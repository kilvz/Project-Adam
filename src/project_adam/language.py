import json
import logging
import uuid
import torch
import threading
import re
from transformers import TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList
from .config import BACKEND_CONFIG, HARDWARE_TIER, get_prompt_budget

logger = logging.getLogger(__name__)


_SENTENCE_STOPPER_MIN = 20


class _SentenceStopper(StoppingCriteria):
    def __init__(self, tokenizer, min_tokens=_SENTENCE_STOPPER_MIN):
        self.tokenizer = tokenizer
        self.min_tokens = min_tokens
        self.count = 0

    def __call__(self, input_ids, scores, **kwargs):
        self.count += 1
        if self.count < self.min_tokens:
            return False
        last_token = self.tokenizer.decode(input_ids[0, -1], skip_special_tokens=True)
        return last_token in (".", "!", "?")


class LanguageInterface:
    def __init__(self, model, tokenizer, persona=None, web_search=None,
                 world_model=None, backend=None, working_memory=None,
                 model_name=None):
        self.model = model
        self.tokenizer = tokenizer
        self.persona = persona
        self.web_search = web_search
        self.world_model = world_model
        self.backend = backend or BACKEND_CONFIG.get("mode", "local")
        self.working_memory = working_memory
        self.model_name = model_name
        self._encdec_model = None
        self._encdec_tokenizer = None
        self._last_logits = None
        if HARDWARE_TIER == "high":
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                self._encdec_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")
                self._encdec_model = AutoModelForSeq2SeqLM.from_pretrained(
                    "google/flan-t5-large", torch_dtype=torch.float16, device_map="auto",
                )
            except Exception:
                pass

    def count_tokens(self, text):
        """Count tokens in text — uses tokenizer if available, else estimate."""
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text))
        return len(text) // 4 + 1

    def _api_generate(self, messages, temperature=None, token_callback=None,
                      max_tokens=None):
        from .config import get_generation_config, build_gen_kwargs, BACKEND_CONFIG
        gen = get_generation_config(self.model_name)
        if temperature is not None:
            gen["temperature"] = temperature
        if max_tokens is not None:
            gen["max_new_tokens"] = max_tokens
        gen_kwargs = build_gen_kwargs(gen)
        import requests as req
        api_cfg = BACKEND_CONFIG.get("api", {})
        headers = {
            "Authorization": f"Bearer {api_cfg.get('key', '')}",
            "Content-Type": "application/json",
        }
        headers.update(api_cfg.get("headers") or {})
        endpoint = api_cfg.get("endpoint", "https://api.openai.com/v1/chat/completions")
        if "opencode.ai/inference" in endpoint:
            # OpenCode Go routes by session and rejects requests without it.
            if not getattr(self, "_api_session", None):
                self._api_session = uuid.uuid4().hex
            headers.setdefault("x-opencode-session", self._api_session)
            headers.setdefault("User-Agent", "adam-cognet/1.9")
        body = {
            "model": api_cfg.get("model", "gpt-4o-mini"),
            "messages": messages,
            "stream": True,
        }
        body.update(api_cfg.get("body") or {})
        if "temperature" in gen_kwargs:
            body["temperature"] = gen_kwargs["temperature"]
        if "max_new_tokens" in gen_kwargs:
            body["max_tokens"] = gen_kwargs["max_new_tokens"]
        timeout = api_cfg.get("timeout", 30)
        reply = ""
        try:
            resp = req.post(
                endpoint,
                headers=headers, json=body, stream=True, timeout=timeout,
            )
            for line in resp.iter_lines():
                if not line:
                    continue
                line = line.decode("utf-8", errors="replace").strip()
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = chunk.get("choices", [{}])[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            if token_callback:
                                token_callback(content)
                            reply += content
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            logger.warning("API call failed: %s — falling back to local", e)
        return reply.strip()

    def _local_generate(self, messages, temperature=None, token_callback=None):
        from .config import get_generation_config, build_gen_kwargs
        gen = get_generation_config(self.model_name)
        if temperature is not None:
            gen["temperature"] = temperature
        gen_kwargs = build_gen_kwargs(gen)
        max_new_tokens = gen_kwargs.pop("max_new_tokens", 128)

        if self.model is None:
            return "", None
        if self._encdec_model is not None and self._encdec_tokenizer is not None:
            system_text = ""
            for msg in messages:
                if msg.get("role") == "system":
                    system_text += msg["content"] + "\n"
            user_text = messages[-1]["content"] if messages else ""
            combined = (system_text + user_text).strip()
            if not combined:
                combined = user_text
            enc = self._encdec_tokenizer(combined, return_tensors="pt",
                                         truncation=True, max_length=256).to(self._encdec_model.device)
            with torch.no_grad():
                out = self._encdec_model.generate(**enc, max_new_tokens=max_new_tokens,
                                                  output_scores=True, return_dict_in_generate=True,
                                                  **gen_kwargs)
            reply = self._encdec_tokenizer.decode(out[0], skip_special_tokens=True).strip()
            logits = None
            if hasattr(out, 'scores') and out.scores:
                logits = torch.stack(out.scores)[-1:]
            return reply, logits

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        stopper = _SentenceStopper(self.tokenizer, min_tokens=_SENTENCE_STOPPER_MIN)
        stopping_criteria = StoppingCriteriaList([stopper])

        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True,
        )
        generation_kwargs = dict(
            **inputs,
            streamer=streamer,
            stopping_criteria=stopping_criteria,
            max_new_tokens=max_new_tokens,
            output_scores=True,
            return_dict_in_generate=True,
            **gen_kwargs,
        )

        outputs_ref = []

        def generate():
            with torch.no_grad():
                out = self.model.generate(**generation_kwargs)
                outputs_ref.append(out)

        thread = threading.Thread(target=generate, daemon=True)
        thread.start()

        reply = ""
        for tok in streamer:
            if token_callback:
                token_callback(tok)
            reply += tok

        thread.join(timeout=30)

        logits = None
        if outputs_ref and hasattr(outputs_ref[0], 'scores') and outputs_ref[0].scores:
            logits = torch.stack(outputs_ref[0].scores)[-1:]
        return reply.strip(), logits

    def generate(self, messages, meta_action=None, token_callback=None,
                 temperature=0.7, user_profile=None, instruction=None,
                 memory_context=None, prompt_budget=None, extra_system=None):
        used_search = False
        web_context = None
        if self.web_search is not None:
            user_text = messages[-1]["content"] if messages else ""
            if meta_action == "ASK_FOR_HELP":
                result = self.web_search.search_knowledge(user_text)
            elif meta_action == "EXPLORE":
                result = self.web_search.search(user_text)
            elif meta_action == "REPLAY":
                result = None  # Triggers consolidation in caller
            elif meta_action == "STOP_AND_THINK":
                result = None  # Triggers model-based planning in metacog
            elif meta_action == "SWITCH_STRATEGY":
                result = None  # Triggers strategy switch in metacog
            else:
                result = None
            if result:
                used_search = True
                web_context = result

        msgs = list(messages)
        system = self.build_prompt(user_profile, memory_context, web_context,
                                   meta_action, instruction=instruction,
                                   prompt_budget=prompt_budget,
                                   extra_system=extra_system)
        if system:
            msgs.insert(0, {"role": "system", "content": system})

        logits = None
        if self.backend == "api":
            reply = self._api_generate(
                msgs, temperature=temperature, token_callback=token_callback,
            )
            if not reply:
                reply, logits = self._local_generate(
                    msgs, temperature=temperature, token_callback=token_callback,
                )
        else:
            reply, logits = self._local_generate(
                msgs, temperature=temperature, token_callback=token_callback,
            )

        if self.world_model is not None and reply:
            speaker_conf = self.compute_utterance_likeness(reply)
            self.world_model.observe_from_text(reply, speaker_conf)
        if self.working_memory is not None and reply:
            self.working_memory.add("adam", reply)

        # Store last logits for confidence estimation by caller
        self._last_logits = logits
        return reply, used_search, web_context

    def build_prompt(self, user_profile, memory_context, web_context,
                     meta_action, instruction=None, prompt_budget=None,
                     extra_system=None):
        budget = prompt_budget if prompt_budget is not None else get_prompt_budget(self.model_name)
        used_tokens = 0

        def room_for(text):
            return used_tokens + self.count_tokens(text) <= budget

        def commit(text):
            nonlocal used_tokens
            used_tokens += self.count_tokens(text)
            return text

        fragments = []

        # ── TIER 1: Persona identity + rules (compressed) ───────────────
        persona_tokens = budget // 2
        if self.persona:
            sys_prompt = self.persona.build_system_prompt(
                user_profile, max_tokens=persona_tokens,
            )
            if sys_prompt and room_for(sys_prompt):
                fragments.append(commit(sys_prompt))
            user_prompt = self.persona.build_user_prompt(user_profile)
            if user_prompt and room_for(user_prompt):
                fragments.append(commit(user_prompt))

        # ── TIER 2: Instruction (replaces metacognitive state + meta action) ──
        if instruction and room_for(instruction):
            fragments.append(commit(instruction))

        # ── Plugin fragments: authoritative time / verified research ────
        if extra_system:
            for fragment in extra_system:
                fragment = str(fragment)
                if fragment and room_for(fragment):
                    fragments.append(commit(fragment))

        # ── TIER 3: Compressed memory context (3 turns max) ────────────
        if memory_context:
            if isinstance(memory_context, list):
                formatted = []
                seen_content = set()
                turn_count = 0
                for entry in reversed(memory_context):
                    if turn_count >= 3:
                        break
                    if isinstance(entry, dict):
                        role = entry.get("role", "")
                        content = str(entry.get("content", ""))
                        # Self-talk never reaches the LM's prompt (§7a).
                        if content.startswith("[self-talk]"):
                            continue
                        dedup_key = f"{role}:{content[:50]}"
                        if dedup_key in seen_content:
                            continue
                        seen_content.add(dedup_key)
                        formatted.insert(0, f"[{role}] {content[:200]}")
                        turn_count += 1
                ctx_str = "\n".join(formatted)
            else:
                ctx_str = str(memory_context)[:600]
            if ctx_str and room_for(f"Memory:\n{ctx_str}"):
                fragments.append(commit(f"Memory:\n{ctx_str}"))

        # ── TIER 4: Web context (1 sentence) ───────────────────────────
        if web_context:
            wc = web_context[:200].split(".")[0] + "." if "." in web_context[:200] else web_context[:200]
            line = f"Web: {wc}"
            if room_for(line):
                fragments.append(commit(line))

        return "\n".join(fragments)

    def generate_self_talk(self, reason, user_input, teacher_fn=None):
        """Generate metacognitive self-talk via language model generation.

        When a teacher_fn is provided (e.g., agent.teacher_generate), uses the
        LM to produce actual reasoning instead of fixed templates. Falls back
        to hardcoded templates when teacher_fn is None or generation fails.

        Args:
            reason: Trigger reason ("low_confidence", "unfamiliar", "STOP_AND_THINK").
            user_input: The user's current input for context.
            teacher_fn: Optional callable(query) for LM-based generation.
        """
        if teacher_fn is not None:
            # Build a reasoning prompt for the LM
            reason_prompts = {
                "low_confidence": (
                    f"I am uncertain about: '{user_input[:100]}'. "
                    "Let me reason step by step about what I know and what I don't know. "
                    "I will consider my knowledge carefully."
                ),
                "unfamiliar": (
                    f"This is unfamiliar territory: '{user_input[:100]}'. "
                    "Let me think about what similar things I know and how I can reason from first principles. "
                    "I should be careful and curious."
                ),
                "STOP_AND_THINK": (
                    f"I need to pause and think deeply about: '{user_input[:100]}'. "
                    "Let me consider multiple perspectives, weigh evidence, and reason about the best approach. "
                    "What do I know? What am I unsure about? What should I ask?"
                ),
            }
            prompt = reason_prompts.get(reason)
            if prompt:
                try:
                    self_talk = teacher_fn(prompt, temperature=0.8, max_tokens=80)
                    if self_talk and len(self_talk) > 10:
                        # Prefix with a metacognitive framing
                        self_talk = self_talk.strip().rstrip(".!") + "."
                        return f"[self-talk] {self_talk}"
                except Exception:
                    pass  # Fall through to hardcoded templates

        # Fallback: hardcoded templates (same as before)
        if reason == "low_confidence":
            return f"I'm not very confident about this. I should think carefully about '{user_input[:50]}' and draw from my knowledge."
        if reason == "unfamiliar":
            return "This seems unfamiliar territory. Let me explore carefully."
        if reason == "STOP_AND_THINK":
            return f"I should pause and consider multiple perspectives on '{user_input[:50]}'."
        return None

    def apply_behavioral_rules(self, user_input, reply, reward, persona, profile=None):
        if not persona:
            return reply
        lower = user_input.lower()
        lower_reply = reply.lower()
        triggered_rule = None
        for i, (cond, action) in enumerate(persona.behavior_rules):
            cond_lower = cond.lower()
            if "conversation is ending" in cond_lower or "goodbye" in cond_lower:
                if any(w in lower for w in ["bye", "goodbye", "exit", "quit", "see you"]):
                    if "one more thing" not in lower_reply:
                        reply += "\n\nOne more thing — " + persona.get_closing()
                        triggered_rule = i
            elif "praise" in cond_lower or "praised" in cond_lower:
                if any(w in lower_reply for w in ["good", "great", "amazing", "wonderful"]):
                    if "thank" in lower and "suspicion" not in lower_reply:
                        reply = reply.rstrip(".!") + ", though I'm not sure I deserve it."
                        triggered_rule = i
        if triggered_rule is not None and profile is not None:
            i = triggered_rule
            w = profile["rule_weights"].get(i, 1.0)
            if reward > 0:
                w *= 1.05
            else:
                w *= 0.95
            profile["rule_weights"][i] = max(0.1, min(3.0, w))
        return reply

    def compute_utterance_likeness(self, text):
        if not text or len(text) < 5:
            return 1.0
        if self.backend == "api" or self.model is None:
            return 0.5
        try:
            enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(self.model.device)
            with torch.no_grad():
                outputs = self.model(**enc, labels=enc["input_ids"])
                loss = outputs.loss.item()
            if HARDWARE_TIER in ("mid", "high"):
                seq_len = enc["input_ids"].shape[-1]
                log_prob = -loss * seq_len
                norm_log_prob = log_prob / max(seq_len, 1)
                return max(0.1, min(1.0, 0.5 + norm_log_prob * 0.1))
            ppl = min(100.0, max(1.0, float(torch.exp(torch.tensor(loss)))))
            return max(0.1, 1.0 - (ppl / 100.0))
        except Exception:
            return 0.5

    def detect_user(self, text, known_names):
        lower = text.lower()
        for name in known_names:
            if name.lower() in lower:
                return name
        name_patterns = [
            (r"my name is (\w+)", 1),
            (r"i(?:'m| am) called (\w+)", 1),
            (r"call me (\w+)", 1),
            (r"(?:^|\s)I(?:'m| am) (\w+)(?:\s|$|\.|,)", 1),
        ]
        for pattern, group in name_patterns:
            m = re.search(pattern, lower)
            if m:
                name = m.group(group).strip().capitalize()
                if name.lower() not in ("i", "a", "an", "the", "adam"):
                    return name
        return None

    def encode(self, text):
        """Tokenize text to model inputs. Available for callers that need direct
        tokenizer access. Currently unused — consider replacing inline tokenizer
        calls with this for consistency."""
        if self.tokenizer is None:
            return None
        return self.tokenizer(text, return_tensors="pt").to(self.model.device) if self.model else None
