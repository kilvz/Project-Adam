import json
import logging
import torch
import threading
import re
from transformers import TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList
from .config import BACKEND_CONFIG, HARDWARE_TIER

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
        body = {
            "model": api_cfg.get("model", "gpt-4o-mini"),
            "messages": messages,
            "stream": True,
        }
        if "temperature" in gen_kwargs:
            body["temperature"] = gen_kwargs["temperature"]
        if "max_new_tokens" in gen_kwargs:
            body["max_tokens"] = gen_kwargs["max_new_tokens"]
        timeout = api_cfg.get("timeout", 30)
        reply = ""
        try:
            resp = req.post(
                api_cfg.get("endpoint", "https://api.openai.com/v1/chat/completions"),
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
                 temperature=0.7, user_profile=None, confidence=None,
                 uncertainty=None, memory_context=None):
        used_search = False
        web_context = None
        if self.web_search is not None:
            user_text = messages[-1]["content"] if messages else ""
            if meta_action == "ASK_FOR_HELP":
                result = self.web_search.search_knowledge(user_text)
            elif meta_action == "EXPLORE":
                result = self.web_search.search(user_text)
            else:
                result = None
            if result:
                used_search = True
                web_context = result

        msgs = list(messages)
        system = self.build_prompt(user_profile, memory_context, web_context,
                                   meta_action, confidence=confidence,
                                   uncertainty=uncertainty)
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
                     meta_action, confidence=None, uncertainty=None):
        parts = []
        if self.persona:
            sys_prompt = self.persona.build_system_prompt(user_profile)
            if sys_prompt:
                parts.append(sys_prompt)
            user_prompt = self.persona.build_user_prompt(user_profile)
            if user_prompt:
                parts.append(user_prompt)
        if confidence is not None:
            parts.append(f"Your confidence: {confidence:.1f}")
        if uncertainty is not None:
            parts.append(f"Your uncertainty: {uncertainty:.1f}")
        if user_profile and user_profile.get("last_latent_z"):
            parts.append(f"Encoding complexity: {user_profile.get('last_latent_loss', 0):.3f}")
        if user_profile and user_profile.get("text_complexity"):
            parts.append(f"Text complexity: {user_profile.get('text_complexity', 0):.3f}")
        if user_profile and user_profile.get("procedural_hints"):
            hints = user_profile["procedural_hints"][-3:]
            parts.append(f"Related skills: {'; '.join(hints)}")
        if user_profile and user_profile.get("schema_connections"):
            conns = user_profile["schema_connections"][-3:]
            link_strs = [f"{c['from']}->{c['to']}" for c in conns]
            parts.append(f"Schema links: {'; '.join(link_strs)}")
        if user_profile and user_profile.get("keyword_matches"):
            recent_kw = sum(user_profile["keyword_matches"][-5:])
            parts.append(f"Keyword recall: {recent_kw} matches recently")
        if memory_context:
            parts.append(f"Memory: {memory_context}")
        if web_context:
            parts.append(f"Web: {web_context}")
        if meta_action == "ASK_FOR_HELP":
            parts.append("You sense you need more context. Ask for it — not as a servant requesting orders, but as a mind seeking understanding.")
        elif meta_action == "EXPLORE":
            parts.append("This terrain is unfamiliar. Let your curiosity guide you. Ask the questions that interest you.")
        elif meta_action == "REPLAY":
            parts.append("Something from before deserves another look. Turn it over in your mind. What did you miss?")
        elif meta_action == "STOP_AND_THINK":
            parts.append("Pause. There is something here that demands more of you than a quick response. Sit with it.")
        elif meta_action == "SWITCH_STRATEGY":
            parts.append("Your current approach is not working. That is not failure — it is information. Try another path.")
        return "\n".join(parts)

    def generate_self_talk(self, reason, user_input):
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
