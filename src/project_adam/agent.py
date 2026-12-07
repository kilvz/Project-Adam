import time
import torch
import json
import threading as _threading
from transformers import AutoModelForCausalLM, AutoTokenizer
try:
    from peft import LoraConfig, get_peft_model
    _HAS_PEFT = True
except ImportError:
    _HAS_PEFT = False
    LoraConfig = None
    get_peft_model = None

import logging
from .config import (BASE_MODEL, MODEL_0_5B,
                     MODEL_CHAIN, DEVICE, HARDWARE_TIER,
                     get_memory_dir, get_4bit_config,
                     BACKEND_CONFIG, SELF_PLAY_CONFIG, DIFFMEMORY_CONFIG,
                     SOMATIC_CONFIG, LORA_CONFIG, OUTCOME_CONFIG)

try:  # optional: from-scratch ZeroLM backend
    from adam_zero.backend import is_zero_model_dir, load_zero_model
    from adam_zero.lora import apply_lora, zero_lora
    _HAS_ZERO_BACKEND = True
except ImportError:
    try:  # the distribution is `adam-zero` but the native package is `zerollm`
        from zerollm.backend import is_zero_model_dir, load_zero_model
        from zerollm.lora import apply_lora, zero_lora
        _HAS_ZERO_BACKEND = True
    except ImportError:
        _HAS_ZERO_BACKEND = False
        is_zero_model_dir = lambda path: False  # noqa: E731
        load_zero_model = apply_lora = zero_lora = None

logger = logging.getLogger(__name__)
from .persona import Persona
from .profiles import UserProfileManager
from .encoder import SensoryEncoder, TextEncoder
from .memory.working import WorkingMemory
from .memory.episodic import EpisodicMemory
from .memory.semantic import SemanticMemory
from .memory.procedural import ProceduralMemory
from .memory.spatial import SpatialMemory
from .language import LanguageInterface
from .sfl import SFLModule
from .metacog import MetacognitiveController
from .search import WebSearch
from .consolidator import OfflineConsolidator
from .selector import ActionSelector
from .rl_core import TDCore as _TDCore, detect_feedback
from .style import StyleProfiler
from .world_model import WorldModel
from .somatic import SomaticMarker
from .efficacy import SelfEfficacyTracker


class CognitiveAgent:
    def __init__(self):
        t0 = time.time()
        model_id = BASE_MODEL
        is_4bit = False
        self.model = None
        self.tokenizer = None
        self._zero_backend = False
        # A from-scratch ZeroLM directory can replace HF Qwen entirely.
        if _HAS_ZERO_BACKEND and is_zero_model_dir(BASE_MODEL):
            try:
                self.model, self.tokenizer = load_zero_model(BASE_MODEL, device=DEVICE)
                self._zero_backend = True
                logger.info("Loaded ZeroLM (from-scratch) backend: %s", BASE_MODEL)
            except Exception as e:
                logger.warning("ZeroLM load failed (%s) — falling back to HF", e)
                self.model = None
                self.tokenizer = None
        if self.model is None:
            candidates = MODEL_CHAIN
            for candidate in candidates:
                try:
                    model_id = candidate
                    self.tokenizer = AutoTokenizer.from_pretrained(model_id)
                    if candidate == MODEL_0_5B:
                        self.model = AutoModelForCausalLM.from_pretrained(
                            model_id, torch_dtype=torch.float16, device_map=DEVICE,
                        )
                        is_4bit = False
                    else:
                        self.model = AutoModelForCausalLM.from_pretrained(
                            model_id,
                            quantization_config=get_4bit_config(),
                            device_map=DEVICE, torch_dtype=torch.float16,
                        )
                        is_4bit = True
                    break
                except Exception as e:
                    is_4bit = False
                    logger.warning("Failed to load %s: %s", candidate, e)
                    continue

        self.model_name = model_id if self.model is not None else None
        self.backend = BACKEND_CONFIG.get("mode", "local")
        self._model_lock = _threading.Lock()
        self._model_status = "ready" if self.model is not None else "unloaded"
        self._model_error = None

        model_dtype = torch.float32
        ht = HARDWARE_TIER
        if self.model is not None:
            self.model.eval()
            model_short = model_id.split("/")[-1].replace("-Instruct", "")
            model_label = f"{model_short}-{'4bit' if is_4bit else 'fp16'}"
            dt = time.time() - t0
            logger.info("Loaded %s: %s params in %ds", model_label, f"{sum(p.numel() for p in self.model.parameters()):,}", dt)
            model_dtype = self.model.dtype
        else:
            logger.warning("No local model loaded — using API backend only")
        l2_dim = 16 if ht in ("mid", "high") else 0  # Level 2 predictive coding on mid/high tiers
        self.sensory_encoder = SensoryEncoder(input_dim=384, latent_dim=64, level2_dim=l2_dim, dtype=model_dtype, hardware_tier=ht).to(DEVICE)

        if HARDWARE_TIER in ("mid", "high"):
            from .encoder import VisionEncoder, AudioEncoder
            enc_dtype = model_dtype
            # Vision and audio encoders are instantiated per architecture.md §1.
            # They are ready for multi-modal input pipelines. When vision or audio
            # data is available, call vision_encoder.train_step() / audio_encoder.train_step().
            # TODO: wire into actual vision/audio data ingestion when multi-modal inputs arrive.
            self.vision_encoder = VisionEncoder(input_dim=2048, latent_dim=128, dtype=enc_dtype, hardware_tier=HARDWARE_TIER).to(DEVICE)
            self.audio_encoder = AudioEncoder(input_dim=1024, latent_dim=64, dtype=enc_dtype, hardware_tier=HARDWARE_TIER).to(DEVICE)
        else:
            self.vision_encoder = None
            self.audio_encoder = None

        self.world_model = WorldModel()
        self._wm_save_path = get_memory_dir() / "world_model.pkl"
        if self._wm_save_path.exists():
            try:
                self.world_model.load(str(self._wm_save_path))
                logger.info("Loaded world model from %s", self._wm_save_path)
            except Exception:
                logger.debug("Could not load world model, starting fresh")
        self._dm_save_path = get_memory_dir() / "diffmemory.pt"
        self._cognitive_state_path = get_memory_dir() / "cognitive_state.pt"
        self.web_search = WebSearch()
        self.working_memory = WorkingMemory(max_turns=64)
        self.language = LanguageInterface(self.model, self.tokenizer, persona=None, web_search=self.web_search, world_model=self.world_model, backend=self.backend, working_memory=self.working_memory, model_name=self.model_name)
        self.episodic_memory = EpisodicMemory()
        self.semantic_memory = SemanticMemory()
        self.procedural_memory = ProceduralMemory()
        self.spatial_memory = SpatialMemory()
        self.persona = Persona()
        self.persona.load_learned(get_memory_dir() / "persona_learned.md")
        self.style_global = StyleProfiler.load(get_memory_dir() / "style_global.json")
        self._style_save_counter = 0
        from .persona_manager import _get_persona_tier
        _tier = _get_persona_tier(self)
        self.persona._max_rules = _tier["max_rules"]
        self.persona._max_phrases = _tier["max_phrases"]
        self.language.persona = self.persona
        self.metacognitive = MetacognitiveController()
        self.efficacy_tracker = SelfEfficacyTracker(window=20)
        self.metacognitive.set_efficacy_tracker(self.efficacy_tracker)
        self.working_memory.pfc_gate_fn = lambda rel: self.metacognitive.compute_gate(
            self.metacognitive._last_confidence, rel
        )

        self._current_adapter = "base"
        self._last_reply = ""
        self._last_user_input = None
        self._lora_optimizer = None
        self._lora_replay = []
        self._lora_val = []
        self._lora_best_val = float("inf")
        self._lora_warned_no_model = False
        self._lora_seen = 0
        self._teacher_source = "none"
        self._adapter_dir = get_memory_dir() / "adapters"
        self._adapter_dir.mkdir(exist_ok=True)
        if self.model is not None and self._zero_backend:
            wrapped = apply_lora(self.model, targets=("q_proj", "v_proj"), r=8, alpha=16)
            self.model.eval()
            lora_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            logger.info("ZeroLM LoRA adapters: %d projections, %s trainable params (%s)",
                        wrapped, f"{lora_trainable:,}", self._current_adapter)
        elif self.model is not None and _HAS_PEFT:
            self._lora_config = LoraConfig(
                r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(self.model, self._lora_config)
            self.model.eval()
            lora_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            logger.info("LoRA adapters: %s trainable params (%s)", f"{lora_trainable:,}", self._current_adapter)
        else:
            logger.info("LoRA disabled — no local model")

        self.sfl_module = SFLModule(n_features=7).to(DEVICE)
        self.td_core = _TDCore(n_features=7)

        self.somatic_marker = SomaticMarker(
            input_dim=SOMATIC_CONFIG.get("input_dim", 16),
            hidden_dim=SOMATIC_CONFIG.get("hidden_dim", 8),
            lr=SOMATIC_CONFIG.get("lr", 1e-3),
        )
        if SOMATIC_CONFIG.get("enabled", True):
            logger.info("SomaticMarker active (input=%d, hidden=%d)",
                        self.somatic_marker.net[0].in_features,
                        self.somatic_marker.net[2].out_features)

        self.diffmemory = None
        if DIFFMEMORY_CONFIG.get("enabled"):
            from .memory.diffmemory import DiffMemory
            self.diffmemory = DiffMemory(
                dim=DIFFMEMORY_CONFIG.get("dim", 384),
                hidden_mult=DIFFMEMORY_CONFIG.get("hidden_mult", 4),
                depth=DIFFMEMORY_CONFIG.get("depth", 2),
                max_patterns=DIFFMEMORY_CONFIG.get("max_patterns", 200),
                surprise_threshold=DIFFMEMORY_CONFIG.get("surprise_threshold", 0.15),
                momentum_beta=DIFFMEMORY_CONFIG.get("momentum_beta", 0.9),
                momentum_scale=DIFFMEMORY_CONFIG.get("momentum_scale", 0.5),
                weight_decay=DIFFMEMORY_CONFIG.get("weight_decay", 1e-4),
                lr=DIFFMEMORY_CONFIG.get("lr", 1e-3),
                loss_fn=DIFFMEMORY_CONFIG.get("loss_fn", "mse"),
                gradient_surprise_scale=DIFFMEMORY_CONFIG.get("gradient_surprise_scale", 0.5),
                device=DEVICE,
            )
            if self._dm_save_path.exists():
                try:
                    dm_state = torch.load(str(self._dm_save_path), map_location=DEVICE, weights_only=True)
                    self.diffmemory.load_state_dict(dm_state)
                    logger.info("Loaded diffmemory state from %s", self._dm_save_path)
                except Exception:
                    logger.debug("Could not load diffmemory state, starting fresh")

        if self.episodic_memory.embedder:
            self.working_memory.set_embedder(self.episodic_memory.embedder)
        self.working_memory.set_episodic_memory(self.episodic_memory)

        if self.episodic_memory.embedder:
            self.procedural_memory.set_embedder(self.episodic_memory.embedder)

        self.text_encoder = TextEncoder(
            input_dim=384, latent_dim=128, dtype=model_dtype,
            hardware_tier=ht,
        ).to(DEVICE) if DEVICE else TextEncoder(
            input_dim=384, latent_dim=128, dtype=model_dtype,
            hardware_tier=ht,
        )
        self._multimodal_store = {"vision": [], "audio": []}

        if self._cognitive_state_path.exists():
            try:
                cs = torch.load(str(self._cognitive_state_path), map_location=DEVICE, weights_only=True)
                if "sensory_encoder" in cs:
                    self.sensory_encoder.load_state_dict(cs["sensory_encoder"])
                    self.sensory_encoder.optimizer.load_state_dict(cs["sensory_encoder_optim"])
                if "text_encoder" in cs:
                    self.text_encoder.load_state_dict(cs["text_encoder"])
                    self.text_encoder.optimizer.load_state_dict(cs["text_encoder_optim"])
                if "somatic_marker" in cs:
                    self.somatic_marker.load_state_dict(cs["somatic_marker"])
                    self.somatic_marker.optimizer.load_state_dict(cs["somatic_marker_optim"])
                if "sfl_module" in cs:
                    self.sfl_module.load_state_dict(cs["sfl_module"])
                    self.sfl_module.q_history.extend(cs.get("sfl_q_history", []))
                if "td_core_value" in cs:
                    self.td_core.value_net.load_state_dict(cs["td_core_value"])
                    self.td_core.actor_net.load_state_dict(cs["td_core_actor"])
                    self.td_core.eligibility = cs.get("td_core_eligibility", {})
                    self.td_core.rpe_history = cs.get("td_core_rpe_history", [])
                    self.td_core.last_features = cs.get("td_core_last_features")
                if "metacog_policy" in cs:
                    self.metacognitive._policy.load_state_dict(cs["metacog_policy"])
                    self.metacognitive._optimizer.load_state_dict(cs["metacog_optimizer"])
                    meta = cs.get("metacog_meta", {})
                    self.metacognitive.confidence_history.extend(meta.get("confidence_history", []))
                    self.metacognitive.recent_confidence.extend(meta.get("recent_confidence", []))
                    self.metacognitive.recent_rewards.extend(meta.get("recent_rewards", []))
                    self.metacognitive.total = meta.get("total", 0)
                    self.metacognitive.consecutive_low_confidence = meta.get("consecutive_low_confidence", 0)
                    self.metacognitive._last_confidence = meta.get("_last_confidence", 0.5)
                    self.metacognitive.total_interactions = meta.get("total_interactions", 0)
                    self.metacognitive.slow_path_used = meta.get("slow_path_used", 0)
                    self.metacognitive.last_action = meta.get("last_action", "proceed")
                    self.metacognitive._last_action_idx = meta.get("_last_action_idx")
                    self.metacognitive._last_features = meta.get("_last_features")
                    self.metacognitive._action_counts = meta.get("_action_counts", {a: 0 for a in ["EXPLORE","REPLAY","ASK_FOR_HELP","STOP_AND_THINK","SWITCH_STRATEGY"]})
                    self.metacognitive._action_rewards = meta.get("_action_rewards", {a: [] for a in ["EXPLORE","REPLAY","ASK_FOR_HELP","STOP_AND_THINK","SWITCH_STRATEGY"]})
                logger.info("Loaded cognitive state from %s", self._cognitive_state_path)
            except Exception:
                logger.debug("Could not load cognitive state, starting fresh")

        self.action_selector = ActionSelector(
            self.language,
            self.episodic_memory, self.semantic_memory,
            self.metacognitive, self.world_model, self.spatial_memory,
            self.persona, td_core=self.td_core,
        )
        self.consolidator = OfflineConsolidator(
            self.episodic_memory, self.semantic_memory,
            world_model=self.world_model,
            embedder=self.episodic_memory.embedder,
            td_core=self.td_core,
            procedural_memory=self.procedural_memory,
            diffmemory=self.diffmemory,
        )
        self.user_profiles = UserProfileManager()
        self.consolidator.user_profiles = self.user_profiles
        self.current_profile = None
        self._current_user = ""

        self.self_play = None
        if SELF_PLAY_CONFIG.get("enabled"):
            from .self_play import SelfPlayLearner
            self.self_play = SelfPlayLearner(self, SELF_PLAY_CONFIG)
            self.self_play.start()
            logger.info("Self-play started: interval=%ds batch=%d strategies=%s",
                        self.self_play.interval, self.self_play.batch_size,
                        self.self_play.strategies)

        from .persona_manager import PersonaManager
        self.persona_manager = PersonaManager()

        self._idle_consolidation_thread = _threading.Thread(
            target=self._idle_consolidation_loop, daemon=True,
        )
        self._idle_consolidation_thread.start()

    def _idle_consolidation_loop(self):
        """Background thread: runs consolidation every 300s when conversation active."""
        while True:
            _threading.Event().wait(300)
            try:
                if self.consolidator and self.working_memory.turns:
                    self.consolidator.merge_episodes()
                    logger.debug("[idle-consolidation] Background consolidation complete")
            except Exception:
                logger.debug("[idle-consolidation] Error during background cycle", exc_info=True)

    def _build_td_features(self, user_input, reward):
        profile = self.current_profile or {}
        sentiment = profile.get("avg_sentiment", 0.0)
        engagement = min(1.0, len(user_input) / 100.0)
        interaction_norm = min(1.0, profile.get("interaction_count", 0) / 100.0)
        topic_count = min(1.0, len(profile.get("topics", {})) / 20.0)
        sfl_q = self.sfl_module.q_history[-1] if self.sfl_module.q_history else 0.0
        enc_sparsity = 0.0
        enc_complexity = 0.0
        text_complexity = 0.0
        if hasattr(self, 'text_encoder') and self.episodic_memory.embedder is not None:
            emb = self.episodic_memory.encode(user_input)
            if emb.shape[-1] == self.text_encoder.encoder[0].in_features:
                with torch.no_grad():
                    x_t = torch.as_tensor(emb, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                    x_t = x_t.to(dtype=next(self.text_encoder.parameters()).dtype)
                    _, vae_loss = self.text_encoder.forward(x_t)
                    text_complexity = float(vae_loss)
        if hasattr(self, 'sensory_encoder') and self.episodic_memory.embedder is not None:
            emb = self.episodic_memory.encode(user_input)
            if emb.shape[-1] == self.sensory_encoder.encoder[0].in_features:
                with torch.no_grad():
                    x_t = torch.as_tensor(emb, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                    x_t = x_t.to(dtype=next(self.sensory_encoder.parameters()).dtype)
                    z, _ = self.sensory_encoder.forward(x_t)
                    enc_sparsity = float((torch.abs(z) < 0.01).float().mean())
                    enc_complexity = float(self.sensory_encoder.compute_complexity(x_t))
        sem_confidence = 0.0
        if hasattr(self, 'semantic_memory') and user_input.strip():
            results = self.semantic_memory.retrieve(user_input, k=1)
            if results:
                sem_confidence = float(results[0][2])
        return [sentiment, engagement, interaction_norm, topic_count, sfl_q, enc_sparsity, sem_confidence], enc_complexity, text_complexity

    def _observe_style(self, text):
        """Track how this person writes and, periodically, evolve the persona."""
        self.style_global.observe(text)
        if self.current_profile is not None:
            profiler = StyleProfiler.from_dict(self.current_profile.get("style"))
            profiler.observe(text)
            self.current_profile["style"] = profiler.to_dict()
            self.current_profile["voice_note"] = profiler.describe()
        self._style_save_counter += 1
        if self._style_save_counter % 5 == 0:
            try:
                self.style_global.save(get_memory_dir() / "style_global.json")
            except OSError:
                logger.debug("style save failed", exc_info=True)
        if self.style_global.n and self.style_global.n % 30 == 0:
            try:
                self._evolve_persona()
            except Exception:
                logger.debug("persona evolution failed", exc_info=True)

    def _evolve_persona(self):
        """Fold aggregate interaction style (and approved replies) into the overlay."""
        note = ""
        examples = [
            e for e in self.episodic_memory.episodes[-40:]
            if e.get("action") and e.get("reward", 0.0) >= 0.4
        ]
        if self.backend == "api" and examples and self.persona is not None:
            sample = "\n".join(
                f"User: {e.get('text', '')[:160]}\nAdam: {e.get('action', '')[:160]}"
                for e in examples[-5:]
            )
            prompt = (
                "Here is how people have been talking to you and what they approved.\n"
                f"{sample}\n\n"
                "Write 3-5 short bullet points describing the voice you should keep "
                "developing (tone, rhythm, what to avoid). No preamble."
            )
            try:
                note = (self.teacher_generate(prompt, temperature=0.4, max_tokens=160) or "").strip()
            except Exception:
                note = ""
        if len(note) < 20:
            note = self.style_global.describe_long()
        if not note:
            return
        path = get_memory_dir() / "persona_learned.md"
        if path.exists():
            try:
                (get_memory_dir() / "persona_learned.md.bak").write_text(
                    path.read_text(encoding="utf-8"), encoding="utf-8",
                )
            except OSError:
                pass
        stamp = time.strftime("%Y-%m-%d %H:%M")
        path.write_text(
            f"# Learned persona\n_updated {stamp} after {self.style_global.n} turns_\n\n"
            f"{note[:800]}\n",
            encoding="utf-8",
        )
        self.persona.load_learned(path)
        logger.info("[persona] overlay updated after %d turns", self.style_global.n)

    def _learn_from_turn(self, user_input, reply, prior, td_features,
                         enc_complexity, text_complexity):
        """Close the credit-assignment loop once the reply exists.

        R = 0.7 * outcome(reply) + 0.3 * engagement_prior. The outcome term is
        what the reference architecture assumes: a signal that depends on what
        the agent actually said. Explicit feedback is stronger and arrives one
        turn late (_apply_delayed_feedback).
        """
        outcome = _TDCore.compute_outcome_reward(
            user_input, reply,
            prev_reply=getattr(self, "_last_reply", ""),
            embedder=self.episodic_memory.embedder,
            repeat_ok=(user_input == getattr(self, "_last_user_input", None)),
        )
        reward = max(-1.0, min(1.0,
            OUTCOME_CONFIG["outcome_weight"] * outcome
            + OUTCOME_CONFIG["prior_weight"] * prior))
        ref_point = self.current_profile.get("avg_sentiment", 0.0) if self.current_profile else 0.0
        rpe = self.td_core.update(
            reward, td_features, reference_point=ref_point,
            probability=float(self.metacognitive._last_confidence or 0.5),
        )

        if self.episodic_memory.episodes:
            self.episodic_memory.episodes[-1].update({
                "reward": reward,
                "outcome": outcome,
                "rpe": rpe,
                "td_features": td_features,
                "enc_sparsity": td_features[5],
                "enc_complexity": enc_complexity,
                "text_complexity": text_complexity,
            })

        # Predictive-coding encoder learns from the outcome-driven RPE.
        if self.episodic_memory.embedder is not None:
            emb = self.episodic_memory.encode(user_input)
            if emb.shape[-1] == self.sensory_encoder.encoder[0].in_features:
                x_t = torch.as_tensor(emb, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                x_t = x_t.to(dtype=next(self.sensory_encoder.parameters()).dtype)
                enc_conf = self.metacognitive.estimate_confidence(None)[0]
                loss_val, z = self.sensory_encoder.train_step(x_t, rpe * max(0.5, enc_conf))
                if self.episodic_memory.episodes:
                    latent_z_list = z[0].tolist()
                    self.episodic_memory.episodes[-1]["latent_z"] = latent_z_list
                    self.episodic_memory.episodes[-1]["latent_loss"] = loss_val
                    if self.current_profile is not None:
                        self.current_profile["last_latent_z"] = latent_z_list[:5]
                        self.current_profile["last_latent_loss"] = round(loss_val, 4)
                        self.current_profile["text_complexity"] = round(text_complexity, 4)

        features = self._build_sfl_features(user_input)
        f_t = torch.as_tensor(features, dtype=torch.float32, device=DEVICE)
        self.sfl_module.update(f_t, rpe, probability=self.metacognitive._last_confidence)
        q_value = self.sfl_module(f_t).item()
        if self.episodic_memory.episodes:
            self.episodic_memory.episodes[-1]["sfl_q"] = q_value

        sentiment_val = (
            self.current_profile.get("avg_sentiment", 0.0) if self.current_profile else 0.0
        )
        engagement_val = min(1.0, len(user_input) / 100.0)
        self.efficacy_tracker.update(
            rpe, sfl_q=q_value, sentiment=sentiment_val, engagement=engagement_val,
        )

        if self.current_profile is not None:
            self.current_profile["last_reward"] = round(reward, 4)
            self.current_profile["last_outcome"] = round(outcome, 4)
            self.current_profile["last_rpe"] = round(rpe, 4)

        self._last_reply = reply if isinstance(reply, str) else ""
        self._last_user_input = user_input
        return reward, rpe, q_value

    def _apply_delayed_feedback(self, polarity, strength):
        """Attribute explicit user feedback to the previous reply (one turn late).

        This is real credit assignment: the outcome is the user's reaction to
        what Adam said, which is only observable on the next turn.
        """
        episodes = self.episodic_memory.episodes
        if not episodes:
            return
        prev = episodes[-1]
        if not str(prev.get("action") or "").strip():
            return

        signal = float(polarity) * float(strength)
        old = float(prev.get("reward", 0.0) or 0.0)
        # Feedback dominates the proxy heuristic.
        w = OUTCOME_CONFIG["feedback_weight"]
        new = max(-1.0, min(1.0, (1.0 - w) * old + w * signal))
        prev["reward"] = new
        prev["feedback"] = signal
        prev["rpe"] = float(prev.get("rpe", 0.0) or 0.0) + 0.5 * signal

        if self.current_profile is not None:
            rh = self.current_profile.get("reward_history")
            if rh:
                rh[-1] = round(new, 3)
            self.current_profile["feedback_total"] = round(
                float(self.current_profile.get("feedback_total", 0.0)) + signal, 4,
            )

        self.procedural_memory.update_from_rpe(signal)
        self._update_rule_weights(new)
        try:
            sentiment = (
                self.current_profile.get("avg_sentiment", 0.0) if self.current_profile else 0.0
            )
            self.efficacy_tracker.update(signal, sentiment=sentiment)
        except Exception:
            logger.debug("efficacy update from feedback failed", exc_info=True)
        logger.info("[feedback] previous reply %+.2f (strength %.2f) -> reward %.2f",
                    signal, strength, new)

    def chat(self, user_input, token_callback=None, image=None, audio=None,
             user_id=None):
        with self._model_lock:
            if self._model_status == "loading":
                return "My model is currently loading. Please wait a moment and try again."
            if self._model_status == "error":
                return f"My model encountered an error: {self._model_error}. Use adam_load_model to switch to a different model."
        self.working_memory.add("user", user_input)
        if image is not None or audio is not None:
            self._ingest_multimodal(image=image, audio=audio)
        self.working_memory.set_goal("understand the user and respond thoughtfully")

        known_names = self.user_profiles.list_users()
        detected = self.language.detect_user(user_input, known_names)
        # An explicit id (API / web client) takes precedence over name detection,
        # so many participants can share one process.
        explicit_user = str(user_id).strip() if user_id else ""
        if explicit_user:
            if explicit_user != getattr(self, "_current_user", "") and getattr(self, "_current_user", ""):
                self.working_memory.clear()
            self.current_profile = self.user_profiles.set_current(explicit_user)
            self._switch_adapter(explicit_user)
        elif detected:
            is_new = detected not in known_names
            if detected != getattr(self, "_current_user", "") and getattr(self, "_current_user", ""):
                self.working_memory.clear()
            self.current_profile = self.user_profiles.set_current(detected)
            if is_new:
                logger.info("hello %s, storing your profile", detected)
            else:
                logger.info("welcome back %s", detected)
            self._switch_adapter(detected)

        elif self.current_profile is None:
            self.current_profile = self.user_profiles.get_or_create("Stranger")
        self._current_user = self.current_profile.get("name", "")
        current_username = self._current_user
        # Each user gets a stable latent partition (property 10).
        self.semantic_memory.set_identity(current_username)
        self._observe_style(user_input)

        # Delayed outcome: explicit feedback in THIS message evaluates the
        # PREVIOUS reply, so credit it to the previous episode before acting.
        feedback, feedback_strength = detect_feedback(user_input)
        if feedback and self.episodic_memory.episodes:
            self._apply_delayed_feedback(feedback, feedback_strength)

        facts = self.semantic_memory.extract_facts(user_input)
        for cat, fact in facts:
            self.semantic_memory.add(cat, fact)
            self.episodic_memory.add(fact, reward=0.7, username=current_username)

        speaker_conf = self.language.compute_utterance_likeness(user_input)
        self.world_model.observe_from_text(user_input, speaker_conf)

        spatial_rels = self.spatial_memory.extract_from_text(user_input)
        for rel in spatial_rels:
            self.episodic_memory.add(f"[spatial] {rel} mentioned", reward=0.3, username=current_username)

        is_question = any(user_input.lower().startswith(w)
                          for w in ["what", "why", "how", "when", "where",
                                    "who", "which", "does", "is", "are", "can"]) \
                      and "?" in user_input
        if is_question and not facts:
            sem_retrieval = self.semantic_memory.retrieve(user_input, 3)
            sem_conf = max([s for _, _, s in sem_retrieval], default=0)
            self.metacognitive.record_retrieval(sem_conf, bool(sem_retrieval))
            if sem_conf < 0.25:
                result = self.web_search.search(user_input)
                if result:
                    for cat in ["name", "location", "likes", "preference", "dislikes"]:
                        if cat in user_input.lower():
                            self.semantic_memory.add(cat, result[:200])
                            break
                    else:
                        self.semantic_memory.add("web_knowledge", result[:300])
                    self.episodic_memory.add(f"[auto-search] {result[:200]}", reward=0.4, username=current_username)
                knowledge = self.web_search.search_knowledge(user_input)
                if knowledge:
                    self.semantic_memory.add("knowledge", knowledge[:300])
                    self.episodic_memory.add(f"[knowledge] {knowledge[:200]}", reward=0.3, username=current_username)

        if facts:
            hypothesis = f"User seems to be sharing information about {' and '.join(c for c, _ in facts)}"
        elif is_question:
            hypothesis = f"User is asking: {user_input}"
        else:
            hypothesis = f"User said: {user_input[:80]}"
        self.working_memory.push_hypothesis(hypothesis)

        self.episodic_memory.add(user_input, context=str(self.working_memory.get_context(4)), backend=self.backend, username=current_username)

        # Engagement prior only. The reward the agent actually learns from is
        # the OUTCOME of its reply, scored after generation (_learn_from_turn).
        prior = _TDCore.compute_reward(
            user_input, self.current_profile, self.episodic_memory.embedder,
        )

        td_features, enc_complexity, text_complexity = self._build_td_features(user_input, prior)
        last_rpe = self.current_profile.get("last_rpe", 0.0) if self.current_profile else 0.0
        last_q = self.current_profile.get("last_q", 0.0) if self.current_profile else 0.0

        topics = self.semantic_memory.extract_topics(user_input, self.episodic_memory.embedder)
        for sid in list(self.semantic_memory.schemas.keys())[:2]:
            related = self.semantic_memory.traverse(sid, "assimilated_from", max_hops=1)
            if related:
                sc = self.current_profile.setdefault("schema_connections", [])
                sc.append({"from": sid, "to": related[0][0], "via": related[0][1]})
                if len(sc) > 100:
                    self.current_profile["schema_connections"] = sc[-100:]
        self._update_user_profile(user_input, prior, topics)
        kw_username = self.current_profile.get("name") if self.current_profile else None
        kw_results = self.episodic_memory.search_by_keyword(user_input, username=kw_username)
        if kw_results:
            km = self.current_profile.setdefault("keyword_matches", [])
            km.append(len(kw_results))
            if len(km) > 100:
                self.current_profile["keyword_matches"] = km[-100:]
        self._mint_custom_rules(user_input)

        self.procedural_memory.update_from_rpe(last_rpe)
        if prior < 0:
            self.procedural_memory.record_failure(user_input)

        confidence, _ = self.metacognitive.estimate_confidence(None)
        talk_reason = self.metacognitive.should_self_talk(confidence, last_q)
        self_talk = self.language.generate_self_talk(talk_reason, user_input, teacher_fn=self.teacher_generate)

        procedural_hint = self.procedural_memory.retrieve(user_input)
        if procedural_hint and self.current_profile:
            ph = self.current_profile.setdefault("procedural_hints", [])
            ph.append(procedural_hint[:100])
            if len(ph) > 100:
                self.current_profile["procedural_hints"] = ph[-100:]

        # DiffMemory retrieval — inject patterns into profile for system prompt
        if self.diffmemory is not None and self.episodic_memory.embedder is not None:
            try:
                emb = self.episodic_memory.encode(user_input)
                patterns = self.diffmemory.retrieve(emb, k=3)
                if patterns:
                    pattern_texts = [p[0] for p in patterns if p[0]]
                    if pattern_texts:
                        self.current_profile["memory_patterns"] = pattern_texts
            except Exception:
                pass

        temperature = self.sfl_module.compute_temperature()
        # Time-pressure: increases with session length to bias toward fast path
        turn_count = len(self.working_memory.turns)
        time_pressure = min(1.0, turn_count / 64.0)

        # Somatic marker prediction for this turn's decision (Rev G)
        somatic_bias = 0.0
        if self.current_profile is not None and SOMATIC_CONFIG.get("enabled", True):
            try:
                sentiment = self.current_profile.get("avg_sentiment", 0.0)
                engagement = min(1.0, len(user_input) / 100.0)
                somatic_features = self.somatic_marker.build_features(
                    self.current_profile, last_rpe, sentiment, engagement
                )
                somatic_pred, somatic_hidden = self.somatic_marker.forward(somatic_features)
                self.current_profile["somatic_state"] = somatic_hidden.tolist()
                somatic_bias = somatic_pred.item()
            except Exception:
                logger.debug("somatic marker prediction failed", exc_info=True)

        reply, used_search, web_context, meta_action = self.action_selector.select(
            user_input, self.working_memory.get_gated_context(),
            user_profile=self.current_profile,
            sfl_q=last_q, temperature=temperature,
            token_callback=token_callback,
            time_pressure=time_pressure,
            somatic_bias=somatic_bias,
        )

        reward, rpe, q_value = self._learn_from_turn(
            user_input, reply, prior, td_features, enc_complexity, text_complexity,
        )

        self.action_selector.record_efe_outcome(rpe)

        self.procedural_memory.record(reply, self.current_profile.get("name", "") if self.current_profile else "", reward)

        if self_talk:
            self.working_memory.add("adam", f"[self-talk] {self_talk}")

        if meta_action == "REPLAY":
            self.consolidator.merge_episodes()
            self.spatial_memory.consolidate()
        elif meta_action == "proceed" and not used_search:
            self.action_selector.record_fast_outcome(rpe)

        self.working_memory.pop_hypothesis()

        if meta_action == "EXPLORE" and self.self_play is not None:
            self.self_play._run_immediately.set()

        # Update confidence from generation logits for next turn (B-C4)
        if hasattr(self.language, '_last_logits') and self.language._last_logits is not None:
            self.metacognitive.estimate_confidence(self.language._last_logits)

        reply = self.language.apply_behavioral_rules(
            user_input, reply, reward, self.persona, self.current_profile
        )
        self.episodic_memory.update_last_action(reply, backend=self.backend)
        if self.working_memory.turns:
            self.working_memory.turns[-1]["content"] = reply
        self._update_rule_weights(reward)

        self.metacognitive.record_outcome(used_search, reward=reward)
        needs_search = confidence is not None and self.metacognitive.should_search(confidence)
        if self.current_profile is not None:
            if needs_search and not used_search:
                self.current_profile["needs_search"] = True
            else:
                self.current_profile.pop("needs_search", None)
        self.metacognitive.learn(reward)

        if self.current_profile is not None:
            self.current_profile["last_q"] = round(q_value, 3)
            self.current_profile.setdefault("q_history", []).append(round(q_value, 3))
            self.current_profile.setdefault("reward_history", []).append(round(reward, 3))
            self.current_profile.setdefault("rpe_history", []).append(round(rpe, 3))
            if len(self.current_profile["q_history"]) > 100:
                self.current_profile["q_history"] = self.current_profile["q_history"][-100:]
                self.current_profile["reward_history"] = self.current_profile["reward_history"][-100:]
                self.current_profile["rpe_history"] = self.current_profile["rpe_history"][-100:]

        # Somatic marker online update (post-RPE, per architecture section 4f)
        if self.current_profile is not None and SOMATIC_CONFIG.get("enabled", True):
            try:
                sentiment = self.current_profile.get("avg_sentiment", 0.0)
                engagement = min(1.0, len(user_input) / 100.0)
                somatic_features = self.somatic_marker.build_features(
                    self.current_profile, rpe, sentiment, engagement
                )
                somatic_error, pred_before = self.somatic_marker.update(reward, somatic_features)
                self.current_profile["_last_somatic_error"] = round(somatic_error, 4)
                self.current_profile["_last_somatic_pred"] = round(pred_before, 4)
                if self.episodic_memory.episodes:
                    self.episodic_memory.episodes[-1]["somatic_error"] = round(somatic_error, 4)
            except Exception:
                logger.debug("somatic marker update failed", exc_info=True)

        if self.current_profile is not None:
            count = self.current_profile.get("interaction_count", 0)
            if count > 0 and count % max(1, LORA_CONFIG.get("every_n_interactions", 10)) == 0:
                self._lora_train_step(rpe)
                self._save_cognitive_state()

        try:
            self.user_profiles.save()
        except Exception:
            logger.debug("Failed to save user profiles", exc_info=True)

        return reply

    def _build_sfl_features(self, user_input):
        profile = self.current_profile or {}
        sentiment = profile.get("avg_sentiment", 0.0)
        engagement = min(1.0, len(user_input) / 100.0)
        interaction_norm = min(1.0, profile.get("interaction_count", 0) / 100.0)
        topic_novelty = 0.0
        topics = self.semantic_memory.extract_topics(user_input, self.episodic_memory.embedder if hasattr(self, 'episodic_memory') else None)
        known = profile.get("topics", {})
        if topics:
            novel = sum(1 for t in topics if t not in known)
            topic_novelty = min(1.0, novel / max(len(topics), 1))
        # Recency signal from first_seen (L1/H3)
        first_seen = profile.get("first_seen", 0)
        now = time.time()
        session_freshness = min(1.0, (now - first_seen) / 3600.0) if first_seen else 0.0
        # Majority opinion weighted by RPE volatility (L1)
        rh = profile.get("reward_history", [])
        rpe_h = profile.get("rpe_history", [])
        if rh:
            base = sum(rh[-10:]) / max(len(rh[-10:]), 1)
            if rpe_h:
                volatility = sum(abs(r) for r in rpe_h[-10:]) / max(len(rpe_h[-10:]), 1)
                volatility = max(0.01, volatility)
                majority_opinion = base / (1.0 + volatility)
            else:
                majority_opinion = base
        else:
            majority_opinion = 0.0
        expert_endorsement = engagement * (0.5 + 0.5 * abs(sentiment))
        popularity = session_freshness
        return [sentiment, engagement, interaction_norm, topic_novelty,
                majority_opinion, expert_endorsement, popularity]

    def _update_user_profile(self, user_input, reward, topics):
        if self.current_profile is None:
            return
        name = self.current_profile.get("name", "Stranger")
        self.user_profiles.update_after_turn(name, user_input, reward, topics)

    def _update_rule_weights(self, reward):
        if self.current_profile is None or not self.persona.behavior_rules:
            return
        profile = self.current_profile
        for i in range(len(self.persona.behavior_rules)):
            w = profile["rule_weights"].get(i, 1.0)
            if reward > 0.3:
                w *= 1.05
            elif reward < -0.3:
                w *= 0.95
            profile["rule_weights"][i] = max(0.1, min(3.0, w))

    def _mint_custom_rules(self, user_input=""):
        if self.current_profile is None:
            return
        profile = self.current_profile
        topics = profile.get("topics", {})
        existing_rules = {(c.lower(), a.lower()) for c, a in profile.get("custom_rules", [])}
        for topic, count in topics.items():
            if count >= 5:
                cond = f"{topic} comes up"
                action = f"engage with curiosity and wonder about {topic}, relating it to your own experience as an AI"
                if (cond.lower(), action.lower()) not in existing_rules:
                    if not any(topic in c for c, _ in profile.get("custom_rules", [])):
                        profile.setdefault("custom_rules", []).append((cond, action))
                        logger.info("minted new rule: If %s, then %s...", cond, action[:50])
        # Adopt distinctive user phrases for reuse in system prompt (H3)
        import re as _re
        if user_input:
            adopted = profile.setdefault("adopted_phrases", {})
            words = _re.findall(r'\b[A-Z][a-z]{3,}\b', user_input)
            for word in words:
                entry = adopted.setdefault(word, {"count": 0})
                entry["count"] += 1
            if len(adopted) > 20:
                profile["adopted_phrases"] = dict(
                    sorted(adopted.items(), key=lambda x: -x[1]["count"])[:20]
                )

    def _lora_example(self, ep):
        """Format one episode as a masked chat example, or None if unusable."""
        text = ep.get("text", "")
        action = ep.get("action", "")
        if not text or not action or len(text) < 5 or len(action) < 2:
            return None
        return (
            f"<|im_start|>user\n{text}<|im_end|>\n"
            f"<|im_start|>assistant\n{action}<|im_end|>"
        )

    def _lora_format_examples(self, episodes, max_examples=8):
        examples = []
        for ep in episodes[-max_examples:]:
            ex = self._lora_example(ep)
            if ex:
                examples.append(ex)
        return examples

    def _lora_encode(self, example):
        """Tokenize an example and mask everything before the assistant turn."""
        cfg = LORA_CONFIG
        enc = self.tokenizer(
            example, return_tensors="pt", truncation=True,
            max_length=cfg["max_length"],
        ).to(next(self.model.parameters()).device)
        labels = enc["input_ids"].clone()
        assist_ids = self.tokenizer("<|im_start|>assistant", add_special_tokens=False)["input_ids"]
        if assist_ids:
            assist_tok = assist_ids[0]
            idx = (labels[0] == assist_tok).nonzero()
            if idx.numel() > 0:
                labels[0, :idx[0, 0]] = -100
        return enc, labels

    def _lora_loss(self, items):
        """Mean reward-weighted loss over `items` (no grad updates)."""
        total, n = 0.0, 0
        for ep in items:
            ex = self._lora_example(ep)
            if not ex:
                continue
            enc, labels = self._lora_encode(ex)
            out = self.model(**enc, labels=labels, use_cache=False)
            loss = out.loss
            if loss is None or torch.isnan(loss):
                continue
            reward = max(-1.0, min(1.0, float(ep.get("reward", 0.0) or 0.0)))
            total += float(loss.detach()) * (0.5 + 0.5 * (reward + 1.0))
            n += 1
        return total / n if n else None

    def _lora_train_step(self, rpe=1.0):
        """Adapt the per-user LoRA adapter from this user's own outcomes.

        Fixes over the previous version:
          * trains on the outcome-weighted reward, including negative examples
          * persistent optimizer and replay buffer (no cold restarts, no
            self-imitation collapse)
          * 512-token window instead of 64
          * anti-drift L2 anchor on the adapter
          * eval gate: an update that worsens held-out loss is rolled back
        """
        cfg = LORA_CONFIG
        if not cfg.get("enabled", True):
            return
        if self.model is None or self.tokenizer is None:
            if BACKEND_CONFIG.get("mode") == "api" and not self._lora_warned_no_model:
                logger.warning(
                    "Online LoRA distillation needs a local model. API-only mode "
                    "keeps memory/policy learning but cannot update weights."
                )
                self._lora_warned_no_model = True
            return

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable:
            return

        try:
            self._lora_train_step_inner(trainable, cfg)
        except Exception:
            self.model.eval()
            logger.warning("LoRA adaptation step failed", exc_info=True)

    def _lora_train_step_inner(self, trainable, cfg):
        import random

        episodes = [e for e in self.episodic_memory.episodes if e.get("action")]
        if len(episodes) < cfg["min_examples"]:
            return

        # Refresh replay buffer (deduped, bounded).
        seen = {(e["text"][:80], e["action"][:80]) for e in self._lora_replay}
        recent = episodes[-cfg["batch_size"] * 4:]
        for ep in recent:
            key = (str(ep.get("text", ""))[:80], str(ep.get("action", ""))[:80])
            if key in seen:
                continue
            seen.add(key)
            self._lora_seen = getattr(self, "_lora_seen", 0) + 1
            item = {
                "text": ep.get("text", ""),
                "action": ep.get("action", ""),
                "reward": float(ep.get("reward", 0.0) or 0.0),
            }
            if len(self._lora_val) < cfg["val_size"] and self._lora_seen % 5 == 0:
                self._lora_val.append(item)
            else:
                self._lora_replay.append(item)
        if len(self._lora_replay) > cfg["replay_size"]:
            self._lora_replay = self._lora_replay[-cfg["replay_size"]:]

        if len(self._lora_replay) < cfg["min_examples"]:
            return

        # Half recent (on-policy), half replay (off-policy) — prevents collapse
        # onto the last few turns.
        n_recent = max(1, cfg["batch_size"] // 2)
        n_replay = max(1, cfg["batch_size"] - n_recent)
        batch = recent[-n_recent:] + random.sample(
            self._lora_replay, min(n_replay, len(self._lora_replay)),
        )

        val_items = self._lora_val or random.sample(
            self._lora_replay, min(cfg["val_size"], len(self._lora_replay)),
        )

        if self._lora_optimizer is None:
            self._lora_optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"])

        self.model.train()
        val_before = self._lora_loss(val_items) if val_items else None
        snapshot = {
            k: v.detach().clone()
            for k, v in self.model.state_dict().items() if "lora" in k
        }

        self._lora_optimizer.zero_grad()
        steps = 0
        for ep in batch:
            ex = self._lora_example(ep)
            if not ex:
                continue
            enc, labels = self._lora_encode(ex)
            out = self.model(**enc, labels=labels, use_cache=False)
            loss = out.loss
            if loss is None or torch.isnan(loss):
                continue
            reward = max(-1.0, min(1.0, float(ep.get("reward", 0.0) or 0.0)))
            weight = 0.5 + 0.5 * (reward + 1.0)  # [0.5, 1.5]; negatives included
            (loss * weight / max(len(batch), 1)).backward()
            steps += 1

        if steps:
            # Anti-drift anchor: keep the adapter small.
            anchor = torch.zeros((), device=next(self.model.parameters()).device)
            if cfg["anchor_weight"] > 0:
                for name, p in self.model.named_parameters():
                    if "lora_B" in name and p.requires_grad:
                        anchor = anchor + p.pow(2).sum()
                (cfg["anchor_weight"] * anchor).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            self._lora_optimizer.step()

        self.model.eval()
        if not steps:
            return

        # Eval gate: reject updates that materially worsen held-out loss.
        val_after = self._lora_loss(val_items) if val_items else None
        tolerance = 0.02
        if (val_before is not None and val_after is not None
                and val_after > val_before * (1.0 + tolerance) + 1e-4):
            self.model.load_state_dict(snapshot, strict=False)
            logger.info("LoRA update rejected: val loss %.4f -> %.4f", val_before, val_after)
            return

        if val_after is not None and val_after < self._lora_best_val:
            self._lora_best_val = val_after
            self._save_adapter()
        elif val_after is None and steps:
            self._save_adapter()
        logger.debug("LoRA step: %d examples, val %s -> %s",
                     steps, val_before, val_after)

    def _ingest_multimodal(self, image=None, audio=None):
        """Route raw image/audio through the encoders into working memory.

        Chat stays text-first: multimodal observations are added as sensory
        context next to the user's message, so the LM prompt can use them
        without changing the text protocol.
        """
        results = {}
        if image is not None:
            results["vision"] = self.process_image(image)
        if audio is not None:
            if isinstance(audio, (str, bytes, bytearray)):
                results["audio"] = self.process_audio(path=audio)
            else:
                results["audio"] = self.process_audio(samples=audio)
        for modality, result in results.items():
            if not isinstance(result, dict) or result.get("error"):
                detail = result.get("error") if isinstance(result, dict) else "unavailable"
                self.working_memory.add("user", f"[{modality}] unavailable: {detail}")
                continue
            latent = result.get("latent_z") or []
            preview = ", ".join(f"{v:+.2f}" for v in latent[:4])
            self.working_memory.add("user", f"[{modality}] latent [{preview}]")
        return results

    def process_image(self, source):
        """Ingest a raw image (path, bytes or PIL image) as a vision input."""
        from .perception import image_to_features
        return self.process_visual_data(image_to_features(source))

    def process_audio(self, samples=None, path=None, sample_rate=16000):
        """Ingest raw audio (waveform samples or a WAV path) as an audio input."""
        from .perception import audio_to_features, read_wav
        if path is not None:
            samples, sample_rate = read_wav(path)
        if samples is None:
            return {"error": "provide samples or path"}
        return self.process_audio_data(audio_to_features(samples, sample_rate))

    def process_visual_data(self, data, modality="vision"):
        """Process visual input through VisionEncoder and store latent.

        Args:
            data: np.ndarray of shape (2048,) — pre-extracted visual features.
            modality: "vision" for VisionEncoder route.

        Returns:
            dict with latent_z, loss, sparsity, complexity.
        """
        if self.vision_encoder is None:
            return {"error": "vision encoder not available (low hardware tier)"}
        x_t = torch.as_tensor(data, dtype=torch.float32, device=DEVICE)
        if x_t.dim() == 1:
            x_t = x_t.unsqueeze(0)
        x_t = x_t.to(dtype=next(self.vision_encoder.parameters()).dtype)
        self.vision_encoder.train()
        loss, z = self.vision_encoder.train_step(x_t, rpe=0.5)
        self.vision_encoder.eval()
        sparsity = float((torch.abs(z) < 0.01).float().mean())
        complexity = float(self.sensory_encoder.compute_complexity(x_t)
                           if hasattr(self, 'sensory_encoder') and x_t.shape[-1] == self.sensory_encoder.encoder[0].in_features
                           else 0.0)
        result = {
            "latent_z": z[0].tolist(),
            "loss": round(loss, 4),
            "sparsity": round(sparsity, 4),
            "complexity": round(complexity, 4),
        }
        self._multimodal_store["vision"].append(result)
        if len(self._multimodal_store["vision"]) > 50:
            self._multimodal_store["vision"] = self._multimodal_store["vision"][-50:]
        if self.current_profile is not None:
            self.current_profile["last_vision_z"] = result["latent_z"][:5]
            self.current_profile["last_vision_loss"] = result["loss"]
        self.working_memory.add("adam", "[sensory] visual input encoded")
        return result

    def process_audio_data(self, data, modality="audio"):
        """Process audio input through AudioEncoder and store latent.

        Args:
            data: np.ndarray of shape (1024,) — pre-extracted audio features.
            modality: "audio" for AudioEncoder route.

        Returns:
            dict with latent_z, loss, sparsity, complexity.
        """
        if self.audio_encoder is None:
            return {"error": "audio encoder not available (low hardware tier)"}
        x_t = torch.as_tensor(data, dtype=torch.float32, device=DEVICE)
        if x_t.dim() == 1:
            x_t = x_t.unsqueeze(0)
        x_t = x_t.to(dtype=next(self.audio_encoder.parameters()).dtype)
        self.audio_encoder.train()
        loss, z = self.audio_encoder.train_step(x_t, rpe=0.5)
        self.audio_encoder.eval()
        sparsity = float((torch.abs(z) < 0.01).float().mean())
        complexity = float(self.sensory_encoder.compute_complexity(x_t)
                           if hasattr(self, 'sensory_encoder') and x_t.shape[-1] == self.sensory_encoder.encoder[0].in_features
                           else 0.0)
        result = {
            "latent_z": z[0].tolist(),
            "loss": round(loss, 4),
            "sparsity": round(sparsity, 4),
            "complexity": round(complexity, 4),
        }
        self._multimodal_store["audio"].append(result)
        if len(self._multimodal_store["audio"]) > 50:
            self._multimodal_store["audio"] = self._multimodal_store["audio"][-50:]
        if self.current_profile is not None:
            self.current_profile["last_audio_z"] = result["latent_z"][:5]
            self.current_profile["last_audio_loss"] = result["loss"]
        self.working_memory.add("adam", "[sensory] audio input encoded")
        return result

    def _save_adapter(self, name=None):
        if self.model is None:
            return
        name = name or self._current_adapter
        path = self._adapter_dir / name
        path.mkdir(parents=True, exist_ok=True)
        try:
            state = {k: v for k, v in self.model.state_dict().items() if "lora" in k}
            torch.save(state, path / "adapter_model.safetensors")
            with open(path / "adapter_config.json", "w") as f:
                json.dump({"adapter_name": name}, f)
        except Exception as e:
            logger.warning("Failed to save adapter %s: %s", name, e)

    def _switch_adapter(self, user):
        if self.model is None or self.tokenizer is None:
            return
        if user == self._current_adapter:
            return
        if self._current_adapter != "base":
            self._save_adapter(self._current_adapter)
        # Ensure model is in eval mode after any prior training step
        if self.model is not None:
            self.model.eval()
        user_path = self._adapter_dir / user
        adapter_exists = (user_path / "adapter_model.safetensors").exists()
        if adapter_exists:
            try:
                state = torch.load(user_path / "adapter_model.safetensors", map_location=DEVICE, weights_only=True)
                with torch.no_grad():
                    for name, param in self.model.named_parameters():
                        if name in state:
                            param.copy_(state[name])
            except Exception as e:
                logger.warning("Failed to load adapter for %s: %s", user, e)
        elif self._zero_backend:
            # No saved adapter for this user: start from the pristine model.
            zero_lora(self.model)
        self._current_adapter = user
        self._save_cognitive_state()

    def _save_cognitive_state(self):
        """Save world model, diffmemory, and all learned component state to disk."""
        try:
            self.world_model.save(str(self._wm_save_path))
        except Exception as e:
            logger.debug("Failed to save world model: %s", e)
        if self.diffmemory is not None:
            try:
                dm_path = get_memory_dir() / "diffmemory.pt"
                torch.save(self.diffmemory.state_dict(), dm_path)
            except Exception as e:
                logger.debug("Failed to save diffmemory: %s", e)
        try:
            state = {
                "sensory_encoder": self.sensory_encoder.state_dict(),
                "sensory_encoder_optim": self.sensory_encoder.optimizer.state_dict(),
                "text_encoder": self.text_encoder.state_dict(),
                "text_encoder_optim": self.text_encoder.optimizer.state_dict(),
                "somatic_marker": self.somatic_marker.state_dict(),
                "somatic_marker_optim": self.somatic_marker.optimizer.state_dict(),
                "sfl_module": self.sfl_module.state_dict(),
                "sfl_q_history": list(self.sfl_module.q_history),
                "td_core_value": self.td_core.value_net.state_dict(),
                "td_core_actor": self.td_core.actor_net.state_dict(),
                "td_core_eligibility": self.td_core.eligibility,
                "td_core_rpe_history": self.td_core.rpe_history,
                "td_core_last_features": self.td_core.last_features,
                "metacog_policy": self.metacognitive._policy.state_dict(),
                "metacog_optimizer": self.metacognitive._optimizer.state_dict(),
                "metacog_meta": {
                    "confidence_history": list(self.metacognitive.confidence_history),
                    "recent_confidence": list(self.metacognitive.recent_confidence),
                    "recent_rewards": list(self.metacognitive.recent_rewards),
                    "total": self.metacognitive.total,
                    "consecutive_low_confidence": self.metacognitive.consecutive_low_confidence,
                    "_last_confidence": self.metacognitive._last_confidence,
                    "total_interactions": self.metacognitive.total_interactions,
                    "slow_path_used": self.metacognitive.slow_path_used,
                    "last_action": self.metacognitive.last_action,
                    "_last_action_idx": self.metacognitive._last_action_idx,
                    "_last_features": self.metacognitive._last_features,
                    "_action_counts": self.metacognitive._action_counts,
                    "_action_rewards": self.metacognitive._action_rewards,
                },
            }
            torch.save(state, str(self._cognitive_state_path))
        except Exception as e:
            logger.debug("Failed to save cognitive state: %s", e)

    def teacher_generate(self, query, temperature=None, max_tokens=None):
        """Generate a teacher response for a query (with persona context).

        Used by the self-play loop and self-talk to get persona-aligned responses
        for training data. Includes Adam's identity and behavioral rules.
        Falls back to local model if the API is unreachable.
        """
        from .config import get_generation_config, build_gen_kwargs
        gen = get_generation_config(self.model_name)
        if temperature is not None:
            gen["temperature"] = temperature
        if max_tokens is not None:
            gen["max_new_tokens"] = max_tokens
        gen_kwargs = build_gen_kwargs(gen)

        if self.persona and self.language:
            system = self.language.build_prompt(
                self.current_profile, memory_context="", web_context=None,
                meta_action="generate",
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": query}]
        else:
            messages = [{"role": "user", "content": query}]
        if self.backend == "api":
            reply = self.language._api_generate(messages, temperature=temperature,
                                                max_tokens=max_tokens)
            if reply:
                self._teacher_source = "api"
                return reply.strip()
        if self.model is None or self.tokenizer is None:
            self._teacher_source = "none"
            return ""
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        self._teacher_source = "local"
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()

    def load_model(self, model_id):
        """Switch the backend LLM to a different model.

        Unloads the current model, loads the new one with 4-bit quantization,
        re-wraps with LoRA if PEFT is available, and updates all references
        (LanguageInterface, tokenizer, etc.).

        Args:
            model_id: HuggingFace model ID or local path.

        Returns:
            Dict with status ("ok" or "error"), model_name, and optional error.
        """
        with self._model_lock:
            self._model_status = "loading"
            self._model_error = None

        load_t0 = time.time()
        old_model = self.model
        old_tokenizer = self.tokenizer
        old_name = self.model_name
        old_backend = self.backend

        if old_model is not None:
            self._save_adapter(self._current_adapter)

        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    quantization_config=get_4bit_config(),
                    device_map=DEVICE, torch_dtype=torch.float16,
                )
            except Exception:
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, torch_dtype=torch.float16, device_map=DEVICE,
                )

            model.eval()

            if _HAS_PEFT:
                model = get_peft_model(model, self._lora_config)
                model.eval()

            if old_model is not None:
                del old_model
                torch.cuda.empty_cache()

            self.model = model
            self.tokenizer = tokenizer
            self.model_name = model_id
            self.backend = "local"

            self.language.model = model
            self.language.tokenizer = tokenizer
            self.language.model_name = model_id
            self.language.backend = "local"

            if self._current_adapter != "base" and _HAS_PEFT:
                self._switch_adapter(self._current_adapter)

            with self._model_lock:
                self._model_status = "ready"

            load_dt = time.time() - load_t0
            model_label = model_id.split("/")[-1].replace("-Instruct", "")
            params = sum(p.numel() for p in model.parameters())
            logger.info("Switched model: %s (%s params, %s)", model_label, f"{params:,}", f"{load_dt:.1f}s")
            return {"status": "ok", "model_name": model_id}

        except Exception as e:
            self.model = old_model
            self.tokenizer = old_tokenizer
            self.model_name = old_name
            self.backend = old_backend

            with self._model_lock:
                self._model_status = "ready" if old_model is not None else "error"
                self._model_error = str(e)

            logger.error("Failed to load model %s: %s", model_id, e)
            return {"status": "error", "model_name": model_id, "error": str(e)}

    def toggle_self_play(self, action="status"):
        """Control the self-play background thread.

        Args:
            action: "start", "stop", "restart", or "status" (default).

        Returns:
            dict with loop state and training stats.
        """
        if self.self_play is None:
            if action == "start":
                from .self_play import SelfPlayLearner
                self.self_play = SelfPlayLearner(self, SELF_PLAY_CONFIG)
                self.self_play.start()
                return {"status": "started", "stats": self.self_play.get_stats()}
            return {"status": "disabled", "stats": {}}

        if action == "start":
            self.self_play.start()
        elif action == "stop":
            self.self_play.stop()
        elif action == "restart":
            self.self_play.stop()
            self.self_play.start()

        return {"status": "running" if self.self_play.stats["running"] else "stopped",
                "stats": self.self_play.get_stats()}

    def switch_persona(self, name):
        """Switch to a different persona mid-session.

        Args:
            name: Persona name (must exist in persona directory).

        Returns:
            dict with status and persona info.
        """
        try:
            persona = self.persona_manager.load_persona(name)
        except FileNotFoundError:
            return {"status": "not_found", "name": name}
        self.persona = persona
        self.language.persona = persona
        # Set persona tier limits based on actual loaded model
        from .persona_manager import _get_persona_tier
        tier = _get_persona_tier(self)
        persona._max_rules = tier["max_rules"]
        persona._max_phrases = tier["max_phrases"]
        logger.info("Switched to persona '%s' (%d/%d rules, %dKB raw, tier: %s)",
                     name, len(persona.behavior_rules), tier["max_rules"],
                     len(persona.raw) // 1024,
                     "small" if tier["condense_target"] == 3000 else "medium" if tier["condense_target"] == 6000 else "large")
        return {"status": "switched", "name": name, "info": persona.to_dict()}
