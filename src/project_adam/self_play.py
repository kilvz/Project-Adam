"""Self-play learner — generates (query, teacher_response) pairs into episodic memory.

Implements Rev O: Spaced repetition scheduling with increasing intervals
(1min -> 5min -> ... -> 12hr) and graded retrieval difficulty.
"""

import json
import hashlib
import logging
import threading
import time
import torch
import numpy as np
from collections import deque

from .config import DEVICE, get_memory_dir

logger = logging.getLogger(__name__)

# Rev O: increasing intervals per Karpicke 2008
SPACED_REPETITION_INTERVALS = [
    60,       # 1 minute
    300,      # 5 minutes
    900,      # 15 minutes
    1800,     # 30 minutes
    3600,     # 1 hour
    7200,     # 2 hours
    14400,    # 4 hours
    28800,    # 8 hours
    43200,    # 12 hours
]
MAX_INTERVAL_INDEX = len(SPACED_REPETITION_INTERVALS) - 1
_DIFFICULTY_LABELS = ["easy", "medium", "hard", "synthesis"]


class SelfPlayLearner:
    def __init__(self, agent, config):
        self.agent = agent
        self._running = threading.Event()
        self._thread = None

        self.interval = config.get("interval_seconds", 120)
        self.batch_size = config.get("batch_size", 8)
        self.reward = config.get("reward", 0.85)
        self.strategies = config.get("strategies",
            ["schema", "world_model", "procedural", "creative"])
        self.checkpoint_interval = config.get("checkpoint_interval", 50)

        self._query_history = deque(maxlen=config.get("max_recent_queries", 200))
        self._recent_responses = deque(maxlen=200)
        self._checkpoint_path = get_memory_dir() / "self_play_checkpoint.json"
        self._load_checkpoint()
        self._run_immediately = threading.Event()
        self._stats_lock = threading.Lock()

        # Rev O: Spaced repetition schedule — key -> {repetitions, next_review, strategy, interval_index}
        self._schedule = {}
        self._schedule_path = get_memory_dir() / "self_play_schedule.json"
        self._load_schedule()

        self.stats = {
            "total_queries": 0,
            "total_trained": 0,
            "rejected": 0,
            "current_strategy": None,
            "running": False,
            "started_at": None,
            "last_error": None,
        }

    def start(self):
        if self._running.is_set():
            return
        self._running.set()
        self.stats["running"] = True
        self.stats["started_at"] = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("Self-play: thread started (interval=%ds, batch=%d)", self.interval, self.batch_size)

    def stop(self):
        self._running.clear()
        self._run_immediately.set()  # wake sleeping thread
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self.stats["running"] = False
        self._save_checkpoint()
        self._save_schedule()
        logger.info("Self-play: thread stopped")

    # ── Spaced repetition scheduling (Rev O) ───────────────────────

    def _ensure_scheduled(self, key, strategy):
        """Add a new topic to the schedule if not already tracked."""
        if key not in self._schedule:
            self._schedule[key] = {
                "repetitions": 0,
                "next_review": time.time(),
                "strategy": strategy,
                "interval_index": 0,
            }

    def _get_due_topics(self):
        """Return list of (key, entry) tuples for topics due for review."""
        now = time.time()
        due = []
        for key, entry in list(self._schedule.items()):
            if entry["next_review"] <= now:
                due.append((key, entry))
        return due

    def _advance_schedule(self, key):
        """Advance a topic to the next spaced repetition interval."""
        if key not in self._schedule:
            return
        entry = self._schedule[key]
        entry["repetitions"] += 1
        next_idx = min(entry["interval_index"] + 1, MAX_INTERVAL_INDEX)
        entry["interval_index"] = next_idx
        interval = SPACED_REPETITION_INTERVALS[next_idx]
        entry["next_review"] = time.time() + interval

    def _get_difficulty_level(self, repetitions):
        """Map repetition count to difficulty: 0=easy ... 3=synthesis."""
        if repetitions < 2:
            return 0   # easy: basic factual recall
        elif repetitions < 4:
            return 1   # medium: descriptive elaboration
        elif repetitions < 6:
            return 2   # hard: relational reasoning
        else:
            return 3   # synthesis: cross-domain integration

    def _get_next_review_time(self):
        """Get the earliest scheduled review time, or far future if empty."""
        if not self._schedule:
            return time.time() + self.interval
        return min(e["next_review"] for e in self._schedule.values())

    def _load_schedule(self):
        """Load spaced repetition schedule from disk."""
        try:
            if self._schedule_path.exists():
                with open(self._schedule_path, encoding="utf-8") as f:
                    self._schedule = json.load(f)
                logger.info("Loaded self-play schedule with %d topics", len(self._schedule))
        except Exception as e:
            logger.debug("Could not load self-play schedule: %s", e)

    def _save_schedule(self):
        """Save spaced repetition schedule to disk."""
        try:
            with open(self._schedule_path, "w", encoding="utf-8") as f:
                json.dump(self._schedule, f)
        except Exception as e:
            logger.debug("Could not save self-play schedule: %s", e)

    # ── Main loop ──────────────────────────────────────────────────

    def get_stats(self):
        with self._stats_lock:
            return dict(self.stats)

    def _loop(self):
        while self._running.is_set():
            conf = self.agent.metacognitive.confidence_history[-1] if self.agent.metacognitive.confidence_history else 0.5
            unc = 1.0 - conf
            q = self.agent.sfl_module.q_history[-1] if self.agent.sfl_module.q_history else 0.5
            if not self.agent.metacognitive.should_explore(conf, unc, q):
                if not self._run_immediately.is_set():
                    # Rev O: wait for next scheduled review even when not exploring
                    next_review = self._get_next_review_time()
                    wait = max(10, min(self.interval, next_review - time.time()))
                    time.sleep(wait)
                    continue
                self._run_immediately.clear()

            # Rev O: collect due topics from spaced repetition schedule
            due_topics = self._get_due_topics()
            if not due_topics:
                # No topics due yet — generate fresh topics to bootstrap the schedule
                for strategy in self.strategies:
                    if not self._running.is_set():
                        break
                    with self._stats_lock:
                        self.stats["current_strategy"] = strategy
                    n = max(1, self.batch_size // len(self.strategies))
                    # Fresh topics: difficulty=0 (easy) by default
                    queries = self._generate_queries(strategy, n, difficulty=0)
                    queries = self._dedup(queries)
                    for query in queries:
                        if not self._running.is_set():
                            break
                        resp, topic_key = self._execute_review(query, strategy)
                        if resp is None:
                            continue
                        # Schedule this topic for spaced repetition
                        if topic_key:
                            self._ensure_scheduled(topic_key, strategy)
                    with self._stats_lock:
                        if self.stats["total_queries"] % self.checkpoint_interval == 0:
                            self._save_checkpoint()
                            self._save_schedule()
                # After generating fresh topics, sleep until next review
                next_review = self._get_next_review_time()
                wait = max(10, min(self.interval, next_review - time.time()))
                time.sleep(wait)
                continue

            # Rev O: review due topics with graded difficulty
            for key, entry in due_topics:
                if not self._running.is_set():
                    break
                strategy = entry["strategy"]
                repetitions = entry["repetitions"]
                difficulty = self._get_difficulty_level(repetitions)
                with self._stats_lock:
                    self.stats["current_strategy"] = strategy
                # Generate a single query for this due topic
                queries = self._generate_queries(strategy, 1, difficulty=difficulty, topic_key=key)
                queries = self._dedup(queries)
                for query in queries:
                    if not self._running.is_set():
                        break
                    resp, _ = self._execute_review(query, strategy)
                    if resp is None:
                        continue
                    # Rev O: advance this topic's interval after successful review
                    self._advance_schedule(key)

                with self._stats_lock:
                    if self.stats["total_queries"] % self.checkpoint_interval == 0:
                        self._save_checkpoint()
                        self._save_schedule()

            # Sleep until the next due review or the fixed interval, whichever is sooner
            next_review = self._get_next_review_time()
            wait = max(10, min(self.interval, next_review - time.time()))
            time.sleep(wait)

    def _execute_review(self, query, strategy):
        """Execute a single self-play review: teacher -> store -> surrogates.

        Returns:
            (response, topic_key) tuple. topic_key is None if no topic could be extracted.
        """
        resp = self._call_teacher(query)
        if not resp or not self._accept_pair(query, resp):
            with self._stats_lock:
                self.stats["rejected"] += 1
            return None, None
        # Local self-generation is weaker evidence than an API teacher, so it
        # carries a lower reward and therefore less weight in LoRA/consolidation.
        source = getattr(self.agent, "_teacher_source", "unknown")
        reward = self.reward if source == "api" else min(self.reward, 0.6)
        self.agent.episodic_memory.add(
            text=query,
            reward=reward,
            action=resp,
            context="self_play",
        )
        # Compute surrogate TD features and RPE proxy for consolidation replay.
        # Forward-pass only — no td_core.update() (avoids B-C1 zero-feature
        # poisoning of last_features), no backward/step (arch. constraint).
        features, enc_c, text_c, rpe = self._compute_selfplay_surrogates(query, resp)
        if self.agent.episodic_memory.episodes:
            ep = self.agent.episodic_memory.episodes[-1]
            ep["rpe"] = rpe
            ep["td_features"] = features
            ep["enc_sparsity"] = features[5]
            ep["enc_complexity"] = enc_c
            ep["text_complexity"] = text_c
        self._query_history.append(query)
        with self._stats_lock:
            self.stats["total_queries"] += 1
            self.stats["total_trained"] += 1
        # Extract a topic key for the schedule from the query content
        topic_key = self._extract_topic_key(query, strategy)
        return resp, topic_key

    def _extract_topic_key(self, query, strategy):
        """Extract a schedule-friendly topic key from a query and strategy."""
        # Strip common prefixes
        clean = query.lower().replace("explain ", "").replace("what is ", "").replace("how do i handle ", "").replace("teach me about ", "").strip().rstrip("?.!")
        # Take first significant noun phrase (up to 3 words)
        words = clean.split()[:3]
        if words:
            key = f"{strategy}:{'_'.join(words)}"
            return key
        return f"{strategy}:unknown_{int(time.time())}"

    # ── Query generation (4 strategies, Rev O graded difficulty) ─────

    def _generate_queries(self, strategy, n, difficulty=0, topic_key=None):
        if strategy == "schema":
            return self._queries_from_schemas(n, difficulty=difficulty, topic_key=topic_key)
        elif strategy == "world_model":
            return self._queries_from_world_model(n, difficulty=difficulty, topic_key=topic_key)
        elif strategy == "procedural":
            return self._queries_from_procedural_gaps(n, difficulty=difficulty, topic_key=topic_key)
        elif strategy == "creative":
            return self._queries_creative(n, difficulty=difficulty, topic_key=topic_key)
        return []

    # Rev O: Graded difficulty templates per repetition level
    _DIFFICULTY_TEMPLATES = {
        "schema": {
            0: "Explain {topic} to me. Focus on what I don't know yet.",
            1: "Tell me more about {topic}. What are the key aspects I should understand?",
            2: "How does {topic} relate to other things I know? What are the nuances or edge cases?",
            3: "Synthesize what you know about {topic}. How would it connect with broader patterns? What deeper principles are at work?",
        },
        "world_model": {
            0: "What is {topic}? I want to understand it better.",
            1: "Describe {topic} in more detail. What are its key characteristics?",
            2: "How does {topic} connect to other concepts? What are the causal relationships?",
            3: "Analyze {topic} from multiple perspectives. What are the deeper implications and how would changes in one aspect affect others?",
        },
        "procedural": {
            0: "How do I handle {topic}? I've struggled with this.",
            1: "What strategies work best for {topic}? Give me specific techniques.",
            2: "When should I use different approaches for {topic}? What are the trade-offs?",
            3: "Design a comprehensive approach to {topic}. How does it relate to other skills I have, and what novel combinations could work?",
        },
        "creative": {
            0: "Explain {topic} to me. What should I know about it?",
            1: "Explore {topic} more deeply. What are the interesting subtleties?",
            2: "Connect {topic} with other domains. How does it influence or get influenced by adjacent fields?",
            3: "Using {topic} as a foundation, propose novel insights. How does this concept generalize to new domains I haven't considered?",
        },
    }

    def _get_template(self, strategy, difficulty, fallback_topic="science"):
        """Get the appropriate query template for the given difficulty level."""
        strat_templates = self._DIFFICULTY_TEMPLATES.get(strategy, self._DIFFICULTY_TEMPLATES["schema"])
        template = strat_templates.get(min(difficulty, 3), strat_templates[0])
        return template

    def _queries_from_schemas(self, n, difficulty=0, topic_key=None):
        schemas = self.agent.semantic_memory.schemas
        if not schemas:
            topic = "science"
            template = self._get_template("schema", difficulty, topic)
            return [template.format(topic=topic)]
        candidates = []
        if topic_key and topic_key.startswith("schema:"):
            # Specific schema topic requested
            target_cat = topic_key[len("schema:"):]
            for sid, s in schemas.items():
                cat = s.get("category", "unknown")
                if target_cat in cat.lower().replace(" ", "_"):
                    candidates.append((1.0, cat))
            if not candidates:
                candidates = [(s.get("prediction_error", 1.0), s.get("category", "unknown")) for _, s in schemas.items()]
        else:
            for _, s in schemas.items():
                pe = s.get("prediction_error", 1.0)
                oc = s.get("observed_count", 0)
                if pe > 0.2 or oc < 3:
                    candidates.append((pe, s.get("category", "unknown")))
        if not candidates:
            topic = "science"
            template = self._get_template("schema", difficulty, topic)
            return [template.format(topic=topic)]
        candidates.sort(key=lambda x: x[0], reverse=True)
        template = self._get_template("schema", difficulty)
        return [template.format(topic=cat) for _, cat in candidates[:n]]

    def _queries_from_world_model(self, n, difficulty=0, topic_key=None):
        entities = self.agent.world_model.entities
        if not entities:
            return []
        scored = []
        if topic_key and topic_key.startswith("world_model:"):
            # Specific entity requested
            target_ent = topic_key[len("world_model:"):]
            for entity, attrs in entities.items():
                if target_ent in entity.lower().replace(" ", "_"):
                    uncertainties = []
                    for attr in attrs:
                        u = self.agent.world_model.uncertainty(entity, attr)
                        uncertainties.append(u)
                    avg_u = sum(uncertainties) / max(len(uncertainties), 1)
                    scored.append((avg_u, entity))
        else:
            for entity, attrs in entities.items():
                uncertainties = []
                for attr in attrs:
                    u = self.agent.world_model.uncertainty(entity, attr)
                    uncertainties.append(u)
                avg_u = sum(uncertainties) / max(len(uncertainties), 1)
                scored.append((avg_u, entity))
        if not scored:
            return []
        scored.sort(key=lambda x: x[0], reverse=True)
        template = self._get_template("world_model", difficulty)
        return [template.format(topic=entity) for _, entity in scored[:n]]

    def _queries_from_procedural_gaps(self, n, difficulty=0, topic_key=None):
        skills = self.agent.procedural_memory.skills
        if not skills:
            return []
        candidates = []
        if topic_key and topic_key.startswith("procedural:"):
            # Specific skill requested
            target_kw = topic_key[len("procedural:"):]
            for _, skill in skills.items():
                kw = " ".join(skill.keywords)
                if target_kw in kw.lower().replace(" ", "_"):
                    candidates.append((skill.q_value, kw))
        else:
            for _, skill in skills.items():
                if skill.q_value < 0.3 or skill.success_rate < 0.5:
                    keywords = " ".join(skill.keywords)
                    candidates.append((skill.q_value, keywords))
        if not candidates:
            return []
        candidates.sort(key=lambda x: x[0])
        template = self._get_template("procedural", difficulty)
        return [template.format(topic=kw) for _, kw in candidates[:n]]

    def _queries_creative(self, n, difficulty=0, topic_key=None):
        queries = []
        max_attempts = max(n * 2, 4)
        attempts = 0
        while len(queries) < n and attempts < max_attempts:
            attempts += 1
            topic_query = "Suggest a topic for me to learn about. Give me one specific concept."
            topic = self._call_teacher(topic_query)
            if not topic:
                continue
            topic_clean = topic.split(".")[0].split(":")[0].strip()
            if len(topic_clean) < 3:
                continue
            # Dedup check against existing query history
            topic_dup = False
            if self.agent.episodic_memory.embedder:
                t_emb = self.agent.episodic_memory.encode(topic_clean)
                for recent in list(self._query_history):
                    r_emb = self.agent.episodic_memory.encode(recent)
                    sim = float(t_emb @ r_emb / (np.linalg.norm(t_emb) * np.linalg.norm(r_emb) + 1e-8))
                    if sim > 0.85:
                        topic_dup = True
                        break
            if topic_dup:
                continue
            self._query_history.append(topic_clean)
            template = self._get_template("creative", difficulty, topic_clean)
            queries.append(template.format(topic=topic_clean))
        return queries[:n]

    def _accept_pair(self, query, response):
        """Quality gate for generated training pairs.

        Rejects empty/very short answers, echoes of the query, and repeated
        responses. Without it, a weak local teacher floods episodic memory with
        degenerate pairs that the LoRA step then imitates.
        """
        text = str(response).strip()
        if len(text) < 12:
            return False
        if text.lower() == str(query).strip().lower():
            return False
        q_words = set(str(query).lower().split())
        r_words = set(text.lower().split())
        if q_words and len(r_words & q_words) / max(len(r_words), 1) > 0.8:
            return False
        digest = hashlib.sha256(text.lower().encode("utf-8")).hexdigest()
        if digest in self._recent_responses:
            return False
        self._recent_responses.append(digest)
        return True

    # ── Teacher call ────────────────────────────────────────────────

    def _call_teacher(self, query):
        try:
            return self.agent.teacher_generate(query)
        except Exception as e:
            logger.warning("Self-play teacher call failed: %s", e)
            self.stats["last_error"] = str(e)
            return None

    # ── Dedup ───────────────────────────────────────────────────────

    def _dedup(self, queries):
        seen = set()
        exact_deduped = []
        for q in queries:
            if q not in seen:
                seen.add(q)
                exact_deduped.append(q)
        if not self._query_history or not self.agent.episodic_memory.embedder:
            return exact_deduped
        result = []
        for q in exact_deduped:
            q_emb = self.agent.episodic_memory.encode(q)
            is_dup = False
            for recent in list(self._query_history):
                r_emb = self.agent.episodic_memory.encode(recent)
                sim = float(q_emb @ r_emb / (np.linalg.norm(q_emb) * np.linalg.norm(r_emb) + 1e-8))
                if sim > 0.85:
                    is_dup = True
                    break
            if not is_dup:
                result.append(q)
        return result

    # ── Surrogate TD features + RPE for consolidation ──────────────

    def _compute_selfplay_surrogates(self, query, response):
        """Build TD features + RPE proxy using forward-pass only operations.

        Returns: (td_features_7d, enc_complexity, text_complexity, rpe_surrogate)
        No td_core.update() (avoids B-C1), no backward/step (arch. constraint).
        """
        agent = self.agent

        sentiment = 0.5
        engagement = min(1.0, len(response) / 100.0)
        interaction_norm = min(1.0, len(agent.episodic_memory.episodes) / 100.0)
        topic_count = min(1.0, len(getattr(agent.semantic_memory, 'schemas', {})) / 20.0)
        sfl_q = agent.sfl_module.q_history[-1] if agent.sfl_module.q_history else 0.5
        enc_sparsity = 0.0
        sem_confidence = 0.0
        enc_complexity = 0.0
        text_complexity = 0.0

        if agent.episodic_memory.embedder is not None:
            if hasattr(agent, 'sensory_encoder'):
                emb = agent.episodic_memory.encode(response)
                if emb.shape[-1] == agent.sensory_encoder.encoder[0].in_features:
                    with torch.no_grad():
                        x_t = torch.as_tensor(emb, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                        x_t = x_t.to(dtype=next(agent.sensory_encoder.parameters()).dtype)
                        z, _ = agent.sensory_encoder.forward(x_t)
                        enc_sparsity = float((torch.abs(z) < 0.01).float().mean())
                        enc_complexity = float(agent.sensory_encoder.compute_complexity(x_t))

            if hasattr(agent, 'text_encoder'):
                emb = agent.episodic_memory.encode(response)
                if emb.shape[-1] == agent.text_encoder.encoder[0].in_features:
                    with torch.no_grad():
                        x_t = torch.as_tensor(emb, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                        x_t = x_t.to(dtype=next(agent.text_encoder.parameters()).dtype)
                        _, vae_loss = agent.text_encoder.forward(x_t)
                        text_complexity = float(vae_loss)

        if hasattr(agent, 'semantic_memory') and query.strip():
            results = agent.semantic_memory.retrieve(query, k=1)
            if results:
                sem_confidence = float(results[0][2])

        features = [sentiment, engagement, interaction_norm, topic_count,
                    sfl_q, enc_sparsity, sem_confidence]

        # RPE proxy: bounded VAE surprise from sensory encoder.
        # Higher enc_complexity = more surprising content = higher priority.
        rpe = self.reward
        if enc_complexity > 0:
            rpe = float(torch.tanh(torch.tensor(enc_complexity)))
            rpe = 0.2 + 0.8 * rpe

        return features, enc_complexity, text_complexity, rpe

    # ── Checkpointing ───────────────────────────────────────────────

    def _save_checkpoint(self):
        try:
            data = {
                "query_history": list(self._query_history),
                "stats": {k: v for k, v in self.stats.items() if k != "started_at"},
                "schedule": self._schedule,
            }
            with open(self._checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(data, f)
        except Exception as e:
            logger.warning("Self-play checkpoint save failed: %s", e)

    def _load_checkpoint(self):
        try:
            if self._checkpoint_path.exists():
                with open(self._checkpoint_path, encoding="utf-8") as f:
                    data = json.load(f)
                self._query_history.extend(data.get("query_history", []))
                saved = data.get("stats", {})
                for k in ("total_queries", "total_trained"):
                    if k in saved:
                        self.stats[k] = saved[k]
                # Rev O: restore schedule from checkpoint if present
                schedule_data = data.get("schedule")
                if schedule_data:
                    self._schedule.update(schedule_data)
        except Exception as e:
            logger.warning("Self-play checkpoint load failed: %s", e)
