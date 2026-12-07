import time
import threading
import re
import uuid
from collections import Counter

import torch
import numpy as np


_BUFFER_NAMES = ("phonological", "visuospatial", "episodic")
_BUFFER_SLOTS = 7  # 7±2 slots per buffer (Miller 1956)
_ROLE_TO_BUFFER = {
    "user": "phonological",
    "assistant": "phonological",
    "system": "phonological",
    "hypothesis": "phonological",
    "goal": "phonological",
    "spatial": "visuospatial",
    "position": "visuospatial",
    "place": "visuospatial",
    "episodic": "episodic",
    "cross_modal": "episodic",
}


class WorkingMemory:
    def __init__(self, max_turns=64, max_tokens=2048, relevance_threshold=0.3,
                 embedder=None, episodic_memory=None, decay_tau=15.0,
                 pfc_gate_fn=None):
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.relevance_threshold = relevance_threshold
        self.pfc_gate_fn = pfc_gate_fn
        self.turns = []
        self.relevance_scores = []
        self._timestamps = []
        self._total_tokens = 0
        self._embedder = embedder
        self._episodic = episodic_memory
        self._lock = threading.Lock()
        self.goal = ""
        self.hypothesis_stack = []
        self._decay_tau = decay_tau
        # N-gram chunking (Rev D)
        self._chunked = []
        self._chunk_min_freq = 2
        self._chunk_max_n = 3
        # 3 sub-buffers (Rev C)
        self.buffers = {}
        for name in _BUFFER_NAMES:
            self.buffers[name] = {
                "turns": [],
                "relevance": [],
                "timestamps": [],
                "tokens": 0,
            }
        # Articulatory rehearsal timestamp for phonological loop
        self._last_rehearsal = time.time()
        self._rehearsal_interval = 5.0  # seconds
        # Cross-modal bindings: maps item_id -> linked item_ids across buffers
        self._bindings = {}

    def _buffer_for_role(self, role):
        """Determine which sub-buffer an item belongs to based on role."""
        role_lower = role.lower().strip()
        return _ROLE_TO_BUFFER.get(role_lower, "phonological")

    def _rebuild_turns(self):
        """Reconstruct self.turns from sub-buffers in chronological order."""
        all_entries = []
        for name in _BUFFER_NAMES:
            buf = self.buffers[name]
            for i, turn in enumerate(buf["turns"]):
                all_entries.append((
                    buf["timestamps"][i],
                    turn,
                    buf["relevance"][i],
                    name,
                ))
        all_entries.sort(key=lambda x: x[0])  # chronological
        self.turns = [e[1] for e in all_entries]
        self.relevance_scores = [e[2] for e in all_entries]
        self._timestamps = [e[0] for e in all_entries]
        self._total_tokens = sum(
            buf["tokens"] for buf in self.buffers.values()
        )

    def set_embedder(self, embedder):
        self._embedder = embedder

    def set_episodic_memory(self, episodic_memory):
        self._episodic = episodic_memory

    def set_goal(self, goal):
        with self._lock:
            self.goal = goal

    def push_hypothesis(self, hypothesis):
        with self._lock:
            self.hypothesis_stack.append(hypothesis)

    def pop_hypothesis(self):
        with self._lock:
            if self.hypothesis_stack:
                return self.hypothesis_stack.pop()
        return None

    def get_hypothesis(self):
        with self._lock:
            return self.hypothesis_stack[-1] if self.hypothesis_stack else None

    def _tokenise(self, text):
        return re.findall(r'\w+', text.lower())

    def _ngrams_from_turns(self, turns, n):
        all_tokens = []
        for turn in turns:
            all_tokens.extend(self._tokenise(turn.get("content", "")))
        if len(all_tokens) < n:
            return []
        return [tuple(all_tokens[i:i + n]) for i in range(len(all_tokens) - n + 1)]

    def _chunk_ngrams(self):
        recent = self.turns[-self.max_turns:]
        if len(recent) < 2:
            return
        new_chunks = []
        for n in range(1, self._chunk_max_n + 1):
            ngrams = self._ngrams_from_turns(recent, n)
            if not ngrams:
                continue
            counts = Counter(ngrams)
            for gram, freq in counts.items():
                if freq >= self._chunk_min_freq:
                    content = " ".join(gram) if n > 1 else gram[0]
                    new_chunks.append({
                        "content": content,
                        "frequency": freq,
                        "n": n,
                    })
        seen = set()
        deduped = []
        for c in new_chunks:
            if c["content"] not in seen:
                seen.add(c["content"])
                deduped.append(c)
        deduped.sort(key=lambda x: -x["frequency"])
        self._chunked = deduped[:7]

    def _chunked_context(self, turns_list, max_slots=7):
        if not self._chunked:
            return turns_list
        result = []
        for turn in turns_list:
            tokens = " ".join(self._tokenise(turn.get("content", "")))
            if not tokens:
                result.append(turn)
                continue
            matched = False
            for chunk in self._chunked:
                if chunk["content"] in tokens:
                    result.append({
                        "role": "chunk",
                        "content": f"[{chunk['content']}] ×{chunk['frequency']}",
                    })
                    matched = True
                    break
            if not matched:
                result.append(turn)
        deduped = []
        prev_chunk = None
        for entry in result:
            if entry.get("role") == "chunk" and entry["content"] == prev_chunk:
                continue
            deduped.append(entry)
            prev_chunk = entry["content"] if entry.get("role") == "chunk" else None
        if len(deduped) > max_slots:
            deduped = deduped[-max_slots:]
        return deduped

    def _compute_relevance(self, content):
        if self._embedder is None or not self.turns:
            return 1.0
        try:
            emb = self._embedder.encode([content], convert_to_numpy=True)[0]
            context_texts = [t["content"] for t in self.turns[-4:]]
            context_embs = self._embedder.encode(context_texts, convert_to_numpy=True)
            scores = context_embs @ emb
            d_k = float(emb.shape[0]) if emb.ndim > 0 else 1.0
            attn_weights = np.exp(scores / np.sqrt(max(d_k, 1.0)))
            attn_weights = attn_weights / (attn_weights.sum() + 1e-8)
            return float(attn_weights.max())
        except Exception:
            return 1.0

    def add(self, role, content, coords=None, bind_to=None):
        now = time.time()
        relevance = self._compute_relevance(content)
        # PFC gate (Rev J) applies to sensory input, not to the agent's own
        # output: a reply that was just generated is, by definition, the
        # current state of the conversation.
        gated = role not in ("adam", "assistant")
        if self.pfc_gate_fn is not None and gated:
            admit_prob = self.pfc_gate_fn(relevance)
            if torch.rand(1).item() >= admit_prob and self._episodic is not None:
                self._episodic.add(f"[wm-gate] {role}: {content[:200]}", reward=0.1)
                return
        elif gated and relevance < self.relevance_threshold and self._episodic is not None:
            self._episodic.add(f"[wm-gate] {role}: {content[:200]}", reward=0.1)
            return
        n_tokens = len(content.split())
        buffer_name = self._buffer_for_role(role)
        buf = self.buffers[buffer_name]
        with self._lock:
            item_id = str(uuid.uuid4())[:8]
            entry = {"role": role, "content": content, "item_id": item_id}
            if coords is not None and buffer_name == "visuospatial":
                entry["coords"] = (float(coords[0]), float(coords[1]))
            buf["turns"].append(entry)
            buf["relevance"].append(relevance)
            buf["timestamps"].append(now)
            buf["tokens"] += n_tokens
            # Cross-modal binding (Rev C)
            if bind_to is not None:
                self._bindings[item_id] = bind_to
                self._bindings.setdefault(bind_to, []).append(item_id)
            # Evict oldest/least-relevant from sub-buffer if exceeds 7±2 slots
            while len(buf["turns"]) > _BUFFER_SLOTS:
                decayed = []
                for i in range(len(buf["relevance"])):
                    age = now - buf["timestamps"][i]
                    decay = max(0.1, 1.0 - age / self._decay_tau)
                    decayed.append(buf["relevance"][i] * decay)
                min_idx = min(range(len(decayed)), key=lambda i: decayed[i])
                evicted = buf["turns"].pop(min_idx)
                buf["tokens"] -= len(evicted.get("content", "").split())
                buf["relevance"].pop(min_idx)
                buf["timestamps"].pop(min_idx)
                evicted_id = evicted.get("item_id")
                if evicted_id and evicted_id in self._bindings:
                    linked = self._bindings.pop(evicted_id, [])
                    if not isinstance(linked, list):
                        linked = [linked]
                    for lid in linked:
                        self._bindings.pop(lid, None)
                if self._episodic is not None:
                    self._episodic.add(
                        f"[wm-evict-{buffer_name}] {evicted['role']}: {evicted['content'][:200]}",
                        reward=0.2,
                    )
            # Articulatory rehearsal: refresh timestamps of phonological items
            if buffer_name == "phonological":
                self._articulatory_rehearsal(now)
            # Rebuild unified view
            self._rebuild_turns()
            # Global eviction: enforce max_turns / max_tokens across all buffers
            while (len(self.turns) > self.max_turns or
                   self._total_tokens > self.max_tokens) and self.turns:
                # Find globally least-relevant item across all buffers
                worst_val = float("inf")
                worst_buf = None
                worst_idx = None
                for name in _BUFFER_NAMES:
                    buf = self.buffers[name]
                    if not buf["turns"]:
                        continue
                    decayed = []
                    for i in range(len(buf["relevance"])):
                        age = now - buf["timestamps"][i]
                        decay_val = max(0.1, 1.0 - age / self._decay_tau)
                        decayed.append(buf["relevance"][i] * decay_val)
                    min_i = min(range(len(decayed)), key=lambda i: decayed[i])
                    if decayed[min_i] < worst_val:
                        worst_val = decayed[min_i]
                        worst_buf = name
                        worst_idx = min_i
                if worst_buf is None:
                    break
                buf = self.buffers[worst_buf]
                evicted = buf["turns"].pop(worst_idx)
                buf["tokens"] -= len(evicted.get("content", "").split())
                buf["relevance"].pop(worst_idx)
                buf["timestamps"].pop(worst_idx)
                evicted_id = evicted.get("item_id")
                if evicted_id and evicted_id in self._bindings:
                    linked = self._bindings.pop(evicted_id, [])
                    if not isinstance(linked, list):
                        linked = [linked]
                    for lid in linked:
                        self._bindings.pop(lid, None)
                if self._episodic is not None:
                    self._episodic.add(
                        f"[wm-evict-global-{worst_buf}] {evicted['role']}: {evicted['content'][:200]}",
                        reward=0.2,
                    )
                self._rebuild_turns()
        self._chunk_ngrams()

    def _articulatory_rehearsal(self, now=None):
        """Phonological loop refresh (Rev C).

        Periodically refreshes timestamps of verbal items to prevent
        decay-based eviction of important dialogue context.
        """
        if now is None:
            now = time.time()
        if now - self._last_rehearsal < self._rehearsal_interval:
            return
        self._last_rehearsal = now
        buf = self.buffers["phonological"]
        if not buf["turns"]:
            return
        # Refresh the most recent items (keeping recent dialogue alive)
        refresh_count = min(3, len(buf["turns"]))
        for i in range(-refresh_count, 0):
            buf["timestamps"][i] = now

    def get_context(self, n=None):
        with self._lock:
            ctx = list(self.turns[-(n or self.max_turns):])
            ctx = self._chunked_context(ctx)
            if self.goal:
                ctx.insert(0, {"role": "goal", "content": self.goal})
            if self.hypothesis_stack:
                ctx.insert(0, {"role": "hypothesis", "content": self.hypothesis_stack[-1]})
            return ctx

    def get_buffer_stats(self):
        """Return per-buffer statistics for inspection."""
        stats = {}
        with self._lock:
            for name in _BUFFER_NAMES:
                buf = self.buffers[name]
                stats[name] = {
                    "size": len(buf["turns"]),
                    "tokens": buf["tokens"],
                    "slots": _BUFFER_SLOTS,
                }
        return stats

    def get_bindings(self, item_id=None):
        """Return cross-modal bindings. If item_id given, return its linked ids."""
        if item_id is not None:
            raw = self._bindings.get(item_id, [])
            return raw if isinstance(raw, list) else [raw]
        return dict(self._bindings)

    def clear(self):
        with self._lock:
            for name in _BUFFER_NAMES:
                buf = self.buffers[name]
                buf["turns"] = []
                buf["relevance"] = []
                buf["timestamps"] = []
                buf["tokens"] = 0
            self.turns = []
            self.relevance_scores = []
            self._timestamps = []
            self._total_tokens = 0
            self._chunked = []
            self._bindings.clear()

    def get_gated_context(self, threshold=None):
        t = threshold or self.relevance_threshold
        with self._lock:
            ctx = [turn for turn, score in zip(self.turns, self.relevance_scores)
                    if score >= t]
            ctx = self._chunked_context(ctx)
            if self.goal:
                ctx.insert(0, {"role": "goal", "content": self.goal})
            if self.hypothesis_stack:
                ctx.insert(0, {"role": "hypothesis", "content": self.hypothesis_stack[-1]})
            return ctx
