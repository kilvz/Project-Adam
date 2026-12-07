"""Two-task retention check (Key Novel Property 11).

Teach task A, consolidate, teach task B, consolidate, then ask whether A is
still there and still retrievable. This is the minimal experiment the spec's
"catastrophic forgetting resistance" claim needs; it covers the knowledge
stores. The LM adapter is protected separately by the held-out eval gate.
"""
import numpy as np

from project_adam.memory.semantic import SemanticMemory


class _OrthogonalEmbedder:
    """Deterministic one-hot embeddings, so similarity is exactly 0 or 1."""

    def __init__(self, dim=32):
        self.dim = dim
        self._vectors = {}

    def encode(self, text, convert_to_numpy=True):
        key = str(text).lower()
        if key not in self._vectors:
            v = np.zeros(self.dim, dtype=np.float32)
            v[len(self._vectors) % self.dim] = 1.0
            self._vectors[key] = v
        return self._vectors[key]


def _teach(memory, category, prefix, n, embedder):
    ids = []
    for i in range(n):
        fact = f"{prefix} fact number {i}"
        sid = memory.add(category, fact)
        memory.schemas[sid]["observed_count"] = 2  # seen twice: survives prune
        ids.append(sid)
    return ids


def _top_category(memory, query):
    results = memory.retrieve(query, k=1)
    return results[0][0] if results else None


def test_two_task_retention_in_semantic_memory():
    memory = SemanticMemory()
    memory.embedder = _OrthogonalEmbedder()
    memory.set_identity("tester")

    task_a = _teach(memory, "alpha", "alpha", 8, memory.embedder)
    memory.consolidate()
    assert set(task_a) <= set(memory.schemas)
    before = [_top_category(memory, f"alpha fact number {i}") for i in range(8)]
    assert before == ["alpha"] * 8

    task_b = _teach(memory, "beta", "beta", 8, memory.embedder)
    memory.consolidate()

    # Task A survived learning task B.
    assert set(task_a) <= set(memory.schemas)
    assert set(task_b) <= set(memory.schemas)
    after = [_top_category(memory, f"alpha fact number {i}") for i in range(8)]
    assert after == ["alpha"] * 8
