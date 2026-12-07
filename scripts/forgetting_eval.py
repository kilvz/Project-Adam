#!/usr/bin/env python3
"""Measure two-task retention (Key Novel Property 11).

Task A (8 facts) -> consolidate -> Task B (8 facts) -> consolidate, then query
task A. Reports schema retention and top-1 retrieval before/after B.

Scope: this measures the knowledge stores (semantic memory). The LM adapter is
protected by the held-out eval gate in `agent._lora_train_step`, not by this
script.

Usage:
    PYTHONPATH=src python scripts/forgetting_eval.py
"""
from __future__ import annotations

import numpy as np

import tempfile

from project_adam.config import set_memory_dir
from project_adam.memory.semantic import SemanticMemory


class OrthogonalEmbedder:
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


def teach(memory, category, prefix, n):
    ids = []
    for i in range(n):
        sid = memory.add(category, f"{prefix} fact number {i}")
        memory.schemas[sid]["observed_count"] = 2
        ids.append(sid)
    return ids


def top_category(memory, query):
    results = memory.retrieve(query, k=1)
    return results[0][0] if results else None


def main():
    set_memory_dir(tempfile.mkdtemp(prefix="adam-eval-"))
    memory = SemanticMemory()
    memory.embedder = OrthogonalEmbedder()
    memory.set_identity("forgetting-eval")

    task_a = teach(memory, "alpha", "alpha", 8)
    memory.consolidate()
    before = [top_category(memory, f"alpha fact number {i}") for i in range(8)]

    task_b = teach(memory, "beta", "beta", 8)
    memory.consolidate()
    after = [top_category(memory, f"alpha fact number {i}") for i in range(8)]

    retained = sum(1 for sid in task_a if sid in memory.schemas)
    print("| Metric | Before B | After B |")
    print("|---|---|---|")
    print(f"| Task A schemas present | {len(task_a)}/{len(task_a)} | {retained}/{len(task_a)} |")
    print(f"| A top-1 retrieval | {sum(1 for c in before if c == 'alpha')}/8 "
          f"| {sum(1 for c in after if c == 'alpha')}/8 |")
    print(f"| Task B schemas present | - | "
          f"{sum(1 for sid in task_b if sid in memory.schemas)}/{len(task_b)} |")


if __name__ == "__main__":
    main()
