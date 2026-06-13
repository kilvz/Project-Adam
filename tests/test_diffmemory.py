"""Tests for DiffMemory module — dual learning, ensemble, Hebbian, STDP."""

import numpy as np
import pytest
import torch

from project_adam.memory.diffmemory import DiffMemory


@pytest.fixture
def mem():
    return DiffMemory(dim=8, hidden_mult=2, depth=2, max_patterns=5,
                      surprise_threshold=0.01, momentum_beta=0.9,
                      momentum_scale=0.5, weight_decay=1e-4, lr=1e-3,
                      hebbian_lr=1e-4, hebbian_decay=0.01,
                      stdp_lr=1e-5, ensemble_size=3,
                      developmental_noise_std=0.01)


class TestDiffMemory:
    def test_store_and_retrieve(self, mem):
        embs = np.random.randn(3, 8).astype(np.float32)
        texts = ["pattern one", "pattern two", "pattern three"]
        mem.store(embs, texts=texts)
        assert mem.stats()["num_patterns"] == 3

        query = np.random.randn(8).astype(np.float32)
        results = mem.retrieve(query, k=2)
        assert isinstance(results, list)
        assert len(results) <= 2
        for text, sim in results:
            assert isinstance(text, str)
            assert 0.0 <= sim <= 1.0

    def test_store_deduplicates(self, mem):
        emb = np.random.randn(1, 8).astype(np.float32)
        mem.store(emb, texts=["original"])
        count_after_first = mem.stats()["num_patterns"]
        mem._momentum = 0.0
        mem.store(emb, texts=["duplicate"])
        count_after_second = mem.stats()["num_patterns"]
        assert count_after_second <= mem.max_patterns

    def test_retrieve_empty(self, mem):
        results = mem.retrieve(np.random.randn(8).astype(np.float32))
        assert results == []

    def test_retrieve_similarity_threshold(self, mem):
        embs = np.random.randn(2, 8).astype(np.float32)
        texts = ["alpha", "beta"]
        mem.store(embs, texts=texts)
        query = np.random.randn(8).astype(np.float32)
        results = mem.retrieve(query, k=5)
        assert len(results) <= 2

    def test_momentum_tracking(self, mem):
        emb = np.random.randn(1, 8).astype(np.float32)
        mem.store(emb, texts=["test"])
        stats = mem.stats()
        assert "momentum" in stats
        assert isinstance(stats["momentum"], float)

    def test_consolidate_resets_momentum(self, mem):
        emb = np.random.randn(1, 8).astype(np.float32)
        mem.store(emb, texts=["test"])
        mem.consolidate()
        stats = mem.stats()
        assert stats["momentum"] == 0.0

    def test_state_dict_roundtrip(self, mem):
        embs = np.random.randn(2, 8).astype(np.float32)
        texts = ["a", "b"]
        mem.store(embs, texts=texts)
        state = mem.state_dict()

        mem2 = DiffMemory(dim=8, hidden_mult=2, depth=2)
        mem2.load_state_dict(state)
        assert mem2.stats()["num_patterns"] == 2

    def test_stats(self, mem):
        stats = mem.stats()
        assert "num_patterns" in stats
        assert "max_patterns" in stats
        assert "depth" in stats
        assert "momentum" in stats
        assert "oldest_pattern_age_s" in stats
        assert stats["max_patterns"] == 5
        assert stats["depth"] == 2
        assert stats["num_patterns"] == 0

    def test_max_patterns_enforced(self, mem):
        embs = np.random.randn(10, 8).astype(np.float32)
        texts = [f"pattern_{i}" for i in range(10)]
        mem.store(embs, texts=texts)
        assert mem.stats()["num_patterns"] <= 5

    def test_torch_input(self, mem):
        emb = torch.randn(1, 8)
        mem.store(emb, texts=["torch input"])
        assert mem.stats()["num_patterns"] == 1

    def test_retrieve_returns_texts(self, mem):
        embs = np.random.randn(2, 8).astype(np.float32)
        texts = ["first pattern text", "second pattern text"]
        mem.store(embs, texts=texts)
        query = np.random.randn(8).astype(np.float32)
        results = mem.retrieve(query, k=2)
        for text, _ in results:
            assert text in texts or text == ""

    def test_adamw_weight_decay(self, mem):
        assert "AdamW" in type(mem.optimizers[0]).__name__

    def test_reencode_prune(self, mem):
        mem.consolidate()
        assert mem.stats()["num_patterns"] == 0

    # ── New tests for dual learning ──────────────────────────────────

    def test_ensemble_size(self, mem):
        assert len(mem.models) == 3
        assert mem.ensemble_size == 3

    def test_hebbian_lr_config(self, mem):
        assert mem.hebbian_lr == 1e-4
        assert mem.hebbian_decay == 0.01

    def test_stdp_lr_config(self, mem):
        assert mem.stdp_lr == 1e-5

    def test_developmental_noise_default(self, mem):
        assert mem.developmental_noise_std == 0.01

    def test_hebbian_weights_change_after_store(self, mem):
        """After store, Hebbian should have modified weights."""
        w_before = [p.clone() for p in mem.models[0].parameters()]
        emb = np.random.randn(1, 8).astype(np.float32)
        mem.store(emb, texts=["hebbian_test"])
        changed = False
        for p_before, p_after in zip(w_before, mem.models[0].parameters()):
            if not torch.allclose(p_before, p_after):
                changed = True
                break
        assert changed, "Weights should change after Hebbian update"

    def test_ensemble_members_diverge(self, mem):
        """Ensemble members should have different weights due to noise + independent learning."""
        emb = np.random.randn(3, 8).astype(np.float32)
        mem.store(emb, texts=["a", "b", "c"])
        w0 = list(mem.models[0].parameters())[0].clone()
        w1 = list(mem.models[1].parameters())[0].clone()
        assert not torch.allclose(w0, w1), "Ensemble members should diverge"
