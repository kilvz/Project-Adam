from unittest.mock import MagicMock
from project_adam.memory.episodic import EpisodicMemory
from project_adam.memory.working import WorkingMemory
from project_adam.rl_core import TDCore


class TestEpisodicMemoryUpdateLastAction:
    def test_update_last_action_on_empty(self):
        em = EpisodicMemory()
        em.embedder = None
        em.update_last_action("some action")
        # No crash is success

    def test_update_last_action_sets_action(self):
        em = EpisodicMemory()
        em.embedder = None
        em.add("hello", reward=0.5)
        em.update_last_action("wave")
        assert em.episodes[-1]["action"] == "wave"

    def test_update_last_action_sets_backend(self):
        em = EpisodicMemory()
        em.embedder = None
        em.add("hello", reward=0.5)
        em.update_last_action("wave", backend="test")
        assert em.episodes[-1]["backend"] == "test"


class TestEpisodicMemoryRecent:
    def test_recent_empty(self):
        em = EpisodicMemory()
        em.embedder = None
        assert em.recent() == []

    def test_recent_returns_n(self):
        em = EpisodicMemory()
        em.embedder = None
        for i in range(10):
            em.add(f"msg {i}", reward=0.1)
        recent = em.recent(n=3)
        assert len(recent) == 3

    def test_recent_returns_latest(self):
        em = EpisodicMemory()
        em.embedder = None
        em.add("first", reward=0.0)
        em.add("last", reward=1.0)
        recent = em.recent(n=1)
        assert recent[0]["text"] == "last"


class TestEpisodicMemoryPrune:
    def test_prune_removes_low_reward(self):
        em = EpisodicMemory()
        em.embedder = None
        em.add("good", reward=0.8)
        em.add("bad", reward=-0.5)
        em.prune(threshold=0.3)
        assert len(em.episodes) == 1

    def test_prune_no_removal_all_high(self):
        em = EpisodicMemory()
        em.embedder = None
        for i in range(5):
            em.add(f"good_{i}", reward=0.8)
        em.prune(threshold=0.3)
        assert len(em.episodes) == 5

    def test_prune_caps_at_100(self):
        em = EpisodicMemory()
        em.embedder = None
        for i in range(150):
            em.add(f"e{i}", reward=0.5)
        em.prune(threshold=0.3)
        assert len(em.episodes) <= 100

    def test_prune_rebuilds_index(self):
        em = EpisodicMemory()
        em.embedder = None
        em.add("hello world", reward=1.0)
        em.add("bad", reward=0.0)
        em.prune(threshold=0.3)
        # Index should be rebuilt for remaining entries
        assert "hello" in em._symbolic_index or "world" in em._symbolic_index


class TestEpisodicMemoryEncode:
    def test_encode_without_embedder(self):
        em = EpisodicMemory()
        em.embedder = None
        vec = em.encode("test")
        import numpy as np
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (384,)
        assert (vec == 0).all()

    def test_encode_with_mock_embedder(self):
        em = EpisodicMemory()
        mock = MagicMock()
        mock.encode.return_value = "encoded"
        em.embedder = mock
        result = em.encode("test")
        mock.encode.assert_called_once_with("test", convert_to_numpy=True)
        assert result == "encoded"


class TestWorkingMemoryGetHypothesis:
    def test_get_hypothesis_empty(self):
        wm = WorkingMemory()
        assert wm.get_hypothesis() is None

    def test_get_hypothesis_peek(self):
        wm = WorkingMemory()
        wm.push_hypothesis("first")
        wm.push_hypothesis("second")
        assert wm.get_hypothesis() == "second"
        # Should not pop
        assert wm.get_hypothesis() == "second"

    def test_push_hypothesis(self):
        wm = WorkingMemory()
        wm.push_hypothesis("test hypothesis")
        assert wm.hypothesis_stack == ["test hypothesis"]

    def test_pop_hypothesis(self):
        wm = WorkingMemory()
        wm.push_hypothesis("h1")
        wm.push_hypothesis("h2")
        popped = wm.pop_hypothesis()
        assert popped == "h2"
        assert wm.get_hypothesis() == "h1"

    def test_pop_hypothesis_empty(self):
        wm = WorkingMemory()
        assert wm.pop_hypothesis() is None


class TestWorkingMemorySetEmbedder:
    def test_set_embedder(self):
        wm = WorkingMemory()
        embedder = MagicMock()
        wm.set_embedder(embedder)
        assert wm._embedder is embedder

    def test_set_episodic_memory(self):
        wm = WorkingMemory()
        em = MagicMock()
        wm.set_episodic_memory(em)
        assert wm._episodic is em


class TestTDCoreComputeReward:
    def test_compute_reward_positive(self):
        r = TDCore.compute_reward("this is wonderful and great")
        assert r > 0

    def test_compute_reward_negative(self):
        r = TDCore.compute_reward("this is terrible and awful")
        assert r < 0

    def test_compute_reward_neutral(self):
        r = TDCore.compute_reward("the book is on the table")
        assert 0.0 <= r <= 1.0

    def test_compute_reward_empty(self):
        r = TDCore.compute_reward("")
        assert r == 0.0
