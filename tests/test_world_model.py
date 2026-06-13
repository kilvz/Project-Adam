import math
import pytest
from project_adam.world_model import WorldModel


class TestWorldModel:
    def test_init_defaults(self):
        wm = WorldModel()
        assert wm.entities == {}
        assert wm._causal_edges == []
        assert wm._prior_mean == 0.0
        assert wm._prior_var == 1.0

    def test_observe_creates_entity(self):
        wm = WorldModel()
        wm.observe("Alice", "intelligence", 0.8)
        result = wm.query("Alice")
        assert "intelligence" in result

    def test_observe_empty_entity_returns(self):
        wm = WorldModel()
        wm.observe("", "attr", 1.0)
        assert wm.entities == {}

    def test_observe_empty_attribute_returns(self):
        wm = WorldModel()
        wm.observe("alice", "", 1.0)
        assert wm.entities == {}

    def test_observe_case_insensitive(self):
        wm = WorldModel()
        wm.observe("Alice", "attr", 1.0)
        wm.observe("alice", "attr", 0.5)
        result = wm.query("ALICE", "attr")
        assert result["attr"][2] == 2

    def test_observe_bayesian_delegates(self):
        wm = WorldModel()
        wm.observe_bayesian("Bob", "kindness", 0.9, speaker_likelihood=0.5)
        result = wm.query("Bob", "kindness")
        assert result["kindness"][2] == 1

    def test_query_missing_entity(self):
        wm = WorldModel()
        assert wm.query("Ghost") == {}

    def test_query_missing_attribute(self):
        wm = WorldModel()
        wm.observe("Alice", "a", 1.0)
        result = wm.query("Alice", "nonexistent")
        assert result["nonexistent"][1] == 1.0

    def test_query_returns_all(self):
        wm = WorldModel()
        wm.observe("Alice", "a", 1.0)
        wm.observe("Alice", "b", 0.5)
        result = wm.query("Alice")
        assert len(result) == 2

    def test_observe_causal(self):
        wm = WorldModel()
        wm.observe_causal("Rain", "Growth", "causes")
        graph = wm.get_causal_graph()
        assert len(graph) == 1
        assert ("rain", "growth", "causes") in graph

    def test_get_causal_graph_copy(self):
        wm = WorldModel()
        wm.observe_causal("a", "b")
        graph = wm.get_causal_graph()
        graph.append(("x", "y", "z"))
        assert len(wm.get_causal_graph()) == 1

    def test_predict_transition_not_enough_data(self):
        wm = WorldModel()
        wm.observe("X", "v", 0.5)
        assert wm.predict_transition("X", "v") is None

    def test_predict_transition_returns_estimate(self):
        wm = WorldModel()
        wm.observe("X", "v", 0.5)
        wm.observe("X", "v", 1.0)
        wm.observe("X", "v", 0.0)
        result = wm.predict_transition("X", "v")
        assert result is not None
        mean, std = result
        assert isinstance(mean, float)
        assert isinstance(std, float)

    def test_observe_from_text_parses_entities(self):
        wm = WorldModel()
        wm.observe_from_text("Alice likes Bob and Charlie", confidence=0.5)
        assert "alice" in wm.entities
        assert "bob" in wm.entities
        assert "charlie" in wm.entities

    def test_observe_from_text_adds_causal(self):
        wm = WorldModel()
        wm.observe_from_text("Alice encourages Bob", confidence=0.5)
        assert len(wm._causal_edges) >= 1

    def test_consolidate_prunes_empty(self):
        wm = WorldModel()
        wm.entities = {"keep": {"a": (1.0, 0.1, 2)}, "drop": {"b": (0.0, 0.0, 0)}}
        wm._transition_history[("drop", "b")].append(0.0)
        wm.consolidate()
        assert "keep" in wm.entities
        assert "drop" not in wm.entities

    def test_uncertainty(self):
        wm = WorldModel()
        wm.observe("Alice", "height", 1.7)
        u = wm.uncertainty("Alice", "height")
        assert u > 0

    def test_uncertainty_missing_entity(self):
        wm = WorldModel()
        u = wm.uncertainty("Ghost", "attr")
        assert u == math.sqrt(1.0)

    def test_save_load_roundtrip(self, tmp_path):
        wm = WorldModel()
        wm.observe("Alice", "a", 1.0)
        wm.observe("Bob", "b", 0.5)
        wm.observe_causal("Alice", "Bob")
        p = tmp_path / "wm.pkl"
        wm.save(p)

        wm2 = WorldModel()
        wm2.load(p)
        mean_a, var_a, count_a = wm2.query("Alice", "a")["a"]
        assert mean_a == pytest.approx(1.0, abs=0.5)
        assert count_a == 1
        mean_b, var_b, count_b = wm2.query("Bob", "b")["b"]
        assert mean_b == pytest.approx(0.5, abs=0.5)
        assert count_b == 1
        assert len(wm2.get_causal_graph()) == 1

    def test_simulate_with_transition(self):
        wm = WorldModel()
        wm.observe("X", "v", 0.5)
        wm.observe("X", "v", 1.0)
        wm.observe("X", "v", 0.0)
        result = wm.simulate("X", "v", 0.5)
        assert isinstance(result, float)

    def test_simulate_without_transition(self):
        wm = WorldModel()
        wm.observe("X", "v", 0.7)
        result = wm.simulate("X", "v", 0.5)
        assert isinstance(result, float)

    def test_observe_from_text_empty(self):
        wm = WorldModel()
        wm.observe_from_text("", confidence=0.5)
        assert wm.entities == {}

    def test_observe_updates_mean(self):
        wm = WorldModel()
        wm.observe("Alice", "score", 0.0)
        wm.observe("Alice", "score", 1.0)
        mean, var, count = wm.query("Alice", "score")["score"]
        assert count == 2
        assert 0.0 < mean < 1.0

    def test_consolidate_noop_when_all_active(self):
        wm = WorldModel()
        wm.observe("Alice", "a", 1.0)
        wm.observe("Bob", "b", 0.0)
        wm.consolidate()
        assert "alice" in wm.entities
        assert "bob" in wm.entities
