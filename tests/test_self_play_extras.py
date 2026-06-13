from unittest.mock import MagicMock
from project_adam.self_play import SelfPlayLearner

_CONFIG = {"interval_seconds": 120, "batch_size": 8, "max_recent_queries": 200}


class TestSelfPlayDedup:
    def test_dedup_removes_duplicates(self):
        agent = MagicMock()
        sp = SelfPlayLearner(agent, _CONFIG)
        queries = ["hello", "hello", "world"]
        result = sp._dedup(queries)
        assert result == ["hello", "world"]

    def test_dedup_preserves_order(self):
        agent = MagicMock()
        sp = SelfPlayLearner(agent, _CONFIG)
        queries = ["b", "a", "c", "a", "b"]
        result = sp._dedup(queries)
        assert result == ["b", "a", "c"]

    def test_dedup_empty(self):
        sp = SelfPlayLearner(MagicMock(), _CONFIG)
        assert sp._dedup([]) == []


class TestSelfPlayGenerateQueries:
    def test_generate_queries_schema(self):
        agent = MagicMock()
        agent.semantic_memory.schemas = {"1": {"category": "test"}, "2": {"category": "demo"}}
        sp = SelfPlayLearner(agent, _CONFIG)
        queries = sp._queries_from_schemas(n=3)
        assert len(queries) <= 3
        assert all(isinstance(q, str) for q in queries)

    def test_generate_queries_schema_empty(self):
        agent = MagicMock()
        agent.semantic_memory.schemas = {}
        sp = SelfPlayLearner(agent, _CONFIG)
        queries = sp._queries_from_schemas(n=3)
        assert len(queries) == 1
        assert "science" in queries[0]

    def test_generate_queries_world_model(self):
        agent = MagicMock()
        agent.world_model.entities = {
            "alice": {"likes": (1.0, 0.1, 3)},
            "bob": {"age": (25.0, 0.5, 1)},
        }
        agent.world_model.uncertainty.return_value = 0.5
        sp = SelfPlayLearner(agent, _CONFIG)
        queries = sp._queries_from_world_model(n=2)
        assert len(queries) <= 2

    def test_generate_queries_world_model_empty(self):
        agent = MagicMock()
        agent.world_model.entities = {}
        sp = SelfPlayLearner(agent, _CONFIG)
        assert sp._queries_from_world_model(n=2) == []

    def test_generate_queries_procedural_gaps_empty(self):
        agent = MagicMock()
        agent.procedural_memory.skills = {}
        sp = SelfPlayLearner(agent, _CONFIG)
        queries = sp._queries_from_procedural_gaps(n=2)
        assert len(queries) == 0

    def test_creative_queries_produced(self):
        agent = MagicMock()
        agent.semantic_memory.schemas = {"1": {"category": "science"}}
        sp = SelfPlayLearner(agent, _CONFIG)
        queries = sp._queries_creative(n=3)
        assert len(queries) <= 3


class TestSelfPlayCheckpoint:
    def test_save_load_checkpoint(self, tmp_path):
        agent = MagicMock()
        sp = SelfPlayLearner(agent, _CONFIG)
        sp._checkpoint_path = tmp_path / "sp_checkpoint.json"
        sp._query_history.append("test query")
        sp._save_checkpoint()
        assert (tmp_path / "sp_checkpoint.json").exists()
        sp2 = SelfPlayLearner(agent, _CONFIG)
        sp2._checkpoint_path = tmp_path / "sp_checkpoint.json"
        sp2._load_checkpoint()
        assert "test query" in sp2._query_history
