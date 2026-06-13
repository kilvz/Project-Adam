from unittest.mock import MagicMock
from project_adam.consolidator import OfflineConsolidator


class TestConsolidatorClusterPatterns:
    def test_cluster_patterns_creates_semantic_patterns(self):
        episodic = MagicMock()
        episodic.episodes = [
            {"text": "Alice loves the garden", "reward": 1.0},
            {"text": "Bob gardens every day", "reward": 0.8},
            {"text": "Charlie planted roses", "reward": 0.6},
        ]
        semantic = MagicMock()
        semantic.phrase_cluster.return_value = ["garden pattern"]
        c = OfflineConsolidator(
            episodic_memory=episodic,
            semantic_memory=semantic,
        )
        c._cluster_patterns(episodic.episodes)
        semantic.phrase_cluster.assert_called_once()
        semantic.add.assert_called_once_with("pattern", "garden pattern")

    def test_cluster_patterns_skips_with_few_texts(self):
        episodic = MagicMock()
        episodic.episodes = [
            {"text": "Hi", "reward": 1.0},
            {"text": "Bye", "reward": 0.5},
        ]
        semantic = MagicMock()
        c = OfflineConsolidator(episodic_memory=episodic, semantic_memory=semantic)
        c._cluster_patterns(episodic.episodes)
        semantic.phrase_cluster.assert_not_called()

    def test_cluster_patterns_empty_episodes(self):
        episodic = MagicMock()
        episodic.episodes = []
        semantic = MagicMock()
        c = OfflineConsolidator(episodic_memory=episodic, semantic_memory=semantic)
        c._cluster_patterns([])
        semantic.phrase_cluster.assert_not_called()


class TestConsolidatorDistill:
    def test_distill_no_profiles_returns(self):
        c = OfflineConsolidator(
            episodic_memory=MagicMock(),
            semantic_memory=MagicMock(),
        )
        c.user_profiles = None
        c._distill_cross_user_patterns()

    def test_distill_with_profiles(self):
        episodic = MagicMock()
        episodic.episodes = []
        semantic = MagicMock()
        semantic.cross_user_distill.return_value = [
            ("gardening", ["Alice", "Bob"]),
        ]
        profiles = MagicMock()
        profiles.profiles = {
            "alice": {"topics": {"gardening": 5}},
            "bob": {"topics": {"gardening": 3}},
        }
        c = OfflineConsolidator(
            episodic_memory=episodic,
            semantic_memory=semantic,
        )
        c.user_profiles = profiles
        c._distill_cross_user_patterns()
        semantic.cross_user_distill.assert_called_once_with(profiles.profiles)
        episodic.add.assert_called_once()

    def test_distill_no_patterns(self):
        semantic = MagicMock()
        semantic.cross_user_distill.return_value = []
        profiles = MagicMock()
        profiles.profiles = {"alice": {"topics": {"x": 1}}}
        c = OfflineConsolidator(
            episodic_memory=MagicMock(),
            semantic_memory=semantic,
        )
        c.user_profiles = profiles
        c._distill_cross_user_patterns()
        # The method checks patterns list first — no add if empty
