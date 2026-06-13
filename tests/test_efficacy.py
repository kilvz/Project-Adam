"""Tests for SelfEfficacyTracker — 4-source Bandura efficacy model."""

from project_adam.efficacy import SelfEfficacyTracker


class TestSelfEfficacyInit:
    def test_init_defaults(self):
        e = SelfEfficacyTracker()
        assert e.window == 20
        assert e.composite() == 0.5

    def test_vector_defaults(self):
        e = SelfEfficacyTracker()
        vec = e.vector()
        assert len(vec) == 4
        for v in vec:
            assert v == 0.5

    def test_stats_defaults(self):
        e = SelfEfficacyTracker()
        s = e.stats()
        assert "mastery" in s
        assert "vicarious" in s
        assert "verbal" in s
        assert "physiological" in s
        assert "composite" in s


class TestSelfEfficacyUpdate:
    def test_update_mastery_from_reward(self):
        e = SelfEfficacyTracker(window=5)
        for _ in range(5):
            e.update(0.5, sfl_q=0.5, sentiment=0.0, engagement=0.5)
        assert e.mastery > 0.5

    def test_update_mastery_low_reward(self):
        e = SelfEfficacyTracker(window=5)
        for _ in range(5):
            e.update(-0.5, sfl_q=0.5, sentiment=0.0, engagement=0.5)
        assert e.mastery < 0.5

    def test_vicarious_from_sfl_q(self):
        e = SelfEfficacyTracker()
        e.update(0.0, sfl_q=0.9, sentiment=0.0, engagement=0.5)
        assert e.vicarious > 0.5

    def test_vicarious_low_sfl(self):
        e = SelfEfficacyTracker()
        e.update(0.0, sfl_q=0.1, sentiment=0.0, engagement=0.5)
        assert e.vicarious < 0.5

    def test_verbal_from_sentiment(self):
        e = SelfEfficacyTracker()
        e.update(0.0, sfl_q=0.5, sentiment=0.8, engagement=0.5)
        assert e.verbal > 0.5

    def test_verbal_negative_sentiment(self):
        e = SelfEfficacyTracker()
        e.update(0.0, sfl_q=0.5, sentiment=-0.8, engagement=0.5)
        assert e.verbal < 0.5

    def test_physiological_inverse_engagement(self):
        e = SelfEfficacyTracker()
        e.update(0.0, sfl_q=0.5, sentiment=0.0, engagement=0.0)
        assert e.physiological > 0.5  # low engagement → high efficacy (rested)

    def test_physiological_high_engagement(self):
        e = SelfEfficacyTracker()
        e.update(0.0, sfl_q=0.5, sentiment=0.0, engagement=1.0)
        assert e.physiological < 0.5  # high engagement → lower efficacy (aroused)

    def test_composite_mean(self):
        e = SelfEfficacyTracker()
        for _ in range(10):
            e.update(0.5, sfl_q=0.7, sentiment=0.3, engagement=0.5)
        comp = e.composite()
        vec = e.vector()
        assert abs(comp - sum(vec) / 4) < 0.01

    def test_stats_after_updates(self):
        e = SelfEfficacyTracker()
        for _ in range(5):
            e.update(0.5, sfl_q=0.6, sentiment=0.2, engagement=0.3)
        s = e.stats()
        assert 0.0 <= s["mastery"] <= 1.0
        assert 0.0 <= s["vicarious"] <= 1.0
        assert 0.0 <= s["verbal"] <= 1.0
        assert 0.0 <= s["physiological"] <= 1.0
        assert 0.0 <= s["composite"] <= 1.0
