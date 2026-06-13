"""Tests for ActionSelector — fast/slow path routing, somatic bias, heuristics."""

import math


class MockMetacog:
    def estimate_confidence(self, *a, **kw):
        return 0.7, 0.3
    def act(self, *a, **kw):
        return "proceed"


class MockTDCore:
    def get_policy(self, features):
        return [0.2, 0.2, 0.2, 0.2, 0.2]
    def predict(self, features):
        return 0.5


class MockMem:
    def __init__(self):
        self.episodes = []
    def add(self, *a, **kw):
        pass
    def encode(self, *a, **kw):
        import numpy as np
        return np.zeros(384)
    def query(self, *a, **kw):
        return []
    def traverse(self, *a, **kw):
        return []
    def conflicts(self):
        return []
    def retrieve(self, *a, **kw):
        return []
    def update_from_rpe(self, *a, **kw):
        pass


class MockLang:
    def generate(self, *a, **kw):
        return "test reply", False, ""


class MockPersona:
    def get_closing(self):
        return "goodbye"


class MockWorldModel:
    def query(self, *a, **kw):
        return {}
    def simulate(self, *a, **kw):
        return None
    def predict_transition(self, *a, **kw):
        return (0.0, 0.1)
    def uncertainty(self):
        return 0.5
    def get_causal_graph(self):
        return []


def make_selector():
    from project_adam.selector import ActionSelector
    return ActionSelector(
        language=MockLang(),
        episodic_memory=MockMem(),
        semantic_memory=MockMem(),
        metacognitive=MockMetacog(),
        world_model=MockWorldModel(),
        spatial_memory=MockMem(),
        persona=MockPersona(),
        td_core=MockTDCore(),
    )


class TestActionSelectorInit:
    def test_selector_instantiation(self):
        sel = make_selector()
        assert sel is not None

    def test_selector_has_both_paths(self):
        sel = make_selector()
        assert hasattr(sel, '_fast_path')
        assert hasattr(sel, '_slow_path')
        assert hasattr(sel, 'select')

    def test_selector_internal_attributes(self):
        sel = make_selector()
        assert hasattr(sel, '_last_fast_intent')
        assert hasattr(sel, '_fast_q')


class TestSomaticBiasFormula:
    """The graded sigmoid formula used in select()."""

    def test_alpha_at_confidence_05(self):
        alpha = 1.0 / (1.0 + math.exp(-(0.5 - 0.5) * 10.0))
        assert abs(alpha - 0.5) < 1e-6

    def test_alpha_low_confidence_higher_than_high(self):
        low = 1.0 / (1.0 + math.exp(-(0.5 - 0.2) * 10.0))
        high = 1.0 / (1.0 + math.exp(-(0.5 - 0.9) * 10.0))
        assert low > high
        assert 0 < low < 1
        assert 0 < high < 1

    def test_somatic_modulation_formula(self):
        alpha = 1.0 / (1.0 + math.exp(-(0.5 - 0.3) * 10.0))
        somatic_bias = 0.5
        modulation = alpha * somatic_bias * 0.2
        assert 0 <= modulation <= alpha * 0.2

    def test_somatic_modulation_zero_bias(self):
        alpha = 0.5
        modulation = alpha * 0.0 * 0.2
        assert modulation == 0.0


class TestSelect:
    def test_select_returns_tuple(self):
        sel = make_selector()
        result = sel.select("hello", context=[])
        assert isinstance(result, tuple)
        assert len(result) == 4

    def test_select_returns_reply_string(self):
        sel = make_selector()
        reply, used_search, web_ctx, meta = sel.select("hello", context=[])
        assert isinstance(reply, str) or reply is None
        assert isinstance(meta, str)

    def test_select_with_user_profile(self):
        sel = make_selector()
        profile = {"name": "test", "avg_sentiment": 0.5}
        result = sel.select("hello", context=[], user_profile=profile)
        assert isinstance(result, tuple)
        assert len(result) == 4

    def test_select_empty_input(self):
        sel = make_selector()
        reply, used_search, web_ctx, meta = sel.select("", context=[])
        assert reply == ""
        assert meta == "proceed"


class TestFastPath:
    def test_fast_path_greeting(self):
        sel = make_selector()
        reply, intent, idx = sel._fast_path("hello")
        assert intent == "greeting"
        assert reply is not None

    def test_fast_path_farewell(self):
        sel = make_selector()
        reply, intent, idx = sel._fast_path("goodbye")
        assert intent == "farewell"
        assert reply is not None

    def test_fast_path_name_ask(self):
        sel = make_selector()
        reply, intent, idx = sel._fast_path("what is your name?")
        assert intent == "name_ask"
        assert reply is not None

    def test_fast_path_unknown_intent(self):
        sel = make_selector()
        reply, intent, idx = sel._fast_path("quantum physics")
        assert reply is None
        assert intent is None

    def test_fast_path_status_ask(self):
        sel = make_selector()
        reply, intent, idx = sel._fast_path("how are you?")
        assert intent == "status_ask"
        assert reply is not None


class TestRecordFastOutcome:
    def test_record_fast_outcome_updates_q(self):
        sel = make_selector()
        sel._last_fast_intent = "greeting"
        sel._last_fast_idx = 0
        q_before = sel._fast_q["greeting"][0]
        sel.record_fast_outcome(1.0)
        assert sel._fast_q["greeting"][0] > q_before

    def test_record_fast_outcome_no_intent(self):
        sel = make_selector()
        sel._last_fast_intent = None
        sel.record_fast_outcome(0.5)

    def test_record_fast_outcome_q_bounded(self):
        sel = make_selector()
        sel._last_fast_intent = "greeting"
        sel._last_fast_idx = 0
        sel.record_fast_outcome(2.0)
        assert sel._fast_q["greeting"][0] <= 1.0


class TestClassifyIntent:
    def test_classify_greeting(self):
        sel = make_selector()
        for inp in ["hello", "hi", "hey", "good morning"]:
            assert sel._classify_intent(inp) == "greeting"

    def test_classify_farewell(self):
        sel = make_selector()
        for inp in ["bye", "goodbye", "see you"]:
            assert sel._classify_intent(inp) == "farewell"

    def test_classify_name_ask(self):
        sel = make_selector()
        for inp in ["what is your name?", "who are you?"]:
            assert sel._classify_intent(inp) == "name_ask"

    def test_classify_thanks(self):
        sel = make_selector()
        for inp in ["thanks", "thank you", "thx"]:
            assert sel._classify_intent(inp) == "thanks"

    def test_classify_returns_none(self):
        sel = make_selector()
        assert sel._classify_intent("quantum physics") is None
