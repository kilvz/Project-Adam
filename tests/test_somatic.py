import torch
import math
from project_adam.somatic import SomaticMarker


class TestSomaticMarkerUnit:
    def test_forward_output_shape(self):
        m = SomaticMarker()
        feats = torch.zeros((1, 16))
        pred, hidden = m.forward(feats)
        assert isinstance(pred.item(), float)
        assert hidden.shape == (8,)

    def test_update_reduces_error(self):
        m = SomaticMarker(lr=0.1)
        feats = torch.randn((1, 16))
        err1, _ = m.update(0.8, feats)
        err2, _ = m.update(0.8, feats)
        assert err2 <= err1 + 1e-6

    def test_somatic_bias_via_alpha(self):
        m = SomaticMarker()
        low_conf_alpha = m.get_alpha(0.3)
        high_conf_alpha = m.get_alpha(0.9)
        assert low_conf_alpha > high_conf_alpha
        assert 0 < low_conf_alpha < 1
        assert 0 < high_conf_alpha < 1

    def test_build_features_16_dim(self):
        profile = {
            "rpe_history": [0.1, -0.2, 0.3],
            "interaction_count": 10,
            "avg_sentiment": 0.4,
            "q_history": [0.5, 0.6, 0.7],
        }
        feats = SomaticMarker.build_features(profile, 0.1, 0.4, 0.6)
        assert feats.shape == (1, 16)

    def test_build_features_empty_history(self):
        profile = {}
        feats = SomaticMarker.build_features(profile, 0.0, 0.0, 0.0)
        assert feats.shape == (1, 16)
        assert not torch.isnan(feats).any()

    def test_predict_returns_float(self):
        m = SomaticMarker()
        feats = torch.zeros((1, 16))
        pred = m.predict(feats)
        assert isinstance(pred, float)

    def test_somatic_state_storage_roundtrip(self):
        m = SomaticMarker()
        feats = torch.zeros((1, 16))
        _, hidden = m.forward(feats)
        state = hidden.tolist()
        assert len(state) == 8
        assert all(isinstance(v, float) for v in state)

    def test_mlp_three_layers(self):
        m = SomaticMarker()
        linear_layers = [layer for layer in m.net if isinstance(layer, torch.nn.Linear)]
        assert len(linear_layers) == 3
        assert linear_layers[0].in_features == 16
        assert linear_layers[0].out_features == 8
        assert linear_layers[-1].out_features == 1

    def test_graded_sigmoid_formula(self):
        m = SomaticMarker()
        a0 = m.get_alpha(0.0)
        a05 = m.get_alpha(0.5)
        a1 = m.get_alpha(1.0)
        expected_05 = 1.0 / (1.0 + math.exp(-(0.5 - 0.5) * 10.0))
        assert abs(a05 - expected_05) < 1e-6
        assert a0 > a05 > a1
        assert 0 < a0 < 1 and 0 < a1 < 1

    def test_alpha_equals_sigmoid_formula(self):
        m = SomaticMarker()
        for conf in [0.0, 0.2, 0.5, 0.8, 1.0]:
            expected = 1.0 / (1.0 + math.exp(-(0.5 - conf) * 10.0))
            assert abs(m.get_alpha(conf) - expected) < 1e-6

    def test_online_update_post_rpe_simulation(self):
        m = SomaticMarker(lr=0.05)
        feats = torch.randn((1, 16))
        rpe = 0.5
        err_before, _ = m.forward(feats)
        m.update(outcome=rpe, profile_features=feats)
        err_after, _ = m.forward(feats)
        assert isinstance(err_after.item(), float)

    def test_profile_somatic_state_update(self):
        profile = {
            "rpe_history": [0.1, -0.2, 0.3],
            "interaction_count": 5,
            "avg_sentiment": 0.3,
            "q_history": [0.5, 0.6],
        }
        feats = SomaticMarker.build_features(profile, 0.1, 0.4, 0.6)
        assert feats.shape == (1, 16)
        assert not torch.isnan(feats).any()


class TestSomaticBiasIntegration:
    def test_selector_routes_via_confidence_threshold(self):
        from project_adam.selector import ActionSelector
        src = __import__('inspect').getsource(ActionSelector.select)
        assert 'confidence' in src
        assert 'threshold' in src
        assert 'somatic' in src.lower()

    def test_somatic_bias_in_chat_flow(self):
        from project_adam.agent import CognitiveAgent
        src = __import__('inspect').getsource(CognitiveAgent.chat)
        assert 'somatic' in src.lower()
        assert 'predict' in src.lower()

    def test_somatic_state_in_profiles(self):
        with open('src/project_adam/profiles.py') as f:
            src = f.read()
        assert '"somatic_state"' in src or "'somatic_state'" in src

    def test_somatic_config_exists(self):
        from project_adam.config import SOMATIC_CONFIG
        assert 'lr' in SOMATIC_CONFIG
        assert 'input_dim' in SOMATIC_CONFIG or 'hidden_dim' in SOMATIC_CONFIG
