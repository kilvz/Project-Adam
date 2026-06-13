import numpy as np
from project_adam.rl_core import TDCore


class TestTDCorePredict:
    def test_predict_returns_float(self):
        td = TDCore(n_features=6)
        features = [0.5, 0.3, 0.1, 0.0, 0.8, 0.2]
        val = td.predict(features)
        assert isinstance(val, float)
        assert val is not None

    def test_predict_changes_after_update(self):
        td = TDCore(n_features=6, lr=0.1)
        f1 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        f2 = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        v1 = td.predict(f1)
        td.update(1.0, f1)
        td.update(1.0, f2)
        v2 = td.predict(f1)
        assert v1 != v2

    def test_predict_different_features(self):
        td = TDCore(n_features=6)
        v_a = td.predict([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        v_b = td.predict([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        assert isinstance(v_a, float)
        assert isinstance(v_b, float)


class TestTDCoreGetPolicy:
    def test_get_policy_returns_array(self):
        td = TDCore(n_features=6)
        features = [0.5, 0.3, 0.1, 0.0, 0.8, 0.2]
        policy = td.get_policy(features)
        assert isinstance(policy, np.ndarray)
        assert policy.shape == (5,)

    def test_get_policy_is_probability(self):
        td = TDCore(n_features=6)
        policy = td.get_policy([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        assert abs(policy.sum() - 1.0) < 1e-6
        assert (policy >= 0).all()

    def test_get_policy_different_after_training(self):
        td = TDCore(n_features=6, actor_lr=0.01)
        f = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        p1 = td.get_policy(f)
        for _ in range(20):
            td.update(1.0, f, action_idx=2)
        p2 = td.get_policy(f)
        assert not np.allclose(p1, p2)

    def test_get_policy_default_n_actions(self):
        td = TDCore(n_features=6)
        policy = td.get_policy([0.0] * 6)
        # Default is _N_ACTIONS = 5
        assert policy.shape == (5,)

    def test_reset_clears_state(self):
        td = TDCore(n_features=6)
        td.update(1.0, [0.5] * 6)
        assert td.last_features is not None
        td.reset()
        assert td.last_features is None
        assert td.eligibility == {}
        assert td.rpe_history == []

    def test_predict_no_grad_leak(self):
        td = TDCore(n_features=6)
        val = td.predict([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        # Should not require grad
        for p in td.value_net.parameters():
            assert not p.grad
