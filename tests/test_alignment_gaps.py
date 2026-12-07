"""Tests for the gaps closed after the alignment audit.

Covers the previously nominal items: per-dimension precision weighting, the
mutual-information bound, learned grid cells, per-user latent partitions, and
raw image/audio ingestion.
"""
import numpy as np
import pytest
import torch

from project_adam.encoder import SensoryEncoder
from project_adam.memory.spatial import GridCellLayer
from project_adam.memory.semantic import SemanticMemory, _SCHEMA_ASSIMILATION_THRESHOLD
from project_adam.partition import (
    partition_gain,
    partition_signature,
    stable_seed,
    threshold_shift,
)
from project_adam.perception import audio_to_features, image_to_features


# ── Encoder: precision per dimension + MI bound ──────────────────────


def test_precision_is_per_dimension_not_scalar():
    enc = SensoryEncoder(input_dim=32, latent_dim=8)
    x = torch.randn(4, 32)
    z, _, _ = enc._encode(x)
    _, _, precision = enc._recon_loss(x, z)
    assert precision.shape == (4, 32)
    # A scalar multiplier would give a constant across dimensions.
    assert float(precision.std()) > 1e-5


def test_mutual_information_bound_is_positive():
    enc = SensoryEncoder(input_dim=32, latent_dim=8)
    mi = enc.estimate_mutual_information(torch.randn(4, 32))
    assert torch.isfinite(mi)
    assert float(mi) > 0.0


def test_efficient_coding_task_term_uses_rpe():
    torch.manual_seed(0)
    enc = SensoryEncoder(input_dim=32, latent_dim=8)
    x = torch.randn(4, 32)
    # Seed so the reparameterisation noise is identical across the two calls.
    torch.manual_seed(0)
    with_rpe = float(enc.compute_loss(x, rpe=1.0)[0])
    torch.manual_seed(0)
    without = float(enc.compute_loss(x, rpe=0.0)[0])
    assert with_rpe < without


# ── Spatial: grid cells are learned ─────────────────────────────────


def test_grid_cells_learn_from_positions():
    grid = GridCellLayer(n_modules=4, cells_per_module=6)
    positions = [(np.cos(i / 5), np.sin(i / 5)) for i in range(40)]
    before = float(torch.nn.functional.mse_loss(
        grid(torch.tensor(positions, dtype=torch.float32)),
        torch.tensor(positions, dtype=torch.float32),
    ))
    phase_before = grid.phases.detach().clone()
    for _ in range(30):
        grid.train_step(positions)
    after = float(torch.nn.functional.mse_loss(
        grid(torch.tensor(positions, dtype=torch.float32)),
        torch.tensor(positions, dtype=torch.float32),
    ))
    assert after < before
    assert not torch.allclose(phase_before, grid.phases.detach())


def test_grid_encode_still_returns_bounded_list():
    grid = GridCellLayer()
    rates = grid.encode(0.5, 0.5)
    assert len(rates) == grid.n_cells
    assert all(0.0 <= r <= 1.0 for r in rates)


# ── Per-user latent partitions ──────────────────────────────────────


def test_partition_is_deterministic_and_user_specific():
    assert stable_seed("alice") == stable_seed("alice")
    assert stable_seed("alice") != stable_seed("bob")

    a = partition_gain("alice", 16)
    b = partition_gain("bob", 16)
    assert a.shape == (16,)
    assert np.all(a > 0)
    assert not np.allclose(a, b)
    assert threshold_shift("alice") != pytest.approx(threshold_shift("bob"), abs=1e-9)
    assert partition_signature("alice")["seed"] == stable_seed("alice")


def test_semantic_memory_uses_the_partition():
    v1 = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 1.0, 1.0], dtype=np.float32)

    sm = SemanticMemory()
    sm.embedder = None

    sm.set_identity("alice")
    alice = sm._cosine(v1, v2)
    alice_again = sm._cosine(v1, v2)
    threshold_alice = sm.assimilation_threshold

    sm.set_identity("bob")
    bob = sm._cosine(v1, v2)

    assert alice == pytest.approx(alice_again)          # deterministic
    assert alice != pytest.approx(bob)                  # user-specific geometry
    assert threshold_alice != pytest.approx(sm.assimilation_threshold)
    assert threshold_alice != _SCHEMA_ASSIMILATION_THRESHOLD


# ── Raw perception front ends ───────────────────────────────────────


def test_image_features_shape_and_range():
    from PIL import Image
    img = Image.new("RGB", (50, 20), (255, 0, 0))
    feats = image_to_features(img)
    assert feats.shape == (2048,)
    assert feats.min() >= 0.0 and feats.max() <= 1.0


def test_audio_features_shape_and_determinism():
    sr = 16000
    t = np.arange(sr) / sr
    wave = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    a = audio_to_features(wave, sr)
    b = audio_to_features(wave, sr)
    assert a.shape == (1024,)
    assert np.isfinite(a).all()
    assert np.array_equal(a, b)
    assert a.min() >= 0.0 and a.max() <= 1.0


def test_agent_image_and_audio_helpers_delegate():
    from project_adam.agent import CognitiveAgent

    agent = object.__new__(CognitiveAgent)
    seen = {}

    def fake_visual(data):
        seen["vision"] = data
        return {"ok": True}

    def fake_audio(data):
        seen["audio"] = data
        return {"ok": True}

    agent.process_visual_data = fake_visual
    agent.process_audio_data = fake_audio

    from PIL import Image
    img = Image.new("RGB", (16, 16), (0, 0, 0))
    assert agent.process_image(img) == {"ok": True}
    assert seen["vision"].shape == (2048,)

    samples = np.zeros(16000, dtype=np.float32)
    assert agent.process_audio(samples=samples) == {"ok": True}
    assert seen["audio"].shape == (1024,)


# ── Wiring that was previously dead ─────────────────────────────────


def test_efe_predictor_exists_and_becomes_active():
    from project_adam.selector import ActionSelector
    from project_adam.world_model import WorldModel

    wm = WorldModel()
    assert wm._outcome_predictor is not None, "EFE predictor must exist from init"

    selector = object.__new__(ActionSelector)
    selector.world_model = wm
    state = torch.tensor([0.1] * 7)

    _, g_values = selector._efe_select_action(state, "proceed")
    assert g_values is None, "a random predictor must not steer decisions"

    for i in range(40):
        wm.record_outcome(torch.rand(7), torch.rand(5), 0.1 * (i % 5))

    assert wm._outcome_train_steps > 0
    _, g_values = selector._efe_select_action(state, "proceed")
    assert g_values is not None and len(g_values) == 5


def test_td_update_uses_probability_weighting():
    from project_adam.rl_core import TDCore

    features = [0.2] * 7
    torch.manual_seed(0)
    high = TDCore(n_features=7)
    torch.manual_seed(0)
    low = TDCore(n_features=7)

    # First call only seeds last_features (returns 0.0).
    high.update(0.5, features)
    low.update(0.5, features)

    before_high = high.value_net.fc[0].weight.detach().clone()
    high.update(0.5, features, probability=1.0)
    delta_high = float((high.value_net.fc[0].weight.detach() - before_high).abs().sum())

    before_low = low.value_net.fc[0].weight.detach().clone()
    low.update(0.5, features, probability=0.2)
    delta_low = float((low.value_net.fc[0].weight.detach() - before_low).abs().sum())

    assert delta_low < delta_high


def test_spatial_relations_anchor_entities_and_train_grid():
    from project_adam.memory.spatial import SpatialMemory

    sm = SpatialMemory()
    sm.add("lamp", "left", "desk")
    assert len(sm._position_history) >= 2
    assert sm.place_cells.get_landmark("lamp") is not None

    phases_before = sm.grid_cells.phases.detach().clone()
    sm.consolidate()
    assert not torch.allclose(phases_before, sm.grid_cells.phases.detach())


def test_efe_prefers_confident_predictions_over_uncertain_ones():
    """G = expected cost - information gain, not + (the old sign rewarded uncertainty)."""
    from project_adam.world_model import WorldModel

    class _Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, state, policy):
            # policy[:, 0] selects variance: 0 -> confident, 1 -> uncertain
            logvar = torch.where(
                policy[:, 0] > 0.5,
                torch.full((policy.shape[0],), 2.0),
                torch.full((policy.shape[0],), -2.0),
            )
            return torch.zeros(policy.shape[0]), logvar

    wm = WorldModel()
    wm._outcome_predictor = _Stub()

    confident = torch.zeros(5)
    uncertain = torch.zeros(5)
    uncertain[0] = 1.0
    policies = torch.stack([confident, uncertain])

    g_values, _, _ = wm.efe(torch.zeros(7), policies, prior_mean=0.0, prior_logvar=0.0)
    assert g_values[0] < g_values[1], "confident policy must have lower expected free energy"


def test_multimodal_ingest_reaches_working_memory():
    from project_adam.agent import CognitiveAgent

    agent = object.__new__(CognitiveAgent)
    added = []
    agent.working_memory = type("WM", (), {
        "add": lambda self, role, content: added.append((role, content)),
    })()
    agent.process_image = lambda source: {"latent_z": [0.1, 0.2, 0.3, 0.4]}
    agent.process_audio = lambda samples=None, path=None: {"latent_z": [-0.1, -0.2]}

    agent._ingest_multimodal(image="fake.png", audio=[0.0, 1.0])
    assert any(content.startswith("[vision]") for _, content in added)
    assert any(content.startswith("[audio]") for _, content in added)

    agent.process_image = lambda source: {"error": "vision encoder not available"}
    added.clear()
    agent._ingest_multimodal(image="fake.png")
    assert "unavailable" in added[0][1]


def test_stdp_pairs_temporal_order_with_correct_orientation():
    import types

    from project_adam.memory.diffmemory import DiffMemory

    layer = torch.nn.Linear(3, 2, bias=False)
    model = types.SimpleNamespace(layers=[layer])
    dm = DiffMemory(dim=3, ensemble_size=1, stdp_lr=0.1, stdp_window=3)

    pre = [torch.ones(1, 3)]
    post = [torch.ones(1, 2)]
    before = layer.weight.detach().clone()

    dm._stdp_update(model, pre, post)   # first pattern only fills the buffer
    assert torch.allclose(layer.weight, before)
    dm._stdp_update(model, pre, post)   # lag-1 LTP (and smaller LTD)

    delta = layer.weight.detach() - before
    assert delta.shape == (2, 3)
    assert float(delta.mean()) > 0  # A+ > A-


def test_stdp_is_wired_into_training():
    import inspect

    from project_adam.memory.diffmemory import DiffMemory

    src = inspect.getsource(DiffMemory._train_ensemble)
    assert "_stdp_update" in src


def test_self_play_rejects_degenerate_pairs():
    import types

    from project_adam.self_play import SelfPlayLearner

    learner = SelfPlayLearner(agent=types.SimpleNamespace(), config={"interval_seconds": 1})

    assert not learner._accept_pair("hello", "hi")                    # too short
    assert not learner._accept_pair("tell me about grace", "tell me about grace")  # echo
    assert learner._accept_pair(
        "tell me about grace", "Grace is unearned favour in Christian theology."
    )
    # Same answer again is rejected as a duplicate.
    assert not learner._accept_pair(
        "another question", "Grace is unearned favour in Christian theology."
    )
