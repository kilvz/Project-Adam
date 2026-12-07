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
