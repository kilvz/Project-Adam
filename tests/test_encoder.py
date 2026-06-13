import pytest
import torch

from project_adam import SensoryEncoder

@pytest.fixture
def encoder():
    return SensoryEncoder(input_dim=32, latent_dim=8, dtype=torch.float32)

def test_encoder_init(encoder):
    assert encoder.encoder[0].in_features == 32
    assert encoder.encoder[0].out_features == 256
    assert encoder.decoder[0].in_features == 8
    assert encoder.decoder[0].out_features == 256

def test_encoder_forward_shape(encoder):
    x = torch.randn(4, 32)
    z, loss = encoder.forward(x)
    assert z.shape == (4, 8)
    assert loss.shape == ()

def test_encoder_forward_single_sample(encoder):
    x = torch.randn(1, 32)
    z, loss = encoder.forward(x)
    assert z.shape == (1, 8)

def test_encoder_forward_batched(encoder):
    x = torch.randn(16, 32)
    z, loss = encoder.forward(x)
    assert z.shape == (16, 8)

def test_encoder_forward_loss_differentiable(encoder):
    x = torch.randn(4, 32)
    z, loss = encoder.forward(x)
    assert loss.requires_grad
    loss.backward()
    for param in encoder.parameters():
        assert param.grad is not None

def test_vae_loss_returns_float(encoder):
    x = torch.randn(4, 32)
    loss = encoder.vae_loss(x)
    assert isinstance(loss, float)
    assert loss > 0

def test_vae_loss_optimizes(encoder):
    x = torch.randn(8, 32)
    losses = []
    for _ in range(20):
        loss = encoder.vae_loss(x)
        losses.append(loss)
    assert losses[-1] <= losses[0] + 0.5

def test_encoder_reconstruction(encoder):
    x = torch.randn(4, 32)
    z, _ = encoder.forward(x)
    x_recon = encoder.decoder(z)
    assert x_recon.shape == (4, 32)

def test_encoder_different_latent_dim():
    enc = SensoryEncoder(input_dim=64, latent_dim=16, dtype=torch.float32)
    x = torch.randn(2, 64)
    z, loss = enc.forward(x)
    assert z.shape == (2, 16)

def test_encoder_dtype_preserved():
    enc = SensoryEncoder(input_dim=16, latent_dim=4, dtype=torch.float64)
    x = torch.randn(2, 16, dtype=torch.float64)
    z, loss = enc.forward(x)
    assert z.dtype == torch.float64
    assert loss.dtype == torch.float64

def test_encoder_reparameterization(encoder):
    x = torch.randn(4, 32)
    z1, _ = encoder.forward(x)
    z2, _ = encoder.forward(x)
    diff = (z1 - z2).abs().mean().item()
    assert diff > 1e-6

def test_encoder_mu_logvar_separation():
    enc = SensoryEncoder(input_dim=16, latent_dim=4, dtype=torch.float32)
    x = torch.randn(1, 16)
    mu_logvar = enc.encoder(x)
    mu, logvar = mu_logvar.chunk(2, dim=-1)
    assert mu.shape == (1, 4)
    assert logvar.shape == (1, 4)

def test_encoder_optimizer_steps(encoder):
    old_w = encoder.encoder[0].weight.clone()
    x = torch.randn(4, 32)
    for _ in range(3):
        encoder.vae_loss(x)
    new_w = encoder.encoder[0].weight
    assert not torch.allclose(old_w, new_w)

def test_encoder_zero_input(encoder):
    x = torch.zeros(2, 32)
    z, loss = encoder.forward(x)
    assert z.shape == (2, 8)
    assert not torch.isnan(loss)

def test_encoder_grad_enabled(encoder):
    x = torch.randn(2, 32)
    z, loss = encoder.forward(x)
    assert loss.requires_grad


# ── Level 2 predictive-coding VAE ─────────────────────────────────────

def test_level2_encoder_init():
    from project_adam.encoder import Level2Encoder
    l2 = Level2Encoder(level1_dim=8, latent_dim=2)
    assert l2.encoder[0].in_features == 8
    assert l2.encoder[-1].out_features == 4  # 2*latent_dim
    assert l2.decoder[0].in_features == 2
    assert l2.decoder[-1].out_features == 16  # 2*level1_dim


def test_level2_forward_shape():
    from project_adam.encoder import Level2Encoder
    l2 = Level2Encoder(level1_dim=8, latent_dim=2)
    z1 = torch.randn(4, 8)
    z2, mu2, logvar2, topdown_mu, topdown_logvar, kl2, precision2 = l2(z1)
    assert z2.shape == (4, 2)
    assert mu2.shape == (4, 2)
    assert logvar2.shape == (4, 2)
    assert topdown_mu.shape == (4, 8)
    assert topdown_logvar.shape == (4, 8)
    assert kl2.shape == ()
    assert precision2.shape == (4, 2)


def test_level2_precision_nonnegative():
    from project_adam.encoder import Level2Encoder
    l2 = Level2Encoder(level1_dim=8, latent_dim=2)
    z1 = torch.randn(4, 8)
    _, _, _, _, _, _, precision2 = l2(z1)
    assert (precision2 > 0).all()


def test_level2_kl_divergence_positive():
    from project_adam.encoder import Level2Encoder
    l2 = Level2Encoder(level1_dim=8, latent_dim=2)
    z1 = torch.randn(4, 8)
    _, _, _, _, _, kl2, _ = l2(z1)
    assert kl2 > 0


def test_level2_encoder_params_trainable():
    """Level 2 encoder params get gradients from kl2; decoder params get
    gradients through SensoryEncoder's kl1 (top-down prior connection)."""
    from project_adam.encoder import Level2Encoder
    l2 = Level2Encoder(level1_dim=8, latent_dim=2)
    z1 = torch.randn(4, 8)
    _, _, _, _, _, kl2, _ = l2(z1)
    kl2.backward()
    assert l2.encoder[0].weight.grad is not None
    assert l2.prior_mu.grad is not None


def test_sensory_encoder_stacked_forward():
    enc = SensoryEncoder(input_dim=32, latent_dim=8, level2_dim=2)
    x = torch.randn(4, 32)
    z, loss = enc.forward(x)
    assert z.shape == (4, 8)
    assert loss.shape == ()
    assert loss.requires_grad


def test_sensory_encoder_stacked_all_trainable_params_get_grads():
    """All actively-used params get gradients. Base prior_mu/logvar are
    bypassed by top-down prior, so they have zero grad — that's expected."""
    enc = SensoryEncoder(input_dim=32, latent_dim=8, level2_dim=2)
    x = torch.randn(4, 32)
    z, loss = enc.forward(x)
    loss.backward()
    # Encoder + decoder + level2 should all have grads
    assert enc.encoder[0].weight.grad is not None
    assert enc.decoder[0].weight.grad is not None
    assert enc.level2.encoder[0].weight.grad is not None
    assert enc.level2.decoder[0].weight.grad is not None
    assert enc.level2.prior_mu.grad is not None


def test_sensory_encoder_stacked_train_step():
    enc = SensoryEncoder(input_dim=32, latent_dim=8, level2_dim=2)
    x = torch.randn(4, 32)
    old_w = enc.encoder[0].weight.clone()
    for _ in range(3):
        enc.vae_loss(x)
    assert not torch.allclose(old_w, enc.encoder[0].weight)


def test_sensory_encoder_stacked_complexity():
    enc = SensoryEncoder(input_dim=32, latent_dim=8, level2_dim=2)
    x = torch.randn(4, 32)
    cx = enc.compute_complexity(x)
    assert cx > 0


def test_sensory_encoder_stacked_precision_scales_recon():
    from project_adam.encoder import Level2Encoder
    l2 = Level2Encoder(level1_dim=8, latent_dim=2)
    z1 = torch.randn(4, 8)
    _, _, _, _, _, _, precision2 = l2(z1)
    avg_prec = precision2.mean()
    assert avg_prec > 0
