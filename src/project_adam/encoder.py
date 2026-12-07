import torch
import torch.nn as nn


_SPARSITY_KEEP_FRAC = 0.1


class _EncoderBase(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, dtype=torch.float32,
                 hardware_tier="low", beta=0.001, sparsity_weight=1e-3):
        super().__init__()
        self.latent_dim = latent_dim
        self.hardware_tier = hardware_tier
        self.sparsity_weight = sparsity_weight
        self.beta = beta
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, dtype=dtype),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2, dtype=dtype),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim, dtype=dtype),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim, dtype=dtype),
        )
        # Heteroscedastic head: per-input-dimension log variance. Prediction
        # errors are weighted by precision = exp(-logvar), so a confidently
        # predicted dimension contributes less error than an uncertain one
        # (architecture.md §1: "prediction errors are weighted by precision").
        self.decoder_logvar = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim, dtype=dtype),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim, dtype=dtype),
        )
        self.prior_mu = nn.Parameter(torch.zeros(1, latent_dim, dtype=dtype))
        self.prior_logvar = nn.Parameter(torch.zeros(1, latent_dim, dtype=dtype))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-4)

    def _kl_with_learned_prior(self, mu, logvar):
        p_mu = self.prior_mu
        p_logvar = self.prior_logvar
        p_var = torch.exp(p_logvar)
        q_var = torch.exp(logvar)
        kl = 0.5 * (q_var / p_var + (mu - p_mu).pow(2) / p_var - 1 + p_logvar - logvar)
        return kl.sum(dim=-1).mean()

    def _topk_sparse(self, z):
        k = max(1, int(z.shape[-1] * _SPARSITY_KEEP_FRAC))
        vals, _ = torch.topk(torch.abs(z), k, dim=-1)
        threshold = vals[..., -1].unsqueeze(-1)
        mask = (torch.abs(z) >= threshold).to(dtype=z.dtype)
        return z * mask

    def _encode(self, x):
        mu_logvar = self.encoder(x)
        mu, logvar = mu_logvar.chunk(2, dim=-1)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return self._topk_sparse(z), mu, logvar

    def _recon_loss(self, x, z):
        """Per-dimension precision-weighted reconstruction error.

        Returns (nll, mean_prediction, precision). The precision vector is the
        inverse variance of each input dimension, so the loss is the Gaussian
        negative log-likelihood rather than a scalar-weighted MSE.
        """
        mu = self.decoder(z)
        logvar = self.decoder_logvar(z).clamp(-8.0, 8.0)
        precision = torch.exp(-logvar)
        nll = 0.5 * (precision * (x.detach() - mu).pow(2) + logvar)
        return nll.sum(dim=-1).mean(), mu, precision

    def forward(self, x):
        z, mu, logvar = self._encode(x)
        recon_loss, _, _ = self._recon_loss(x, z)
        kl_loss = self._kl_with_learned_prior(mu, logvar)
        sparsity_loss = self.sparsity_weight * torch.abs(z).mean()
        return z, recon_loss + self.beta * kl_loss + sparsity_loss

    def estimate_mutual_information(self, x):
        """Variational upper bound on I(X;Z): E[KL(q(z|x) || p(z))]."""
        _, mu, logvar = self._encode(x)
        return self._kl_with_learned_prior(mu, logvar)

    def compute_loss(self, x, rpe=0.0):
        """Efficient-coding objective (architecture.md §4b).

            L_total = L_recon + β·I(X;Z) + λ·|z| + L_task

        I(X;Z) is not approximated by the whole VAE loss any more: it is the
        KL term, which is a variational upper bound on the mutual information
        between input and latent. L_task = -E[reward], approximated by RPE.
        """
        z, mu, logvar = self._encode(x)
        recon_loss, _, _ = self._recon_loss(x, z)
        complexity = self._kl_with_learned_prior(mu, logvar)
        sparsity_loss = self.sparsity_weight * torch.abs(z).mean()
        task_weight = 1.0 if self.hardware_tier in ("mid", "high") else 0.1
        task_loss = -rpe * task_weight  # negative RPE → maximize expected reward
        return recon_loss + self.beta * complexity + sparsity_loss + task_loss, z

    def train_step(self, x, rpe=0.0):
        loss, z = self.compute_loss(x, rpe)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item(), z


class VisionEncoder(_EncoderBase):
    """Vision modality VAE encoder. Level 1 stub for future multi-modal."""

    def __init__(self, input_dim=2048, latent_dim=128, dtype=torch.float32,
                 hardware_tier="low"):
        super().__init__(input_dim, 512, latent_dim, dtype, hardware_tier)


class AudioEncoder(_EncoderBase):
    """Audio modality VAE encoder. Level 1 stub for future multi-modal."""

    def __init__(self, input_dim=1024, latent_dim=64, dtype=torch.float32,
                 hardware_tier="low"):
        super().__init__(input_dim, 256, latent_dim, dtype, hardware_tier)


class TextEncoder(_EncoderBase):
    """Text modality VAE encoder. Level 1 for stacked hierarchy."""

    def __init__(self, input_dim=768, latent_dim=128, dtype=torch.float32,
                 hardware_tier="low"):
        super().__init__(input_dim, 256, latent_dim, dtype, hardware_tier)


class Level2Encoder(nn.Module):
    """Level 2 of the predictive-coding VAE hierarchy (architecture.md §1, Rev L).

    Encodes Level 1's latent (level1_dim) into a lower-dimensional code (latent_dim).
    Its decoder predicts the top-down prior for Level 1's latent, replacing the
    static learned prior with a context-dependent, inferred prior.
    Precision (inverse variance) from Level 2 weights Level 1's prediction errors.

    Architecture:
        Encoder:    level1_dim → hidden → latent_dim*2  (mu, logvar)
        Decoder:    latent_dim → hidden → level1_dim*2   (top-down mu, top-down logvar)
        KL:         q(z2|z1) || N(prior2_mu, prior2_logvar)

    When stacked, Level 1's KL uses the top-down predicted prior:
        KL(q(z1|x) || p(z1|z2))  instead of  KL(q(z1|x) || N(prior1_mu, prior1_logvar))
    """

    def __init__(self, level1_dim, latent_dim, hidden_dim=64, dtype=torch.float32):
        super().__init__()
        self.level1_dim = level1_dim
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Linear(level1_dim, hidden_dim, dtype=dtype),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2, dtype=dtype),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim, dtype=dtype),
            nn.ReLU(),
            nn.Linear(hidden_dim, level1_dim * 2, dtype=dtype),
        )
        self.prior_mu = nn.Parameter(torch.zeros(1, latent_dim, dtype=dtype))
        self.prior_logvar = nn.Parameter(torch.zeros(1, latent_dim, dtype=dtype))

    def forward(self, z1):
        """Forward: Level 1 latent → Level 2 posterior + top-down prior.

        Args:
            z1: Level 1 posterior samples, shape (batch, level1_dim)

        Returns:
            z2:      Level 2 posterior samples, shape (batch, latent_dim)
            mu2:     Level 2 posterior mean
            logvar2: Level 2 posterior log-variance
            topdown_mu:     Top-down predicted prior mean for Level 1
            topdown_logvar: Top-down predicted prior log-variance for Level 1
            kl2:     KL divergence q(z2|z1) || p(z2)
            precision2: Precision = exp(-logvar2), shape (batch, latent_dim)
        """
        mu_logvar = self.encoder(z1)
        mu2, logvar2 = mu_logvar.chunk(2, dim=-1)
        std2 = torch.exp(0.5 * logvar2)
        eps = torch.randn_like(std2)
        z2 = mu2 + eps * std2

        topdown = self.decoder(z2)
        topdown_mu, topdown_logvar = topdown.chunk(2, dim=-1)

        # KL(q(z2|z1) || p(z2)) with learned prior
        p_mu = self.prior_mu
        p_logvar = self.prior_logvar
        q_var = torch.exp(logvar2)
        p_var = torch.exp(p_logvar)
        kl2 = 0.5 * (q_var / p_var + (mu2 - p_mu).pow(2) / p_var - 1 + p_logvar - logvar2)
        kl2 = kl2.sum(dim=-1).mean()

        # Precision = 1 / variance — higher precision = more confident top-down
        precision2 = torch.exp(-logvar2)

        return z2, mu2, logvar2, topdown_mu, topdown_logvar, kl2, precision2


class SensoryEncoder(_EncoderBase):
    """Text modality encoder with optional Level 2 predictive-coding hierarchy.

    When level2_dim > 0, creates a Level2Encoder that compresses Level 1's
    128-dim latent into a lower-dimensional code. Level 2's decoder predicts
    the top-down prior for Level 1, implementing the perception-as-inference
    loop (architecture.md §1, Rev L).
    """

    def __init__(self, input_dim=896, latent_dim=128, beta=0.001, dtype=torch.float32,
                 hardware_tier="low", level2_dim=0):
        super().__init__(input_dim, 256, latent_dim, dtype, hardware_tier,
                         beta=beta, sparsity_weight=1e-3)
        self.level2 = None
        if level2_dim > 0:
            self.level2 = Level2Encoder(
                level1_dim=latent_dim,
                latent_dim=level2_dim,
                hidden_dim=max(32, level2_dim * 2),
                dtype=dtype,
            )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-4)

    def forward(self, x):
        if self.level2 is None:
            return super().forward(x)

        mu_logvar = self.encoder(x)
        mu1, logvar1 = mu_logvar.chunk(2, dim=-1)
        std1 = torch.exp(0.5 * logvar1)
        eps1 = torch.randn_like(std1)
        z1 = mu1 + eps1 * std1
        z1 = self._topk_sparse(z1)

        _, _, _, topdown_mu, topdown_logvar, kl2, precision2 = self.level2(z1)

        # KL(q(z1|x) || p(z1|z2)) — Level 2's top-down replaces static prior
        q_var = torch.exp(logvar1)
        p_var = torch.exp(topdown_logvar)
        kl1 = 0.5 * (q_var / p_var + (mu1 - topdown_mu).pow(2) / p_var - 1 + topdown_logvar - logvar1)
        kl1 = kl1.sum(dim=-1).mean()

        # Precision-weighted reconstruction error at the sensory level (the
        # decoder's own variance head). The top-down precision2 already weights
        # the Level-1 prediction error inside kl1, per dimension.
        recon_loss, _, _ = self._recon_loss(x, z1)

        sparsity_loss = self.sparsity_weight * torch.abs(z1).mean()
        total = recon_loss + self.beta * (kl1 + kl2) + sparsity_loss

        return z1, total

    def compute_complexity(self, x):
        if self.level2 is None:
            mu, logvar = self.encoder(x).chunk(2, dim=-1)
            return self._kl_with_learned_prior(mu, logvar)

        mu_logvar = self.encoder(x)
        mu1, logvar1 = mu_logvar.chunk(2, dim=-1)
        std1 = torch.exp(0.5 * logvar1)
        eps1 = torch.randn_like(std1)
        z1 = mu1 + eps1 * std1
        z1 = self._topk_sparse(z1)

        _, _, _, topdown_mu, topdown_logvar, kl2, _ = self.level2(z1)

        q_var = torch.exp(logvar1)
        p_var = torch.exp(topdown_logvar)
        kl1 = 0.5 * (q_var / p_var + (mu1 - topdown_mu).pow(2) / p_var - 1 + topdown_logvar - logvar1)
        kl1 = kl1.sum(dim=-1).mean()

        return kl1 + kl2

    def vae_loss(self, x, rpe_scale=1.0):
        loss, z = self.train_step(x, rpe_scale)
        return loss
