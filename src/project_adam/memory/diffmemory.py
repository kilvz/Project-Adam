"""DiffMemory — lightweight differentiable memory module with dual learning.

Architecture features:
- Dual learning: gradient descent + Hebbian plasticity (Rev A)
- STDP asymmetry for sequence learning (Δw = lr·(pre_t · post_{t+1}))
- Degenerate ensemble of 3 MemoryMLP instances (architecture §3d)
- Developmental noise perturbations (Rev N, step 3b)
- Momentum-based surprise tracking (Titans-aligned: gradient-norm + recon hybrid)
- Surprise-weighted retention gate (MIRAS-aligned: adaptive forgetting)
- MIRAS design: MLP memory architecture, MSE/Huber attentional bias,
  surprise-scaled retention gate, AdamW optimizer
"""

import logging
import math
import threading
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

logger = logging.getLogger(__name__)


class _MemoryMLP(nn.Module):
    """N-layer MLP that acts as differentiable fast-weight memory.

    Supports activation recording for Hebbian/STDP updates.
    """

    def __init__(self, dim=384, hidden_mult=4, depth=2):
        super().__init__()
        hidden = int(dim * hidden_mult)
        self.depth = depth
        self.layers = nn.ModuleList()
        for i in range(depth):
            in_dim = dim if i == 0 else hidden
            out_dim = dim if i == depth - 1 else hidden
            self.layers.append(nn.Linear(in_dim, out_dim))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.gamma = nn.Parameter(torch.zeros(dim))
        # Activation buffers for Hebbian/STDP
        self._saved_pres = []
        self._saved_posts = []

    def forward(self, x, record=False):
        if record:
            self._saved_pres = []
            self._saved_posts = []
        residual = x
        out = x
        for i, layer in enumerate(self.layers):
            if record:
                self._saved_pres.append(out.detach())
            out = layer(out)
            if record:
                self._saved_posts.append(out.detach())
            if i < self.depth - 1:
                out = F.gelu(out)
        out = self.norm(out + residual) * (self.gamma + 1.0)
        return out


class DiffMemory:
    """Differentiable memory for COGNET with dual learning and ensemble.

    Stores compressed patterns via gradient descent + Hebbian plasticity
    during consolidation. Retrieves via forward pass through an ensemble
    of 3 _MemoryMLP instances. If one model fails to reconstruct, the
    alternatives take over (degenerate ensemble).

    Dual learning signal (architecture Rev A):
      - Gradient descent: AdamW on reconstruction loss
      - Hebbian: Δw = lr·(pre·post - decay·w)
      - STDP: Δw = lr·(pre_t · post_{t+1}) for sequence sensitivity
    """

    def __init__(self, dim=384, hidden_mult=4, depth=2, max_patterns=200,
                 surprise_threshold=0.15, momentum_beta=0.9,
                 momentum_scale=0.5, weight_decay=1e-4, lr=1e-3,
                 device="cpu", loss_fn="mse",
                 gradient_surprise_scale=0.5,
                 hebbian_lr=1e-4, hebbian_decay=0.01,
                 stdp_lr=1e-5, stdp_window=3, stdp_tau=1.0,
                 stdp_ltd_ratio=0.5, ensemble_size=3,
                 developmental_noise_std=0.01,
                 retention_recency_weight=0.3):
        self.dim = dim
        self.max_patterns = max_patterns
        self.surprise_threshold = surprise_threshold
        self.momentum_beta = momentum_beta
        self.momentum_scale = momentum_scale
        self.lr = lr
        self.device = device
        self.depth = depth
        self.loss_fn = loss_fn
        self.gradient_surprise_scale = gradient_surprise_scale
        self.hebbian_lr = hebbian_lr
        self.hebbian_decay = hebbian_decay
        self.stdp_lr = stdp_lr
        self.stdp_window = max(1, int(stdp_window))
        self.stdp_tau = max(1e-3, float(stdp_tau))
        self.stdp_ltd_ratio = float(stdp_ltd_ratio)
        self.ensemble_size = ensemble_size
        self.developmental_noise_std = developmental_noise_std
        self.retention_recency_weight = retention_recency_weight

        # Degenerate ensemble of MemoryMLP instances (architecture §3d)
        self.models = nn.ModuleList([
            _MemoryMLP(dim=dim, hidden_mult=hidden_mult, depth=depth)
            for _ in range(ensemble_size)
        ]).to(device)

        # One optimizer per model (AdamW for principled forgetting)
        self.optimizers = [
            torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay)
            for m in self.models
        ]

        # Momentum buffer for surprise tracking
        self._momentum = 0.0

        # Tracking latest surprise components
        self._last_recon_surprise = 0.0
        self._last_grad_surprise = 0.0

        # Pattern text cache (shared across ensemble)
        self.patterns = []
        self._pattern_lock = threading.Lock()

        # STDP buffer: stores (pre, post) from last sequence step
        self._stdp_buffer = []

    def _add_developmental_noise(self, std=None):
        """Perturb model weights with N(0, σ²) — Rev N step 3b.

        Applied at init and start of consolidation to create structural
        variation before Hebbian selection.
        """
        s = std if std is not None else self.developmental_noise_std
        if s <= 0.0:
            return
        with torch.no_grad():
            for model in self.models:
                for p in model.parameters():
                    p.add_(torch.randn_like(p) * s)

    def _compute_loss(self, reconstructed, target):
        if self.loss_fn == "huber":
            return F.smooth_l1_loss(reconstructed, target)
        return F.mse_loss(reconstructed, target)

    def _hebbian_update(self, model, lr_scale=1.0):
        """Apply Hebbian plasticity: Δw = lr·(pre·post - decay·w).

        Uses activation buffers recorded during forward(record=True).
        Applied to all linear layers in the model.
        """
        lr_h = self.hebbian_lr * lr_scale
        with torch.no_grad():
            for idx, layer in enumerate(model.layers):
                if not isinstance(layer, nn.Linear):
                    continue
                if idx >= len(model._saved_pres) or idx >= len(model._saved_posts):
                    continue
                pre = model._saved_pres[idx]       # (batch, in_dim)
                post = model._saved_posts[idx]      # (batch, out_dim)
                # Δw = lr·(pre·post - decay·w)
                # W is (out_dim, in_dim), post is (batch, out_dim), pre is (batch, in_dim)
                grad_w = post.T @ pre               # (out_dim, in_dim)
                layer.weight.add_(
                    lr_h * (grad_w - self.hebbian_decay * layer.weight)
                )
                if layer.bias is not None:
                    post_mean = post.mean(dim=0)
                    layer.bias.add_(
                        lr_h * (post_mean - self.hebbian_decay * layer.bias)
                    )

    def _stdp_update(self, model, current_pre, current_post):
        """Asymmetric STDP over the last `stdp_window` patterns.

        For every lag k, pre-activations at t-k are paired with post-activations
        at t (LTP, `A+·exp(-k/τ)`) and post-activations at t-k are paired with
        pre-activations at t (LTD, `A-·exp(-k/τ)`, A- = stdp_ltd_ratio·A+).
        This is temporal-order plasticity over pattern steps, not a
        biophysical spike-train simulation.
        """
        if not current_pre or not current_post:
            return
        self._stdp_buffer.append((current_pre, current_post))
        if len(self._stdp_buffer) > self.stdp_window:
            self._stdp_buffer = self._stdp_buffer[-self.stdp_window:]
        if len(self._stdp_buffer) < 2:
            return

        pre_cur, post_cur = self._stdp_buffer[-1]
        with torch.no_grad():
            for lag in range(1, len(self._stdp_buffer)):
                pre_prev, post_prev = self._stdp_buffer[-1 - lag]
                decay = math.exp(-lag / self.stdp_tau)
                a_plus = self.stdp_lr * decay
                a_minus = self.stdp_lr * self.stdp_ltd_ratio * decay
                for idx, layer in enumerate(model.layers):
                    if not isinstance(layer, nn.Linear):
                        continue
                    if idx >= len(pre_prev) or idx >= len(post_cur):
                        continue
                    # weight is (out, in): post^T @ pre
                    ltp = post_cur[idx].T @ pre_prev[idx]
                    layer.weight.add_(a_plus * ltp)
                    if idx < len(pre_cur) and idx < len(post_prev):
                        ltd = post_prev[idx].T @ pre_cur[idx]
                        layer.weight.sub_(a_minus * ltd)

    def _train_ensemble(self, emb, texts=None, idx=None, episode_ids=None, surprise=None):
        """Train all ensemble members on a single embedding.

        Each model gets the same input but learns independently (different
        initializations, different noise trajectories). Stores the surprise
        magnitude at store time for use in retention gate decisions
        (MIRAS-aligned adaptive forgetting).
        """
        for mid, model in enumerate(self.models):
            model.train()
            self.optimizers[mid].zero_grad()
            reconstructed = model(emb, record=True)
            loss = self._compute_loss(reconstructed, emb)
            loss.backward()
            self.optimizers[mid].step()
            model.eval()

            # Hebbian plasticity (dual learning signal)
            self._hebbian_update(model)
            # Spike-timing asymmetry across consecutive stored patterns
            self._stdp_update(model, model._saved_pres, model._saved_posts)

        # Cache pattern text and episode cross-index (Rev N reentry)
        text = texts[idx] if texts and idx < len(texts) else ""
        eids = episode_ids[idx] if episode_ids and idx < len(episode_ids) else []
        surprise_val = surprise if surprise is not None else 0.0
        with self._pattern_lock:
            self.patterns.append({
                "embedding": emb.detach().cpu().numpy().flatten(),
                "text": text,
                "episode_ids": eids,
                "last_access": time.time(),
                "surprise_at_store": surprise_val,
                "retention_score": surprise_val,
            })

    def _best_model(self, emb):
        """Find the ensemble member with lowest reconstruction error.

        Implements the degenerate ensemble: if one model fails to
        reconstruct, alternatives take over.
        """
        best_loss = float('inf')
        best_idx = 0
        with torch.no_grad():
            for mid, model in enumerate(self.models):
                model.eval()
                reconstructed = model(emb)
                loss = self._compute_loss(reconstructed, emb).item()
                if loss < best_loss:
                    best_loss = loss
                    best_idx = mid
        return best_idx

    def store(self, embeddings, texts=None, episode_ids=None):
        """Store patterns via gradient descent + Hebbian plasticity.

        Uses momentum-based surprise tracking with degenerate ensemble.

        Args:
            embeddings: np.ndarray or torch.Tensor, shape (N, dim).
            texts: Optional list of text snippets for retrieval.
            episode_ids: Optional list of episode identifier lists for
                reentry cross-index (architecture Rev N, step 5).
        """
        if isinstance(embeddings, np.ndarray):
            embeddings = torch.from_numpy(embeddings).float().to(self.device)
        else:
            embeddings = embeddings.float().to(self.device)

        self._momentum = 0.0
        self._stdp_buffer = []

        for i in range(embeddings.shape[0]):
            emb = embeddings[i:i+1]

            # Find best ensemble member for this embedding
            best_idx = self._best_model(emb)
            model = self.models[best_idx]

            # 1. Reconstruction + gradient surprise via best model
            with torch.no_grad():
                reconstructed = model(emb)
                recon_surprise = self._compute_loss(reconstructed, emb).item()

            grad_surprise = self._compute_gradient_surprise(emb)
            surprise = recon_surprise + self.gradient_surprise_scale * grad_surprise

            self._last_recon_surprise = recon_surprise
            self._last_grad_surprise = grad_surprise

            self._momentum = (
                self.momentum_beta * self._momentum
                + (1 - self.momentum_beta) * surprise
            )
            effective_surprise = surprise + self.momentum_scale * self._momentum

            if effective_surprise < self.surprise_threshold:
                continue

            # Train all ensemble members on this surprising pattern
            self._train_ensemble(emb, texts, idx=i, episode_ids=episode_ids, surprise=effective_surprise)

        self.prune()

    def retrieve(self, query_emb, k=3):
        """Retrieve top-k matching patterns via ensemble consensus.

        Runs all ensemble members and selects the best reconstruction.
        """
        if not self.patterns:
            return []

        if isinstance(query_emb, np.ndarray):
            query_t = torch.from_numpy(query_emb).float().to(self.device)
        else:
            query_t = query_emb.float().to(self.device)

        # Use best ensemble member for transformation
        best_idx = self._best_model(query_t.unsqueeze(0))
        model = self.models[best_idx]
        with torch.no_grad():
            query_transformed = model(query_t.unsqueeze(0)).squeeze(0).cpu().numpy()

        scores = []
        for p in self.patterns:
            sim = float(np.dot(query_transformed, p["embedding"]) / (
                np.linalg.norm(query_transformed) * np.linalg.norm(p["embedding"]) + 1e-8
            ))
            scores.append((sim, p))

        scores.sort(key=lambda x: x[0], reverse=True)
        results = []
        for sim, p in scores[:k]:
            if sim > 0.5:
                p["last_access"] = time.time()
                results.append((p.get("text", ""), round(sim, 3)))
        return results

    def consolidate(self):
        """Periodic maintenance: prune + momentum reset, following Rev N.

        Note: Developmental noise is applied by the consolidator's Step 3b
        before calling diffmemory.consolidate(). This prevents double noise.
        """
        self.reencode_prune()
        self._momentum = 0.0

    def _compute_gradient_surprise(self, emb):
        """Compute gradient-norm surprise using the best ensemble member."""
        self.models.train()
        for opt in self.optimizers:
            opt.zero_grad()
        best_idx = self._best_model(emb)
        model = self.models[best_idx]
        reconstructed = model(emb)
        loss = self._compute_loss(reconstructed, emb)
        loss.backward()
        grad_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                grad_norm += p.grad.norm().item() ** 2
        self.models.eval()
        return math.sqrt(grad_norm)

    def reencode_prune(self):
        """Drop patterns all ensemble models have 'forgotten'.

        A pattern is kept if at least one ensemble member can reconstruct it
        with error below threshold. Uses adaptive thresholds: patterns stored
        with higher surprise get proportionally more retention slack,
        aligning with Titans' surprise-proportional forgetting.
        """
        with self._pattern_lock:
            if not self.patterns:
                return
            kept = []
            for p in self.patterns:
                emb_t = torch.from_numpy(p["embedding"]).float().to(self.device)
                best_loss = float('inf')
                with torch.no_grad():
                    for model in self.models:
                        model.eval()
                        reconstructed = model(emb_t.unsqueeze(0))
                        loss = self._compute_loss(reconstructed, emb_t.unsqueeze(0)).item()
                        if loss < best_loss:
                            best_loss = loss
                base = p.get("surprise_at_store", 0.0)
                boost = min(base * 2.0, 2.0)
                if best_loss < self.surprise_threshold * (2.0 + boost):
                    kept.append(p)
            dropped = len(self.patterns) - len(kept)
            if dropped:
                logger.debug("[diffmemory] Re-encode prune: dropped %d forgotten patterns", dropped)
            self.patterns = kept[-self.max_patterns:] if len(kept) > self.max_patterns else kept

    def prune(self):
        """Surprise-weighted retention pruning (MIRAS retention gate).

        Patterns compete for survival via a retention score that blends
        their store-time surprise with recency. High-surprise patterns
        survive longer — aligned with Titans' adaptive forgetting
        (surprise-proportional retention). Still respects max_patterns cap.

        Pure LRU behaviour can be restored with retention_recency_weight=1.0.
        """
        with self._pattern_lock:
            if len(self.patterns) <= self.max_patterns:
                return
            now = time.time()
            max_age = max(
                (now - p.get("last_access", now)) for p in self.patterns
            ) + 1e-8
            for p in self.patterns:
                age_ratio = (now - p.get("last_access", now)) / max_age
                base = p.get("surprise_at_store", 0.0)
                w = self.retention_recency_weight
                p["retention_score"] = base * (1.0 - w * age_ratio)
            self.patterns.sort(key=lambda p: p.get("retention_score", 0.0))
            self.patterns = self.patterns[-self.max_patterns:]

    def state_dict(self):
        return {
            "models": [m.state_dict() for m in self.models],
            "optimizers": [opt.state_dict() for opt in self.optimizers],
            "patterns": self.patterns,
            "momentum": self._momentum,
            "loss_fn": self.loss_fn,
            "gradient_surprise_scale": self.gradient_surprise_scale,
            "ensemble_size": self.ensemble_size,
            "retention_recency_weight": self.retention_recency_weight,
        }

    def load_state_dict(self, state):
        model_states = state.get("models", [state.get("model")])  # backward compat
        for mid, m in enumerate(self.models):
            if mid < len(model_states):
                m.load_state_dict(model_states[mid])
        opt_states = state.get("optimizers", [])
        for oid, opt in enumerate(self.optimizers):
            if oid < len(opt_states):
                opt.load_state_dict(opt_states[oid])
        self.patterns = state.get("patterns", [])
        self._momentum = state.get("momentum", 0.0)
        self.loss_fn = state.get("loss_fn", self.loss_fn)
        self.gradient_surprise_scale = state.get("gradient_surprise_scale", self.gradient_surprise_scale)
        self.retention_recency_weight = state.get("retention_recency_weight", 0.3)

    def stats(self):
        with self._pattern_lock:
            now = time.time()
            oldest = now
            if self.patterns:
                oldest = min(p.get("last_access", now) for p in self.patterns)
            age = now - oldest
            return {
                "num_patterns": len(self.patterns),
                "max_patterns": self.max_patterns,
                "oldest_pattern_age_s": round(age, 1),
                "depth": self.depth,
                "momentum": round(self._momentum, 4),
                "loss_fn": self.loss_fn,
                "gradient_surprise_scale": self.gradient_surprise_scale,
                "last_recon_surprise": round(self._last_recon_surprise, 4),
                "last_grad_surprise": round(self._last_grad_surprise, 4),
                "ensemble_size": self.ensemble_size,
                "hebbian_lr": self.hebbian_lr,
                "stdp_lr": self.stdp_lr,
                "retention_recency_weight": self.retention_recency_weight,
                "avg_retention_score": round(
                    np.mean([p.get("retention_score", 0.0) for p in self.patterns])
                    if self.patterns else 0.0, 4
                ),
            }
