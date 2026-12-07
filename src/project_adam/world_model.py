import re
import threading
import math
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F


class OutcomePredictor(nn.Module):
    """Amortized outcome predictor (architecture Rev M).

    Small MLP mapping (state_embedding, policy_embedding) → expected
    outcome distribution Q(o|π).  Avoids expensive multi-step rollouts
    at decision time by amortising the predictive mapping.

    Architecture: Linear(S+P → 64) → ReLU → Linear(64 → 32) → ReLU → Linear(32 → 2)
    Output: [mean, logvar] of predicted outcome.
    """

    def __init__(self, state_dim=7, policy_dim=5, hidden_dim=64):
        super().__init__()
        input_dim = state_dim + policy_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),  # mean, logvar
        )

    def forward(self, state, policy):
        x = torch.cat([state, policy], dim=-1)
        out = self.net(x)
        mean = out[..., 0]
        logvar = out[..., 1]
        return mean, logvar


class WorldModel:
    def __init__(self, prior_mean=0.0, prior_var=1.0, obs_var=0.5, transition_var=0.2):
        self.entities = {}
        self._causal_edges = []
        self._transition_history = defaultdict(list)
        self._lock = threading.Lock()
        self._prior_mean = prior_mean
        self._prior_var = prior_var
        self._obs_var = obs_var
        self._transition_var = transition_var
        # EFE needs an outcome predictor from the start; otherwise the
        # selector's lazy check can never be satisfied (it only called efe(),
        # which was the only thing that created the predictor).
        self._outcome_train_steps = 0
        self._ensure_outcome_predictor()

    def _compute_obs_var(self, confidence, speaker_likelihood=None):
        """Compute observation variance from confidence and optional speaker likelihood.

        The speaker likelihood P(utterance | beliefs) modulates how much weight
        to give an observation. High likelihood (expected utterance) → confirm
        existing belief. Low likelihood (surprising utterance) → more cautious update.
        """
        base = self._obs_var / max(confidence, 0.01)
        if speaker_likelihood is not None:
            # Scale obs_var by inverse likelihood: high likelihood = lower variance
            base = base / max(speaker_likelihood, 0.1)
        return base

    def observe_bayesian(self, entity, attribute, value, speaker_likelihood=0.5):
        """Bayesian observation with explicit speaker model likelihood.

        Uses P(utterance | beliefs) to modulate the observation weight.
        """
        return self.observe(entity, attribute, value, confidence=speaker_likelihood)

    def observe(self, entity, attribute, value, confidence=1.0, speaker_likelihood=None):
        if not entity or not attribute:
            return
        entity = entity.lower()
        value = float(value)
        obs_var = self._compute_obs_var(confidence, speaker_likelihood)
        with self._lock:
            prev = self.entities.get(entity, {}).get(attribute)
            ent = self.entities.setdefault(entity, {})
            if attribute not in ent:
                post_var = 1.0 / (1.0 / self._prior_var + 1.0 / obs_var)
                post_mean = post_var * (self._prior_mean / self._prior_var + value / obs_var)
                ent[attribute] = (post_mean, post_var, 1)
            else:
                mean, var, count = ent[attribute]
                if prev is not None:
                    prev_mean, _, _ = prev
                    delta = value - prev_mean
                    self._transition_history[(entity, attribute)].append(delta)
                post_var = 1.0 / (1.0 / var + 1.0 / obs_var)
                post_mean = post_var * (mean / var + value / obs_var)
                ent[attribute] = (post_mean, post_var, count + 1)

    def observe_causal(self, cause_entity, effect_entity, relation_label="influences"):
        with self._lock:
            self._causal_edges.append((cause_entity.lower(), effect_entity.lower(), relation_label))

    def get_causal_graph(self):
        with self._lock:
            return list(self._causal_edges)

    def predict_transition(self, entity, attribute):
        deltas = self._transition_history.get((entity.lower(), attribute), [])
        if len(deltas) < 2:
            return None
        mean_delta = sum(deltas) / len(deltas)
        var_delta = sum((d - mean_delta) ** 2 for d in deltas) / len(deltas)
        _, _, count = self.entities.get(entity.lower(), {}).get(attribute, (0.0, 1.0, 1))
        post_var = 1.0 / (1.0 / var_delta + 1.0 / self._transition_var) if var_delta > 0 else self._transition_var
        return (mean_delta, math.sqrt(post_var))

    def query(self, entity, attribute=None):
        with self._lock:
            ent = self.entities.get(entity.lower())
            if not ent:
                return {}
            if attribute:
                return {attribute: ent.get(attribute, (0.0, self._prior_var, 0))}
            return dict(ent)

    def observe_from_text(self, text, confidence=0.5):
        entities = set()
        for match in re.finditer(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text):
            entities.add(match.group())
        for e in entities:
            self.observe(e, "sentiment", confidence, confidence=confidence)
        noun_phrases = re.findall(r'\b[A-Z][a-z]+(?:\s+[a-z]+)*\b', text)
        if len(noun_phrases) >= 2:
            for i in range(len(noun_phrases) - 1):
                cause = noun_phrases[i]
                effect = noun_phrases[i + 1]
                if cause != effect:
                    self.observe_causal(cause, effect, "co_occur")

    def consolidate(self):
        with self._lock:
            to_prune = []
            for entity, attrs in self.entities.items():
                total = sum(c for _, _, c in attrs.values())
                if total < 1:
                    to_prune.append(entity)
            for e in to_prune:
                del self.entities[e]
                self._transition_history = {
                    k: v for k, v in self._transition_history.items() if k[0] != e
                }

    # ── Amortized EFE (architecture Rev M) ──────────────────────────────

    def _ensure_outcome_predictor(self, state_dim=7, policy_dim=5):
        """Lazy-init the outcome predictor."""
        if not hasattr(self, '_outcome_predictor') or self._outcome_predictor is None:
            self._outcome_predictor = OutcomePredictor(
                state_dim=state_dim, policy_dim=policy_dim,
            )
            self._outcome_predictor_optimizer = torch.optim.Adam(
                self._outcome_predictor.parameters(), lr=1e-3,
            )
            self._outcome_predictor_buffer = []
            self._outcome_train_steps = getattr(self, "_outcome_train_steps", 0)

    def efe(self, state_vector, policy_matrix, prior_mean=0.0, prior_logvar=0.0):
        """Compute expected free energy G(π) for each candidate policy.

        Args:
            state_vector: 1-D tensor (state_dim,) — current world state embedding.
            policy_matrix: 2-D tensor (n_policies, policy_dim) — candidate policies.
            prior_mean: Scalar prior preference for outcomes (default 0.0).
            prior_logvar: Scalar prior uncertainty (default 0.0 → var=1.0).

        Returns:
            g_values: 1-D tensor (n_policies,) — G(π) for each policy.
            means: 1-D tensor (n_policies,) — predicted outcome means.
            logvars: 1-D tensor (n_policies,) — predicted outcome log-vars.
        """
        self._ensure_outcome_predictor()
        device = next(self._outcome_predictor.parameters()).device
        s = state_vector.to(device).unsqueeze(0)          # (1, state_dim)
        p = policy_matrix.to(device)                       # (n, policy_dim)
        n = p.shape[0]
        s_expanded = s.expand(n, -1)                       # (n, state_dim)

        with torch.no_grad():
            mean, logvar = self._outcome_predictor(s_expanded, p)

        # Pragmatic term: -CrossEntropy(Q(o|π) || P(o))
        # Full Gaussian cross-entropy (Rev M):
        #   H = 0.5*log(2πσ²_p) + (σ²_q + (μ_q - μ_p)²) / (2σ²_p)
        #   G_pragmatic = -H  (negate because EFE = -H - IG)
        var = torch.exp(logvar)
        var_prior = math.exp(prior_logvar)
        cross_entropy = 0.5 * prior_logvar + (var + (mean - prior_mean) ** 2) / (2.0 * var_prior)
        pragmatic = -cross_entropy

        # Epistemic term: KL[Q(s|o,π) || Q(s|π)]
        # Under Gaussian: 0.5 * (logvar_prior - logvar + (var + (mean - prior)^2) / var_prior - 1)
        kl_div = 0.5 * (prior_logvar - logvar + (var + (mean - prior_mean) ** 2) / var_prior - 1.0)

        # Expected free energy = expected cost - expected information gain.
        # (Friston et al. 2015: G = -pragmatic - epistemic; higher epistemic
        # value lowers G.) The previous `+ kl` rewarded uncertainty.
        g_values = -pragmatic - kl_div
        return g_values, mean, logvar

    def record_outcome(self, state_vector, policy_vector, actual_outcome):
        """Record a (state, policy, outcome) triple for predictor training.

        Args:
            state_vector: 1-D tensor (state_dim,).
            policy_vector: 1-D tensor (policy_dim,).
            actual_outcome: Scalar reward/value observed.
        """
        self._ensure_outcome_predictor()
        self._outcome_predictor_buffer.append({
            "state": state_vector.cpu(),
            "policy": policy_vector.cpu(),
            "outcome": float(actual_outcome),
        })
        if len(self._outcome_predictor_buffer) > 500:
            self._outcome_predictor_buffer = self._outcome_predictor_buffer[-300:]
        # Online training once there is enough experience; every 8 outcomes.
        if (len(self._outcome_predictor_buffer) >= 32
                and len(self._outcome_predictor_buffer) % 8 == 0):
            self.train_outcome_predictor()

    def _outcome_nll(self, items):
        """Gaussian NLL for (state, policy, outcome) items, or None."""
        if not items:
            return None
        states = torch.stack([b["state"] for b in items])
        policies = torch.stack([b["policy"] for b in items])
        outcomes = torch.tensor([b["outcome"] for b in items], dtype=torch.float32)
        with torch.no_grad():
            mean, logvar = self._outcome_predictor(states, policies)
            var = torch.exp(logvar).clamp(min=1e-4)
            nll = 0.5 * ((outcomes - mean) ** 2 / var + logvar)
        return float(nll.mean())

    def train_outcome_predictor(self, batch_size=32):
        """Train the amortized outcome predictor with a held-out gate.

        A random or overfitted predictor would steer action selection, so an
        update that worsens held-out NLL is rolled back (same idea as the LoRA
        gate). Returns the accepted training loss.
        """
        self._ensure_outcome_predictor()
        buf = self._outcome_predictor_buffer
        if len(buf) < batch_size:
            return 0.0
        import random

        n_val = max(4, len(buf) // 5)
        val_items = buf[-n_val:]
        train_pool = buf[:-n_val] or buf
        batch = random.sample(train_pool, min(batch_size, len(train_pool)))

        states = torch.stack([b["state"] for b in batch])
        policies = torch.stack([b["policy"] for b in batch])
        outcomes = torch.tensor([b["outcome"] for b in batch], dtype=torch.float32)

        val_before = self._outcome_nll(val_items)
        snapshot = {k: v.detach().clone() for k, v in self._outcome_predictor.state_dict().items()}

        self._outcome_predictor.train()
        self._outcome_predictor_optimizer.zero_grad()
        mean, logvar = self._outcome_predictor(states, policies)
        var = torch.exp(logvar)
        loss = F.mse_loss(mean, outcomes) + 0.5 * (logvar + (outcomes - mean) ** 2 / var).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self._outcome_predictor.parameters(), 1.0)
        self._outcome_predictor_optimizer.step()
        self._outcome_predictor.eval()

        val_after = self._outcome_nll(val_items)
        if (val_before is not None and val_after is not None
                and val_after > val_before * 1.05 + 1e-3):
            self._outcome_predictor.load_state_dict(snapshot)
            return 0.0

        if val_after is not None:
            self._outcome_best_val = min(
                getattr(self, "_outcome_best_val", float("inf")), val_after,
            )
        self._outcome_train_steps = getattr(self, "_outcome_train_steps", 0) + 1
        return loss.item()

    def uncertainty(self, entity, attribute):
        _, var, _ = self.entities.get(entity.lower(), {}).get(attribute, (0.0, self._prior_var, 0))
        return math.sqrt(var)

    def save(self, path):
        import pickle
        with self._lock:
            data = {
                "entities": self.entities,
                "causal_edges": self._causal_edges,
                "transition_history": dict(self._transition_history),
                "prior_mean": self._prior_mean,
                "prior_var": self._prior_var,
                "obs_var": self._obs_var,
                "transition_var": self._transition_var,
            }
            if hasattr(self, '_outcome_predictor') and self._outcome_predictor is not None:
                data["outcome_predictor"] = self._outcome_predictor.state_dict()
                data["outcome_optimizer"] = self._outcome_predictor_optimizer.state_dict()
                data["outcome_buffer"] = self._outcome_predictor_buffer
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path):
        import pickle
        from collections import defaultdict
        with open(path, "rb") as f:
            data = pickle.load(f)
        with self._lock:
            self.entities = data.get("entities", {})
            self._causal_edges = data.get("causal_edges", [])
            self._transition_history = defaultdict(list, data.get("transition_history", {}))
            self._prior_mean = data.get("prior_mean", self._prior_mean)
            self._prior_var = data.get("prior_var", self._prior_var)
            self._obs_var = data.get("obs_var", self._obs_var)
            self._transition_var = data.get("transition_var", self._transition_var)
            pred_state = data.get("outcome_predictor")
            if pred_state is not None:
                self._ensure_outcome_predictor()
                self._outcome_predictor.load_state_dict(pred_state)
                opt_state = data.get("outcome_optimizer")
                if opt_state is not None:
                    self._outcome_predictor_optimizer.load_state_dict(opt_state)
                buf = data.get("outcome_buffer", [])
                self._outcome_predictor_buffer = buf

    def simulate(self, entity, attribute, value):
        pred = self.predict_transition(entity, attribute)
        if pred is not None:
            mean_delta, _ = pred
            predicted_next = value + mean_delta
        else:
            prior = self.query(entity, attribute).get(attribute, (0.0, self._prior_var, 0))
            predicted_next = prior[0]
        return predicted_next
