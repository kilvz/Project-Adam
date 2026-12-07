import torch
import torch.nn as nn
from collections import deque


class SFLModule(nn.Module):
    """Social Feature Learning module with asymmetric loss aversion (Rev H).

    Update rule (architecture §4c):
      Q(f) ← Q(f) + α · w(p) · v(R - Q(f))

    where v() is the Prospect-theoretic value function (λ=2.25) and w(p)
    is the probability weighting function (γ=0.65). Parameters from
    Tversky & Kahneman (1992); see docs/references.md.
    """

    def __init__(self, n_features=7, lr=0.1):
        super().__init__()
        self.fc = nn.Linear(n_features, 1)
        self.lr = lr
        self.q_history = deque(maxlen=100)
        # Probability weighting parameter (γ)
        self._gamma = 0.65

    def forward(self, features):
        return self.fc(features)

    @staticmethod
    def _prospect_value(x):
        """v(x) with λ=2.25 (Rev H asymmetric weighting)."""
        if x >= 0:
            return x ** 0.88
        return -2.25 * (-x) ** 0.88

    @staticmethod
    def _prob_weight(p, gamma=0.65):
        """w(p) — overweights small probabilities."""
        if p <= 0.0:
            return 0.0
        if p >= 1.0:
            return 1.0
        p_g = p ** gamma
        q_g = (1.0 - p) ** gamma
        return p_g / (p_g + q_g) ** (1.0 / gamma)

    def update(self, features, reward, probability=None):
        """Update SFL Q-values with Prospect-theoretic TD.

        Implements Q(f) ← Q(f) + α · w(p) · v(R - Q(f))
        where v() is loss-averse (λ=2.25) and w(p) overweights small probs.

        Args:
            features: 7-dim social feature vector.
            reward: Raw reward (will be transformed via v()).
            probability: Optional probability for weighting (default 1.0).
        """
        with torch.no_grad():
            features = torch.as_tensor(features, dtype=torch.float32,
                                       device=next(self.parameters()).device)
            q = self.forward(features)
            prediction_error = reward - q.item()

            # Asymmetric Prospect-theoretic value (λ=2.25 for negative)
            v_error = self._prospect_value(prediction_error)

            # Probability weighting
            p = probability if probability is not None else 1.0
            w_p = self._prob_weight(p, self._gamma)

            effective_delta = w_p * v_error
            self.fc.weight.add_(self.lr * effective_delta * features.unsqueeze(0))
            self.fc.bias.add_(self.lr * effective_delta)
            new_q = self.forward(features)
            self.q_history.append(new_q.item())
        return prediction_error

    def compute_temperature(self):
        if not self.q_history:
            return 0.7
        q = self.q_history[-1]
        return max(0.4, min(0.9, 0.7 - q * 0.2))
