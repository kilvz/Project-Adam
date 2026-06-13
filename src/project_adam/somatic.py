import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class SomaticMarker(nn.Module):
    """3-layer MLP (16->8->1) implementing Damasio's somatic marker hypothesis.

    Architecture section 4f:
      Input: 16-dim from profile features
      Hidden: 8-dim stored as UserProfile.somatic_state
      Output: 1-dim somatic prediction / "gut feel" bias

    Timing: updated online post-RPE, prediction used for next turn's bias.
    """

    def __init__(self, input_dim=16, hidden_dim=8, lr=1e-3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),
        )
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=lr)
        self._last_prediction = 0.0

    def forward(self, x):
        """Compute somatic prediction and return hidden state.

        Args:
            x: (1, 16) feature tensor

        Returns:
            prediction: scalar in [-1, 1]
            hidden: 8-dim state vector for profile storage
        """
        h1 = self.net[0](x)
        h1 = self.net[1](h1)
        h2 = self.net[2](h1)
        h2 = self.net[3](h2)
        out = self.net[4](h2)
        out = self.net[5](out)
        hidden = h2.squeeze(0)
        self._last_prediction = out.item()
        return out.squeeze(-1), hidden

    def predict(self, profile_features):
        """Forward pass returning scalar prediction only.

        Updates internal buffer for subsequent error computation.
        """
        prediction, _ = self.forward(profile_features)
        return prediction.item()

    def update(self, outcome, profile_features):
        """Online update after outcome observation.

        Args:
            outcome: actual (prospect-theoretic) reward value
            profile_features: 16-dim input tensor

        Returns:
            somatic_error: |outcome - prediction|
            prediction: the pre-update somatic prediction
        """
        self.train()
        prediction, _ = self.forward(profile_features)
        target = torch.tensor(outcome, dtype=torch.float32, device=prediction.device)
        loss = F.mse_loss(prediction.squeeze(), target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.eval()
        somatic_error = abs(outcome - prediction.item())
        logger.debug("somatic: error=%.4f loss=%.4f pred=%.4f outcome=%.4f",
                     somatic_error, loss.item(), prediction.item(), outcome)
        return somatic_error, prediction.item()

    def get_alpha(self, confidence):
        """Graded sigmoid bias strength: alpha = sigma((0.5 - confidence) * 10).

        More uncertainty -> stronger gut feel modulation.
        """
        import math
        raw = (0.5 - confidence) * 10.0
        return 1.0 / (1.0 + math.exp(-raw))

    @staticmethod
    def build_features(profile, recent_rpe, sentiment, engagement):
        """Build 16-dim feature vector from current profile and recent signals.

        Feature layout:
          [0:4]   sentiment x engagement cross terms
          [4:8]   RPE history (recent, mean, max, min)
          [8:12]  interaction features (session_len, avg_sent, abs_sent, has_history)
          [12:16] Q-value history (mean, max, min, last)
        """
        features = []
        s = sentiment
        e = engagement
        features.extend([s, e, s * e, abs(s) * e])

        rpe_h = profile.get("rpe_history", [])
        if rpe_h:
            recent = rpe_h[-5:]
            features.extend([
                recent_rpe,
                sum(recent) / len(recent),
                max(recent),
                min(recent),
            ])
        else:
            features.extend([0.0, 0.0, 0.0, 0.0])

        count = profile.get("interaction_count", 0)
        session_len = min(1.0, count / 100.0)
        avg_sent = profile.get("avg_sentiment", 0.0)
        features.extend([
            session_len,
            avg_sent,
            abs(avg_sent),
            float(count > 0),
        ])

        q_h = profile.get("q_history", [])
        if q_h:
            recent_q = q_h[-5:]
            features.extend([
                sum(recent_q) / len(recent_q),
                max(recent_q),
                min(recent_q),
                recent_q[-1],
            ])
        else:
            features.extend([0.0, 0.0, 0.0, 0.0])

        return torch.tensor([features], dtype=torch.float32)
