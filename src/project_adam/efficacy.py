"""Self-Efficacy Tracker — 4-source Bandura efficacy model (architecture Rev I).

Tracks:
  - Mastery: running rate of reward > 0 over last 20 interactions
  - Vicarious: social feature learning q-value (learning from others' success)
  - Verbal persuasion: linguistic sentiment ratio (positive/negative)
  - Physiological: engagement-length proxy (longer → more aroused → lower efficacy)

Outputs a 4-dim efficacy vector + scalar composite_efficacy = mean(sources).
Feeds into MetacognitiveController as 4 additional features (5→9).
"""

import logging

logger = logging.getLogger(__name__)


class SelfEfficacyTracker:
    """4-source efficacy tracker per Bandura's social cognitive theory.

    Each source produces a value in [0, 1]. The composite is their mean.
    """

    def __init__(self, window=20):
        self.window = window
        self._reward_history = []
        self._pos_neg_ratio = 0.5

    def update(self, reward, sfl_q=None, sentiment=0.0, engagement=0.0):
        """Update all four efficacy sources from a single interaction.

        Args:
            reward: Raw reward for this turn.
            sfl_q: Social feature learning q-value (vicarious source).
            sentiment: avg_sentiment from user profile [-1, 1].
            engagement: interaction engagement [0, 1].
        """
        self._reward_history.append(reward)
        if len(self._reward_history) > self.window * 2:
            self._reward_history = self._reward_history[-self.window:]

        pos = sum(1 for r in self._reward_history[-self.window:] if r > 0)
        denom = min(len(self._reward_history[-self.window:]), self.window)
        self._mastery = pos / max(denom, 1)

        self._vicarious = max(0.0, min(1.0, sfl_q)) if sfl_q is not None else 0.5

        sent_norm = max(0.0, (sentiment + 1.0) / 2.0)
        smoothed = 0.7 * self._pos_neg_ratio + 0.3 * sent_norm
        self._pos_neg_ratio = max(0.0, min(1.0, smoothed))
        self._verbal = self._pos_neg_ratio

        self._physiological = max(0.0, 1.0 - engagement)

    @property
    def mastery(self):
        return getattr(self, '_mastery', 0.5)

    @property
    def vicarious(self):
        return getattr(self, '_vicarious', 0.5)

    @property
    def verbal(self):
        return getattr(self, '_verbal', 0.5)

    @property
    def physiological(self):
        return getattr(self, '_physiological', 0.5)

    def vector(self):
        """4-dim efficacy vector: [mastery, vicarious, verbal, physiological]."""
        return [self.mastery, self.vicarious, self.verbal, self.physiological]

    def composite(self):
        """Scalar composite efficacy = mean of 4 sources."""
        v = self.vector()
        return sum(v) / max(len(v), 1)

    def stats(self):
        return {
            "mastery": round(self.mastery, 3),
            "vicarious": round(self.vicarious, 3),
            "verbal": round(self.verbal, 3),
            "physiological": round(self.physiological, 3),
            "composite": round(self.composite(), 3),
        }
