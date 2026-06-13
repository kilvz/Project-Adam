import math
import threading
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import logging

logger = logging.getLogger(__name__)

CANONICAL_ACTIONS = ("EXPLORE", "REPLAY", "ASK_FOR_HELP", "STOP_AND_THINK", "SWITCH_STRATEGY")
_N_ACTIONS = len(CANONICAL_ACTIONS)


class MetacogPolicy(nn.Module):
    """
    Neural network that learns which metacognitive action to take.
    
    Inputs (9 features, expanded from 5 via Rev I):
    - confidence, uncertainty, sfl_q, consecutive_low_conf,
    - reward_temporal_inconsistency (variance of recent rewards)
    - 4 efficacy sources: mastery, vicarious, verbal, physiological
    
    Output: 5 action logits (EXPLORE, REPLAY, ASK_FOR_HELP, STOP_AND_THINK, SWITCH_STRATEGY)
    """
    
    def __init__(self, n_features=9, n_actions=_N_ACTIONS):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, n_actions),
        )

    def forward(self, x):
        return self.fc(x)


class MetacognitiveController:
    """
    Learns when to use which metacognitive strategy.
    
    Expanded to 9 input features (architecture Rev I), with calibration (Rev K)
    tracking, FOK/TOT detection, and PFC gating (Rev J).
    
    IMPORTANT: This should be PRIMARILY LEARNED (not rule-based).
    The old code was 90% rule-based; this fixes it to be 90% learned.
    
    The learning process:
    1. Take action (rule or learned)
    2. Observe outcome (reward)
    3. Update policy with REINFORCE: ∇J ∝ log π(a|s) * R
    """
    
    def __init__(self, lr=1e-3, rule_phase_length=100):
        # Confidence tracking
        self.confidence_history = deque(maxlen=50)
        self._last_confidence = 0.5
        self.recent_confidence = deque(maxlen=20)
        self.recent_rewards = deque(maxlen=20)
        self.strategy_history = deque(maxlen=20)
        self._lock = threading.Lock()
        
        # Interaction tracking
        self.total = 0
        self.consecutive_low_confidence = 0
        self.last_action = "proceed"
        self.total_interactions = 0
        self.slow_path_used = 0
        
        # Learning components — 9 features (5 original + 4 efficacy)
        self._policy = MetacogPolicy(n_features=9, n_actions=_N_ACTIONS)
        self._optimizer = torch.optim.Adam(self._policy.parameters(), lr=lr)
        self._last_features = None
        self._last_action_idx = None
        self._rule_phase_length = rule_phase_length
        
        # Learning statistics
        self._action_counts = {a: 0 for a in CANONICAL_ACTIONS}
        self._action_rewards = {a: [] for a in CANONICAL_ACTIONS}
        self._policy_loss_history = deque(maxlen=100)
        
        # Self-efficacy tracker reference (injected after creation)
        self._efficacy_tracker = None
        
        # Calibration tracking (Rev K)
        self._confidence_at_retrieval = deque(maxlen=50)
        self._retrieval_success = deque(maxlen=50)
        self._calibration_history = deque(maxlen=50)

    def set_efficacy_tracker(self, tracker):
        """Inject the SelfEfficacyTracker for 4 additional features (5→9)."""
        self._efficacy_tracker = tracker

    def _build_features(self, confidence, uncertainty, sfl_q):
        """Extract 9 features for the metacognitive policy (5→9 via Rev I).

        Features 0-4 (original):
          [0] confidence
          [1] uncertainty
          [2] sfl_q
          [3] consecutive_low_conf (clamped to [0,1])
          [4] reward_temporal_inconsistency (variance of last 20 rewards)

        Features 5-8 (efficacy, from Rev I, if tracker available):
          [5] mastery, [6] vicarious, [7] verbal, [8] physiological
        """
        c = confidence if confidence is not None else 0.5
        u = uncertainty if uncertainty is not None else 0.5
        q = sfl_q if sfl_q is not None else 0.5

        cl = min(1.0, self.consecutive_low_confidence / 10.0)

        reward_variance = 0.0
        if len(self.recent_rewards) >= 2:
            recent = list(self.recent_rewards)
            mean_r = sum(recent) / len(recent)
            reward_variance = sum((r - mean_r) ** 2 for r in recent) / len(recent)
            reward_variance = max(0.0, min(1.0, reward_variance))

        base = [c, u, q, cl, reward_variance]

        if self._efficacy_tracker is not None:
            base.extend(self._efficacy_tracker.vector())
        else:
            base.extend([0.5, 0.5, 0.5, 0.5])

        return torch.tensor(base, dtype=torch.float32)

    def record_confidence(self, value):
        """Record model confidence estimate."""
        with self._lock:
            self.confidence_history.append(value)
            self._last_confidence = value

    def _avg_confidence(self):
        """Thread-safe confidence average."""
        with self._lock:
            if not self.confidence_history:
                return 0.5
            return sum(self.confidence_history) / len(self.confidence_history)

    def estimate_confidence(self, logits):
        """Estimate confidence and uncertainty from model logits."""
        if logits is None:
            avg = self._avg_confidence()
            return avg, 1.0 - avg
        
        # Entropy from softmax probabilities
        probs = logits.softmax(dim=-1)
        entropies = (-probs * (probs + 1e-8).log()).sum(dim=-1).mean().item()
        max_entropy = math.log(logits.shape[-1])
        uncertainty = entropies / max_entropy if max_entropy > 0 else 0.5
        confidence = max(0.0, min(1.0, 1.0 - uncertainty))
        
        self.confidence_history.append(confidence)
        self._last_confidence = confidence
        return confidence, uncertainty

    def should_search(self, confidence, threshold=0.3):
        """Query for external information if confidence too low."""
        self.recent_confidence.append(confidence)
        return confidence < threshold

    def act(self, confidence, uncertainty, sfl_q=None):
        """
        Select a metacognitive action.
        
        KEY FIX (Gap #5):
        - Gradually increase learned policy contribution
        - mixing = min(0.9, total / (total + rule_phase_length))
        - After 100 interactions: 50% learned, 50% rule
        - After 1000 interactions: 90% learned, 10% rule
        """
        self.total += 1
        self.strategy_history.append("act")

        # High confidence → always proceed (fast path)
        # Reset learned state so learn() doesn't use stale features from prior low-conf turn
        if confidence is not None and confidence >= 0.7:
            self.consecutive_low_confidence = 0
            self._last_features = None
            self._last_action_idx = None
            self.last_action = "proceed"
            return "proceed"

        self.consecutive_low_confidence += 1
        
        # Build features for policy input
        features = self._build_features(confidence, uncertainty, sfl_q)
        self._last_features = features

        # Get policy logits
        with torch.no_grad():
            logits = self._policy(features.unsqueeze(0)).squeeze(0)
        
        probs = F.softmax(logits, dim=-1)

        # CRITICAL FIX: Gradually increase learned policy contribution
        # mixing = P(learned policy is selected)
        mixing = min(0.9, self.total / (self.total + self._rule_phase_length))
        
        if torch.rand(1).item() < mixing:
            # Use learned policy (increasingly dominant over time)
            action_idx = torch.multinomial(probs.detach(), 1).item()
            chosen = CANONICAL_ACTIONS[action_idx]
            is_learned = True
        else:
            # Use rule-based fallback (fallback only)
            action_idx = CANONICAL_ACTIONS.index(self._rule_act(confidence, uncertainty, sfl_q))
            chosen = CANONICAL_ACTIONS[action_idx]
            is_learned = False
        
        # Store for learning
        self._last_action_idx = action_idx
        
        # Track for stats
        self._action_counts[chosen] += 1
        
        logger.debug(
            f"[metacog] {chosen} (learned={is_learned}, conf={confidence:.2f}, "
            f"mix={mixing:.1%})"
        )
        
        self.last_action = chosen
        return chosen

    def _rule_act(self, confidence, uncertainty, sfl_q=None):
        """
        Rule-based fallback policy.
        
        These rules are defaults when policy hasn't learned yet.
        Over time (after ~100-200 interactions), policy should override these.
        """
        if uncertainty is not None and uncertainty > 0.7:
            return "STOP_AND_THINK"
        if sfl_q is not None and sfl_q < 0.2:
            return "EXPLORE"
        if self.consecutive_low_confidence >= 5:
            return "REPLAY"
        if confidence is not None and confidence < 0.3:
            return "ASK_FOR_HELP"
        return "SWITCH_STRATEGY"

    def learn(self, reward):
        """
        Update the metacognitive policy using REINFORCE.
        
        REINFORCE: ∇J ∝ ∇log π(a|s) * R
        Where R is the return (cumulative discounted reward).
        
        High reward → increase probability of chosen action
        Low reward → decrease probability of chosen action
        """
        if self._last_features is None or self._last_action_idx is None:
            return
        
        # Forward pass
        logits = self._policy(self._last_features.unsqueeze(0)).squeeze(0)
        log_probs = F.log_softmax(logits, dim=-1)
        
        # REINFORCE loss: -log_prob(action) * reward
        # (negative because we're doing gradient ascent)
        action_log_prob = log_probs[self._last_action_idx]
        policy_loss = -action_log_prob * reward
        
        # Backprop
        self._optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._policy.parameters(), max_norm=1.0)
        self._optimizer.step()
        
        # Track learning
        self._action_rewards[CANONICAL_ACTIONS[self._last_action_idx]].append(reward)
        self._policy_loss_history.append(policy_loss.item())
        
        logger.debug(
            f"[metacog-learn] action={CANONICAL_ACTIONS[self._last_action_idx]} "
            f"reward={reward:.3f} loss={policy_loss.item():.4f}"
        )
        
        # Clean up
        self._last_features = None
        self._last_action_idx = None

    def should_explore(self, confidence=None, uncertainty=None, sfl_q=None):
        with self._lock:
            features = self._build_features(confidence, uncertainty, sfl_q)
            with torch.no_grad():
                logits = self._policy(features.unsqueeze(0)).squeeze(0)
            probs = F.softmax(logits, dim=-1)
            explore_prob = float(probs[0])
            ask_prob = float(probs[2])
            mixing = min(0.9, self.total / (self.total + self._rule_phase_length))
            if torch.rand(1).item() < mixing:
                return explore_prob > 0.3 or ask_prob > 0.3
            rule_explore = self._rule_act(confidence, uncertainty, sfl_q) in ("EXPLORE", "ASK_FOR_HELP")
            return rule_explore

    def should_self_talk(self, confidence, sfl_q=None):
        """Should Adam think out loud?"""
        if confidence < 0.4:
            return "low_confidence"
        if sfl_q is not None and sfl_q < 0.2:
            return "unfamiliar"
        return None

    def record_outcome(self, used_slow_path, reward=None):
        """Record interaction outcome for tracking."""
        self.total_interactions += 1
        if used_slow_path:
            self.slow_path_used += 1
        if reward is not None:
            self.recent_rewards.append(reward)

    def get_mixing_rate(self):
        """What % of actions come from learned policy?"""
        return min(0.9, self.total / (self.total + self._rule_phase_length))

    def stats(self):
        """Return statistics about metacognitive learning."""
        learned_contribution = self.get_mixing_rate()
        
        # Best and worst actions
        best_action = max(
            self._action_rewards.keys(),
            key=lambda a: (
                sum(self._action_rewards[a]) / max(len(self._action_rewards[a]), 1)
                if self._action_rewards[a] else 0
            )
        )
        
        avg_policy_loss = (
            sum(self._policy_loss_history) / len(self._policy_loss_history)
            if self._policy_loss_history else 0.0
        )
        
        return {
            "total_actions": self.total,
            "avg_confidence": (
                sum(self.confidence_history) / max(len(self.confidence_history), 1)
                if self.confidence_history else 0.0
            ),
            "slow_path_rate": (
                self.slow_path_used / max(self.total_interactions, 1)
                if self.total_interactions > 0 else 0.0
            ),
            "last_action": self.last_action,
            "learned_policy_contribution": round(learned_contribution, 2),
            "best_action": best_action,
            "avg_policy_loss": round(avg_policy_loss, 4),
            "action_counts": dict(self._action_counts),
            "avg_calibration": round(self.avg_calibration(), 4),
        }

    # ── Calibration (Rev K) ──────────────────────────────────────────────

    def record_retrieval(self, confidence_at_retrieval, succeeded):
        """Record a retrieval attempt for calibration tracking.

        Args:
            confidence_at_retrieval: Model confidence when retrieval was attempted.
            succeeded: Whether retrieval succeeded (found result).
        """
        self._confidence_at_retrieval.append(confidence_at_retrieval)
        self._retrieval_success.append(1.0 if succeeded else 0.0)

    def metacognitive_accuracy(self):
        """Calibration metric: 1 - |confidence - actual_performance|.

        Returns the average over recent retrieval history. 1.0 = perfectly
        calibrated, 0.0 = completely miscalibrated.
        """
        if not self._confidence_at_retrieval:
            return 1.0
        errors = []
        for conf, success in zip(self._confidence_at_retrieval, self._retrieval_success):
            errors.append(abs(conf - success))
        return max(0.0, 1.0 - (sum(errors) / len(errors)))

    def avg_calibration(self):
        """Average calibration accuracy over recent history."""
        return self.metacognitive_accuracy()

    def detect_fok(self, confidence, retrieval_succeeded):
        """Feeling-of-knowing: confidence at retrieval vs. success.

        Returns True if confidence was high (≥0.7) and retrieval succeeded
        (the agent "knew" it knew).
        """
        return confidence >= 0.7 and retrieval_succeeded

    def detect_tot(self, confidence, retrieval_succeeded):
        """Tip-of-tongue: high confidence + failed retrieval.

        Returns True if the agent was confident but couldn't retrieve,
        indicating a TOT state.
        """
        return confidence >= 0.7 and not retrieval_succeeded

    # ── PFC Gate (Rev J) ─────────────────────────────────────────────────

    @staticmethod
    def compute_gate(conf_prior, relevance, threshold=0.3):
        """PFC gate: P(entry_to_WM) = sigmoid(conf_prior × relevance - threshold).

        Uses prior-turn confidence to break the circular dependency between
        WM contents and metacognitive confidence. Higher conf_prior means the
        agent is more willing to admit new information (trusting its current
        understanding).

        Args:
            conf_prior: Prior-turn metacognitive confidence [0, 1].
            relevance: Dot-product relevance of new content to current context.
            threshold: Baseline admission threshold.

        Returns:
            Probability in [0, 1] of admitting the content into WM.
        """
        raw = conf_prior * relevance - threshold
        return 1.0 / (1.0 + math.exp(-raw * 5.0))  # steepened sigmoid
