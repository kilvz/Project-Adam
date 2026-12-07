import re
import threading
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Prospect-theoretic value function (architecture Rev E) ────────────
# v(x) = x^α for gains, v(x) = -λ·(-x)^α for losses
# α = 0.88 (diminishing sensitivity), λ = 2.25 (loss aversion)
# Both are the median estimates of Tversky & Kahneman (1992), not the 1979
# paper (which has the shape but no fitted parameters).

_ALPHA = 0.88
_LAMBDA = 2.25


def prospect_theoretic_value(x, reference_point=0.0):
    """Prospect-theoretic value function v(x) with loss aversion.

    Args:
        x: Raw outcome (e.g., reward or RPE quantity).
        reference_point: Deviation threshold (default 0.0). Values below
                         reference are treated as losses.

    Returns:
        v(x) with diminishing sensitivity (α=0.88) and loss aversion (λ=2.25).
    """
    delta = x - reference_point
    if delta >= 0:
        return delta ** _ALPHA
    return -_LAMBDA * (-delta) ** _ALPHA


def probability_weight(p, gamma=0.65):
    """Probability weighting function: w(p) = p^γ / (p^γ + (1-p)^γ)^{1/γ}.

    Overweights small probabilities and underweights large ones.

    Tversky & Kahneman (1992) estimate γ = 0.61 for gains and δ = 0.69 for
    losses; 0.65 is a rounded midpoint, not a published point estimate.
    """
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    p_gamma = p ** gamma
    q_gamma = (1.0 - p) ** gamma
    return p_gamma / (p_gamma + q_gamma) ** (1.0 / gamma)


# ── Key word lists for heuristic reward computation ──────────────────

_POSITIVE_WORDS = {"love", "great", "amazing", "interesting", "cool", "nice",
    "beautiful", "wonderful", "thanks", "good", "excellent", "fantastic",
    "helpful", "perfect", "fun", "awesome", "brilliant", "fascinating"}
_NEGATIVE_WORDS = {"bad", "wrong", "no", "hate", "terrible", "awful", "stupid",
    "boring", "incorrect", "useless", "pointless", "annoying", "horrible",
    "disappointing"}
_POS_REFS = ["this is wonderful", "I love this", "great", "amazing", "fantastic"]
_NEG_REFS = ["this is terrible", "I hate this", "bad", "awful", "horrible"]

# ── Explicit feedback detection (delayed outcome signal) ─────────────
# These phrases signal *evaluation of a previous reply*, not the mood of the
# current prompt. They are what the agent should learn from: a reward that
# arrives one turn late and can tell a good answer from a bad one.

_FEEDBACK_POSITIVE = (
    "thanks", "thank you", "that's right", "thats right", "that is right",
    "that's correct", "thats correct", "correct", "exactly", "perfect",
    "good answer", "great answer", "nice answer", "helpful", "makes sense",
    "well said", "well done", "brilliant", "spot on",
    "makasih", "terima kasih", "betul", "benar", "bagus", "mantap", "tepat",
)
_FEEDBACK_NEGATIVE = (
    "wrong", "incorrect", "not correct", "that's not", "thats not",
    "not what i asked", "not what i meant", "doesn't make sense",
    "does not make sense", "you repeated", "stop repeating", "nonsense",
    "useless", "bad answer", "irrelevant", "off topic", "didn't answer",
    "did not answer", "not helpful",
    "salah", "bukan itu", "ngawur", "tidak benar", "gak nyambung",
    "tidak nyambung", "keliru", "ulang lagi", "jawaban salah",
)


def _mentions(text, phrase):
    """Phrase match that respects word boundaries for single words."""
    if " " in phrase:
        return phrase in text
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def detect_feedback(text):
    """Detect explicit feedback about a *previous* reply in `text`.

    Returns:
        (polarity, strength): polarity is +1 (approval), -1 (correction) or 0
        (no feedback); strength in [0, 1].
    """
    if not text:
        return 0, 0.0
    t = " " + " ".join(str(text).lower().split()) + " "
    pos = sum(1 for phrase in _FEEDBACK_POSITIVE if _mentions(t, phrase))
    neg = sum(1 for phrase in _FEEDBACK_NEGATIVE if _mentions(t, phrase))
    if pos == neg:
        return 0, 0.0
    polarity = 1 if pos > neg else -1
    strength = min(1.0, 0.5 + 0.25 * abs(pos - neg))
    return polarity, strength


class ValueNetwork(nn.Module):
    def __init__(self, n_features=6):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.fc(x)


_N_ACTIONS = 5


class ActorNetwork(nn.Module):
    def __init__(self, n_features=6, n_actions=_N_ACTIONS):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x):
        return self.fc(x)


class TDCore:
    def __init__(self, n_features=6, gamma=0.95, lmbda=0.8, lr=5e-2, actor_lr=1e-4):
        self.value_net = ValueNetwork(n_features)
        self.actor_net = ActorNetwork(n_features)
        self.gamma = gamma
        self.lmbda = lmbda
        self.lr = lr
        self.eligibility = {}
        self.last_features = None
        self.rpe_history = []
        self._actor_optimizer = torch.optim.Adam(self.actor_net.parameters(), lr=actor_lr)
        self._lock = threading.Lock()

    def predict(self, features):
        t = torch.as_tensor(features, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            return self.value_net(t).item()

    def get_policy(self, features):
        t = torch.as_tensor(features, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor_net(t).squeeze(0)
            return F.softmax(logits, dim=-1).numpy()

    def update(self, reward, next_features, action_idx=None, reference_point=0.0,
               probability=None):
        f_now = torch.as_tensor(next_features, dtype=torch.float32).unsqueeze(0)

        with self._lock:
            if self.last_features is None:
                self.last_features = next_features
                return 0.0

            f_prev = torch.as_tensor(self.last_features, dtype=torch.float32).unsqueeze(0)
            f_prev.requires_grad_(True)
            v_s = self.value_net(f_prev).squeeze(-1)

            with torch.no_grad():
                v_s_prime = self.value_net(f_now).item()

            # Prospect-theoretic RPE: v(R) + γ·V(s') - V(s)  (architecture Rev E)
            v_reward = prospect_theoretic_value(reward, reference_point=reference_point)
            td_error = v_reward + self.gamma * v_s_prime - v_s
            rpe = td_error.item()
            self.rpe_history.append(rpe)
            if len(self.rpe_history) > 100:
                self.rpe_history.pop(0)

            grad_v = torch.autograd.grad(v_s, self.value_net.parameters(), create_graph=False)

            if not self.eligibility:
                for i, p in enumerate(self.value_net.parameters()):
                    self.eligibility[i] = torch.zeros_like(p)

            for i, g in enumerate(grad_v):
                self.eligibility[i] = self.gamma * self.lmbda * self.eligibility[i] + g.detach()

            # Probability weighting (architecture §4a): w(p) scales the update,
            # so low-confidence outcomes move the value function less.
            w_p = probability_weight(probability) if probability is not None else 1.0
            delta = (w_p * td_error).detach()
            with torch.no_grad():
                for i, p in enumerate(self.value_net.parameters()):
                    if i in self.eligibility:
                        p.add_(self.lr * delta * self.eligibility[i])

            prev_logits = self.actor_net(f_prev).squeeze(0)

            if action_idx is None:
                action_idx = torch.multinomial(F.softmax(prev_logits.detach(), dim=-1), 1).item()

            log_probs = F.log_softmax(prev_logits, dim=-1)
            actor_loss = -log_probs[action_idx] * delta.detach()
            self._actor_optimizer.zero_grad()
            actor_loss.backward()
            self._actor_optimizer.step()

            self.last_features = next_features
            return rpe

    @staticmethod
    def compute_outcome_reward(user_input, reply, prev_reply=None, embedder=None,
                               repeat_ok=False):
        """Score the *outcome* of a reply (post-hoc), not the prompt's wording.

        The architecture's learning equations assume ``R`` is the result of the
        action the agent took. ``compute_reward`` only reads the user's message,
        so on its own it cannot separate a good reply from a bad one. This
        function closes that gap with signals that depend on the reply:

          * relevance        — does the reply engage with the input?
          * echo penalty     — parroting the prompt is not an answer
          * repetition       — repeating the previous reply is not progress
          * informativeness  — degenerate or empty replies score low
          * length sanity    — one-word non-answers / runaway dumps score low

        It is still a proxy (there is no human label), but every term is
        something the policy can actually control. Explicit user feedback is a
        stronger delayed signal and is applied separately by the agent.
        """
        if reply is None or not isinstance(reply, str):
            # No gradeable text (e.g. a backend that returned a non-string):
            # stay neutral instead of scoring a repr.
            return 0.0
        if not reply.strip():
            return -0.5
        reply = str(reply).strip()
        r_words = re.findall(r"\w+", reply.lower())
        u_words = re.findall(r"\w+", (user_input or "").lower())
        if not r_words:
            return -0.4

        r_set = set(r_words)
        u_set = set(u_words)
        score = 0.1

        # Echo: most of the reply is copied from the prompt.
        echo = len(r_set & u_set) / max(len(r_set), 1)
        if echo >= 0.8 and len(r_words) > 6:
            score -= 0.6

        # Repetition of the immediately preceding reply is penalised only when
        # the user asked something new; repeating the same answer to the same
        # question is correct behaviour, not degeneration.
        if prev_reply and not repeat_ok:
            p_set = set(re.findall(r"\w+", str(prev_reply).lower()))
            if p_set and len(r_words) > 4:
                reprise = len(r_set & p_set) / max(len(r_set), 1)
                if reprise >= 0.85:
                    score -= 0.5

        # Relevance (embedding similarity when available, lexical fallback).
        relevance = 0.0
        if embedder is not None and u_words and r_words:
            try:
                a = embedder.encode(user_input, convert_to_numpy=True)
                b = embedder.encode(reply, convert_to_numpy=True)
                denom = float((a @ a) ** 0.5) * float((b @ b) ** 0.5)
                if denom > 0:
                    cos = float(a @ b) / denom
                    relevance = max(0.0, min(1.0, (cos - 0.15) / 0.55))
            except Exception:
                relevance = 0.0
        if relevance == 0.0 and u_words:
            relevance = min(1.0, 2.0 * len(r_set & u_set) / max(len(u_set), 1))

        # Informativeness: unique-token ratio.
        info = len(r_set) / max(len(r_words), 1)
        score += 0.55 * relevance + 0.25 * min(1.0, info / 0.7)

        # Length sanity.
        n_chars = len(reply)
        if n_chars < 10:
            score -= 0.35
        elif n_chars > 4000:
            score -= 0.15

        return max(-1.0, min(1.0, score))

    @staticmethod
    def compute_reward(user_input, user_profile=None, embedder=None):
        """Engagement prior read from the prompt.

        Retained for backward compatibility and used as a small prior. It is
        *not* the outcome signal: prefer ``compute_outcome_reward`` (or explicit
        feedback) whenever the reply is available.
        """
        words = user_input.lower().split()
        if not words:
            return 0.0
        pos = sum(1 for w in words if w.strip(".,!?") in _POSITIVE_WORDS)
        neg = sum(1 for w in words if w.strip(".,!?") in _NEGATIVE_WORDS)
        sentiment = (pos - neg) / max(len(words), 1)
        sentiment = max(-1.0, min(1.0, sentiment))

        if embedder is not None and abs(sentiment) < 0.15 and len(user_input) > 15:
            try:
                q_emb = embedder.encode(user_input, convert_to_numpy=True)
                pos_sim = max(embedder.encode(p, convert_to_numpy=True) @ q_emb for p in _POS_REFS)
                neg_sim = max(embedder.encode(n, convert_to_numpy=True) @ q_emb for n in _NEG_REFS)
                nlu_score = (pos_sim - neg_sim) * 0.5
                nlu_score = max(-0.5, min(0.5, nlu_score))
                sentiment = sentiment * 0.3 + nlu_score * 0.7
            except Exception:
                pass

        sentiment = max(-1.0, min(1.0, sentiment))
        engagement = min(1.0, len(user_input) / 100.0)
        reward = sentiment * 0.6 + engagement * 0.3
        return max(-1.0, min(1.0, reward))

    def reset(self):
        with self._lock:
            self.last_features = None
            self.eligibility = {}
            self.rpe_history.clear()
