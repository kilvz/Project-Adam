"""Interaction-style profiling.

Adam's persona is seeded by `personas/adam.md`, but the specification also says
personality should emerge from experience (Key Novel Property 10). This module
tracks *how people talk* and turns it into a short voice directive that is
injected into the prompt; the agent periodically folds the aggregate into a
learned persona overlay.

Deterministic by construction: no model call is required, so it also works with
the local ZeroLM backend.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

_EMOJI = re.compile(
    "[" "\U0001F300-\U0001FAFF" "\U00002600-\U000027BF" "\U0001F1E6-\U0001F1FF" "]"
)
_FORMAL = {"please", "thank you", "thanks", "kindly", "sir", "madam",
           "mohon", "silakan", "terima kasih", "maaf"}
_CASUAL = {"lol", "lmao", "yeah", "yep", "nah", "gonna", "wanna", "bro",
           "dude", "banget", "gak", "nggak", "aja", "sih", "deh", "kok"}


class StyleProfiler:
    def __init__(self, data: dict | None = None):
        d = data or {}
        self.n = int(d.get("n", 0))
        self.avg_chars = float(d.get("avg_chars", 0.0))
        self.avg_words = float(d.get("avg_words", 0.0))
        self.question_rate = float(d.get("question_rate", 0.0))
        self.exclaim_rate = float(d.get("exclaim_rate", 0.0))
        self.emoji_rate = float(d.get("emoji_rate", 0.0))
        self.lower_ratio = float(d.get("lower_ratio", 0.0))
        self.ttr = float(d.get("ttr", 0.0))
        self.formal_rate = float(d.get("formal_rate", 0.0))
        self.casual_rate = float(d.get("casual_rate", 0.0))

    # ── update ──────────────────────────────────────────────────────
    def observe(self, text: str, alpha: float = 0.1):
        text = (text or "").strip()
        if not text:
            return
        words = re.findall(r"\w+", text.lower())
        n_words = max(len(words), 1)
        n_chars = len(text)
        q = 1.0 if "?" in text else 0.0
        ex = 1.0 if "!" in text else 0.0
        em = min(1.0, len(_EMOJI.findall(text)) / max(len(text) / 40, 1))
        lower = sum(1 for c in text if c.islower()) / max(sum(c.isalpha() for c in text), 1)
        ttr = len(set(words)) / n_words
        formal = sum(w in _FORMAL for w in words) / n_words
        casual = sum(w in _CASUAL for w in words) / n_words

        if self.n == 0:
            (self.avg_chars, self.avg_words, self.question_rate, self.exclaim_rate,
             self.emoji_rate, self.lower_ratio, self.ttr,
             self.formal_rate, self.casual_rate) = (
                n_chars, n_words, q, ex, em, lower, ttr, formal, casual,
            )
        else:
            a = alpha
            self.avg_chars = (1 - a) * self.avg_chars + a * n_chars
            self.avg_words = (1 - a) * self.avg_words + a * n_words
            self.question_rate = (1 - a) * self.question_rate + a * q
            self.exclaim_rate = (1 - a) * self.exclaim_rate + a * ex
            self.emoji_rate = (1 - a) * self.emoji_rate + a * em
            self.lower_ratio = (1 - a) * self.lower_ratio + a * lower
            self.ttr = (1 - a) * self.ttr + a * ttr
            self.formal_rate = (1 - a) * self.formal_rate + a * formal
            self.casual_rate = (1 - a) * self.casual_rate + a * casual
        self.n += 1

    # ── description ─────────────────────────────────────────────────
    def describe(self) -> str:
        """One or two sentences telling Adam how this person writes."""
        if self.n == 0:
            return ""
        length = ("short" if self.avg_words < 8 else
                  "medium-length" if self.avg_words < 22 else "long")
        tone = ("formal" if self.formal_rate > self.casual_rate * 1.5 else
                "casual" if self.casual_rate > self.formal_rate * 1.5 else "neutral")
        bits = [f"writes {length} messages (~{self.avg_words:.0f} words, {tone})"]
        if self.question_rate > 0.5:
            bits.append("usually asks questions")
        if self.emoji_rate > 0.15:
            bits.append("uses emoji")
        if self.lower_ratio > 0.85:
            bits.append("mostly lowercase")
        if self.exclaim_rate > 0.35:
            bits.append("uses exclamation")
        if self.ttr > 0.8:
            bits.append("varied vocabulary")
        return "This person " + ", ".join(bits) + "."

    def describe_long(self) -> str:
        """A compact persona note from aggregate interaction style."""
        if self.n == 0:
            return ""
        register = ("terse and direct" if self.avg_words < 8 else
                    "conversational" if self.avg_words < 22 else "expansive")
        social = ("polite" if self.formal_rate > self.casual_rate else
                  "informal" if self.casual_rate > 0 else "even")
        curiosity = "high" if self.question_rate > 0.5 else "moderate"
        return (
            f"- Most conversations are {register} ({self.avg_words:.0f} words on average, "
            f"{self.n} observations).\n"
            f"- The register is {social}; emoji {'appear' if self.emoji_rate > 0.15 else 'are rare'}.\n"
            f"- Curiosity is {curiosity} ({self.question_rate:.0%} of turns are questions).\n"
            "- Mirror the register without imitating the person; keep your own voice."
        )

    # ── persistence ─────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {
            "n": self.n, "avg_chars": round(self.avg_chars, 3),
            "avg_words": round(self.avg_words, 3),
            "question_rate": round(self.question_rate, 3),
            "exclaim_rate": round(self.exclaim_rate, 3),
            "emoji_rate": round(self.emoji_rate, 3),
            "lower_ratio": round(self.lower_ratio, 3),
            "ttr": round(self.ttr, 3),
            "formal_rate": round(self.formal_rate, 3),
            "casual_rate": round(self.casual_rate, 3),
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "StyleProfiler":
        return cls(data)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "StyleProfiler":
        try:
            return cls(json.loads(Path(path).read_text(encoding="utf-8")))
        except Exception:
            return cls()
