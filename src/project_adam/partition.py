"""Per-user latent partitions (architecture.md, Key Novel Property 10).

The specification claims that "two copies of the same architecture can develop
different personalities based on how they partition experience into latent
states". Until now that was aspirational: every user shared one semantic
geometry. This module makes the partition explicit and deterministic:

  * a seeded per-dimension gain changes how embeddings relate to each other,
    so the same experience is grouped differently by different users;
  * a seeded shift of the schema-assimilation threshold changes how eagerly a
    user folds a new fact into an existing schema.

Both are derived from the user's name with SHA-256, so a user's partition is
stable across sessions and machines, and two users reliably differ.
"""
from __future__ import annotations

import hashlib

import numpy as np

_DEFAULT_STRENGTH = 0.35
_THRESHOLD_JITTER = 0.08


def stable_seed(name: str) -> int:
    """Process-independent 32-bit seed for a user name."""
    digest = hashlib.sha256(str(name).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def partition_gain(name: str, dim: int, strength: float = _DEFAULT_STRENGTH):
    """Per-dimension multiplicative gain for a user's latent space.

    Returns a positive vector of length `dim`. Unit gain means "no partition";
    values above/below 1 stretch or compress individual dimensions, which
    changes cosine structure (an orthogonal rotation would not).
    """
    rng = np.random.RandomState(stable_seed(name))
    return np.exp(rng.normal(0.0, strength, size=dim)).astype(np.float32)


def threshold_shift(name: str) -> float:
    """Seeded shift applied to the schema-assimilation threshold."""
    rng = np.random.RandomState(stable_seed(name) ^ 0x9E3779B9)
    return float(rng.uniform(-_THRESHOLD_JITTER, _THRESHOLD_JITTER))


def partition_signature(name: str) -> dict:
    """Small, human-readable summary of a user's partition (for reports)."""
    return {
        "user": str(name),
        "seed": stable_seed(name),
        "threshold_shift": round(threshold_shift(name), 4),
    }
