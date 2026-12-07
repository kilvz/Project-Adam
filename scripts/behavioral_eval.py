#!/usr/bin/env python3
"""Measure the claims COGNET makes about behaviour.

This is not a human study and not a benchmark score. It is a reproducible
harness for the mechanisms the specification attributes to psychological
findings, so the numbers can be checked instead of asserted:

  1. loss aversion     - does a negative outcome move the SFL parameters more
                         than an equal positive one? (target: ~2.25x)
  2. PFC gating        - is admission probability monotonic in confidence and
                         relevance? (architecture §2)
  3. metacognitive
     calibration       - does accuracy track confidence, and break when
                         confidence is inverted? (§4f/§5)
  4. latent partition  - do two users really get different geometries from the
                         same experience? (property 10)
  5. CLS interleaving  - what fraction of replay is old material when the
                         consolidator mixes new episodes with old schemata? (§15)

Usage:
    PYTHONPATH=src python scripts/behavioral_eval.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np

import tempfile

from project_adam.config import set_memory_dir
from project_adam.consolidator import OfflineConsolidator
from project_adam.memory.semantic import SemanticMemory
from project_adam.metacog import MetacognitiveController
from project_adam.partition import partition_gain, threshold_shift
from project_adam.sfl import SFLModule


def loss_aversion_ratio(trials: int = 200, magnitude: float = 0.5) -> float:
    """Mean |parameter change| for losses divided by the same for gains."""
    rng = random.Random(0)
    gain, loss = [], []
    for _ in range(trials):
        feats = [rng.random() for _ in range(7)]
        for sign, bucket in ((1.0, gain), (-1.0, loss)):
            mod = SFLModule(n_features=7)
            before = mod.fc.weight.detach().clone()
            mod.update(
                __import__("torch").tensor(feats),
                sign * magnitude,
                probability=0.5,
            )
            bucket.append(float((mod.fc.weight.detach() - before).abs().mean()))
    return float(np.mean(loss) / max(np.mean(gain), 1e-9))


def pfc_gate_table() -> list[dict]:
    rows = []
    for conf in (0.1, 0.3, 0.5, 0.7, 0.9):
        for rel in (0.2, 0.5, 0.9):
            rows.append({
                "confidence": conf,
                "relevance": rel,
                "admit_prob": round(MetacognitiveController.compute_gate(conf, rel), 4),
            })
    return rows


def calibration_accuracy(invert: bool = False, trials: int = 60) -> float:
    rng = random.Random(1)
    meta = MetacognitiveController()
    for _ in range(trials):
        success = rng.random() < 0.7
        confidence = (1.0 - 0.7) if invert else 0.7
        meta.record_retrieval(confidence, success)
    return round(meta.metacognitive_accuracy(), 4)


def partition_divergence(dim: int = 64, samples: int = 200) -> dict:
    rng = np.random.RandomState(2)
    ga, gb = partition_gain("alice", dim), partition_gain("bob", dim)
    deltas = []
    for _ in range(samples):
        a = rng.randn(dim)
        b = rng.randn(dim)
        def cos(u, v):
            return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
        deltas.append(abs(cos(a * ga, b * ga) - cos(a * gb, b * gb)))
    return {
        "mean_abs_cosine_delta": round(float(np.mean(deltas)), 4),
        "max_abs_cosine_delta": round(float(np.max(deltas)), 4),
        "threshold_shift_alice": round(threshold_shift("alice"), 4),
        "threshold_shift_bob": round(threshold_shift("bob"), 4),
    }


def cls_interleaving_ratio(n_new: int = 8, n_old: int = 5) -> float:
    semantic = SemanticMemory()
    semantic.embedder = None
    for i in range(n_old):
        sid = semantic.add("topic", f"old consolidated fact {i} about the world")
        semantic.schemas[sid]["observed_count"] = 3
    episodes = [
        {"text": f"new episode {i}", "reward": 0.5, "rpe": 0.2}
        for i in range(n_new)
    ]
    consolidator = OfflineConsolidator(
        episodic_memory=type("E", (), {"episodes": episodes, "add": lambda *a, **k: None})(),
        semantic_memory=semantic,
        diffmemory=None,
    )
    sampled = consolidator._sample_old_schemata(max_samples=n_old)
    total = n_new + len(sampled)
    return round(len(sampled) / max(total, 1), 4)


def main():
    set_memory_dir(tempfile.mkdtemp(prefix="adam-eval-"))
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    report = {
        "loss_aversion_ratio": round(loss_aversion_ratio(), 3),
        "pfc_gate": pfc_gate_table(),
        "calibration_honest": calibration_accuracy(False),
        "calibration_inverted": calibration_accuracy(True),
        "partition": partition_divergence(),
        "cls_old_fraction": cls_interleaving_ratio(),
    }

    print("| Claim | Measurement | Expected |")
    print("|---|---|---|")
    print(f"| Loss aversion | |Δw(loss)| / |Δw(gain)| = {report['loss_aversion_ratio']} | ~2.25 |")
    gate = report["pfc_gate"]
    mono_conf = all(
        gate[i]["admit_prob"] <= gate[i + 3]["admit_prob"] for i in range(len(gate) - 3)
        if gate[i]["relevance"] == gate[i + 3]["relevance"]
    )
    mono_rel = all(
        gate[i]["admit_prob"] <= gate[i + 1]["admit_prob"]
        for i in range(len(gate) - 1) if gate[i]["confidence"] == gate[i + 1]["confidence"]
    )
    print(f"| PFC gate monotonic | confidence {mono_conf}, relevance {mono_rel} "
          f"| both true |")
    print(f"| Calibration | honest {report['calibration_honest']} vs "
          f"inverted {report['calibration_inverted']} | honest > inverted |")
    print(f"| Latent partition | mean |Δcos| = {report['partition']['mean_abs_cosine_delta']} | > 0 |")
    print(f"| CLS interleaving | old fraction = {report['cls_old_fraction']} | > 0 |")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
