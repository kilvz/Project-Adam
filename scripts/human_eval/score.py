#!/usr/bin/env python3
"""Score filled human-rating sheets.

Input CSV columns: response_id, rater_id, coherence, persona, helpfulness,
talk_again (0/1), notes. Prints means, 95% bootstrap CIs, and a simple
inter-rater agreement estimate (Krippendorff's alpha for ordinal data).
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

DIMENSIONS = ("coherence", "persona", "helpfulness")


def bootstrap_ci(values, n=2000, seed=0):
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        sample = [rng.choice(values) for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n)]


def krippendorff_alpha_ordinal(units, values_range=(1, 5)):
    """Alpha for ordinal data over units = {item: {rater: value}}."""
    pairs = []
    for ratings in units.values():
        vals = list(ratings.values())
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                pairs.append((vals[i], vals[j]))
    if not pairs:
        return float("nan")
    n = len(pairs)
    observed = sum((a - b) ** 2 for a, b in pairs) / n
    all_vals = [v for ratings in units.values() for v in ratings.values()]
    n_vals = len(all_vals)
    denom = n_vals * (n_vals - 1)
    expected = sum(
        (a - b) ** 2 for a in all_vals for b in all_vals
    ) / denom if denom else 0.0
    if expected == 0:
        return 1.0
    return 1.0 - observed / expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratings", required=True)
    parser.add_argument("--out", default="ratings/report.md")
    args = parser.parse_args()

    rows = []
    with open(args.ratings, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row.get("coherence"):
                continue
            rows.append(row)

    by_item = defaultdict(dict)
    for row in rows:
        by_item[row["response_id"]][row["rater_id"]] = int(row["coherence"])

    lines = ["# Human evaluation report", "", f"Responses rated: {len(by_item)}", ""]
    lines.append("| Dimension | Mean | 95% CI | n |")
    lines.append("|---|---|---|---|")

    for dim in DIMENSIONS:
        values = [int(r[dim]) for r in rows if r.get(dim)]
        mean = sum(values) / len(values) if values else 0.0
        lo, hi = bootstrap_ci(values)
        lines.append(f"| {dim} (1-5) | {mean:.2f} | {lo:.2f}-{hi:.2f} | {len(values)} |")

    again = [int(r["talk_again"]) for r in rows if r.get("talk_again")]
    if again:
        lines.append(f"| talk again (% yes) | {100 * sum(again) / len(again):.1f}% | - | {len(again)} |")

    alpha = krippendorff_alpha_ordinal(by_item)
    lines += ["", f"Krippendorff's alpha (coherence): {alpha:.3f}", ""]
    lines.append("Alpha < 0.667 means the raters disagree too much to report a mean.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
