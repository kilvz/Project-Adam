#!/usr/bin/env python3
"""Generate blinded responses for human rating.

Reads scenarios (JSONL), asks the configured agent for one reply per scenario,
and writes `responses.jsonl` with anonymous IDs plus a blank rating template.
"""
from __future__ import annotations

import argparse
import json
import random
import uuid
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default="scripts/human_eval/scenarios.jsonl")
    parser.add_argument("--out", default="ratings/responses.jsonl")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    scenarios = [
        json.loads(line) for line in Path(args.scenarios).read_text().splitlines() if line.strip()
    ]
    rng = random.Random(args.seed)

    from project_adam import CognitiveAgent

    agent = CognitiveAgent()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    responses = []
    for scenario in scenarios:
        for run in range(args.runs):
            reply = agent.chat(scenario["prompt"])
            responses.append({
                "response_id": uuid.uuid4().hex[:10],
                "scenario_id": scenario["id"],
                "control": scenario.get("control", ""),
                "run": run,
                "prompt": scenario["prompt"],
                "response": reply,
            })

    rng.shuffle(responses)
    with out_path.open("w", encoding="utf-8") as f:
        for item in responses:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    template = out_path.parent / "rate_template.csv"
    with template.open("w", encoding="utf-8") as f:
        f.write("response_id,rater_id,coherence,persona,helpfulness,talk_again,notes\n")
        for item in responses:
            f.write(f"{item['response_id']},, , , , ,\n")

    print(f"wrote {len(responses)} responses -> {out_path}")
    print(f"blank rating sheet -> {template}")


if __name__ == "__main__":
    main()
