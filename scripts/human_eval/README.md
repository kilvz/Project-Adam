# Human evaluation protocol

The code can measure mechanisms; it cannot decide whether the output feels
coherent, in-character, or helpful. This kit collects those judgements.

## Design

- **Blind, randomised**: responses carry anonymous IDs; raters do not see which
  configuration produced them.
- **Within-subject**: each rater scores every response once.
- **Minimum**: 5 raters × 20 prompts is enough for a directional read; 10×40
  if you intend to publish.
- **Dimensions** (1–5): coherence, persona consistency, helpfulness, and a
  binary "would talk again".
- **Controls**: include 5 prompts whose answers are known-good (curated) and 5
  known-bad (deliberately degenerate) to check rater calibration.

## Hosting for participants

The REST API is ready for a web front end:

- `POST /chat` with `{"message": ..., "user_id": "participant-42"}` — each id
  gets its own profile, adapter and latent partition in the same process.
- CORS is enabled; restrict `allow_origins` before public deployment.
- Log each `(participant_id, message, reply)` pair so ratings can be tied back
  to responses.

## Steps

```bash
# 1. generate responses (needs a configured model)
PYTHONPATH=src python scripts/human_eval/collect.py \
    --scenarios scripts/human_eval/scenarios.jsonl \
    --out ratings/responses.jsonl --runs 1

# 2. hand out responses.jsonl + rate_template.csv to raters

# 3. score the filled CSV
python scripts/human_eval/score.py \
    --ratings ratings/ratings.csv --out ratings/report.md
```

## What this does and does not establish

- It establishes whether *people* prefer one configuration over another on the
  stated dimensions.
- It does not establish consciousness, sentience, or general intelligence.
- Report inter-rater agreement (Krippendorff's alpha) alongside means; the
  scorer prints it.
- Do not publish ratings collected from the authors only.

## Ethics

Tell raters what the system is. Do not collect personal data beyond the ratings.
The scenarios include emotionally loaded prompts; allow raters to skip any item.
