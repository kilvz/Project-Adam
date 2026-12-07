# Research plugin (heartbeat, time, guarded web)

Detached from COGNET: `plugins/adam_research` is loaded by path and talks to the
core through four hooks. With `plugins: []`, Adam behaves exactly as before.

## Hooks

| Hook | Purpose |
|---|---|
| `before_prompt()` | returns the authoritative time block + research directive |
| `research(query)` | guarded research packet (summary + claims + sources) |
| `on_turn(text)` | activity clock |
| `status()` | plugin vitals |

Core touchpoints: `src/project_adam/plugins.py`, one call in `agent.chat`, one in
the API (`POST /research`). No reward/TD/SFL/EFE/memory code is touched.

## Free models

Free models are only usable through the OpenCode client, not raw HTTP. The
plugin shells out to:

```
opencode run --model opencode/deepseek-v4.1-flash-free \
  --agent researcher --format json --archived "<prompt>"
```

Fallbacks (verified to exist in the current free list):
`opencode/tinsel-alpha-free`, `opencode/flint-40b-free`, `opencode/big-pickle`. The
`researcher` agent is defined in `sandbox/.opencode/agent/researcher.md` with
all tools disabled; it only reads the quotes in its prompt.

## Research pipeline

```
question -> clean query
  -> Wikipedia API (search + extracts)
  -> Bing HTML (titles + snippets; DDG is blocked here by TLS)
  -> external links from the Wikipedia page
  -> score: title relevance + trusted domain, one page per domain
  -> quotes (80-1500 chars)
  -> free-model summarizer (quotes only, JSON contract)
  -> verify: every claim's quote must exist in its source; 2 independent domains
  -> packet or "no reliable finding"
```

- **2 domains mandatory** for `verified: true`.
- Summary + sources are stored in `~/.local/share/adam/research/findings.jsonl`.
- Raw page text is never stored.
- Telegram never shows the source line; sources are internal.

## Heartbeat and time

- Pulse 15 s, tick 60 s; the plugin runs its own daemon thread.
- Every 60 s it can drain one curiosity item (max 3/hour), sourced from semantic
  schemas with `observed_count < 2`.
- Time block: `Current time: Mon 2026-12-07 21:50 WIB …` plus a direct-answer
  directive. If the persona model still role-plays not having a clock, the
  agent answers explicit time/date questions from the machine clock.

## Usage

```bash
# API
curl -s localhost:8765/research -H 'content-type: application/json' \
  -d '{"query":"what is the capital of France"}'

# Telegram
/research what is the capital of France
```

## Limits

- Free-model quota is finite; every call is a full `opencode run` (~5k input
  tokens of agent prompt).
- DDG is not reachable here (TLS hostname mismatch); Bing and Wikipedia are.
- Britannica pages are JS/paywalled, so only their search snippet is quotable.
- Synchronous research is capped at 60 s by configuration.
- The 2-domain rule will reject many true single-source answers by design.
