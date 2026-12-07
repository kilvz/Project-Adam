"""Ask an OpenCode free model to summarise quotes under a strict contract."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
SANDBOX = PLUGIN_ROOT / "sandbox"

PROMPT = """You are a research reader. Use ONLY the numbered quotes below.
Write a neutral summary of at most {max_chars} characters.
Return ONE JSON object, no markdown:
{{"summary": "...",
  "claims": [{{"text": "...", "source_ids": ["s1"], "quote": "exact span from that source"}}]}}
Rules:
- Every claim must be supported by a quote that appears verbatim in the numbered quotes.
- Do not add outside knowledge. Do not invent URLs.
- If the quotes do not answer the question, return {{"summary": "", "claims": []}}.

Question: {question}

Quotes:
{quotes}
"""


def _format_quotes(quotes):
    lines = []
    for q in quotes:
        lines.append(f"[{q['source_id']}] {q['text']}")
    return "\n\n".join(lines)


def _extract_json(text: str):
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            candidate = text[start:end + 1]
    if not candidate:
        return None
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def _parse_events(stdout: str):
    chunks = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        part = event.get("part") or {}
        if event.get("type") == "text" and part.get("text"):
            chunks.append(part["text"])
    return "".join(chunks)


def summarize(question, quotes, cfg, runner=None):
    if not quotes:
        return None
    acfg = cfg["research"]["agent"]
    max_chars = cfg["research"]["policy"].get("max_summary_chars", 1200)
    prompt = PROMPT.format(question=question, quotes=_format_quotes(quotes),
                           max_chars=max_chars)

    if runner is not None:
        raw = runner(prompt)
        return _extract_json(raw) if isinstance(raw, str) else raw

    binary = shutil.which(acfg.get("command", "opencode"))
    if not binary:
        return None
    models = [acfg.get("model")] + list(acfg.get("fallback_models") or [])
    for model in filter(None, models):
        cmd = [binary, "run", "--model", model, "--agent", "researcher",
               "--format", "json", "--archived", "--title", "adam-research", prompt]
        try:
            proc = subprocess.run(
                cmd, cwd=str(SANDBOX), capture_output=True, text=True,
                timeout=acfg.get("timeout", 60),
                env={**os.environ, "OPENCODE_DISABLE_EMBEDDED_WEB_UI": "1"},
            )
        except subprocess.TimeoutExpired:
            continue
        except Exception:
            continue
        raw = _parse_events(proc.stdout)
        parsed = _extract_json(raw)
        if parsed and (parsed.get("summary") or parsed.get("claims")):
            return parsed
    return None
