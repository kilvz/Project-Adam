from __future__ import annotations

import os
from pathlib import Path

import yaml

DEFAULTS = {
    "time": {"timezone": "Asia/Jakarta", "in_prompt": True, "format": "24h"},
    "heartbeat": {"pulse_seconds": 15, "tick_seconds": 60},
    "research": {
        "enabled": True,
        "agent": {
            "model": "opencode/deepseek-v4.1-flash-free",
            "fallback_models": [
                "opencode/tinsel-alpha-free",
                "opencode/flint-40b-free",
                "opencode/big-pickle",
            ],
            "timeout": 60,
            "max_pages": 3,
            "command": "opencode",
        },
        "retrieval": {
            "wikipedia": True,
            "ddg": True,
            "searxng_url": "",
            "timeout": 10,
        },
        "policy": {
            "verified_min_domains": 2,
            "block_private_ips": True,
            "max_page_bytes": 2_000_000,
            "max_quotes": 12,
            "max_summary_chars": 1200,
        },
        "budget": {"per_hour": 6, "curiosity_per_hour": 3},
    },
    "curiosity": {"enabled": True, "max_queue": 20},
    "storage": {
        "path": os.path.expanduser("~/.local/share/adam/research/findings.jsonl"),
        "queue": os.path.expanduser("~/.local/share/adam/research/queue.json"),
    },
}


def _deep_merge(base, override):
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | None = None):
    base = Path(__file__).resolve().parent
    cfg_path = Path(path) if path else base / "config.yaml"
    user = {}
    if cfg_path.exists():
        user = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg = _deep_merge(DEFAULTS, user)
    for key in ("path", "queue"):
        cfg["storage"][key] = os.path.expanduser(cfg["storage"][key])
    return cfg
