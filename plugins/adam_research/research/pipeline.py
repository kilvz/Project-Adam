"""Research pipeline: retrieve -> extract -> free-model summary -> verify."""
from __future__ import annotations

import time

from .agent import summarize
from .extract import extract_quotes
from .retrieve import retrieve
from .verify import verify_packet


def research(query: str, cfg, clock, background: bool = False, runner=None):
    started = time.time()
    max_pages = cfg["research"]["agent"].get("max_pages", 3)
    docs = retrieve(query, cfg, max_pages=max_pages)
    if not docs:
        return None
    quotes = extract_quotes(docs, max_quotes=cfg["research"]["policy"].get("max_quotes", 12))
    if not quotes:
        return None

    parsed = summarize(query, quotes, cfg, runner=runner)
    packet = verify_packet(query, parsed, quotes, cfg)
    if not packet.get("summary"):
        return None
    packet.update({
        "latency_s": round(time.time() - started, 2),
        "background": background,
        "mode": "agent" if parsed else "extractive",
    })
    clock.touch()
    return packet
