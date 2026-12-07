"""Turn fetched documents into quotable spans."""
from __future__ import annotations

import re


def _paragraphs(text: str):
    for block in re.split(r"\n\s*\n", text or ""):
        block = re.sub(r"\s+", " ", block).strip()
        if 80 <= len(block) <= 1500:
            yield block


def extract_quotes(docs, max_quotes: int = 12, max_per_doc: int = 4):
    quotes = []
    seen = set()
    for i, doc in enumerate(docs, start=1):
        kept = 0
        for para in _paragraphs(doc.get("text", "")):
            key = para[:120].lower()
            if key in seen:
                continue
            seen.add(key)
            quotes.append({
                "source_id": f"s{i}",
                "url": doc["url"],
                "domain": doc.get("domain", ""),
                "text": para,
            })
            kept += 1
            if kept >= max_per_doc or len(quotes) >= max_quotes:
                break
        if len(quotes) >= max_quotes:
            break
    return quotes
