"""Persist research packets (summary + provenance, never raw page text)."""
from __future__ import annotations

import json
import os
import time


class FindingStore:
    def __init__(self, path: str):
        self.path = path

    def save(self, packet: dict):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        record = dict(packet)
        record.setdefault("created_at", time.time())
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def recent(self, limit: int = 5):
        try:
            with open(self.path, encoding="utf-8") as f:
                lines = f.readlines()[-limit:]
            return [json.loads(line) for line in lines if line.strip()]
        except Exception:
            return []
