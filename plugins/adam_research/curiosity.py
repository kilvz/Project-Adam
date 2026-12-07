"""Bounded queue of things Adam is curious about."""
from __future__ import annotations

import json
import os
import time


class CuriosityQueue:
    def __init__(self, path: str, max_items: int = 20):
        self.path = path
        self.max_items = max_items
        self.items = self._load()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.items[-self.max_items:], f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    def add(self, topic: str, reason: str = "", score: float = 1.0):
        topic = (topic or "").strip()
        if not topic:
            return False
        if any(item["topic"].lower() == topic.lower() for item in self.items):
            return False
        self.items.append({
            "topic": topic[:200],
            "reason": reason,
            "score": float(score),
            "created_at": time.time(),
        })
        self.items = sorted(self.items, key=lambda x: x["score"], reverse=True)[: self.max_items]
        self._save()
        return True

    def pop(self):
        if not self.items:
            return None
        item = self.items.pop(0)
        self._save()
        return item
