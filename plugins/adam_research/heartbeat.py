"""Heartbeat: one cheap clock that drives periodic plugin work."""
from __future__ import annotations

import threading
import time
from collections import deque

import logging

log = logging.getLogger(__name__)


class Heartbeat:
    def __init__(self, plugin, cfg):
        self.plugin = plugin
        self.pulse = float(cfg.get("pulse_seconds", 15))
        self.tick_every = float(cfg.get("tick_seconds", 60))
        self.beats = 0
        self.last_beat = 0.0
        self.stats = {"research_calls": 0, "curiosity_calls": 0, "ticks": 0}
        self._calls = deque()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="adam-research-heartbeat")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _loop(self):
        last_tick = 0.0
        while not self._stop.wait(self.pulse):
            self.beats += 1
            self.last_beat = time.time()
            now = time.monotonic()
            if now - last_tick >= self.tick_every:
                last_tick = now
                self.stats["ticks"] += 1
                try:
                    self.plugin.tick()
                except Exception:
                    log.debug("[research] heartbeat tick failed", exc_info=True)

    def budget_left(self):
        now = time.time()
        while self._calls and now - self._calls[0] > 3600:
            self._calls.popleft()
        limit = self.plugin.cfg["research"]["budget"].get("curiosity_per_hour", 3)
        return max(0, limit - len(self._calls))

    def note_call(self):
        self._calls.append(time.time())
