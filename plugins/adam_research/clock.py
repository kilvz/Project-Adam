"""Wall clock + monotonic uptime + prompt-safe time block."""
from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo


class Clock:
    def __init__(self, timezone: str = "Asia/Jakarta"):
        try:
            self.tz = ZoneInfo(timezone)
        except Exception:
            self.tz = ZoneInfo("UTC")
        self.started = time.monotonic()
        self.last_user_activity = time.monotonic()

    def now(self) -> datetime:
        return datetime.now(self.tz)

    def uptime(self) -> float:
        return time.monotonic() - self.started

    def idle_seconds(self) -> float:
        return time.monotonic() - self.last_user_activity

    def touch(self):
        self.last_user_activity = time.monotonic()

    def now_block(self) -> str:
        now = self.now()
        idle = self.idle_seconds()
        if idle < 90:
            idle_s = "just now"
        elif idle < 3600:
            idle_s = f"{int(idle // 60)}m ago"
        else:
            idle_s = f"{int(idle // 3600)}h ago"
        return (
            f"Current time: {now.strftime('%a %Y-%m-%d %H:%M')} {now.tzname() or ''} "
            f"(use this exact value for time/date questions) · last spoke {idle_s}"
        ).strip()
