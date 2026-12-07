"""Adam research plugin — heartbeat, time awareness, guarded internet research.

Detached from the COGNET core: the core only asks this plugin for prompt
fragments and, when a question is uncertain, for a verified research packet.

Safety model:
  * retrieval and fetching are done here (SSRF-safe, size/time bounded);
  * the free model only sees extracted quotes and returns claims mapped to them;
  * a packet needs two independent domains, otherwise it is stored as
    unverified and never presented as fact.
"""
from __future__ import annotations


import logging
import re
import os
import sys
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .clock import Clock                    # noqa: E402
from .config import load_config             # noqa: E402
from .heartbeat import Heartbeat            # noqa: E402
from .research.pipeline import research     # noqa: E402
from .research.store import FindingStore    # noqa: E402
from .curiosity import CuriosityQueue       # noqa: E402


class ResearchPlugin:
    name = "adam_research"

    def __init__(self, host):
        self.host = host
        self.cfg = load_config()
        self.clock = Clock(self.cfg["time"]["timezone"])
        self.store = FindingStore(self.cfg["storage"]["path"])
        self.queue = CuriosityQueue(
            self.cfg["storage"]["queue"],
            max_items=self.cfg["curiosity"]["max_queue"],
        )
        self.heartbeat = Heartbeat(self, self.cfg["heartbeat"])
        self.heartbeat.start()

    # ── hooks called by the core ────────────────────────────────────
    def before_prompt(self):
        fragments = []
        if self.cfg["time"]["in_prompt"]:
            fragments.append(self.clock.now_block())
            fragments.append(
                "If asked for the time or date, state the exact value above. "
                "Never claim to lack a clock."
            )
        return fragments

    def research(self, query):
        if not self.cfg["research"]["enabled"]:
            return None
        # Time/date questions are answered by the clock fragment, not the web.
        if re.search(r"\b(what time|what date|what day|current time|today|tonight|sekarang jam)\b",
                     query, re.I):
            return None
        packet = research(query, self.cfg, self.clock)
        if packet:
            self.store.save(packet)
            self.heartbeat.stats["research_calls"] += 1
        return packet

    def now_text(self):
        now = self.clock.now()
        return now.strftime("%A, %d %B %Y %H:%M %Z")

    def on_turn(self, user_text):
        self.clock.touch()

    def status(self):
        return {
            "beats": self.heartbeat.beats,
            "uptime": self.clock.uptime(),
            "queue": len(self.queue.items),
            "research_calls": self.heartbeat.stats["research_calls"],
            "last_beat": self.heartbeat.last_beat,
        }

    def close(self):
        self.heartbeat.stop()

    # ── heartbeat work ──────────────────────────────────────────────
    def tick(self):
        self._fill_queue()
        if not self.cfg["curiosity"]["enabled"]:
            return
        if self.heartbeat.budget_left() <= 0:
            return
        item = self.queue.pop()
        if not item:
            return
        log.info("[research] curious about: %s", item["topic"])
        packet = research(item["topic"], self.cfg, self.clock, background=True)
        if packet:
            self.store.save(packet)
            self.heartbeat.stats["curiosity_calls"] += 1

    def _fill_queue(self):
        if len(self.queue.items) >= self.queue.max_items:
            return
        agent = self.host.agent
        try:
            schemas = list(agent.semantic_memory.schemas.values())
        except Exception:
            return
        for schema in schemas:
            if schema.get("observed_count", 0) >= 2:
                continue
            topic = " ".join(schema.get("facts", [])).strip()
            # Skip internal markers and the agent's own traces.
            if (len(topic) < 15 or topic.startswith("[")
                    or "wm-gate" in topic or topic.lower().startswith("user said")):
                continue
            self.queue.add(topic[:120], reason="low_observation")


def _load_config_into_env(cfg):
    # Free models are reached through the OpenCode CLI, which has its own auth.
    if cfg["research"]["agent"].get("model"):
        os.environ.setdefault("ADAM_RESEARCH_MODEL", cfg["research"]["agent"]["model"])


def create_plugin(host):
    plugin = ResearchPlugin(host)
    _load_config_into_env(plugin.cfg)
    return plugin
