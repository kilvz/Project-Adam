"""Minimal plugin host.

Plugins live outside ``project_adam`` and are loaded by path. The core only
exposes four hooks; if no plugin is configured, behaviour is unchanged:

    before_prompt() -> list[str]   fragments appended to the system prompt
    research(query) -> dict|None   guarded research packet
    on_turn(user_text)             activity / telemetry
    status() -> dict               merged into /health
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def _load_module(spec: str):
    path = Path(spec).expanduser()
    if path.is_dir():
        parent = str(path.parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        return importlib.import_module(path.name)
    if path.is_file():
        name = f"adam_plugin_{path.stem}"
        mod_spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[name] = module
        mod_spec.loader.exec_module(module)
        return module
    return importlib.import_module(spec)


class PluginHost:
    def __init__(self, agent, paths=None):
        self.agent = agent
        self.plugins = []
        for spec in paths or []:
            try:
                module = _load_module(spec)
                factory = getattr(module, "create_plugin", None)
                if factory is None:
                    logger.warning("plugin %s has no create_plugin()", spec)
                    continue
                self.plugins.append(factory(self))
                logger.info("plugin loaded: %s", spec)
            except Exception:
                logger.warning("plugin failed to load: %s", spec, exc_info=True)

    def before_prompt(self):
        fragments = []
        for plugin in self.plugins:
            try:
                fragments.extend(plugin.before_prompt() or [])
            except Exception:
                logger.debug("plugin before_prompt failed", exc_info=True)
        return fragments

    def research(self, query):
        for plugin in self.plugins:
            try:
                packet = plugin.research(query)
                if packet:
                    return packet
            except Exception:
                logger.debug("plugin research failed", exc_info=True)
        return None

    def now_text(self):
        for plugin in self.plugins:
            try:
                if hasattr(plugin, "now_text"):
                    return plugin.now_text()
            except Exception:
                continue
        return None

    def on_turn(self, user_text):
        for plugin in self.plugins:
            try:
                plugin.on_turn(user_text)
            except Exception:
                logger.debug("plugin on_turn failed", exc_info=True)

    def status(self):
        out = {}
        for plugin in self.plugins:
            try:
                out[getattr(plugin, "name", plugin.__class__.__name__)] = plugin.status()
            except Exception:
                out[getattr(plugin, "name", "plugin")] = {"error": True}
        return out

    def close(self):
        for plugin in self.plugins:
            try:
                plugin.close()
            except Exception:
                pass
