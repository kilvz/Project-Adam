"""Plugin host tests (dummy plugin, no network)."""
import textwrap

from project_adam.plugins import PluginHost


class FakeAgent:
    pass


def test_plugin_host_loads_and_calls(tmp_path):
    plugin_dir = tmp_path / "dummy_plugin"
    plugin_dir.mkdir()
    (plugin_dir / "__init__.py").write_text(textwrap.dedent("""
        class Plugin:
            name = "dummy"
            def before_prompt(self): return ["Now: test"]
            def research(self, query): return {"summary": "found " + query}
            def on_turn(self, text): self.last = text
            def status(self): return {"ok": True}
            def close(self): pass

        def create_plugin(host):
            return Plugin()
    """), encoding="utf-8")

    host = PluginHost(FakeAgent(), [str(plugin_dir)])
    assert host.before_prompt() == ["Now: test"]
    assert host.research("x")["summary"] == "found x"
    host.on_turn("hi")
    assert host.status()["dummy"]["ok"] is True


def test_plugin_host_empty_is_noop():
    host = PluginHost(FakeAgent(), [])
    assert host.before_prompt() == []
    assert host.research("x") is None
    assert host.status() == {}
