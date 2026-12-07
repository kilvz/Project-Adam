"""Persona emergence from interaction style."""
import types

from project_adam.persona import Persona
from project_adam.style import StyleProfiler


def test_style_profiler_distinguishes_registers():
    terse = StyleProfiler()
    for _ in range(20):
        terse.observe("lol yeah")
    verbose = StyleProfiler()
    for _ in range(20):
        verbose.observe(
            "Please explain, in a detailed and formal manner, how the memory "
            "consolidation process works across several sessions, including the "
            "interaction between episodic replay, semantic abstraction, and the "
            "sleep-like offline phase that follows a long conversation."
        )

    assert "short" in terse.describe()
    assert "casual" in terse.describe()
    assert "long" in verbose.describe()
    assert terse.describe() != verbose.describe()
    assert "terse and direct" in terse.describe_long()


def test_voice_note_and_learned_overlay_reach_the_prompt(tmp_path):
    persona = Persona()
    profile = {"name": "Tester", "interaction_count": 3,
               "voice_note": "This person writes short, casual messages."}
    user_prompt = persona.build_user_prompt(profile)
    assert "short, casual" in user_prompt

    overlay = tmp_path / "persona_learned.md"
    overlay.write_text(
        "# Learned persona\n_updated now_\n\n- Keep replies compact.\n- Avoid lists.\n",
        encoding="utf-8",
    )
    persona.load_learned(overlay)
    system = persona.build_system_prompt(profile)
    assert "Keep replies compact" in system
    assert "Voice learned from conversations" in system


def _bare_agent():
    from project_adam.agent import CognitiveAgent

    agent = object.__new__(CognitiveAgent)
    agent.persona = Persona()
    agent.style_global = StyleProfiler()
    agent._style_save_counter = 0
    agent.current_profile = {"name": "Tester"}
    agent.backend = "local"
    agent.episodic_memory = types.SimpleNamespace(episodes=[])
    return agent


def test_agent_evolves_persona_every_thirty_turns():
    agent = _bare_agent()
    for _ in range(29):
        agent._observe_style("short question?")
    from project_adam.config import get_memory_dir
    assert not (get_memory_dir() / "persona_learned.md").exists()

    agent._observe_style("short question?")
    path = get_memory_dir() / "persona_learned.md"
    assert path.exists()
    assert "Learned persona" in path.read_text(encoding="utf-8")
    assert agent.persona.learned
    assert agent.current_profile["voice_note"]
