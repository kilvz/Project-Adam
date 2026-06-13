import pytest
from project_adam.persona_manager import PersonaManager, _get_persona_tier


class TestPersonaManagerList:
    def test_list_empty_dir(self, tmp_path):
        pm = PersonaManager(persona_dir=tmp_path)
        assert pm.list_personas() == []

    def test_list_finds_md_files(self, tmp_path):
        (tmp_path / "alice.md").write_text("# Persona: Alice\n")
        (tmp_path / "bob.md").write_text("# Persona: Bob\n")
        pm = PersonaManager(persona_dir=tmp_path)
        names = pm.list_personas()
        assert "alice" in names
        assert "bob" in names

    def test_list_finds_synthesized_subdir(self, tmp_path):
        sub = tmp_path / "charlie"
        sub.mkdir()
        (sub / "synthesized.md").write_text("# Persona: Charlie\n")
        pm = PersonaManager(persona_dir=tmp_path)
        assert "charlie" in pm.list_personas()

    def test_list_ignores_non_md(self, tmp_path):
        (tmp_path / "notes.txt").write_text("not a persona")
        pm = PersonaManager(persona_dir=tmp_path)
        assert pm.list_personas() == []

    def test_list_sorts(self, tmp_path):
        for name in ["zara", "alice", "bob"]:
            (tmp_path / f"{name}.md").write_text(f"# Persona: {name}\n")
        pm = PersonaManager(persona_dir=tmp_path)
        assert pm.list_personas() == sorted(["alice", "bob", "zara"])


class TestPersonaManagerInfo:
    def test_get_info_nonexistent(self):
        pm = PersonaManager(persona_dir="/nonexistent")
        info = pm.get_persona_info("ghost")
        assert info["found"] is False

    def test_get_info_existing(self, tmp_path):
        content = (
            "# Persona: Test\n\n"
            "### 0. Core Essence\n\n"
            "- **Identity**: test\n\n"
            "#### Behavioral Rules\n\n"
            "1. If user says hello -> Then greet back\n"
            "2. If user asks about weather -> Then answer\n\n"
            "#### Opening phrases\n\n"
            "- Hello there\n"
            "- Hi!\n\n"
            "#### Closing phrases\n\n"
            "- Goodbye\n"
            "- See you\n"
        )
        (tmp_path / "test.md").write_text(content)
        pm = PersonaManager(persona_dir=tmp_path)
        info = pm.get_persona_info("test")
        assert info["found"] is True
        assert info["name"] == "test"

    def test_get_info_subdir(self, tmp_path):
        sub = tmp_path / "mypersona"
        sub.mkdir()
        (sub / "synthesized.md").write_text("# Persona: MyPersona\n\n### 0. Essence\n- test\n")
        pm = PersonaManager(persona_dir=tmp_path)
        info = pm.get_persona_info("mypersona")
        assert info["found"] is True


class TestPersonaManagerLoad:
    def test_load_existing(self, tmp_path):
        (tmp_path / "alice.md").write_text("# Persona: Alice\n\n### 0. Core Essence\n- test\n")
        pm = PersonaManager(persona_dir=tmp_path)
        p = pm.load_persona("alice")
        assert p is not None

    def test_load_nonexistent_raises(self):
        pm = PersonaManager(persona_dir="/nonexistent")
        with pytest.raises(FileNotFoundError):
            pm.load_persona("ghost")


class TestGetPersonaTier:
    class FakeAgent:
        def __init__(self, model_name):
            self.model_name = model_name

    def test_tier_large_by_default(self):
        assert _get_persona_tier(self.FakeAgent(None))["max_rules"] == 20

    def test_tier_small_for_0_5b(self):
        tier = _get_persona_tier(self.FakeAgent("Qwen2.5-0.5B"))
        assert tier["max_rules"] == 5

    def test_tier_medium_for_1_5b(self):
        tier = _get_persona_tier(self.FakeAgent("Qwen2.5-1.5B"))
        assert tier["max_rules"] == 10

    def test_tier_large_for_3b(self):
        tier = _get_persona_tier(self.FakeAgent("Qwen2.5-3B"))
        assert tier["max_rules"] == 20
