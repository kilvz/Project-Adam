from pathlib import Path
from project_adam.persona import Persona


class TestPersonaToDict:
    def test_to_dict_basic(self, tmp_path):
        content = (
            "# Persona: Test\n\n"
            "### 0. Core Essence\n\n"
            "- **Identity**: A helpful assistant\n\n"
            "### 1. Biographical Foundation\n\n"
            "Some bio text here.\n\n"
            "#### Behavioral Rules\n\n"
            "1. If user says hello -> Then greet back\n\n"
            "#### Opening phrases\n\n"
            "- Hello there\n"
            "- Hi\n\n"
            "#### Closing phrases\n\n"
            "- Goodbye\n"
        )
        p = Path(tmp_path / "test.md")
        p.write_text(content)
        persona = Persona(path=p)
        d = persona.to_dict()
        assert d is not None
        assert isinstance(d, dict)

    def test_to_dict_contains_essence(self, tmp_path):
        content = "# Persona: Test\n\n### 0. Core Essence\n\n- **Identity**: test\n\n"
        p = Path(tmp_path / "test.md")
        p.write_text(content)
        persona = Persona(path=p)
        d = persona.to_dict()
        assert any("essence" in str(v).lower() or "identity" in str(v).lower()
                   for k, v in d.items() if isinstance(v, str))

    def test_to_dict_contains_sections(self, tmp_path):
        content = (
            "# Persona: Test\n\n"
            "### 0. Core Essence\n\n- test\n\n"
            "### 1. Background\n\nmore text\n\n"
            "### 2. Voice\n\neven more\n"
        )
        p = Path(tmp_path / "test.md")
        p.write_text(content)
        persona = Persona(path=p)
        d = persona.to_dict()
        assert len(d) >= 2

    def test_to_dict_empty_persona(self, tmp_path):
        p = Path(tmp_path / "empty.md")
        p.write_text("")
        persona = Persona(path=p)
        d = persona.to_dict()
        assert isinstance(d, dict)


class TestPersonaSelectWeightedRules:
    def test_select_weighted_rules_uses_weights(self, tmp_path):
        content = (
            "# Persona: Test\n\n"
            "#### Behavioral Rules\n\n"
            "1. If user says hello → Then greet\n"
            "2. If user asks for help → Then help\n"
            "3. If user is sad → Then comfort\n"
        )
        p = Path(tmp_path / "test.md")
        p.write_text(content)
        persona = Persona(path=p)
        rules = persona.select_weighted_rules(k=2, rule_weights={"hello": 3.0, "sad": 1.0})
        assert len(rules) <= 2

    def test_select_weighted_rules_no_weights(self, tmp_path):
        content = (
            "# Persona: Test\n\n"
            "#### Behavioral Rules\n\n"
            "1. If user says hello → Then greet\n"
        )
        p = Path(tmp_path / "test.md")
        p.write_text(content)
        persona = Persona(path=p)
        rules = persona.select_weighted_rules(k=5)
        assert len(rules) == 1

    def test_select_weighted_rules_empty(self, tmp_path):
        p = Path(tmp_path / "test.md")
        p.write_text("# Persona: Test\n")
        persona = Persona(path=p)
        assert persona.select_weighted_rules() == []


class TestPersonaBuildUserPrompt:
    def test_build_user_prompt_with_profile(self, tmp_path):
        content = "# Persona: Test\n\n### 0. Core Essence\n\n- test\n"
        p = Path(tmp_path / "test.md")
        p.write_text(content)
        persona = Persona(path=p)
        prompt = persona.build_user_prompt({"name": "Alice", "interaction_count": 5})
        assert "Alice" in prompt
        assert isinstance(prompt, str)

    def test_build_user_prompt_no_profile(self, tmp_path):
        p = Path(tmp_path / "test.md")
        p.write_text("# Persona: Test\n")
        persona = Persona(path=p)
        prompt = persona.build_user_prompt(None)
        assert isinstance(prompt, str)


class TestPersonaLanguagePatterns:
    def test_language_patterns_extracted(self, tmp_path):
        content = (
            "# Persona: Test\n\n"
            "#### Opening phrases\n\n"
            "- Hello\n- How are you\n\n"
            "#### Closing phrases\n\n"
            "- Goodbye\n"
        )
        p = Path(tmp_path / "test.md")
        p.write_text(content)
        persona = Persona(path=p)
        assert len(persona.opening_phrases) >= 2
        assert len(persona.closing_phrases) >= 1
