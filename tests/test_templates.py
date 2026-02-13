"""Tests for the local PromptTemplate class (no MLflow server required)."""

import pytest

from src.prompts.templates import ModelConfig, PromptTemplate


class TestPromptTemplate:
    def test_text_variables(self):
        tpl = PromptTemplate("Hello {{name}}, welcome to {{place}}!")
        assert tpl.variables == {"name", "place"}

    def test_text_format(self):
        tpl = PromptTemplate("Hello {{name}}!")
        assert tpl.format(name="Alice") == "Hello Alice!"

    def test_chat_variables(self):
        tpl = PromptTemplate([
            {"role": "system", "content": "You are a {{style}} assistant."},
            {"role": "user", "content": "{{question}}"},
        ])
        assert tpl.variables == {"style", "question"}
        assert tpl.is_chat is True

    def test_chat_format(self):
        tpl = PromptTemplate([
            {"role": "system", "content": "Style: {{style}}"},
            {"role": "user", "content": "{{question}}"},
        ])
        result = tpl.format(style="helpful", question="What is MLflow?")
        assert result == [
            {"role": "system", "content": "Style: helpful"},
            {"role": "user", "content": "What is MLflow?"},
        ]

    def test_missing_variable_raises(self):
        tpl = PromptTemplate("Hello {{name}} from {{place}}!")
        with pytest.raises(ValueError, match="Missing template variables"):
            tpl.format(name="Alice")

    def test_no_variables_warning(self):
        tpl = PromptTemplate("Static prompt with no variables.")
        warnings = tpl.validate()
        assert any("no variables" in w for w in warnings)

    def test_missing_role_warning(self):
        tpl = PromptTemplate([{"content": "Hello"}])
        warnings = tpl.validate()
        assert any("missing 'role'" in w for w in warnings)

    def test_is_chat_false_for_text(self):
        tpl = PromptTemplate("Just a text prompt.")
        assert tpl.is_chat is False


class TestModelConfig:
    def test_to_dict_omits_none(self):
        config = ModelConfig(model_name="gpt-4", temperature=0.7)
        d = config.to_dict()
        assert d == {"model_name": "gpt-4", "temperature": 0.7}
        assert "max_tokens" not in d

    def test_to_dict_merges_extra_params(self):
        config = ModelConfig(
            model_name="claude-3",
            extra_params={"anthropic_version": "2024-01-01"},
        )
        d = config.to_dict()
        assert d["model_name"] == "claude-3"
        assert d["anthropic_version"] == "2024-01-01"
