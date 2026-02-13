"""
Prompt template design utilities.

Provides helpers for authoring prompt templates with double-brace variable
syntax (e.g. ``{{variable}}``) and optional model configuration. Templates
can be plain text strings or structured chat message lists.
"""

import re
from dataclasses import dataclass, field
from typing import Any

# Matches double-brace variables like {{name}} or {{ name }}
VARIABLE_PATTERN = re.compile(
    r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*)\s*\}\}"
)


@dataclass
class ModelConfig:
    """Model configuration to associate with a prompt version.

    Stores inference parameters such as model name, temperature, and max
    tokens alongside the prompt template for reproducibility.

    Args:
        model_name: Model identifier (e.g. ``"gpt-4"``, ``"claude-3-opus"``).
        temperature: Sampling temperature (0.0–2.0).
        max_tokens: Maximum tokens to generate.
        top_p: Nucleus sampling parameter (0.0–1.0).
        stop_sequences: Sequences that stop generation.
        extra_params: Provider-specific parameters.
    """

    model_name: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    stop_sequences: list[str] | None = None
    extra_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary, omitting ``None`` values and merging extra_params."""
        result: dict[str, Any] = {}
        if self.model_name is not None:
            result["model_name"] = self.model_name
        if self.temperature is not None:
            result["temperature"] = self.temperature
        if self.max_tokens is not None:
            result["max_tokens"] = self.max_tokens
        if self.top_p is not None:
            result["top_p"] = self.top_p
        if self.stop_sequences is not None:
            result["stop_sequences"] = self.stop_sequences
        result.update(self.extra_params)
        return result


@dataclass
class PromptTemplate:
    """A prompt template with variable placeholders and optional model config.

    Use ``{{variable}}`` syntax to mark dynamic content that will be
    substituted at runtime via :meth:`format`.

    Args:
        template: Text string or list of chat message dicts.
        model_config: Optional model configuration for this prompt.

    Examples::

        # Text template
        tpl = PromptTemplate("Summarize this article: {{article}}")
        print(tpl.variables)  # {'article'}
        print(tpl.format(article="MLflow 3.0 released ..."))

        # Chat template
        chat = PromptTemplate([
            {"role": "system", "content": "You are a {{style}} assistant."},
            {"role": "user", "content": "{{question}}"},
        ])
        messages = chat.format(style="helpful", question="What is MLflow?")
    """

    template: str | list[dict[str, Any]]
    model_config: ModelConfig | None = None

    @property
    def is_chat(self) -> bool:
        """Return ``True`` if this is a chat (multi-message) template."""
        return isinstance(self.template, list)

    @property
    def variables(self) -> set[str]:
        """Extract all ``{{variable}}`` names from the template."""
        if isinstance(self.template, str):
            text = self.template
        else:
            text = " ".join(msg.get("content", "") for msg in self.template)
        return set(VARIABLE_PATTERN.findall(text))

    def format(self, **kwargs: Any) -> str | list[dict[str, Any]]:
        """Substitute variables in the template.

        Args:
            **kwargs: Variable name to value mappings.

        Returns:
            Formatted string (text prompt) or list of message dicts (chat prompt).

        Raises:
            ValueError: If required variables are missing.
        """
        missing = self.variables - set(kwargs.keys())
        if missing:
            raise ValueError(f"Missing template variables: {missing}")

        if isinstance(self.template, str):
            return _substitute(self.template, kwargs)

        return [
            {
                "role": msg["role"],
                "content": _substitute(msg.get("content", ""), kwargs),
            }
            for msg in self.template
        ]

    def validate(self) -> list[str]:
        """Check template for common issues. Returns a list of warnings."""
        warnings: list[str] = []
        if not self.variables:
            warnings.append("Template has no variables — it will always produce the same output.")
        if self.is_chat:
            for i, msg in enumerate(self.template):
                if "role" not in msg:
                    warnings.append(f"Message at index {i} is missing 'role' key.")
                if "content" not in msg:
                    warnings.append(f"Message at index {i} is missing 'content' key.")
        return warnings


def _substitute(text: str, values: dict[str, Any]) -> str:
    """Replace ``{{key}}`` placeholders in *text* with values from *values*."""
    for key, value in values.items():
        replacement = str(value).replace("\\", "\\\\")
        text = re.sub(r"\{\{\s*" + re.escape(key) + r"\s*\}\}", replacement, text)
    return text
