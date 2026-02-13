"""
Application settings for prompt management workflows.

Loads configuration from a YAML file or provides sensible defaults.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class PromptSettings:
    """Settings that control the prompt management workflow.

    Args:
        tracking_uri: MLflow tracking server URI.
        prompt_name: Name of the prompt to register / manage.
        template: Prompt template text or chat messages.
        commit_message: Commit message for the version.
        tags: Version-level metadata tags.
        model_config: Model configuration dict.
        aliases: Mapping of alias name to version number.
        cache_ttl_seconds: Cache TTL when loading prompts.
    """

    tracking_uri: str = "http://localhost:5000"
    prompt_name: str = "example_prompt"
    template: str | list[dict[str, Any]] = "You are a helpful {{style}} assistant. Answer: {{question}}"
    commit_message: str | None = None
    tags: dict[str, str] = field(default_factory=dict)
    model_config: dict[str, Any] | None = None
    aliases: dict[str, int] = field(default_factory=dict)
    cache_ttl_seconds: float | None = None


def load_settings(config_path: str | Path | None = None) -> PromptSettings:
    """Load settings from a YAML file, falling back to defaults.

    Args:
        config_path: Path to a YAML configuration file. If ``None``, returns
            default settings.

    Returns:
        A :class:`PromptSettings` instance.
    """
    if config_path is None:
        logger.info("No config file specified, using defaults")
        return PromptSettings()

    path = Path(config_path)
    if not path.exists():
        logger.warning("Config file %s not found, using defaults", path)
        return PromptSettings()

    try:
        import yaml
    except ImportError:
        logger.warning("PyYAML not installed — cannot load YAML config, using defaults")
        return PromptSettings()

    logger.info("Loading settings from %s", path)
    with open(path) as f:
        data = yaml.safe_load(f) or {}

    return PromptSettings(
        tracking_uri=data.get("tracking_uri", PromptSettings.tracking_uri),
        prompt_name=data.get("prompt_name", PromptSettings.prompt_name),
        template=data.get("template", PromptSettings.template),
        commit_message=data.get("commit_message"),
        tags=data.get("tags", {}),
        model_config=data.get("model_config"),
        aliases=data.get("aliases", {}),
        cache_ttl_seconds=data.get("cache_ttl_seconds"),
    )
