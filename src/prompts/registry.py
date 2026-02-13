"""
Prompt registry operations.

Wraps MLflow's ``mlflow.genai`` prompt APIs for registering, loading,
aliasing, and searching prompts in the MLflow Prompt Registry.
"""

import logging
from typing import Any

import mlflow.genai

logger = logging.getLogger(__name__)


def register_prompt(
    name: str,
    template: str | list[dict[str, Any]],
    commit_message: str | None = None,
    tags: dict[str, str] | None = None,
    model_config: dict[str, Any] | None = None,
) -> Any:
    """Register a new prompt or create a new version of an existing prompt.

    If a prompt with the given *name* already exists, a new version is
    created automatically. Each version keeps its own template, model
    config, and metadata.

    Args:
        name: Prompt name (alphanumeric, hyphens, underscores, dots).
        template: Text string with ``{{variable}}`` placeholders, or a list
            of chat message dicts (each with ``role`` and ``content``).
        commit_message: Description of the change (like a git commit message).
        tags: Version-level metadata tags.
        model_config: Model parameters (model_name, temperature, etc.).

    Returns:
        A ``PromptVersion`` object from the MLflow registry.
    """
    logger.info("Registering prompt '%s'", name)

    prompt_version = mlflow.genai.register_prompt(
        name=name,
        template=template,
        commit_message=commit_message,
        tags=tags,
        model_config=model_config,
    )

    logger.info(
        "Registered prompt '%s' version %s",
        prompt_version.name,
        prompt_version.version,
    )
    return prompt_version


def set_prompt_alias(name: str, alias: str, version: int) -> None:
    """Point an alias to a specific prompt version.

    Aliases like ``"production"`` or ``"staging"`` give applications stable
    references without hard-coding version numbers.

    Args:
        name: Prompt name.
        alias: Alias string (e.g. ``"production"``).
        version: Version number to point the alias to.
    """
    logger.info("Setting alias '%s' on prompt '%s' version %d", alias, name, version)
    mlflow.genai.set_prompt_alias(name=name, alias=alias, version=version)


def delete_prompt_alias(name: str, alias: str) -> None:
    """Remove an alias from a prompt.

    Args:
        name: Prompt name.
        alias: Alias to delete.
    """
    logger.info("Deleting alias '%s' from prompt '%s'", alias, name)
    mlflow.genai.delete_prompt_alias(name=name, alias=alias)


def load_prompt(
    name_or_uri: str,
    version: int | None = None,
    cache_ttl_seconds: float | None = None,
) -> Any:
    """Load a prompt from the MLflow Prompt Registry.

    The prompt can be specified by name and version, or by URI::

        # By name and version
        prompt = load_prompt("my_prompt", version=2)

        # By URI with alias
        prompt = load_prompt("prompts:/my_prompt@production")

        # By URI with version
        prompt = load_prompt("prompts:/my_prompt/3")

    Args:
        name_or_uri: Prompt name or URI.
        version: Version number (required when using a plain name without URI).
        cache_ttl_seconds: Cache time-to-live. ``0`` bypasses the cache.

    Returns:
        A ``PromptVersion`` object with ``.template``, ``.format()``,
        ``.model_config``, etc.
    """
    logger.info("Loading prompt '%s' (version=%s)", name_or_uri, version)

    prompt_version = mlflow.genai.load_prompt(
        name_or_uri=name_or_uri,
        version=version,
        cache_ttl_seconds=cache_ttl_seconds,
    )

    logger.info(
        "Loaded prompt '%s' version %s",
        prompt_version.name,
        prompt_version.version,
    )
    return prompt_version


def search_prompts(
    filter_string: str | None = None,
    max_results: int | None = None,
) -> list[Any]:
    """Search for prompts in the registry.

    Args:
        filter_string: SQL-like filter (e.g. ``"name LIKE 'qa_%'"``).
        max_results: Maximum number of prompts to return.

    Returns:
        A list of ``Prompt`` objects matching the criteria.
    """
    logger.info("Searching prompts (filter=%s, max_results=%s)", filter_string, max_results)
    return mlflow.genai.search_prompts(
        filter_string=filter_string,
        max_results=max_results,
    )
