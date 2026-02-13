"""Prompt management operations: register, load, alias, search, and format prompts."""

from src.prompts.registry import (
    delete_prompt_alias,
    load_prompt,
    register_prompt,
    search_prompts,
    set_prompt_alias,
)
from src.prompts.templates import PromptTemplate

__all__ = [
    "register_prompt",
    "load_prompt",
    "set_prompt_alias",
    "delete_prompt_alias",
    "search_prompts",
    "PromptTemplate",
]
