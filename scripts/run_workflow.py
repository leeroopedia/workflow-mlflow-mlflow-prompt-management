#!/usr/bin/env python3
"""
Run the full prompt management workflow end-to-end.

Executes all five steps in sequence:
  1. Design a prompt template (local validation)
  2. Register the prompt in MLflow
  3. Set aliases for deployment
  4. Load and format the prompt
  5. Show how to iterate with a new version

Usage:
    python scripts/run_workflow.py --config config/default.yaml
    python scripts/run_workflow.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow

from src.config.settings import load_settings
from src.prompts.registry import (
    load_prompt,
    register_prompt,
    search_prompts,
    set_prompt_alias,
)
from src.prompts.templates import PromptTemplate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--tracking-uri", type=str, default=None)
    args = parser.parse_args()

    settings = load_settings(args.config)
    if args.tracking_uri:
        settings.tracking_uri = args.tracking_uri

    mlflow.set_tracking_uri(settings.tracking_uri)
    logger.info("MLflow tracking URI: %s", settings.tracking_uri)

    # ── Step 1: Design Prompt Template ──────────────────────────
    logger.info("Step 1: Designing prompt template")
    tpl = PromptTemplate(template=settings.template, model_config=None)

    warnings = tpl.validate()
    if warnings:
        for w in warnings:
            logger.warning("  Template warning: %s", w)
    else:
        logger.info("  Template validation passed")

    logger.info("  Variables: %s", tpl.variables)
    logger.info("  Is chat template: %s", tpl.is_chat)

    # ── Step 2: Register Prompt ─────────────────────────────────
    logger.info("Step 2: Registering prompt '%s'", settings.prompt_name)
    v1 = register_prompt(
        name=settings.prompt_name,
        template=settings.template,
        commit_message=settings.commit_message or "Initial version",
        tags=settings.tags or None,
        model_config=settings.model_config,
    )
    logger.info("  Registered version %s", v1.version)

    # ── Step 3: Set Aliases ─────────────────────────────────────
    logger.info("Step 3: Setting aliases")
    set_prompt_alias(name=settings.prompt_name, alias="production", version=v1.version)
    set_prompt_alias(name=settings.prompt_name, alias="staging", version=v1.version)
    logger.info("  Aliases 'production' and 'staging' -> version %s", v1.version)

    # ── Step 4: Load and Use ────────────────────────────────────
    logger.info("Step 4: Loading prompt by alias")
    loaded = load_prompt(f"prompts:/{settings.prompt_name}@production")
    logger.info("  Loaded version %s", loaded.version)

    # Format with example values
    example_vars = {var: f"<{var}>" for var in loaded.variables}
    formatted = loaded.format(**example_vars)
    logger.info("  Formatted output:")
    if isinstance(formatted, str):
        for line in formatted.strip().splitlines():
            logger.info("    %s", line)
    else:
        logger.info("    %s", json.dumps(formatted, indent=2))

    if loaded.model_config:
        logger.info("  Model config: %s", json.dumps(loaded.model_config))

    # ── Step 5: Iterate and Version ─────────────────────────────
    logger.info("Step 5: Iterating — registering an updated version")
    if isinstance(settings.template, str):
        updated_template = settings.template.rstrip() + "\n\nPlease be thorough in your response."
    else:
        updated_template = settings.template

    v2 = register_prompt(
        name=settings.prompt_name,
        template=updated_template,
        commit_message="Added instruction for thorough responses",
        tags=settings.tags or None,
        model_config=settings.model_config,
    )
    logger.info("  Registered version %s", v2.version)

    # Promote v2 to staging
    set_prompt_alias(name=settings.prompt_name, alias="staging", version=v2.version)
    logger.info("  Moved 'staging' alias -> version %s", v2.version)

    # Search for all prompts
    all_prompts = search_prompts()
    logger.info("  Total prompts in registry: %d", len(all_prompts))

    logger.info("Workflow completed successfully!")


if __name__ == "__main__":
    main()
