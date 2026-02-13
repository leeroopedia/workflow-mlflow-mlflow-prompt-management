#!/usr/bin/env python3
"""
Register a prompt in the MLflow Prompt Registry.

Creates a new prompt or adds a new version to an existing one. Reads
the template, tags, and model configuration from a YAML config file
or command-line arguments.

Usage:
    python scripts/register_prompt.py --config config/default.yaml
    python scripts/register_prompt.py --name my_prompt --template "Hello {{name}}"
    python scripts/register_prompt.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow

from src.config.settings import load_settings
from src.prompts.registry import register_prompt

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
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (e.g. config/default.yaml)",
    )
    parser.add_argument("--name", type=str, default=None, help="Prompt name")
    parser.add_argument("--template", type=str, default=None, help="Prompt template text")
    parser.add_argument("--commit-message", type=str, default=None, help="Version commit message")
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow tracking URI (default: http://localhost:5000)",
    )
    args = parser.parse_args()

    # Load settings from config file first, then override with CLI args
    settings = load_settings(args.config)

    if args.tracking_uri:
        settings.tracking_uri = args.tracking_uri
    if args.name:
        settings.prompt_name = args.name
    if args.template:
        settings.template = args.template
    if args.commit_message:
        settings.commit_message = args.commit_message

    mlflow.set_tracking_uri(settings.tracking_uri)
    logger.info("MLflow tracking URI: %s", settings.tracking_uri)

    prompt_version = register_prompt(
        name=settings.prompt_name,
        template=settings.template,
        commit_message=settings.commit_message,
        tags=settings.tags or None,
        model_config=settings.model_config,
    )

    logger.info("Prompt registered successfully")
    logger.info("  Name:    %s", prompt_version.name)
    logger.info("  Version: %s", prompt_version.version)
    logger.info("  URI:     prompts:/%s/%s", prompt_version.name, prompt_version.version)


if __name__ == "__main__":
    main()
