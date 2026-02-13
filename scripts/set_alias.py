#!/usr/bin/env python3
"""
Set an alias on a prompt version in the MLflow Prompt Registry.

Aliases (e.g. "production", "staging") provide stable references so
applications can load prompts without hard-coding version numbers.

Usage:
    python scripts/set_alias.py --name qa_assistant --alias production --version 1
    python scripts/set_alias.py --config config/default.yaml
    python scripts/set_alias.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow

from src.config.settings import load_settings
from src.prompts.registry import set_prompt_alias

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
    parser.add_argument("--config", type=str, default=None, help="YAML configuration file")
    parser.add_argument("--name", type=str, default=None, help="Prompt name")
    parser.add_argument("--alias", type=str, default=None, help="Alias name (e.g. 'production')")
    parser.add_argument("--version", type=int, default=None, help="Prompt version number")
    parser.add_argument("--tracking-uri", type=str, default=None, help="MLflow tracking URI")
    args = parser.parse_args()

    settings = load_settings(args.config)

    if args.tracking_uri:
        settings.tracking_uri = args.tracking_uri
    if args.name:
        settings.prompt_name = args.name

    mlflow.set_tracking_uri(settings.tracking_uri)
    logger.info("MLflow tracking URI: %s", settings.tracking_uri)

    # If explicit alias/version provided on CLI, use those
    if args.alias and args.version:
        set_prompt_alias(
            name=settings.prompt_name,
            alias=args.alias,
            version=args.version,
        )
        logger.info(
            "Alias '%s' -> %s version %d", args.alias, settings.prompt_name, args.version
        )
    elif settings.aliases:
        # Apply all aliases from config
        for alias, version in settings.aliases.items():
            set_prompt_alias(
                name=settings.prompt_name,
                alias=alias,
                version=version,
            )
            logger.info("Alias '%s' -> %s version %d", alias, settings.prompt_name, version)
    else:
        parser.error("Provide --alias and --version, or define aliases in the config file.")


if __name__ == "__main__":
    main()
