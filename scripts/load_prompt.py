#!/usr/bin/env python3
"""
Load a prompt from the MLflow Prompt Registry and display its details.

Supports loading by name + version, or by URI with alias.

Usage:
    python scripts/load_prompt.py --name qa_assistant --version 1
    python scripts/load_prompt.py --uri "prompts:/qa_assistant@production"
    python scripts/load_prompt.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow

from src.prompts.registry import load_prompt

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
    parser.add_argument("--name", type=str, default=None, help="Prompt name")
    parser.add_argument("--version", type=int, default=None, help="Prompt version number")
    parser.add_argument(
        "--uri",
        type=str,
        default=None,
        help="Prompt URI (e.g. 'prompts:/my_prompt@production')",
    )
    parser.add_argument(
        "--cache-ttl",
        type=float,
        default=None,
        help="Cache TTL in seconds (0 to bypass cache)",
    )
    parser.add_argument("--tracking-uri", type=str, default="http://localhost:5000")
    parser.add_argument(
        "--format-vars",
        type=str,
        default=None,
        help='JSON object of variables to format, e.g. \'{"style": "helpful"}\'',
    )
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)

    if args.uri:
        prompt_version = load_prompt(args.uri, cache_ttl_seconds=args.cache_ttl)
    elif args.name:
        prompt_version = load_prompt(
            args.name, version=args.version, cache_ttl_seconds=args.cache_ttl
        )
    else:
        parser.error("Provide either --name or --uri")
        return

    print(f"\n{'=' * 60}")
    print(f"  Prompt:  {prompt_version.name}")
    print(f"  Version: {prompt_version.version}")
    print(f"  URI:     prompts:/{prompt_version.name}/{prompt_version.version}")

    if prompt_version.aliases:
        print(f"  Aliases: {', '.join(prompt_version.aliases)}")
    if prompt_version.commit_message:
        print(f"  Message: {prompt_version.commit_message}")
    if prompt_version.model_config:
        print(f"  Model:   {json.dumps(prompt_version.model_config, indent=2)}")

    print(f"\n  Template:")
    template = prompt_version.template
    if isinstance(template, str):
        for line in template.splitlines():
            print(f"    {line}")
    else:
        print(f"    {json.dumps(template, indent=4)}")

    print(f"\n  Variables: {prompt_version.variables}")
    print(f"{'=' * 60}")

    # Optionally format the prompt
    if args.format_vars:
        variables = json.loads(args.format_vars)
        formatted = prompt_version.format(**variables)
        print(f"\n  Formatted output:")
        if isinstance(formatted, str):
            for line in formatted.splitlines():
                print(f"    {line}")
        else:
            print(f"    {json.dumps(formatted, indent=4)}")
        print()


if __name__ == "__main__":
    main()
