#!/usr/bin/env python3
"""
Search for prompts in the MLflow Prompt Registry.

Lists prompts with optional filtering to help discover and audit
registered prompt templates.

Usage:
    python scripts/search_prompts.py
    python scripts/search_prompts.py --filter "name LIKE 'qa_%'"
    python scripts/search_prompts.py --max-results 10
    python scripts/search_prompts.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow

from src.prompts.registry import search_prompts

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
        "--filter",
        type=str,
        default=None,
        help="SQL-like filter string (e.g. \"name LIKE 'qa_%'\")",
    )
    parser.add_argument("--max-results", type=int, default=None, help="Maximum results to return")
    parser.add_argument("--tracking-uri", type=str, default="http://localhost:5000")
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)

    prompts = search_prompts(filter_string=args.filter, max_results=args.max_results)

    if not prompts:
        print("\nNo prompts found.")
        return

    print(f"\nFound {len(prompts)} prompt(s):\n")
    print(f"{'Name':<30} {'Description':<40} {'Tags'}")
    print(f"{'-' * 30} {'-' * 40} {'-' * 30}")

    for prompt in prompts:
        desc = (prompt.description or "")[:40]
        tags_str = ", ".join(f"{k}={v}" for k, v in (prompt.tags or {}).items())
        print(f"{prompt.name:<30} {desc:<40} {tags_str}")

    print()


if __name__ == "__main__":
    main()
