#!/usr/bin/env python3
"""
Quick-start example: register, alias, and use a prompt with MLflow.

Prerequisites:
    1. An MLflow tracking server running at http://localhost:5000
       (start one with: mlflow server --port 5000)
    2. pip install mlflow>=2.15
"""

import mlflow

# ── Configuration ───────────────────────────────────────────────
mlflow.set_tracking_uri("http://localhost:5000")

PROMPT_NAME = "quickstart_greeting"

# ── Step 1: Design the template ─────────────────────────────────
template = "Hello {{name}}! You asked about {{topic}}. Let me help you with that."

# ── Step 2: Register the prompt ─────────────────────────────────
v1 = mlflow.genai.register_prompt(
    name=PROMPT_NAME,
    template=template,
    commit_message="Initial greeting prompt",
    tags={"author": "quickstart"},
    model_config={"model_name": "gpt-4o-mini", "temperature": 0.7},
)
print(f"Registered: {v1.name} v{v1.version}")

# ── Step 3: Set an alias ────────────────────────────────────────
mlflow.genai.set_prompt_alias(name=PROMPT_NAME, alias="production", version=v1.version)
print(f"Alias 'production' -> v{v1.version}")

# ── Step 4: Load and format ─────────────────────────────────────
prompt = mlflow.genai.load_prompt(f"prompts:/{PROMPT_NAME}@production")
formatted = prompt.format(name="Alice", topic="MLflow prompts")
print(f"\nFormatted prompt:\n  {formatted}")

# Access the model config
if prompt.model_config:
    print(f"\nModel config: {prompt.model_config}")

# ── Step 5: Iterate with a new version ──────────────────────────
v2 = mlflow.genai.register_prompt(
    name=PROMPT_NAME,
    template="Hi {{name}}! Great question about {{topic}}. Here's a detailed answer:",
    commit_message="More concise greeting",
)
print(f"\nRegistered: {v2.name} v{v2.version}")

# Promote v2 to production
mlflow.genai.set_prompt_alias(name=PROMPT_NAME, alias="production", version=v2.version)
print(f"Alias 'production' -> v{v2.version}")

# Verify
latest = mlflow.genai.load_prompt(f"prompts:/{PROMPT_NAME}@production")
print(f"\nProduction now serves v{latest.version}")
