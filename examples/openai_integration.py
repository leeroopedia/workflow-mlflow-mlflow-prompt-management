#!/usr/bin/env python3
"""
Example: integrate MLflow prompts with the OpenAI API.

Shows how to load a versioned prompt from the registry and use it
with the OpenAI chat completions API. The prompt's model configuration
is used to set inference parameters.

Prerequisites:
    pip install mlflow openai
    export OPENAI_API_KEY="sk-..."
"""

import mlflow

mlflow.set_tracking_uri("http://localhost:5000")

# ── Register a prompt with model config ─────────────────────────
prompt_version = mlflow.genai.register_prompt(
    name="openai_summarizer",
    template=[
        {
            "role": "system",
            "content": "You are a {{tone}} summarizer. Summarize text in {{language}}.",
        },
        {"role": "user", "content": "Summarize this:\n\n{{text}}"},
    ],
    commit_message="Summarizer prompt for OpenAI integration",
    model_config={
        "model_name": "gpt-4o-mini",
        "temperature": 0.5,
        "max_tokens": 512,
    },
)

mlflow.genai.set_prompt_alias(
    name="openai_summarizer",
    alias="production",
    version=prompt_version.version,
)

# ── Load and use in production code ─────────────────────────────
prompt = mlflow.genai.load_prompt("prompts:/openai_summarizer@production")

# Format the prompt with actual values
messages = prompt.format(
    tone="concise and professional",
    language="English",
    text=(
        "MLflow is an open-source platform for managing the end-to-end "
        "machine learning lifecycle. It includes experiment tracking, model "
        "registry, model serving, and GenAI tooling including prompt "
        "management and evaluation."
    ),
)

# Use the prompt's model config for inference parameters
config = prompt.model_config or {}

print("Messages to send to OpenAI:")
for msg in messages:
    print(f"  [{msg['role']}] {msg['content'][:80]}...")

print(f"\nModel: {config.get('model_name', 'gpt-4o-mini')}")
print(f"Temperature: {config.get('temperature', 0.7)}")
print(f"Max tokens: {config.get('max_tokens', 512)}")

# Uncomment to actually call OpenAI:
#
# import openai
# client = openai.OpenAI()
# response = client.chat.completions.create(
#     model=config.get("model_name", "gpt-4o-mini"),
#     messages=messages,
#     temperature=config.get("temperature", 0.7),
#     max_tokens=config.get("max_tokens", 512),
# )
# print(f"\nResponse: {response.choices[0].message.content}")
