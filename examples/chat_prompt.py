#!/usr/bin/env python3
"""
Example: register and use a chat-style prompt with multiple messages.

Chat prompts store a list of messages (system, user, assistant) instead
of a single text string, making them ideal for conversational LLM APIs.
"""

import json

import mlflow

mlflow.set_tracking_uri("http://localhost:5000")

PROMPT_NAME = "chat_code_reviewer"

# ── Register a chat prompt ──────────────────────────────────────
chat_template = [
    {
        "role": "system",
        "content": (
            "You are an expert {{language}} code reviewer. "
            "Focus on {{review_focus}} when reviewing code."
        ),
    },
    {
        "role": "user",
        "content": "Please review this code:\n\n```{{language}}\n{{code}}\n```",
    },
]

prompt_version = mlflow.genai.register_prompt(
    name=PROMPT_NAME,
    template=chat_template,
    commit_message="Code review chat prompt",
    model_config={
        "model_name": "gpt-4o",
        "temperature": 0.3,
        "max_tokens": 2048,
    },
)
print(f"Registered chat prompt: {prompt_version.name} v{prompt_version.version}")

# ── Load and format ─────────────────────────────────────────────
loaded = mlflow.genai.load_prompt(PROMPT_NAME, version=prompt_version.version)

messages = loaded.format(
    language="Python",
    review_focus="security and performance",
    code="def get_user(id):\n    return db.execute(f'SELECT * FROM users WHERE id={id}')",
)

print("\nFormatted messages:")
print(json.dumps(messages, indent=2))

# These messages can be passed directly to an OpenAI-compatible API:
#
#   import openai
#   client = openai.OpenAI()
#   response = client.chat.completions.create(
#       model=loaded.model_config["model_name"],
#       messages=messages,
#       temperature=loaded.model_config.get("temperature", 0.7),
#   )
