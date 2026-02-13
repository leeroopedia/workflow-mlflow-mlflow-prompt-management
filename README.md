# MLflow Prompt Management

> Version, manage, and deploy LLM prompts using MLflow's prompt registry with template variables, model configurations, and alias-based deployment.

## Overview

### What is this?

A complete workflow for managing LLM prompts as versioned, reusable assets using [MLflow's Prompt Registry](https://mlflow.org/docs/latest/genai/prompt-version-mgmt/prompt-registry/). Instead of hard-coding prompts in application code, this workflow stores them in a central registry where they can be versioned, tagged, aliased, and loaded at runtime.

### Why use this?

Without a prompt registry, teams typically manage prompts in source code, config files, or spreadsheets. This leads to:

- No version history when prompts change
- No way to roll back a broken prompt
- Tight coupling between prompt text and application code
- No visibility into which prompt version is running in production

MLflow's prompt registry solves these problems by providing Git-like versioning for prompts, alias-based deployment pointers, and a searchable catalog.

### When to use this?

This workflow is the right choice when:

- Multiple applications or services share the same prompts
- You need to audit or roll back prompt changes
- Prompt versions need to be promoted through dev → staging → production
- You want to associate model configurations (temperature, max tokens) with prompts

**Example use cases:**

- Managing customer-facing chatbot system prompts across environments
- Versioning evaluation prompts used in LLM scoring pipelines
- Centralizing prompt templates for a team of ML engineers
- A/B testing prompt variations by swapping aliases

---

## Quick Start

### Prerequisites

- Python 3.10+
- An MLflow tracking server (local or remote)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mlflow-mlflow-prompt-management.git
cd workflow-mlflow-mlflow-prompt-management
pip install -r requirements.txt
```

### Start an MLflow Server

```bash
mlflow server --port 5000
```

### Basic Usage

```bash
# Register a prompt from a config file
python scripts/register_prompt.py --config config/default.yaml

# Set a production alias
python scripts/set_alias.py --name qa_assistant --alias production --version 1

# Load and inspect the prompt
python scripts/load_prompt.py --uri "prompts:/qa_assistant@production"

# Run the full workflow end-to-end
python scripts/run_workflow.py --config config/default.yaml
```

---

## Project Structure

```
workflow-mlflow-mlflow-prompt-management/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml           # Text prompt configuration
│   └── chat_prompt.yaml       # Chat-style prompt configuration
├── src/
│   ├── __init__.py
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── registry.py        # MLflow prompt registry operations
│   │   └── templates.py       # Local template design utilities
│   └── config/
│       ├── __init__.py
│       └── settings.py        # YAML config loader
├── scripts/
│   ├── register_prompt.py     # Register a prompt version
│   ├── set_alias.py           # Set aliases on prompt versions
│   ├── load_prompt.py         # Load and inspect a prompt
│   ├── search_prompts.py      # Search the prompt catalog
│   └── run_workflow.py        # Full end-to-end workflow
├── examples/
│   ├── quickstart.py          # Minimal working example
│   ├── chat_prompt.py         # Chat-style prompt example
│   └── openai_integration.py  # Using prompts with OpenAI API
└── tests/
    └── test_templates.py      # Unit tests for template utilities
```

**Why this structure?** Prompt management is a lifecycle workflow with distinct operations (design, register, alias, load, iterate). The `src/prompts/` module separates local template utilities from registry operations. The `scripts/` directory provides one entry point per operation so users can run individual steps or compose them. The `config/` directory keeps prompt definitions separate from code.

---

## Configuration

Prompts are configured via YAML files in `config/`. Each file defines the template, metadata, and model parameters for a prompt.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `tracking_uri` | MLflow tracking server URL | `http://localhost:5000` |
| `prompt_name` | Name for the prompt in the registry | `example_prompt` |
| `template` | Text string or list of chat messages with `{{variable}}` placeholders | — |
| `commit_message` | Version description (like a git commit message) | `None` |
| `tags` | Key-value metadata for organization | `{}` |
| `model_config` | Model parameters: `model_name`, `temperature`, `max_tokens`, etc. | `None` |
| `aliases` | Mapping of alias name to version number | `{}` |
| `cache_ttl_seconds` | Cache TTL for loading prompts in production | `None` |

### Template Syntax

Use double-brace syntax for variables:

```yaml
# Text template
template: "You are a {{style}} assistant. Answer: {{question}}"

# Chat template
template:
  - role: "system"
    content: "You are a {{persona}} assistant."
  - role: "user"
    content: "{{user_message}}"
```

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Design a Prompt Template

Create a template with `{{variable}}` placeholders. Variables are substituted at runtime.

```python
from src.prompts.templates import PromptTemplate

tpl = PromptTemplate("Summarize this {{document_type}}: {{content}}")
print(tpl.variables)     # {'document_type', 'content'}
print(tpl.validate())    # [] (no warnings)
```

#### Step 2: Register the Prompt

```bash
python scripts/register_prompt.py \
    --name summarizer \
    --template "Summarize this {{document_type}}: {{content}}" \
    --commit-message "Initial summarizer prompt"
```

Or via Python:

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
v1 = mlflow.genai.register_prompt(
    name="summarizer",
    template="Summarize this {{document_type}}: {{content}}",
    commit_message="Initial summarizer prompt",
    model_config={"model_name": "gpt-4o-mini", "temperature": 0.5},
)
```

#### Step 3: Set Aliases

```bash
python scripts/set_alias.py --name summarizer --alias production --version 1
```

#### Step 4: Load and Format

```bash
python scripts/load_prompt.py \
    --uri "prompts:/summarizer@production" \
    --format-vars '{"document_type": "article", "content": "MLflow 3.0 is out..."}'
```

Or via Python:

```python
prompt = mlflow.genai.load_prompt("prompts:/summarizer@production")
text = prompt.format(document_type="article", content="MLflow 3.0 is out...")
```

#### Step 5: Iterate

Register an updated version, then move the alias:

```python
v2 = mlflow.genai.register_prompt(
    name="summarizer",
    template="Provide a concise summary of this {{document_type}}:\n\n{{content}}",
    commit_message="More concise instruction",
)
mlflow.genai.set_prompt_alias(name="summarizer", alias="production", version=v2.version)
```

### Advanced Options

| Flag / Variable | Description |
|-----------------|-------------|
| `--tracking-uri` | Override the MLflow server URL on any script |
| `--cache-ttl` | Set cache TTL when loading (0 = no cache) |
| `--format-vars` | JSON object of variables to substitute when loading |
| `MLFLOW_TRACKING_URI` | Environment variable alternative to `--tracking-uri` |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

Tests for the local `PromptTemplate` class run without an MLflow server.

---

## References

- [MLflow Prompt Registry Documentation](https://mlflow.org/docs/latest/genai/prompt-version-mgmt/prompt-registry/)
- [MLflow Prompt Quickstart Guide](https://mlflow.org/docs/latest/genai/prompt-registry/create-and-edit-prompts/)
- [MLflow GitHub Repository](https://github.com/mlflow/mlflow)
- [MLflow GenAI API Reference](https://mlflow.org/docs/latest/python_api/mlflow.genai.html)

---

## License

This project is provided under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
