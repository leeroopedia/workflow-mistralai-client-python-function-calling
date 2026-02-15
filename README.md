# Mistral AI Function Calling

> Enable Mistral AI models to call your Python functions during a conversation, giving them access to real-time data and external actions.

## Overview

### What is this?

Function calling (also known as tool use) lets a Mistral AI model decide _on its own_ to invoke developer-defined functions when it needs information it doesn't have. Instead of hallucinating an answer, the model asks your code to run a function, receives the result, and incorporates it into a natural-language reply. This repository provides a clean, reusable implementation of that pattern.

### Why use this?

Without function calling, an LLM can only work with the knowledge baked into its training data. It cannot look up a customer's order status, query a live database, or call an external API. This workflow bridges that gap: you describe your functions with JSON Schema, the model generates the right arguments, your code executes the function, and the model weaves the result into its answer.

### When to use this?

Use this workflow when you need a Mistral model to:

- Retrieve live data (database lookups, API calls, file reads)
- Perform calculations or transformations
- Trigger side-effects (send emails, create records, update state)
- Combine multiple data sources in a single conversational turn

**Example use cases:**
- A support bot that looks up transaction or order status by ID
- An assistant that fetches live weather, stock prices, or exchange rates
- An agent that queries internal databases and returns structured answers

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [Mistral AI API key](https://console.mistral.ai/)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mistralai-client-python-function-calling.git
cd workflow-mistralai-client-python-function-calling
pip install -r requirements.txt
```

### Set your API key

```bash
export MISTRAL_API_KEY="your-api-key"
```

### Basic Usage

```bash
# Single query
python scripts/run_function_calling.py --query "What is the status of transaction T1001?"

# Interactive conversation
python scripts/run_function_calling.py

# Use a specific model
python scripts/run_function_calling.py --model mistral-large-latest
```

---

## Project Structure

```
workflow-mistralai-client-python-function-calling/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml                # Model and logging settings
├── src/
│   ├── __init__.py
│   ├── tools/
│   │   ├── __init__.py
│   │   └── definitions.py          # ToolRegistry: register & dispatch tools
│   ├── client/
│   │   ├── __init__.py
│   │   └── mistral_client.py       # Client initialization helper
│   └── function_calling/
│       ├── __init__.py
│       └── executor.py             # Multi-turn function calling loop
├── scripts/
│   └── run_function_calling.py     # CLI entry point
└── examples/
    └── payment_lookup.py           # Self-contained minimal example
```

**Why this structure?** Function calling involves three distinct concerns — tool definition, API client management, and the orchestration loop — so each gets its own module under `src/`. The `scripts/` directory provides a ready-to-run entry point, while `examples/` offers a standalone file that doesn't depend on the project's module structure, making it easy to copy into other projects.

---

## Configuration

Settings are loaded from `config/default.yaml` and can be overridden with CLI flags.

### Key Parameters

| Parameter | Description | Default | CLI Flag |
|-----------|-------------|---------|----------|
| `client.model` | Mistral model ID | `mistral-small-latest` | `--model` |
| `client.temperature` | Sampling temperature (0 = deterministic) | `0` | `--temperature` |
| `client.tool_choice` | Tool selection strategy | `auto` | — |
| `logging.level` | Log verbosity | `INFO` | — |

---

## Detailed Usage

### How Function Calling Works

The workflow follows five steps:

1. **Define tools** — Register Python functions alongside JSON Schema descriptions of their parameters.
2. **Send request** — Call `chat.complete()` with your messages _and_ the tool definitions.
3. **Detect tool calls** — Check if the model's response contains `tool_calls` instead of (or alongside) text.
4. **Execute functions** — Parse the arguments, call the matching Python function, collect the result.
5. **Return results** — Append a `ToolMessage` with the result and send a follow-up request so the model can produce a final answer.

Steps 2–5 repeat automatically when the model needs to call additional tools.

### Registering Custom Tools

Use the `ToolRegistry` to add your own functions:

```python
from src.tools.definitions import ToolRegistry
import json

registry = ToolRegistry()

@registry.register(
    name="get_weather",
    description="Get current weather for a city",
    parameters={
        "type": "object",
        "required": ["city"],
        "properties": {
            "city": {"type": "string", "description": "City name"}
        },
    },
)
def get_weather(city: str) -> str:
    # Replace with a real API call
    return json.dumps({"city": city, "temp_f": 72, "condition": "sunny"})
```

Or register imperatively:

```python
registry.add(
    name="get_weather",
    description="Get current weather for a city",
    parameters={ ... },
    func=get_weather,
)
```

### Advanced Options

```bash
# Override model
python scripts/run_function_calling.py --model mistral-large-latest

# Custom temperature
python scripts/run_function_calling.py --temperature 0.3

# Explicit API key (instead of environment variable)
python scripts/run_function_calling.py --api-key sk-...

# Custom config file
python scripts/run_function_calling.py --config config/custom.yaml
```

### Running the Standalone Example

The `examples/payment_lookup.py` script is self-contained and doesn't import from `src/`. It demonstrates all five steps in a single file:

```bash
python examples/payment_lookup.py
```

---

## References

- [Mistral AI Python Client](https://github.com/mistralai/client-python) — official SDK
- [Mistral AI Function Calling Documentation](https://docs.mistral.ai/capabilities/function_calling/) — API reference
- [JSON Schema Specification](https://json-schema.org/) — for writing tool parameter schemas

---

## License

This project is provided under the [MIT License](https://opensource.org/licenses/MIT).
