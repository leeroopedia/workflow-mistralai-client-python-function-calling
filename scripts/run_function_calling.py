#!/usr/bin/env python3
"""Run a Mistral function calling conversation from the command line.

Usage:
    python scripts/run_function_calling.py
    python scripts/run_function_calling.py --model mistral-large-latest
    python scripts/run_function_calling.py --config config/default.yaml
    python scripts/run_function_calling.py --query "What is the status of transaction T1001?"

The script loads a sample payment database and registers two tools
(retrieve_payment_status, retrieve_payment_date) that the model can
call to answer user queries about transactions.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

# Add project root to path so src package is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.client.mistral_client import create_client
from src.function_calling.executor import FunctionCallingExecutor
from src.tools.definitions import ToolRegistry

logger = logging.getLogger(__name__)

# ── Sample data ──────────────────────────────────────────────────────────────

PAYMENT_DATA: dict[str, list[Any]] = {
    "transaction_id": ["T1001", "T1002", "T1003", "T1004", "T1005"],
    "customer_id": ["C001", "C002", "C003", "C002", "C001"],
    "payment_amount": [125.50, 89.99, 120.00, 54.30, 210.20],
    "payment_date": [
        "2021-10-05",
        "2021-10-06",
        "2021-10-07",
        "2021-10-05",
        "2021-10-08",
    ],
    "payment_status": ["Paid", "Unpaid", "Paid", "Paid", "Pending"],
}


# ── Tool functions ───────────────────────────────────────────────────────────


def retrieve_payment_status(transaction_id: str) -> str:
    """Look up the payment status for a given transaction ID."""
    for i, tid in enumerate(PAYMENT_DATA["transaction_id"]):
        if tid == transaction_id:
            return json.dumps({"status": PAYMENT_DATA["payment_status"][i]})
    return json.dumps({"error": f"Transaction {transaction_id} not found"})


def retrieve_payment_date(transaction_id: str) -> str:
    """Look up the payment date for a given transaction ID."""
    for i, tid in enumerate(PAYMENT_DATA["transaction_id"]):
        if tid == transaction_id:
            return json.dumps({"date": PAYMENT_DATA["payment_date"][i]})
    return json.dumps({"error": f"Transaction {transaction_id} not found"})


# ── Registry setup ───────────────────────────────────────────────────────────

TRANSACTION_ID_PARAM = {
    "type": "object",
    "required": ["transaction_id"],
    "properties": {
        "transaction_id": {
            "type": "string",
            "description": "The transaction id.",
        }
    },
}


def build_registry() -> ToolRegistry:
    """Create and populate the tool registry with payment lookup tools."""
    registry = ToolRegistry()

    registry.add(
        name="retrieve_payment_status",
        description="Get payment status of a transaction id",
        parameters=TRANSACTION_ID_PARAM,
        func=retrieve_payment_status,
    )

    registry.add(
        name="retrieve_payment_date",
        description="Get payment date of a transaction id",
        parameters=TRANSACTION_ID_PARAM,
        func=retrieve_payment_date,
    )

    return registry


# ── Main ─────────────────────────────────────────────────────────────────────


def load_config(config_path: str) -> dict:
    """Load YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        logger.warning("Config file not found: %s — using defaults", config_path)
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Mistral model ID (overrides config file)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Mistral API key (overrides MISTRAL_API_KEY env var)",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Single query to run (non-interactive mode)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (overrides config file)",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    client_config = config.get("client", {})
    log_config = config.get("logging", {})

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, log_config.get("level", "INFO")),
        format=log_config.get("format", "%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
    )

    # Resolve settings (CLI args override config)
    model = args.model or client_config.get("model", "mistral-small-latest")
    temperature = args.temperature if args.temperature is not None else client_config.get("temperature", 0)

    # Initialize
    client = create_client(api_key=args.api_key)
    registry = build_registry()

    logger.info("Available tools: %s", registry.names)
    logger.info("Using model: %s", model)

    executor = FunctionCallingExecutor(
        client=client,
        registry=registry,
        model=model,
        temperature=temperature,
        tool_choice=client_config.get("tool_choice"),
    )

    if args.query:
        # Non-interactive: single query
        executor.add_user_message(args.query)
        response = executor.run()
        print(f"\nAssistant: {response}")
        return

    # Interactive mode
    print("Mistral Function Calling — Interactive Mode")
    print(f"Model: {model}")
    print(f"Tools: {', '.join(registry.names)}")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        executor.add_user_message(user_input)
        response = executor.run()
        print(f"Assistant: {response}\n")


if __name__ == "__main__":
    main()
