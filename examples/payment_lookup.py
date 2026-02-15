#!/usr/bin/env python3
"""Self-contained example: payment status lookup with Mistral function calling.

This is a minimal, standalone script demonstrating the complete function calling
workflow without the project's module structure. Use this as a reference for
integrating function calling into your own applications.

Prerequisites:
    pip install mistralai
    export MISTRAL_API_KEY="your-api-key"

Usage:
    python examples/payment_lookup.py
"""

import json
import os
from typing import Any

from mistralai.client import Mistral
from mistralai.client.models import (
    AssistantMessage,
    Function,
    Tool,
    ToolMessage,
    UserMessage,
)

# ── Step 1: Define tool functions and schemas ────────────────────────────────

# Sample payment database
PAYMENTS: dict[str, list[Any]] = {
    "transaction_id": ["T1001", "T1002", "T1003", "T1004", "T1005"],
    "customer_id": ["C001", "C002", "C003", "C002", "C001"],
    "payment_amount": [125.50, 89.99, 120.00, 54.30, 210.20],
    "payment_date": ["2021-10-05", "2021-10-06", "2021-10-07", "2021-10-05", "2021-10-08"],
    "payment_status": ["Paid", "Unpaid", "Paid", "Paid", "Pending"],
}


def retrieve_payment_status(transaction_id: str) -> str:
    for i, tid in enumerate(PAYMENTS["transaction_id"]):
        if tid == transaction_id:
            return json.dumps({"status": PAYMENTS["payment_status"][i]})
    return json.dumps({"error": f"Transaction {transaction_id} not found"})


def retrieve_payment_date(transaction_id: str) -> str:
    for i, tid in enumerate(PAYMENTS["transaction_id"]):
        if tid == transaction_id:
            return json.dumps({"date": PAYMENTS["payment_date"][i]})
    return json.dumps({"error": f"Transaction {transaction_id} not found"})


# Map function names to implementations
names_to_functions = {
    "retrieve_payment_status": retrieve_payment_status,
    "retrieve_payment_date": retrieve_payment_date,
}

# Tool schema definitions
tools = [
    Tool(
        function=Function(
            name="retrieve_payment_status",
            description="Get payment status of a transaction id",
            parameters={
                "type": "object",
                "required": ["transaction_id"],
                "properties": {
                    "transaction_id": {
                        "type": "string",
                        "description": "The transaction id.",
                    }
                },
            },
        ),
    ),
    Tool(
        function=Function(
            name="retrieve_payment_date",
            description="Get payment date of a transaction id",
            parameters={
                "type": "object",
                "required": ["transaction_id"],
                "properties": {
                    "transaction_id": {
                        "type": "string",
                        "description": "The transaction id.",
                    }
                },
            },
        ),
    ),
]

# ── Step 2: Initialize client and send request with tool definitions ─────────

api_key = os.environ["MISTRAL_API_KEY"]
model = "mistral-small-latest"
client = Mistral(api_key=api_key)

messages = [UserMessage(content="What's the status of my transaction T1001?")]

print("User: What's the status of my transaction T1001?")

response = client.chat.complete(
    model=model, messages=messages, tools=tools, temperature=0
)

# ── Step 3: Detect and parse tool calls ──────────────────────────────────────

tool_calls = response.choices[0].message.tool_calls

if tool_calls:
    print(f"\nModel wants to call {len(tool_calls)} tool(s):")

    # Append assistant message with tool_calls to history
    messages.append(
        AssistantMessage(
            content=response.choices[0].message.content,
            tool_calls=tool_calls,
        )
    )

    # ── Step 4: Execute functions and collect results ────────────────────────

    for tool_call in tool_calls:
        function_name = tool_call.function.name
        function_args = json.loads(str(tool_call.function.arguments))
        print(f"  -> {function_name}({function_args})")

        result = names_to_functions[function_name](**function_args)
        print(f"  <- {result}")

        # ── Step 5: Return results and get final response ───────────────────

        messages.append(
            ToolMessage(
                name=function_name,
                content=result,
                tool_call_id=tool_call.id,
            )
        )

    # Send follow-up with tool results
    final_response = client.chat.complete(
        model=model, messages=messages, tools=tools, temperature=0
    )
    print(f"\nAssistant: {final_response.choices[0].message.content}")
else:
    # Model responded directly without tool calls
    print(f"\nAssistant: {response.choices[0].message.content}")
