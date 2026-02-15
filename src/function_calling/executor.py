"""Function calling executor for multi-turn tool use with Mistral models.

Orchestrates the loop of: send request -> detect tool calls -> execute
functions -> return results -> get final response.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from mistralai.client import Mistral
from mistralai.client.models import (
    AssistantMessage,
    ChatCompletionRequestMessage,
    ChatCompletionResponse,
    ToolMessage,
    UserMessage,
)

from src.tools.definitions import ToolRegistry

logger = logging.getLogger(__name__)

# Maximum rounds of tool calling to prevent infinite loops
DEFAULT_MAX_ROUNDS = 10


class FunctionCallingExecutor:
    """Manages multi-turn function calling conversations with Mistral.

    Handles the full cycle: sending messages with tool definitions,
    detecting tool call requests, dispatching to registered functions,
    and feeding results back to the model.

    Args:
        client: An initialized Mistral client.
        registry: A ToolRegistry containing the available tools.
        model: Model ID to use (e.g. "mistral-small-latest").
        temperature: Sampling temperature (0 recommended for tool calling).
        tool_choice: Tool choice strategy ("auto", "any", or "none").
        max_rounds: Maximum tool-calling rounds before stopping.
    """

    def __init__(
        self,
        client: Mistral,
        registry: ToolRegistry,
        model: str = "mistral-small-latest",
        temperature: float = 0,
        tool_choice: Optional[str] = None,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
    ) -> None:
        self.client = client
        self.registry = registry
        self.model = model
        self.temperature = temperature
        self.tool_choice = tool_choice
        self.max_rounds = max_rounds
        self.messages: List[ChatCompletionRequestMessage] = []

    def add_user_message(self, content: str) -> None:
        """Append a user message to the conversation history.

        Args:
            content: The user's message text.
        """
        self.messages.append(UserMessage(content=content))
        logger.info("User: %s", content)

    def run(self) -> str:
        """Execute the function calling loop until the model produces a final text response.

        Sends the current conversation (with tool definitions) to the model.
        If the model requests tool calls, executes them, appends results,
        and re-sends. Repeats until the model returns a text-only response
        or the maximum number of rounds is reached.

        Returns:
            The model's final text response.

        Raises:
            RuntimeError: If the maximum number of tool-calling rounds is exceeded.
        """
        tools = self.registry.get_tool_definitions()

        for round_num in range(1, self.max_rounds + 1):
            logger.info("Round %d: sending request to model %s", round_num, self.model)

            complete_kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": self.messages,
                "tools": tools,
                "temperature": self.temperature,
            }
            if self.tool_choice is not None:
                complete_kwargs["tool_choice"] = self.tool_choice

            response: ChatCompletionResponse = self.client.chat.complete(
                **complete_kwargs
            )

            choice = response.choices[0]
            tool_calls = choice.message.tool_calls

            if not tool_calls:
                # Model produced a final text response
                content = choice.message.content or ""
                logger.info("Model response (final): %s", content)
                self.messages.append(
                    AssistantMessage(content=content)
                )
                return content

            # Model wants to call tools
            logger.info(
                "Model requested %d tool call(s): %s",
                len(tool_calls),
                [tc.function.name for tc in tool_calls],
            )

            # Append the assistant message with tool_calls
            self.messages.append(
                AssistantMessage(
                    content=choice.message.content,
                    tool_calls=tool_calls,
                )
            )

            # Execute each tool call and append results
            for tool_call in tool_calls:
                function_name = tool_call.function.name
                arguments = json.loads(str(tool_call.function.arguments))

                logger.info(
                    "Executing tool: %s(%s)", function_name, arguments
                )

                try:
                    result = self.registry.call(function_name, **arguments)
                except Exception as exc:
                    result = json.dumps({"error": str(exc)})
                    logger.error(
                        "Tool %s raised an error: %s", function_name, exc
                    )

                self.messages.append(
                    ToolMessage(
                        name=function_name,
                        content=result,
                        tool_call_id=tool_call.id,
                    )
                )

        raise RuntimeError(
            f"Exceeded maximum of {self.max_rounds} tool-calling rounds. "
            "The model may be stuck in a tool-calling loop."
        )

    def reset(self) -> None:
        """Clear the conversation history."""
        self.messages.clear()
        logger.info("Conversation history cleared")
