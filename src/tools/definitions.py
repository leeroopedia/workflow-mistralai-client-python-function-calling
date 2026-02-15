"""Tool registry for defining and managing function calling tools.

Provides a registry pattern for registering Python functions with their
JSON Schema definitions so they can be exposed to Mistral models as tools.
"""

import json
import logging
from typing import Any, Callable, Dict, List, Optional

from mistralai.client.models import Function, Tool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Registry that maps tool schemas to their Python implementations.

    Usage:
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
            return json.dumps({"temperature": 72, "unit": "F"})

        tools = registry.get_tool_definitions()
        result = registry.call("get_weather", city="London")
    """

    def __init__(self) -> None:
        self._functions: Dict[str, Callable[..., str]] = {}
        self._tools: List[Tool] = []

    def register(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
    ) -> Callable:
        """Decorator to register a function as a tool.

        Args:
            name: Function name the model will use to request this tool.
            description: Human-readable description of what the function does.
            parameters: JSON Schema dict describing the function's parameters.

        Returns:
            The original function, unmodified.
        """

        def decorator(func: Callable[..., str]) -> Callable[..., str]:
            self._functions[name] = func
            self._tools.append(
                Tool(
                    function=Function(
                        name=name,
                        description=description,
                        parameters=parameters,
                    )
                )
            )
            logger.debug("Registered tool: %s", name)
            return func

        return decorator

    def add(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        func: Callable[..., str],
    ) -> None:
        """Register a function as a tool imperatively (non-decorator style).

        Args:
            name: Function name the model will use to request this tool.
            description: Human-readable description of what the function does.
            parameters: JSON Schema dict describing the function's parameters.
            func: The callable to invoke when the tool is called.
        """
        self._functions[name] = func
        self._tools.append(
            Tool(
                function=Function(
                    name=name,
                    description=description,
                    parameters=parameters,
                )
            )
        )
        logger.debug("Registered tool: %s", name)

    def get_tool_definitions(self) -> List[Tool]:
        """Return all registered Tool objects for passing to chat.complete(tools=...).

        Returns:
            List of Tool schema objects.
        """
        return list(self._tools)

    def call(self, name: str, **kwargs: Any) -> str:
        """Invoke a registered function by name.

        Args:
            name: The registered function name.
            **kwargs: Arguments to pass to the function.

        Returns:
            The function's string result.

        Raises:
            KeyError: If the function name is not registered.
        """
        if name not in self._functions:
            registered = ", ".join(self._functions.keys()) or "(none)"
            raise KeyError(
                f"Unknown tool '{name}'. Registered tools: {registered}"
            )
        logger.info("Calling tool: %s(%s)", name, kwargs)
        result = self._functions[name](**kwargs)
        logger.debug("Tool %s returned: %s", name, result)
        return result

    def has(self, name: str) -> bool:
        """Check if a tool is registered.

        Args:
            name: The function name to check.

        Returns:
            True if the tool is registered.
        """
        return name in self._functions

    @property
    def names(self) -> List[str]:
        """Return the names of all registered tools."""
        return list(self._functions.keys())
