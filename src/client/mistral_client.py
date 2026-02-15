"""Mistral client initialization and configuration.

Handles creating and configuring the Mistral API client, including
API key resolution and optional server URL overrides.
"""

import logging
import os
from typing import Optional

from mistralai.client import Mistral

logger = logging.getLogger(__name__)


def create_client(
    api_key: Optional[str] = None,
    server_url: Optional[str] = None,
    timeout_ms: Optional[int] = None,
) -> Mistral:
    """Create and return a configured Mistral client.

    The API key is resolved in this order:
    1. Explicit ``api_key`` argument
    2. ``MISTRAL_API_KEY`` environment variable

    Args:
        api_key: Mistral API key. Falls back to MISTRAL_API_KEY env var.
        server_url: Optional base URL override for the Mistral API.
        timeout_ms: Optional request timeout in milliseconds.

    Returns:
        A configured Mistral client instance.

    Raises:
        ValueError: If no API key is provided or found in environment.
    """
    resolved_key = api_key or os.environ.get("MISTRAL_API_KEY")
    if not resolved_key:
        raise ValueError(
            "Mistral API key is required. Provide it via the api_key argument "
            "or set the MISTRAL_API_KEY environment variable."
        )

    kwargs = {"api_key": resolved_key}
    if server_url:
        kwargs["server_url"] = server_url
    if timeout_ms is not None:
        kwargs["timeout_ms"] = timeout_ms

    client = Mistral(**kwargs)
    logger.info("Mistral client initialized (model requests will use the API key provided)")
    return client
