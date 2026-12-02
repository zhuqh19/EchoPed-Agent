"""Shared, lazily initialized OpenAI-compatible client."""
from __future__ import annotations

from typing import Optional
from openai import OpenAI
from echoped_settings import API_KEY, BASE_URL

_CLIENT: Optional[OpenAI] = None


def get_client() -> OpenAI:
    """Initialize the API client lazily so imports do not require an API key."""
    global _CLIENT
    if _CLIENT is None:
        if not API_KEY.strip():
            raise RuntimeError(
                "API key not configured. Edit API_KEY in echoped_settings.py."
            )
        _CLIENT = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    return _CLIENT
