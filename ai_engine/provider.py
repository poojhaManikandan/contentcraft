"""Local-only provider selection for ContentCraft.

ContentCraft always uses Ollama running on the local machine (or a locally
trusted Ollama host). Settings are read from the environment first, then from
Streamlit secrets so the same code works in local development and Docker.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from ai_engine.local_model import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    LocalModel,
    get_default_host,
    get_default_model,
    normalize_host,
)
from ai_engine.model_client import TextModel


def _read_setting(name: str, default: str = "") -> str:
    """Read a setting from the environment first, then Streamlit secrets."""
    value = os.getenv(name)
    if value and value.strip():
        return value.strip()

    try:
        import streamlit as st

        secret = st.secrets.get(name)
        if secret is not None and str(secret).strip():
            return str(secret).strip()
    except Exception:
        pass
    return default


@dataclass(frozen=True)
class ProviderConfig:
    """Non-secret description of the local Ollama provider."""

    mode: str
    label: str
    model: str
    endpoint: str
    hosted: bool = False
    key_configured: bool = True


def get_provider_config() -> ProviderConfig:
    """Return the active local Ollama configuration."""
    return ProviderConfig(
        mode="local",
        label="Local Ollama",
        model=_read_setting("OLLAMA_MODEL", get_default_model() or DEFAULT_MODEL),
        endpoint=normalize_host(_read_setting("OLLAMA_HOST", get_default_host() or DEFAULT_HOST)),
    )


def create_model(config: Optional[ProviderConfig] = None) -> TextModel:
    """Create the local Ollama client."""
    config = config or get_provider_config()
    return LocalModel(model=config.model, host=config.endpoint)


def model_description(config: Optional[ProviderConfig] = None) -> str:
    """Return a short label for captions and result metadata."""
    config = config or get_provider_config()
    return f"{config.model} via {config.label}"
