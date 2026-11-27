"""Reusable Ollama service for ContentCraft's local AI features.

The implementation lives in :mod:`ai_engine.local_model`. This module gives the
application a stable, descriptive entry point for Ollama without duplicating
HTTP code. Every AI feature (content generation, abstractive summarization,
document summarization and rewriting) uses this service through the shared
``TextModel`` interface.

No external API key and no cloud AI service is used anywhere in this module.
"""

from __future__ import annotations

from typing import Optional

from ai_engine.local_model import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    DEFAULT_NUM_CTX,
    LocalModel,
    ModelStatus,
    get_default_host,
    get_default_model,
    normalize_host,
    setup_steps,
)
from ai_engine.errors import ModelError

LocalModelError = ModelError


class OllamaService(LocalModel):
    """Ollama client with a name that matches the local-only architecture."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: int = 300,
        num_ctx: int = DEFAULT_NUM_CTX,
    ) -> None:
        super().__init__(model=model, host=host, timeout=timeout, num_ctx=num_ctx)


def create_service(
    model: Optional[str] = None,
    host: Optional[str] = None,
) -> OllamaService:
    """Create an Ollama client from explicit values or environment defaults."""
    return OllamaService(
        model=(model or get_default_model()).strip() or DEFAULT_MODEL,
        host=normalize_host(host or get_default_host()),
    )


def check_ollama(host: Optional[str] = None, model: Optional[str] = None) -> ModelStatus:
    """Check that Ollama is running and the requested model is installed."""
    return create_service(model=model, host=host).check()


def generate_text(
    prompt: str,
    host: Optional[str] = None,
    model: Optional[str] = None,
    system: Optional[str] = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 1024,
    seed: Optional[int] = None,
) -> str:
    """Generate text with the local Ollama model."""
    return create_service(model=model, host=host).generate(
        prompt,
        system=system,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
    )


__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_MODEL",
    "DEFAULT_NUM_CTX",
    "LocalModelError",
    "ModelStatus",
    "OllamaService",
    "check_ollama",
    "create_service",
    "generate_text",
    "get_default_host",
    "get_default_model",
    "normalize_host",
    "setup_steps",
]
