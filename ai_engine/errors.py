"""Shared exceptions for the local Ollama provider."""

from __future__ import annotations


class ModelError(RuntimeError):
    """Raised when an AI model is unavailable or a generation request fails."""


LocalModelError = ModelError
