"""Tests for the local-only Ollama service and provider selection."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import requests

from ai_engine.local_model import LocalModel, LocalModelError
from ai_engine.provider import create_model, get_provider_config
from ollama_service import OllamaService, check_ollama, create_service


class FakeResponse:
    def __init__(self, data: dict, status_code: int = 200) -> None:
        self._data = data
        self.status_code = status_code
        self.text = ""

    def json(self) -> dict:
        return self._data

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class OllamaServiceTests(unittest.TestCase):
    def test_facade_creates_local_client(self) -> None:
        service = create_service(model="qwen2.5:3b", host="http://localhost:11434")
        self.assertIsInstance(service, OllamaService)
        self.assertIsInstance(service, LocalModel)
        self.assertEqual(service.model, "qwen2.5:3b")
        self.assertEqual(service.host, "http://localhost:11434")

    def test_offline_ollama_is_reported(self) -> None:
        status = check_ollama(host="http://127.0.0.1:1")
        self.assertFalse(status.connected)
        self.assertFalse(status.model_available)
        self.assertIn("not reachable", status.message)

    def test_missing_model_is_reported(self) -> None:
        response = FakeResponse({"models": [{"name": "llama3.2:1b"}]})
        with patch("ai_engine.local_model.requests.get", return_value=response):
            status = check_ollama(host="http://example.test", model="qwen2.5:3b")

        self.assertTrue(status.connected)
        self.assertFalse(status.model_available)
        self.assertIn("ollama pull qwen2.5:3b", status.message)

    def test_ready_status_and_generation(self) -> None:
        tags = FakeResponse({"models": [{"name": "qwen2.5:3b"}]})
        generated = FakeResponse({"response": "  Local answer.  "})
        with patch("ai_engine.local_model.requests.get", return_value=tags), patch(
            "ai_engine.local_model.requests.post", return_value=generated
        ) as post:
            service = create_service(model="qwen2.5:3b", host="http://example.test")
            status = service.test_connection()
            answer = service.generate("Hello", max_tokens=64)

        self.assertTrue(status.connected)
        self.assertTrue(status.model_available)
        self.assertTrue(status.verified)
        self.assertEqual(answer, "Local answer.")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "qwen2.5:3b")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"]["num_predict"], 64)

    def test_timeout_message(self) -> None:
        tags = FakeResponse({"models": [{"name": "qwen2.5:3b"}]})
        with patch("ai_engine.local_model.requests.get", return_value=tags), patch(
            "ai_engine.local_model.requests.post",
            side_effect=requests.exceptions.Timeout,
        ):
            service = create_service(model="qwen2.5:3b", host="http://example.test")
            with self.assertRaisesRegex(LocalModelError, "timed out"):
                service.generate("Hello", max_tokens=64)

    def test_missing_model_generation_is_clear(self) -> None:
        tags = FakeResponse({"models": [{"name": "qwen2.5:3b"}]})
        missing = FakeResponse({"error": "model not found"}, status_code=404)
        with patch("ai_engine.local_model.requests.get", return_value=tags), patch(
            "ai_engine.local_model.requests.post", return_value=missing
        ):
            service = create_service(model="qwen2.5:3b", host="http://example.test")
            with self.assertRaisesRegex(LocalModelError, "ollama pull"):
                service.generate("Hello")


class LocalProviderTests(unittest.TestCase):
    def test_provider_is_always_local(self) -> None:
        env = {"OLLAMA_HOST": "http://127.0.0.1:11434", "OLLAMA_MODEL": "qwen2.5:3b"}
        with patch.dict(os.environ, env, clear=True):
            config = get_provider_config()
            model = create_model(config)

        self.assertEqual(config.mode, "local")
        self.assertEqual(config.label, "Local Ollama")
        self.assertFalse(config.hosted)
        self.assertEqual(config.model, "qwen2.5:3b")
        self.assertIsInstance(model, LocalModel)

    def test_provider_ignores_cloud_keys(self) -> None:
        env = {
            "GEMINI_API_KEY": "should-not-be-used",
            "AI_API_KEY": "should-not-be-used",
            "OLLAMA_MODEL": "qwen2.5:3b",
        }
        with patch.dict(os.environ, env, clear=True):
            config = get_provider_config()
            model = create_model(config)

        self.assertEqual(config.mode, "local")
        self.assertIsInstance(model, LocalModel)
        self.assertFalse(hasattr(model, "api_key"))


if __name__ == "__main__":
    unittest.main()
