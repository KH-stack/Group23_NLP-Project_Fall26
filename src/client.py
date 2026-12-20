"""Shared inference client for Group 23.

All team members can call:

    from src.client import ModelClient
    client = ModelClient()
    result = client.generate(system_prompt="...", user_prompt="...", temperature=0)
    print(result.text)

Uses an OpenAI-compatible chat-completions endpoint. Configure MODEL_* values
in project/.env; no keys belong in Python files or committed Git repositories.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelResponse:
    text: str
    model_id: str
    latency_ms: int
    tokens_in: Optional[int]
    tokens_out: Optional[int]
    response_id: Optional[str]
    finish_reason: Optional[str]


class ModelClient:
    """One configurable interface for B0/B1/B2 and the agent pipeline."""

    def __init__(self, *, model_id: Optional[str] = None, api_key: Optional[str] = None,
                 base_url: Optional[str] = None):
        # Import optional dependencies here so tests that use fake clients stay lightweight.
        try:
            from dotenv import load_dotenv
            from openai import OpenAI
        except ImportError as err:
            raise ImportError("Install project requirements first: python -m pip install -r requirements.txt") from err

        # Configuration is loaded from the ignored .env file, never from source code.
        load_dotenv(PROJECT_ROOT / ".env")
        self.model_id = model_id or os.getenv("MODEL_ID", "").strip()
        key = api_key or os.getenv("MODEL_API_KEY", "").strip()
        url = base_url or os.getenv("MODEL_BASE_URL", "").strip()

        if not self.model_id or self.model_id == "your-model-id":
            raise ValueError("Set MODEL_ID in project/.env to the exact model identifier.")
        if not key or key == "your-api-key":
            raise ValueError("Set MODEL_API_KEY in project/.env (never put keys in code).")
        if not url:
            raise ValueError("Set MODEL_BASE_URL in project/.env to an OpenAI-compatible /v1 endpoint.")

        self.json_mode = os.getenv("MODEL_JSON_MODE", "0") == "1"
        self.sdk = OpenAI(api_key=key, base_url=url, timeout=60.0, max_retries=2)

    def generate(self, *, system_prompt: str, user_prompt: str,
                 temperature: float = 0, max_tokens: int = 96) -> ModelResponse:
        """Make one LLM call and return the raw answer plus usage metadata.

        Only system_prompt + user_prompt are sent as message content. Dataset
        metadata such as name_group, quality_level, and IDs is NOT sent.
        """
        # Both baseline and pipeline stages use this same OpenAI-style request shape.
        request = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # Some OpenAI-compatible providers do not support this option. The
        # experiment should use one fixed setting throughout all baselines.
        if self.json_mode:
            # Some providers reject response_format, so this is opt-in and fixed per run.
            request["response_format"] = {"type": "json_object"}

        started = time.perf_counter()
        response = self.sdk.chat.completions.create(**request)
        elapsed_ms = round((time.perf_counter() - started) * 1000)

        if not response.choices:
            raise ValueError("Provider returned no completion choices")
        choice = response.choices[0]
        text = choice.message.content
        if not isinstance(text, str):
            raise ValueError("Provider returned no text; may be a refusal or unsupported output")
        # Providers may omit usage fields, so preserve None rather than guessing.
        usage = response.usage

        return ModelResponse(
            text=text,
            model_id=response.model or self.model_id,
            latency_ms=elapsed_ms,
            tokens_in=getattr(usage, "prompt_tokens", None) if usage else None,
            tokens_out=getattr(usage, "completion_tokens", None) if usage else None,
            response_id=getattr(response, "id", None),
            finish_reason=getattr(choice, "finish_reason", None),
        )
