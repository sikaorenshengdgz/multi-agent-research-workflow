from __future__ import annotations

import json
from typing import Any

import httpx

from app.config import Settings


class LLMClient:
    """Small OpenAI-compatible client with a deterministic offline fallback."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._client = client

    @property
    def enabled(self) -> bool:
        return bool(self.settings.llm_api_key)

    async def complete(self, system: str, user: str) -> str:
        if not self.enabled:
            return self._fallback(user)
        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=self.settings.request_timeout_seconds)
        try:
            response = await client.post(
                f"{self.settings.llm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.llm_api_key}"},
                json={
                    "model": self.settings.llm_model,
                    "temperature": 0.2,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        finally:
            if owns_client:
                await client.aclose()

    @staticmethod
    def _fallback(text: str) -> str:
        compact = " ".join(text.split())
        if len(compact) > 900:
            compact = compact[:897] + "..."
        return compact or "No content was available."

    async def complete_json(self, system: str, user: str) -> dict[str, Any]:
        raw = await self.complete(system + " Return valid JSON only.", user)
        raw = raw.strip().removeprefix("```json").removesuffix("```").strip()
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return {"text": raw}
        return value if isinstance(value, dict) else {"value": value}
