from __future__ import annotations

from urllib.parse import quote_plus

import httpx
from bs4 import BeautifulSoup

from app.config import Settings
from app.models import Source


class SearchClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._client = client

    async def search(self, query: str, limit: int = 5) -> list[Source]:
        if not query.strip():
            return []
        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(
            timeout=self.settings.request_timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 research-workflow/0.1"},
        )
        try:
            if self.settings.search_provider.lower() == "tavily" and self.settings.tavily_api_key:
                return await self._tavily(client, query, limit)
            return await self._duckduckgo(client, query, limit)
        finally:
            if owns_client:
                await client.aclose()

    async def _tavily(self, client: httpx.AsyncClient, query: str, limit: int) -> list[Source]:
        response = await client.post(
            "https://api.tavily.com/search",
            json={"api_key": self.settings.tavily_api_key, "query": query, "max_results": limit},
        )
        response.raise_for_status()
        return [
            Source(title=item.get("title", "Untitled"), url=item.get("url", ""), snippet=item.get("content", ""))
            for item in response.json().get("results", [])[:limit]
        ]

    async def _duckduckgo(self, client: httpx.AsyncClient, query: str, limit: int) -> list[Source]:
        response = await client.get(f"https://html.duckduckgo.com/html/?q={quote_plus(query)}")
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        results: list[Source] = []
        for item in soup.select(".result"):
            anchor = item.select_one(".result__a")
            if anchor is None:
                continue
            snippet = item.select_one(".result__snippet")
            results.append(
                Source(
                    title=anchor.get_text(" ", strip=True),
                    url=str(anchor.get("href", "")),
                    snippet=snippet.get_text(" ", strip=True) if snippet else "",
                )
            )
            if len(results) >= limit:
                break
        return results
