from __future__ import annotations

import asyncio
from pathlib import Path
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from app.agents.base import AgentContext, AgentNode
from app.models import AgentResult, Source, TaskKind, TaskNode


class WebSearchAgent(AgentNode):
    async def run(self, task: TaskNode, context: AgentContext) -> AgentResult:
        sources = await context.search.search(
            str(task.payload.get("query", context.request.query)), int(task.payload.get("max_results", 5))
        )
        if not sources:
            return AgentResult(
                task_id=task.id,
                kind=TaskKind.WEB_SEARCH,
                content="No web search results were returned.",
                metadata={"empty": True},
            )
        evidence = "\n".join(f"- {source.title}: {source.snippet}" for source in sources)
        content = await context.llm.complete(
            "Summarize web evidence faithfully. Preserve uncertainty and do not invent facts.",
            f"Research question: {context.request.query}\nEvidence:\n{evidence}",
        )
        return AgentResult(task_id=task.id, kind=TaskKind.WEB_SEARCH, content=content, sources=sources)


class DocReaderAgent(AgentNode):
    async def run(self, task: TaskNode, context: AgentContext) -> AgentResult:
        texts: list[tuple[str, str]] = []
        for document in task.payload.get("documents", []):
            path = Path(str(document)).resolve()
            if not path.is_file():
                continue
            try:
                content = await asyncio.to_thread(path.read_text, encoding="utf-8", errors="replace")
            except OSError:
                continue
            texts.append((path.name, content[:100_000]))

        urls = [str(url) for url in task.payload.get("urls", [])]
        if urls:
            async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
                fetched = await asyncio.gather(*(self._fetch(client, url) for url in urls), return_exceptions=True)
            for url, result in zip(urls, fetched, strict=True):
                if isinstance(result, str) and result:
                    texts.append((url, result))

        if not texts:
            return AgentResult(
                task_id=task.id,
                kind=TaskKind.DOC_READ,
                content="No readable documents were supplied.",
                metadata={"empty": True},
            )

        joined = "\n\n".join(f"## {name}\n{text[:12_000]}" for name, text in texts)
        summary = await context.llm.complete(
            "Summarize the supplied documents for the research question. Identify agreements and conflicts.",
            f"Question: {context.request.query}\n\n{joined}",
        )
        sources = [
            Source(title=Path(name).name if not urlparse(name).scheme else name, url=name if urlparse(name).scheme else "")
            for name, _ in texts
        ]
        return AgentResult(task_id=task.id, kind=TaskKind.DOC_READ, content=summary, sources=sources)

    @staticmethod
    async def _fetch(client: httpx.AsyncClient, url: str) -> str:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return ""
        response = await client.get(url)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if "text" not in content_type and "html" not in content_type:
            return ""
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(" ", strip=True)[:100_000]


class DataQueryAgent(AgentNode):
    async def run(self, task: TaskNode, context: AgentContext) -> AgentResult:
        query = str(task.payload.get("query", ""))
        sources = await context.knowledge.query(query, int(task.payload.get("max_results", 5)))
        if not sources:
            return AgentResult(
                task_id=task.id,
                kind=TaskKind.DATA_QUERY,
                content="No matching knowledge-base records were found.",
                metadata={"empty": True},
            )
        evidence = "\n".join(f"- {item.title}: {item.snippet}" for item in sources)
        content = await context.llm.complete(
            "Answer from the supplied knowledge-base records only.", f"Query: {query}\nRecords:\n{evidence}"
        )
        return AgentResult(task_id=task.id, kind=TaskKind.DATA_QUERY, content=content, sources=sources)
