from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path

from app.models import Source


class KnowledgeBase:
    def __init__(self, database_path: str) -> None:
        self.path = Path(database_path)

    async def initialize(self) -> None:
        await asyncio.to_thread(self._initialize_sync)

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_sync(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute("CREATE VIRTUAL TABLE IF NOT EXISTS documents USING fts5(title, content, url UNINDEXED)")
            connection.commit()

    async def add(self, title: str, content: str, url: str = "") -> None:
        await asyncio.to_thread(self._add_sync, title, content, url)

    def _add_sync(self, title: str, content: str, url: str) -> None:
        with closing(self._connect()) as connection:
            connection.execute("INSERT INTO documents(title, content, url) VALUES (?, ?, ?)", (title, content, url))
            connection.commit()

    async def query(self, query: str, limit: int = 5) -> list[Source]:
        if not query.strip():
            return []
        return await asyncio.to_thread(self._query_sync, query, limit)

    def _query_sync(self, query: str, limit: int) -> list[Source]:
        tokens = [token.replace('"', "") for token in query.split() if token.strip()]
        if not tokens:
            return []
        expression = " OR ".join(f'"{token}"' for token in tokens[:12])
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT title, url, snippet(documents, 1, '[', ']', '…', 24) AS snippet "
                "FROM documents WHERE documents MATCH ? ORDER BY rank LIMIT ?",
                (expression, limit),
            ).fetchall()
        return [Source(title=row["title"], url=row["url"], snippet=row["snippet"]) for row in rows]
