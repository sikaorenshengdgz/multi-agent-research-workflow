from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class TaskKind(StrEnum):
    WEB_SEARCH = "web_search"
    DOC_READ = "doc_read"
    DATA_QUERY = "data_query"
    AGGREGATE = "aggregate"
    REFLECT = "reflect"
    REPORT = "report"


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"
    SKIPPED = "skipped"


class ResearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    urls: list[str] = Field(default_factory=list, max_length=20)
    documents: list[str] = Field(default_factory=list, max_length=20)
    knowledge_query: str | None = Field(default=None, max_length=2000)
    max_results: int = Field(5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query cannot be blank")
        return value


class TaskNode(BaseModel):
    id: str
    kind: TaskKind
    title: str
    dependencies: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)


class Plan(BaseModel):
    nodes: list[TaskNode]

    def validate_dag(self) -> None:
        ids = {node.id for node in self.nodes}
        if len(ids) != len(self.nodes):
            raise ValueError("task ids must be unique")
        for node in self.nodes:
            missing = set(node.dependencies) - ids
            if missing:
                raise ValueError(f"{node.id} has missing dependencies: {sorted(missing)}")
        visiting: set[str] = set()
        visited: set[str] = set()
        by_id = {node.id: node for node in self.nodes}

        def visit(node_id: str) -> None:
            if node_id in visiting:
                raise ValueError("task graph contains a cycle")
            if node_id in visited:
                return
            visiting.add(node_id)
            for dependency in by_id[node_id].dependencies:
                visit(dependency)
            visiting.remove(node_id)
            visited.add(node_id)

        for task_id in ids:
            visit(task_id)


class Source(BaseModel):
    title: str
    url: str = ""
    snippet: str = ""


class AgentResult(BaseModel):
    task_id: str
    kind: TaskKind
    content: str
    sources: list[Source] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Reflection(BaseModel):
    score: float = Field(ge=0, le=1)
    passed: bool
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


class Report(BaseModel):
    title: str
    executive_summary: str
    findings: list[str]
    sources: list[Source]
    limitations: list[str]
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ProgressEvent(BaseModel):
    run_id: str
    task_id: str | None = None
    agent: str
    status: TaskStatus
    message: str
    progress: float = Field(ge=0, le=1)
    attempt: int = 1
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RunState(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    status: TaskStatus = TaskStatus.PENDING
    events: list[ProgressEvent] = Field(default_factory=list)
    report: Report | None = None
    error: str | None = None
