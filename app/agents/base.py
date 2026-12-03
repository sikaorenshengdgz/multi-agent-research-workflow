from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from app.models import AgentResult, ResearchRequest, TaskNode
from app.services.knowledge import KnowledgeBase
from app.services.llm import LLMClient
from app.services.search import SearchClient


@dataclass(slots=True)
class AgentContext:
    run_id: str
    request: ResearchRequest
    llm: LLMClient
    search: SearchClient
    knowledge: KnowledgeBase
    results: dict[str, AgentResult] = field(default_factory=dict)


class AgentNode(ABC):
    """An independently executable and testable agent subgraph node."""

    @abstractmethod
    async def run(self, task: TaskNode, context: AgentContext) -> AgentResult:
        raise NotImplementedError
