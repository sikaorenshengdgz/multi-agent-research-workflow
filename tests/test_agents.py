from pathlib import Path

import pytest

from app.agents.base import AgentContext
from app.agents.planner import PlannerAgent
from app.agents.research import DataQueryAgent, WebSearchAgent
from app.agents.synthesis import ReflectionAgent
from app.config import Settings
from app.models import AgentResult, ResearchRequest, Source, TaskKind, TaskNode
from app.services.knowledge import KnowledgeBase
from app.services.llm import LLMClient


class FakeSearch:
    async def search(self, query: str, limit: int = 5) -> list[Source]:
        return [Source(title="A", url="https://a.test", snippet=f"evidence about {query}")]


@pytest.mark.asyncio
async def test_web_search_agent_is_independently_executable(tmp_path: Path) -> None:
    settings = Settings(database_path=str(tmp_path / "db.sqlite"))
    request = ResearchRequest(query="reliable agents")
    task = PlannerAgent().plan(request).nodes[0]
    context = AgentContext(
        run_id="run",
        request=request,
        llm=LLMClient(settings),
        search=FakeSearch(),  # type: ignore[arg-type]
        knowledge=KnowledgeBase(settings.database_path),
    )
    result = await WebSearchAgent().run(task, context)
    assert result.sources[0].title == "A"
    assert "reliable agents" in result.content


@pytest.mark.asyncio
async def test_data_query_handles_empty_results(tmp_path: Path) -> None:
    settings = Settings(database_path=str(tmp_path / "db.sqlite"))
    knowledge = KnowledgeBase(settings.database_path)
    await knowledge.initialize()
    request = ResearchRequest(query="q", knowledge_query="missing")
    task = next(node for node in PlannerAgent().plan(request).nodes if node.id == "data-query")
    context = AgentContext(
        run_id="run",
        request=request,
        llm=LLMClient(settings),
        search=FakeSearch(),  # type: ignore[arg-type]
        knowledge=knowledge,
    )
    result = await DataQueryAgent().run(task, context)
    assert result.metadata["empty"] is True


@pytest.mark.asyncio
async def test_reflection_retries_low_quality_synthesis(tmp_path: Path) -> None:
    settings = Settings(database_path=str(tmp_path / "db.sqlite"))
    request = ResearchRequest(query="quality")
    context = AgentContext(
        run_id="run",
        request=request,
        llm=LLMClient(settings),
        search=FakeSearch(),  # type: ignore[arg-type]
        knowledge=KnowledgeBase(settings.database_path),
        results={
            "aggregate": AgentResult(
                task_id="aggregate",
                kind=TaskKind.AGGREGATE,
                content="thin",
                sources=[Source(title="only")],
            )
        },
    )
    task = TaskNode(id="reflect", kind=TaskKind.REFLECT, title="reflect", dependencies=["aggregate"])
    result = await ReflectionAgent(0.9).run(task, context)
    assert result.metadata["retried"] is True
