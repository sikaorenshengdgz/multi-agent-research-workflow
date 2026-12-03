import asyncio
from pathlib import Path

import pytest

from app.agents.base import AgentContext, AgentNode
from app.config import Settings
from app.models import AgentResult, Plan, ResearchRequest, Source, TaskKind, TaskNode, TaskStatus
from app.services.knowledge import KnowledgeBase
from app.services.llm import LLMClient
from app.workflow import ResearchWorkflow


class FakeSearch:
    async def search(self, query: str, limit: int = 5) -> list[Source]:
        return [
            Source(title="One", url="https://one.test", snippet="Substantial first evidence. " * 20),
            Source(title="Two", url="https://two.test", snippet="Independent second evidence. " * 20),
        ]


class FlakyAgent(AgentNode):
    def __init__(self) -> None:
        self.calls = 0

    async def run(self, task: TaskNode, context: AgentContext) -> AgentResult:
        self.calls += 1
        if self.calls == 1:
            raise asyncio.TimeoutError
        return AgentResult(task_id=task.id, kind=task.kind, content="recovered")


class ConcurrencyProbeAgent(AgentNode):
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0

    async def run(self, task: TaskNode, context: AgentContext) -> AgentResult:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.05)
        self.active -= 1
        return AgentResult(task_id=task.id, kind=task.kind, content=task.id)


@pytest.mark.asyncio
async def test_end_to_end_workflow(tmp_path: Path) -> None:
    settings = Settings(database_path=str(tmp_path / "db.sqlite"), max_retries=1)
    knowledge = KnowledgeBase(settings.database_path)
    await knowledge.initialize()
    workflow = ResearchWorkflow(
        settings,
        llm=LLMClient(settings),
        search=FakeSearch(),  # type: ignore[arg-type]
        knowledge=knowledge,
    )
    state = await workflow.execute(ResearchRequest(query="How do robust agent workflows work?"))
    assert state.status == TaskStatus.COMPLETED
    assert state.report is not None
    assert len(state.report.sources) == 2
    assert state.events[-1].progress == 1.0


@pytest.mark.asyncio
async def test_retry_transient_timeout(tmp_path: Path) -> None:
    settings = Settings(database_path=str(tmp_path / "db.sqlite"), max_retries=1)
    flaky = FlakyAgent()
    workflow = ResearchWorkflow(settings, agents={TaskKind.WEB_SEARCH: flaky})
    task = TaskNode(id="web", kind=TaskKind.WEB_SEARCH, title="web")
    context = AgentContext(
        run_id="run",
        request=ResearchRequest(query="q"),
        llm=workflow.llm,
        search=workflow.search,
        knowledge=workflow.knowledge,
    )
    events = []

    async def collect(event) -> None:
        events.append(event)

    result = await workflow._run_with_retry(task, context, collect, 1)
    assert result.content == "recovered"
    assert flaky.calls == 2
    assert any(event.status == TaskStatus.RETRYING for event in events)


@pytest.mark.asyncio
async def test_independent_nodes_run_concurrently(tmp_path: Path) -> None:
    settings = Settings(database_path=str(tmp_path / "db.sqlite"), max_concurrency=2)
    probe = ConcurrencyProbeAgent()
    workflow = ResearchWorkflow(settings, agents={TaskKind.WEB_SEARCH: probe})
    context = AgentContext(
        run_id="run",
        request=ResearchRequest(query="q"),
        llm=workflow.llm,
        search=workflow.search,
        knowledge=workflow.knowledge,
    )
    plan = Plan(
        nodes=[
            TaskNode(id="one", kind=TaskKind.WEB_SEARCH, title="one"),
            TaskNode(id="two", kind=TaskKind.WEB_SEARCH, title="two"),
        ]
    )

    async def discard(event) -> None:
        pass

    await workflow._run_plan(plan, context, discard)
    assert probe.max_active == 2
