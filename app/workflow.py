from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import httpx

from app.agents.base import AgentContext, AgentNode
from app.agents.planner import PlannerAgent
from app.agents.research import DataQueryAgent, DocReaderAgent, WebSearchAgent
from app.agents.synthesis import AggregatorAgent, ReflectionAgent, ReportAgent
from app.config import Settings
from app.models import (
    AgentResult,
    Plan,
    ProgressEvent,
    Report,
    ResearchRequest,
    RunState,
    TaskKind,
    TaskNode,
    TaskStatus,
)
from app.services.knowledge import KnowledgeBase
from app.services.llm import LLMClient
from app.services.search import SearchClient


EventHandler = Callable[[ProgressEvent], Awaitable[None]]
TRANSIENT_ERRORS = (asyncio.TimeoutError, httpx.TimeoutException, httpx.NetworkError, httpx.HTTPStatusError)


class WorkflowError(RuntimeError):
    pass


class ResearchWorkflow:
    def __init__(
        self,
        settings: Settings,
        *,
        llm: LLMClient | None = None,
        search: SearchClient | None = None,
        knowledge: KnowledgeBase | None = None,
        agents: dict[TaskKind, AgentNode] | None = None,
    ) -> None:
        self.settings = settings
        self.planner = PlannerAgent()
        self.llm = llm or LLMClient(settings)
        self.search = search or SearchClient(settings)
        self.knowledge = knowledge or KnowledgeBase(settings.database_path)
        self.agents = agents or {
            TaskKind.WEB_SEARCH: WebSearchAgent(),
            TaskKind.DOC_READ: DocReaderAgent(),
            TaskKind.DATA_QUERY: DataQueryAgent(),
            TaskKind.AGGREGATE: AggregatorAgent(),
            TaskKind.REFLECT: ReflectionAgent(settings.reflection_threshold),
            TaskKind.REPORT: ReportAgent(),
        }

    async def execute(
        self,
        request: ResearchRequest,
        run_state: RunState | None = None,
        on_event: EventHandler | None = None,
    ) -> RunState:
        state = run_state or RunState()
        context = AgentContext(
            run_id=state.id,
            request=request,
            llm=self.llm,
            search=self.search,
            knowledge=self.knowledge,
        )

        async def emit(event: ProgressEvent) -> None:
            state.events.append(event)
            if on_event:
                await on_event(event)

        plan = self.planner.plan(request)
        state.status = TaskStatus.RUNNING
        await emit(
            ProgressEvent(
                run_id=state.id,
                agent="planner",
                status=TaskStatus.COMPLETED,
                message=f"Created {len(plan.nodes)} task nodes",
                progress=0.03,
            )
        )

        try:
            await self._run_plan(plan, context, emit)
            report_payload = context.results["report"].metadata["report"]
            state.report = Report.model_validate(report_payload)
            state.status = TaskStatus.COMPLETED
            await emit(
                ProgressEvent(
                    run_id=state.id,
                    agent="workflow",
                    status=TaskStatus.COMPLETED,
                    message="Research report completed",
                    progress=1.0,
                )
            )
        except Exception as exc:
            state.status = TaskStatus.FAILED
            state.error = str(exc)
            await emit(
                ProgressEvent(
                    run_id=state.id,
                    agent="workflow",
                    status=TaskStatus.FAILED,
                    message=str(exc),
                    progress=self._progress(plan, context),
                )
            )
        return state

    async def _run_plan(self, plan: Plan, context: AgentContext, emit: EventHandler) -> None:
        pending = {node.id: node for node in plan.nodes}
        semaphore = asyncio.Semaphore(self.settings.max_concurrency)
        total = len(plan.nodes)

        while pending:
            ready = [
                node
                for node in pending.values()
                if all(dependency in context.results for dependency in node.dependencies)
            ]
            if not ready:
                raise WorkflowError("No runnable nodes remain; the plan is blocked")

            async def run_ready(node: TaskNode) -> tuple[str, AgentResult]:
                async with semaphore:
                    result = await self._run_with_retry(node, context, emit, total)
                    return node.id, result

            completed = await asyncio.gather(*(run_ready(node) for node in ready))
            for task_id, result in completed:
                context.results[task_id] = result
                pending.pop(task_id)

    async def _run_with_retry(
        self,
        task: TaskNode,
        context: AgentContext,
        emit: EventHandler,
        total: int,
    ) -> AgentResult:
        agent = self.agents[task.kind]
        last_error: Exception | None = None
        for attempt in range(1, self.settings.max_retries + 2):
            status = TaskStatus.RUNNING if attempt == 1 else TaskStatus.RETRYING
            await emit(
                ProgressEvent(
                    run_id=context.run_id,
                    task_id=task.id,
                    agent=task.kind.value,
                    status=status,
                    message=task.title,
                    progress=len(context.results) / total,
                    attempt=attempt,
                )
            )
            try:
                result = await asyncio.wait_for(agent.run(task, context), timeout=self.settings.agent_timeout_seconds)
                await emit(
                    ProgressEvent(
                        run_id=context.run_id,
                        task_id=task.id,
                        agent=task.kind.value,
                        status=TaskStatus.COMPLETED,
                        message=f"{task.title} completed",
                        progress=(len(context.results) + 1) / total,
                        attempt=attempt,
                    )
                )
                return result
            except TRANSIENT_ERRORS as exc:
                last_error = exc
                if attempt <= self.settings.max_retries:
                    await asyncio.sleep(min(0.25 * 2 ** (attempt - 1), 2.0))
                    continue
                break
            except Exception as exc:
                last_error = exc
                break
        message = f"{task.id} failed after retries: {last_error}"
        await emit(
            ProgressEvent(
                run_id=context.run_id,
                task_id=task.id,
                agent=task.kind.value,
                status=TaskStatus.FAILED,
                message=message,
                progress=len(context.results) / total,
                attempt=self.settings.max_retries + 1,
            )
        )
        raise WorkflowError(message) from last_error

    @staticmethod
    def _progress(plan: Plan, context: AgentContext) -> float:
        return len(context.results) / max(len(plan.nodes), 1)
