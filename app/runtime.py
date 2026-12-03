from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from app.models import ProgressEvent, ResearchRequest, RunState
from app.workflow import ResearchWorkflow


@dataclass
class RunRecord:
    state: RunState
    subscribers: set[asyncio.Queue[ProgressEvent]] = field(default_factory=set)
    task: asyncio.Task[RunState] | None = None


class RunManager:
    def __init__(self, workflow: ResearchWorkflow) -> None:
        self.workflow = workflow
        self.runs: dict[str, RunRecord] = {}
        self._lock = asyncio.Lock()

    async def start(self, request: ResearchRequest) -> RunState:
        state = RunState()
        record = RunRecord(state=state)
        async with self._lock:
            self.runs[state.id] = record

        async def publish(event: ProgressEvent) -> None:
            for queue in tuple(record.subscribers):
                try:
                    queue.put_nowait(event)
                except asyncio.QueueFull:
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                    queue.put_nowait(event)

        record.task = asyncio.create_task(self.workflow.execute(request, state, publish))
        return state

    def get(self, run_id: str) -> RunRecord | None:
        return self.runs.get(run_id)

    def subscribe(self, run_id: str) -> asyncio.Queue[ProgressEvent] | None:
        record = self.get(run_id)
        if record is None:
            return None
        queue: asyncio.Queue[ProgressEvent] = asyncio.Queue(maxsize=100)
        record.subscribers.add(queue)
        return queue

    def unsubscribe(self, run_id: str, queue: asyncio.Queue[ProgressEvent]) -> None:
        record = self.get(run_id)
        if record:
            record.subscribers.discard(queue)
