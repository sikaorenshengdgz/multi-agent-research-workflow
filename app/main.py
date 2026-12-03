from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, status

from app.config import get_settings
from app.models import ResearchRequest, RunState, TaskStatus
from app.runtime import RunManager
from app.services.knowledge import KnowledgeBase
from app.workflow import ResearchWorkflow


settings = get_settings()
knowledge = KnowledgeBase(settings.database_path)
workflow = ResearchWorkflow(settings, knowledge=knowledge)
manager = RunManager(workflow)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await knowledge.initialize()
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="DAG-based multi-agent research with live WebSocket progress.",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/research", response_model=RunState, status_code=status.HTTP_202_ACCEPTED)
async def start_research(request: ResearchRequest) -> RunState:
    return await manager.start(request)


@app.get("/v1/research/{run_id}", response_model=RunState)
async def get_research(run_id: str) -> RunState:
    record = manager.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="run not found")
    return record.state


@app.websocket("/v1/research/{run_id}/events")
async def research_events(websocket: WebSocket, run_id: str) -> None:
    record = manager.get(run_id)
    if record is None:
        await websocket.close(code=4404, reason="run not found")
        return
    await websocket.accept()
    for event in record.state.events:
        await websocket.send_json(event.model_dump(mode="json"))
    queue = manager.subscribe(run_id)
    if queue is None:
        await websocket.close(code=4404)
        return
    try:
        while True:
            if record.state.status in {TaskStatus.COMPLETED, TaskStatus.FAILED} and queue.empty():
                await websocket.send_json({"type": "end", "status": record.state.status.value})
                break
            try:
                event = await asyncio.wait_for(queue.get(), timeout=5)
                await websocket.send_json(event.model_dump(mode="json"))
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "heartbeat"})
    except WebSocketDisconnect:
        pass
    finally:
        manager.unsubscribe(run_id, queue)
