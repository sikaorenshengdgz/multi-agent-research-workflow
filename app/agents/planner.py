from __future__ import annotations

from app.models import Plan, ResearchRequest, TaskKind, TaskNode


class PlannerAgent:
    """Builds a deterministic DAG from requested research inputs."""

    def plan(self, request: ResearchRequest) -> Plan:
        nodes: list[TaskNode] = []
        evidence: list[str] = []

        web = TaskNode(
            id="web-search",
            kind=TaskKind.WEB_SEARCH,
            title="Search the web",
            payload={"query": request.query, "max_results": request.max_results},
        )
        nodes.append(web)
        evidence.append(web.id)

        if request.urls or request.documents:
            doc = TaskNode(
                id="document-reader",
                kind=TaskKind.DOC_READ,
                title="Read and summarize documents",
                payload={"urls": request.urls, "documents": request.documents},
            )
            nodes.append(doc)
            evidence.append(doc.id)

        if request.knowledge_query:
            data = TaskNode(
                id="data-query",
                kind=TaskKind.DATA_QUERY,
                title="Query the knowledge base",
                payload={"query": request.knowledge_query, "max_results": request.max_results},
            )
            nodes.append(data)
            evidence.append(data.id)

        nodes.extend(
            [
                TaskNode(id="aggregate", kind=TaskKind.AGGREGATE, title="Merge evidence", dependencies=evidence),
                TaskNode(id="reflect", kind=TaskKind.REFLECT, title="Check evidence quality", dependencies=["aggregate"]),
                TaskNode(id="report", kind=TaskKind.REPORT, title="Generate structured report", dependencies=["aggregate", "reflect"]),
            ]
        )
        plan = Plan(nodes=nodes)
        plan.validate_dag()
        return plan
