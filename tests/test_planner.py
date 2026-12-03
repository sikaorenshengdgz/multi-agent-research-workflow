import pytest

from app.agents.planner import PlannerAgent
from app.models import Plan, ResearchRequest, TaskKind, TaskNode


def test_planner_builds_dependencies_for_all_sources() -> None:
    plan = PlannerAgent().plan(
        ResearchRequest(
            query="agent workflow reliability",
            urls=["https://example.com"],
            documents=["notes.txt"],
            knowledge_query="retry policy",
        )
    )
    by_id = {node.id: node for node in plan.nodes}
    assert by_id["aggregate"].dependencies == ["web-search", "document-reader", "data-query"]
    assert by_id["reflect"].dependencies == ["aggregate"]
    assert by_id["report"].dependencies == ["aggregate", "reflect"]
    plan.validate_dag()


def test_planner_omits_unused_optional_nodes() -> None:
    plan = PlannerAgent().plan(ResearchRequest(query="minimal research"))
    assert [node.kind for node in plan.nodes] == [
        TaskKind.WEB_SEARCH,
        TaskKind.AGGREGATE,
        TaskKind.REFLECT,
        TaskKind.REPORT,
    ]


def test_plan_rejects_cycles() -> None:
    plan = Plan(
        nodes=[
            TaskNode(id="a", kind=TaskKind.AGGREGATE, title="a", dependencies=["b"]),
            TaskNode(id="b", kind=TaskKind.REFLECT, title="b", dependencies=["a"]),
        ]
    )
    with pytest.raises(ValueError, match="cycle"):
        plan.validate_dag()
