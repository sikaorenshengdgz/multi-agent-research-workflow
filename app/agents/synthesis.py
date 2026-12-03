from __future__ import annotations

import json
import re

from app.agents.base import AgentContext, AgentNode
from app.models import AgentResult, Reflection, Source, TaskKind, TaskNode


def _dependency_results(task: TaskNode, context: AgentContext) -> list[AgentResult]:
    return [context.results[item] for item in task.dependencies if item in context.results]


class AggregatorAgent(AgentNode):
    async def run(self, task: TaskNode, context: AgentContext) -> AgentResult:
        results = _dependency_results(task, context)
        usable = [item for item in results if not item.metadata.get("empty")]
        if not usable:
            return AgentResult(
                task_id=task.id,
                kind=TaskKind.AGGREGATE,
                content="Insufficient evidence: all research sources were empty.",
                metadata={"empty": True, "input_count": len(results)},
            )
        evidence = "\n\n".join(f"## {item.kind.value}\n{item.content}" for item in usable)
        content = await context.llm.complete(
            "Merge multi-source evidence. Remove duplication, call out contradictions, and keep source boundaries clear.",
            f"Question: {context.request.query}\n\n{evidence}",
        )
        sources: list[Source] = []
        seen: set[tuple[str, str]] = set()
        for item in usable:
            for source in item.sources:
                key = (source.title, source.url)
                if key not in seen:
                    seen.add(key)
                    sources.append(source)
        return AgentResult(
            task_id=task.id,
            kind=TaskKind.AGGREGATE,
            content=content,
            sources=sources,
            metadata={"input_count": len(usable)},
        )


class ReflectionAgent(AgentNode):
    def __init__(self, threshold: float = 0.65) -> None:
        self.threshold = threshold

    async def run(self, task: TaskNode, context: AgentContext) -> AgentResult:
        aggregate = _dependency_results(task, context)[0]
        score, issues = self._evaluate(aggregate)
        retried = False

        # A failed quality check gets one bounded refinement attempt. Network and
        # execution failures are retried separately by the workflow scheduler.
        if score < self.threshold and not aggregate.metadata.get("empty"):
            aggregate.content = await context.llm.complete(
                "Improve this evidence synthesis. Add missing context, preserve uncertainty, and never invent sources.",
                f"Question: {context.request.query}\nQuality issues: {issues}\nSynthesis: {aggregate.content}",
            )
            score, issues = self._evaluate(aggregate)
            retried = True

        passed = score >= self.threshold
        reflection = Reflection(
            score=score,
            passed=passed,
            issues=issues,
            suggestions=["Add sources or documents and rerun the workflow."] if issues else [],
        )
        return AgentResult(
            task_id=task.id,
            kind=TaskKind.REFLECT,
            content=json.dumps(reflection.model_dump(), ensure_ascii=False),
            metadata={"reflection": reflection.model_dump(), "retried": retried},
        )

    @staticmethod
    def _evaluate(aggregate: AgentResult) -> tuple[float, list[str]]:
        words = len(aggregate.content.split())
        source_count = len(aggregate.sources)
        empty = bool(aggregate.metadata.get("empty"))
        score = 0.0 if empty else min(1.0, 0.25 + min(words / 300, 0.35) + min(source_count / 5, 0.4))
        issues: list[str] = []
        if empty:
            issues.append("No usable evidence was found.")
        if words < 40:
            issues.append("The synthesis is too brief for a supported answer.")
        if source_count < 2:
            issues.append("Fewer than two sources were available for corroboration.")
        return score, issues


class ReportAgent(AgentNode):
    async def run(self, task: TaskNode, context: AgentContext) -> AgentResult:
        aggregate = context.results.get("aggregate")
        reflection_result = context.results.get("reflect")
        if aggregate is None:
            raise ValueError("aggregate result is required")
        reflection = reflection_result.metadata.get("reflection", {}) if reflection_result else {}
        findings = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?。！？])\s+", aggregate.content)
            if sentence.strip()
        ][:8]
        limitations = list(reflection.get("issues", [])) or ["Automated synthesis should be verified against primary sources."]
        payload = {
            "title": f"Research report: {context.request.query[:100]}",
            "executive_summary": aggregate.content[:1200],
            "findings": findings or [aggregate.content],
            "sources": [source.model_dump() for source in aggregate.sources],
            "limitations": limitations,
        }
        return AgentResult(
            task_id=task.id,
            kind=TaskKind.REPORT,
            content=json.dumps(payload, ensure_ascii=False),
            sources=aggregate.sources,
            metadata={"report": payload},
        )
