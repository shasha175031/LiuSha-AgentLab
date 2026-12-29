# LiuSha AgentLab | Modified DeepTutor source, Apache-2.0 | deeptutor/agents/question/review_graph.py
"""Bounded review and revision for a structurally valid quiz question."""

from collections.abc import Awaitable, Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph


class ReviewState(TypedDict):
    payload: dict[str, Any]
    issues: list[str]


async def review_question(
    payload: dict[str, Any],
    review: Callable[[dict[str, Any], int], Awaitable[list[str] | None]],
    revise: Callable[[dict[str, Any], list[str]], Awaitable[dict[str, Any] | None]],
) -> ReviewState:
    async def review_draft(state: ReviewState) -> dict:
        issues = await review(state["payload"], 1)
        return {"issues": issues if issues is not None else ["review_unavailable"]}

    async def revise_draft(state: ReviewState) -> dict:
        revised = await revise(state["payload"], state["issues"])
        if revised is None:
            return {"issues": [*state["issues"], "revision_invalid"]}
        return {"payload": revised, "issues": []}

    async def review_revision(state: ReviewState) -> dict:
        issues = await review(state["payload"], 2)
        return {"issues": issues if issues is not None else ["review_unavailable"]}

    graph = StateGraph(ReviewState)
    graph.add_node("review_draft", review_draft)
    graph.add_node("revise_draft", revise_draft)
    graph.add_node("review_revision", review_revision)
    graph.add_edge(START, "review_draft")
    graph.add_conditional_edges(
        "review_draft",
        lambda state: "revise_draft"
        if state["issues"] and state["issues"] != ["review_unavailable"]
        else END,
    )
    graph.add_conditional_edges(
        "revise_draft", lambda state: END if state["issues"] else "review_revision"
    )
    graph.add_edge("review_revision", END)
    return await graph.compile().ainvoke({"payload": payload, "issues": []})
