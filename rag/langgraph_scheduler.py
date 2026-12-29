# LiuSha AgentLab | Modified DeepTutor source, Apache-2.0 | deeptutor/agents/loop/langgraph_scheduler.py
"""LangGraph scheduler for chat. Model, tool and streaming effects stay in AgentLoopHost."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from deeptutor.core.capability_protocol import CapabilityPrerequisiteError
from deeptutor.services.llm import LLMProviderTransportError
from deeptutor.services.rag.agentic.chat import ChatRetrieval, retrieval_scope

if TYPE_CHECKING:
    from .loop_host import AgentLoopHost


class LoopState(TypedDict):
    """Only scheduling decisions travel between nodes. The host owns the conversation."""

    rounds: int
    exploration_rounds: int
    settlement_rounds: int
    tool_steps: int
    reasoning_budget_recoveries: int
    settlement_started: bool
    recovery_used: bool
    finish_redirect_used: bool
    empty_recoveries: int
    recovery_kind: Literal["none", "empty", "truncated", "reasoning"]
    override: bool
    route: str


def _counts(state: LoopState) -> dict[str, int]:
    return {
        "rounds": state["rounds"],
        "exploration_rounds": state["exploration_rounds"],
        "settlement_rounds": state["settlement_rounds"],
        "tool_steps": state["tool_steps"],
        "reasoning_budget_recoveries": state["reasoning_budget_recoveries"],
    }


@dataclass(slots=True)
class _Turn:
    """Run-scoped effects and limits. Never capture a turn in the cached graph."""

    host: AgentLoopHost
    limits: dict[str, int]
    retrieval: ChatRetrieval | None = None
    failure: str | None = None

    async def invoke(self, state: LoopState, operation: str, **args: Any) -> Any:
        return await self.host.invoke(operation, args, _counts(state))


async def rag_seed(state: LoopState, runtime: Runtime[_Turn]) -> dict:
    """Prepare the first prompt once, before any model round or budget recovery."""
    turn = runtime.context
    with retrieval_scope(turn.retrieval, seed=True):
        messages = await turn.host.loop.prepare_messages()
    turn.host.messages.extend(messages)
    turn.host.checkpoint_boundary = len(turn.host.messages)
    return {"route": "budget"}


async def budget(state: LoopState, runtime: Runtime[_Turn]) -> dict:
    turn = runtime.context
    if state["exploration_rounds"] < turn.limits["explorationBudget"]:
        return {"route": "model"}
    update: dict[str, Any] = {"route": "model"}
    if state["settlement_rounds"] >= turn.limits["settlementBudget"]:
        if state["recovery_used"]:
            return {"route": "reject"}
        choice = await turn.invoke(state, "prepare_recovery")
        if choice["rejected"]:
            return {"route": "reject"}
        if not choice["available"]:
            return {"route": "force"}
        update["recovery_used"] = True
    if not state["settlement_started"]:
        await turn.invoke(state, "begin_settlement")
        update["settlement_started"] = True
    return update


async def model(state: LoopState, runtime: Runtime[_Turn]) -> dict:
    turn = runtime.context
    settling = state["settlement_started"]
    try:
        result = await turn.invoke(
            state, "call_round", settling=settling, first=state["rounds"] == 0
        )
    except Exception as exc:
        # Never replay a failed first request or a partially published model response.
        if (
            isinstance(exc, CapabilityPrerequisiteError)
            or state["rounds"] == 0
            or (isinstance(exc, LLMProviderTransportError) and exc.partial_response)
        ):
            raise
        turn.failure = str(exc)
        return {"route": "force"}

    key = "settlement_rounds" if settling else "exploration_rounds"
    update = {"rounds": state["rounds"] + 1, key: state[key] + 1, "recovery_kind": "none"}
    # A round can contain both narration and tool calls. Dispatch the tools first.
    if result.get("recoveryRejected"):
        update["route"] = "reject"
    elif result["hasTools"]:
        update["route"] = "tools"
    elif result["truncated"] or result["reasoningBudgetExhausted"]:
        kind = "reasoning" if result["reasoningBudgetExhausted"] else "truncated"
        update.update(route="recover", recovery_kind=kind)
    elif not result["hasText"]:
        update.update(route="recover", recovery_kind="empty")
    else:
        update["route"] = "review"
    return update


async def tools(state: LoopState, runtime: Runtime[_Turn]) -> dict:
    # Nest retrieval inside the real tool dispatch. Preserve mixed tool batches,
    # access checks, tool call IDs, stream events and the host's pause protocol.
    with retrieval_scope(runtime.context.retrieval):
        result = await runtime.context.invoke(state, "dispatch_tools")
    return {
        "tool_steps": state["tool_steps"] + 1,
        "route": "pause" if result["pause"] else "after_tools",
    }


async def pause(state: LoopState, runtime: Runtime[_Turn]) -> dict:
    # An unresolved pause already has an incomplete LoopOutcome on the host.
    resumed = await runtime.context.invoke(state, "resolve_pause")
    return {"route": "budget" if resumed else END}


async def after_tools(state: LoopState, runtime: Runtime[_Turn]) -> dict:
    result = await runtime.context.invoke(state, "after_tools")
    if result["override"]:
        return {"override": True, "route": "finish"}
    return {"route": "terminate" if result["terminate"] else "budget"}


async def review(state: LoopState, runtime: Runtime[_Turn]) -> dict:
    turn = runtime.context
    result = await turn.invoke(state, "check_finish")
    if result["redirect"]:
        if state["finish_redirect_used"]:
            return {"route": "reject"}
        await turn.invoke(state, "redirect_finish")
        return {"finish_redirect_used": True, "route": "budget"}
    return {"override": result["override"], "route": "finish"}


async def recover(state: LoopState, runtime: Runtime[_Turn]) -> dict:
    turn = runtime.context
    if state["recovery_kind"] == "empty":
        count = state["empty_recoveries"] + 1
        exhausted = count >= turn.limits["emptyRecoveryBudget"]
        await turn.invoke(state, "recover_empty", force=exhausted)
        return {"empty_recoveries": count, "route": "force" if exhausted else "budget"}

    # The host must see the recovery counter before it adjusts the next output limit.
    count = state["reasoning_budget_recoveries"]
    if state["recovery_kind"] == "reasoning":
        if count >= 1:
            await turn.invoke(state, "raise_reasoning_budget")
        count += 1
    await turn.invoke({**state, "reasoning_budget_recoveries": count}, "continue_truncated")
    return {"route": "budget", "reasoning_budget_recoveries": count}


async def finish(state: LoopState, runtime: Runtime[_Turn]) -> dict:
    await runtime.context.invoke(state, "finish", override=state["override"])
    return {"route": END}


async def terminate(state: LoopState, runtime: Runtime[_Turn]) -> dict:
    await runtime.context.invoke(state, "terminate")
    return {"route": END}


async def reject(state: LoopState, runtime: Runtime[_Turn]) -> dict:
    await runtime.context.invoke(state, "reject_finish")
    return {"route": END}


async def force(state: LoopState, runtime: Runtime[_Turn]) -> dict:
    turn = runtime.context
    result = await turn.invoke(
        state,
        "forced_finish",
        reason="error" if turn.failure is not None else "budget",
        error=turn.failure or "",
    )
    return {"rounds": state["rounds"] + result["extraRounds"], "route": END}


def _route(state: LoopState) -> str:
    return state["route"]


@cache
def build_graph():
    """Compile once. Each transition has one destination and no implicit tool retries."""
    graph = StateGraph(LoopState, context_schema=_Turn)
    for node, targets in (
        (budget, ["model", "reject", "force"]),
        (model, ["tools", "review", "recover", "reject", "force"]),
        (tools, ["pause", "after_tools"]),
        (pause, ["budget", END]),
        (after_tools, ["finish", "terminate", "budget"]),
        (review, ["budget", "finish", "reject"]),
        (recover, ["force", "budget"]),
    ):
        graph.add_node(node)
        graph.add_conditional_edges(node.__name__, _route, targets)
    for terminal in (finish, terminate, force, reject):
        graph.add_node(terminal)
        graph.add_edge(terminal.__name__, END)
    graph.add_node(rag_seed)
    graph.add_conditional_edges(START, _route, ["rag_seed", "budget"])
    graph.add_edge("rag_seed", "budget")
    return graph.compile()


async def run_loop(host: AgentLoopHost, config: dict[str, int]) -> dict[str, int]:
    loop = getattr(host, "loop", None)
    retrieval = loop.chat_retrieval if loop is not None else None
    turn = _Turn(host, dict(config), retrieval)
    initial = LoopState(
        rounds=0,
        exploration_rounds=0,
        settlement_rounds=0,
        tool_steps=0,
        reasoning_budget_recoveries=0,
        settlement_started=False,
        recovery_used=False,
        finish_redirect_used=False,
        empty_recoveries=0,
        recovery_kind="none",
        override=False,
        route="rag_seed" if retrieval and retrieval.attached else "budget",
    )
    # Up to four graph steps per regular round, plus a recovery round and exit.
    rounds = config["explorationBudget"] + config["settlementBudget"] + 1
    result = await build_graph().ainvoke(
        initial, config={"recursion_limit": 4 * rounds + 8}, context=turn
    )
    return _counts(result)
