# LiuSha AgentLab | Modified DeepTutor source, Apache-2.0 | deeptutor/services/rag/agentic/feedback.py
"""First retrieve, then decide whether to spend another search on missing evidence."""

from contextlib import nullcontext
import operator
from typing import Annotated, Any, TypedDict

from ..evaluation_context import capture_chunks, evaluation_chunks
from ..pipelines.llamaindex.candidate_window import hyde_question
from ..pipelines.llamaindex.rerank_policy import query_clock
from .adaptive import HitList, Task, _failed, _priority, _text, lookup_task
from .evidence import assess, select_new
from .expansion import Complete, fuse, generate, normalized
from .graph import Search
from .planner import Plan, plan
from .tracing import run_traced, timed_node


class FeedbackState(TypedDict, total=False):
    request: dict[str, Any]
    plan: Plan
    batches: Annotated[list[HitList], operator.add]
    ranking: dict
    proposals: list[tuple[str, str]]
    expansion: dict
    signals: dict
    pending: list[tuple[str, int | None]]
    selected: list[dict]
    tasks: list[dict]
    stop: str
    response: dict


def build_feedback_search(
    search: Search, *, max_searches: int | None = None, feedback: bool = True,
    multi_query: bool = False, hyde: bool = False, complete: Complete | None = None,
) -> Search:
    """Run expansion once per original question, never recursively on follow-ups."""
    expand = multi_query or hyde
    # One original, up to two variants, one HyDE lookup and two feedback hops.
    limit = 1 + 2 * multi_query + hyde + 2 * feedback
    if max_searches is None:
        max_searches = limit
    if not 1 <= max_searches <= limit:
        raise ValueError(f"--max-searches must be between 1 and {limit}")
    try:
        from langgraph.graph import END, START, StateGraph
        from langgraph.types import Send
    except ModuleNotFoundError as exc:
        if exc.name != "langgraph":
            raise
        raise ValueError("Install with: python scripts/install_extras.py rag-langgraph") from exc

    async def initial(state: FeedbackState):
        req = state["request"]
        root = await lookup_task(search, req, Task(0, req["query"]))
        return {
            "plan": plan(req["query"]), "batches": [root], "ranking": root.result,
            "tasks": [{"id": 0, "query": root.task.query, "depends_on": [],
                       "failed": _failed(root.result)}],
            "signals": {}, "selected": [],
            "stop": "initial_error" if _failed(root.result) else "original_only",
        }

    async def generate_queries(state: FeedbackState):
        req = state["request"]
        if _failed(state["ranking"]) or req.get("document_keys") == []:
            return {"proposals": [], "expansion": {"llm_calls": 0, "skipped": "unavailable"}}
        proposals, stats = await generate(
            req["query"], multi_query=multi_query, hyde=hyde, slots=max_searches - 1,
            complete=complete,
        )
        return {"proposals": proposals, "expansion": stats}

    def dispatch(state: FeedbackState):
        return [
            Send("expand_search", (state["request"], Task(i, text), kind))
            for i, (kind, text) in enumerate(state["proposals"], 1)
        ] or "merge"

    async def expand_search(job):
        req, task, kind = job
        # ContextVar follows this task into LlamaIndex's executor, not into sibling searches.
        token = hyde_question.set(req["query"] if kind == "hyde" else None)
        try:
            return {"batches": [await lookup_task(search, req, task)]}
        finally:
            hyde_question.reset(token)

    def merge(state: FeedbackState):
        batches = sorted(state["batches"], key=lambda b: b.task.index)
        tasks = list(state["tasks"])
        for batch in batches[1:]:
            kind, text = state["proposals"][batch.task.index - 1]
            tasks.append({
                "id": batch.task.index, "kind": kind, "depends_on": [0],
                "failed": _failed(batch.result),
                **({"query": text} if kind == "multi_query" else {}),
            })
        ranking = fuse(batches, state["request"]["top_k"])
        has_extra = any(not _failed(b.result) and b.result.get("sources") for b in batches[1:])
        return {"ranking": ranking, "tasks": tasks, "stop": "expanded" if has_extra else state["stop"]}

    def grade(state: FeedbackState):
        req = state["request"]
        sources = (state["ranking"].get("sources") or [])[:req["top_k"]]
        signals, pending = assess(req["query"], state["plan"], sources)
        if expand:
            used = {
                normalized(t["query"]) for t in state["tasks"]
                if t.get("kind") == "multi_query" and not t["failed"]
            }
            pending = [(q, rank) for q, rank in pending if normalized(q) not in used]
        return {"signals": signals, "pending": pending}

    def slots_left(state: FeedbackState) -> int:
        k = state["request"]["top_k"]
        sources = (state["ranking"].get("sources") or [])[:k]
        protected = min(3, len(sources))
        # K 很小时也为首轮已有的比较对象保留位置。
        if state["plan"].route == "compare":
            for term in state["signals"]["covered_entities"]:
                if not any(_priority(term, s) == 2 for s in sources[:3]):
                    protected += 1
        return k - protected - len(state["selected"])

    def budget(state: FeedbackState):
        # Unused generation slots do not increase the feedback loop's own two-hop limit.
        return min(max_searches, 3 + len(state.get("proposals", [])))

    def decide(state: FeedbackState):
        if _failed(state["ranking"]):
            return {"stop": "initial_error"}
        if slots_left(state) <= 0:
            return {"stop": "top_k_full"}
        if not state["pending"]:
            if len(state["tasks"]) > 1 + len(state.get("proposals", [])):
                return {"stop": "new_evidence" if state["selected"] else "no_gain"}
            if state["signals"]["covered_entities"]:
                return {"stop": "already_covered"}
            return {"stop": "no_follow_up"}
        if len(state["tasks"]) >= budget(state):
            return {"stop": "budget_exhausted"}
        return {"stop": ""}

    def schedule(state: FeedbackState):
        if state["stop"]:
            return "finish"
        used = len(state["tasks"])
        # 比较对象可以并行。桥接实体是候选假设，先验证第一个再决定是否查下一个。
        width = min(budget(state) - used, slots_left(state))
        if state["plan"].route != "compare":
            width = 1
        return [
            Send("supplement", (state["request"], Task(i, term, rank)))
            for i, (term, rank) in enumerate(state["pending"][:width], used)
        ]

    async def supplement(job):
        return {"batches": [await lookup_task(search, *job)]}

    def check_gain(state: FeedbackState):
        tasks = list(state["tasks"])
        selected = list(state["selected"])
        batches = sorted(state["batches"][len(tasks):], key=lambda b: b.task.index)
        root = state["ranking"]
        k = state["request"]["top_k"]
        sources = (root.get("sources") or [])[:k]
        for batch in batches:
            task = batch.task
            entry = {
                "id": task.index, "query": task.query, "depends_on": [0],
                "parent_rank": task.parent_rank, "failed": _failed(batch.result),
            }
            tasks.append(entry)
            if entry["failed"]:
                continue
            best = select_new(
                task.query, batch.result.get("sources") or [], sources + selected, state["signals"]
            )
            if best:
                entry["selected_chunk"] = best["chunk_id"]
                selected.append(best)
                if state["plan"].route == "bridge" and _priority(task.query, best) == 2:
                    return {"selected": selected, "tasks": tasks, "pending": []}
        return {"selected": selected, "tasks": tasks, "pending": state["pending"][len(batches):]}

    def finish(state: FeedbackState):
        result = state["ranking"].copy()
        k = state["request"]["top_k"]
        if state["selected"]:
            sources = result.get("sources") or []
            # 比较题中另一方的词条可能排在原第 5 名，补查时不能把它挤掉。
            tail = sources[3:k]
            if state["plan"].route == "compare":
                covered = state["signals"]["covered_entities"]
                tail = sorted(tail, key=lambda s: not any(_priority(t, s) == 2 for t in covered))
            ranked = (sources[:3] + state["selected"] + tail)[:k]
            result["sources"] = ranked
            result["answer"] = result["content"] = "\n\n".join(map(_text, ranked))
        route = "rewrite" if state["signals"].get("rewrite") else state["plan"].route
        decisions = {
            b.task.index: b.result["rerank"] for b in state["batches"] if b.result.get("rerank")
        }
        tasks = [
            {**task, "rerank": decisions[task["id"]]} if task["id"] in decisions else task
            for task in state["tasks"]
        ]
        result["retrieval_trace"] = {
            "route": route if feedback else "expansion",
            **({"expansion": state["expansion"]} if expand else {}),
            "signals": state["signals"],
            "tasks": tasks, "stop": state["stop"],
            "max_searches": max_searches, "calls": len(state["tasks"]),
        }
        return {"response": result}

    graph = StateGraph(FeedbackState)
    nodes = [initial, finish]
    if expand:
        nodes.extend([generate_queries, expand_search, merge])
    if feedback:
        nodes.extend([grade, decide, supplement, check_gain])
    for node in nodes:
        graph.add_node(node.__name__, timed_node(node))
    graph.add_edge(START, "initial")
    if expand:
        graph.add_edge("initial", "generate_queries")
        graph.add_conditional_edges("generate_queries", dispatch)
        graph.add_edge("expand_search", "merge")
    graph.add_edge("merge" if expand else "initial", "grade" if feedback else "finish")
    if feedback:
        graph.add_edge("grade", "decide")
        graph.add_conditional_edges("decide", schedule)
        graph.add_edge("supplement", "check_gain")
        graph.add_edge("check_gain", "decide")
    graph.add_edge("finish", END)
    app = graph.compile()

    async def run(**request):
        request.setdefault("top_k", 5)
        if not isinstance(request["top_k"], int) or request["top_k"] < 1:
            raise ValueError("top_k must be positive")
        # 评测器已有完整分块缓存。命令行单次检索需要独立创建，结束后释放。
        with capture_chunks() if evaluation_chunks.get() is None else nullcontext():
            with query_clock():
                return await run_traced(app, request, "feedback" if feedback else "expansion")

    return run
