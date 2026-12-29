# LiuSha AgentLab | Modified DeepTutor source, Apache-2.0 | deeptutor/agents/question/workflow.py
"""Chapter quiz orchestration with a durable boundary after each question."""

from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import TypedDict

from deeptutor.agents.question.pipeline import QuizPair, QuizPlan, QuizTemplate


class QuizWorkflowState(TypedDict, total=False):
    finish_text: str
    exploration_trace: str
    plan: QuizPlan
    revised_topics: list[str]
    qa_pairs: list[QuizPair]
    request_key: str


QuizNode = Callable[[QuizWorkflowState], Awaitable[QuizWorkflowState]]


@asynccontextmanager
async def _open_quiz_checkpointer(path: Path | None, mysql_option_file: str):
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    serializer = JsonPlusSerializer(allowed_msgpack_modules=[
        (cls.__module__, cls.__name__) for cls in (QuizPlan, QuizTemplate, QuizPair)
    ])
    if mysql_option_file:
        import aiomysql
        from langgraph.checkpoint.mysql.aio import AIOMySQLSaver
        from pymysql.optionfile import Parser

        option_path = Path(mysql_option_file).expanduser()
        if not option_path.is_file():
            raise FileNotFoundError(option_path)
        options = Parser()
        options.read(option_path)
        async with aiomysql.connect(
            host=options.get("client", "host"),
            port=int(options.get("client", "port")),
            user=options.get("client", "user"),
            password=options.get("client", "password"),
            db=options.get("client", "database"),
            charset="utf8mb4", autocommit=True, connect_timeout=10,
        ) as connection:
            saver = AIOMySQLSaver(connection, serde=serializer)
            await saver.setup()
            yield saver
        return

    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    async with aiosqlite.connect(str(path)) as connection:
        yield AsyncSqliteSaver(connection, serde=serializer)


async def run_quiz_workflow(
    *,
    initial: QuizWorkflowState,
    is_mimic: bool,
    explore: QuizNode,
    plan: QuizNode,
    generate: QuizNode,
    checkpoint_path: Path | None = None,
    thread_id: str = "",
    resume: bool = False,
    restore: Callable[[QuizWorkflowState], Awaitable[None]] | None = None,
) -> QuizWorkflowState:
    def has_next(state: QuizWorkflowState) -> bool:
        return len(state.get("qa_pairs", [])) < len(state["plan"].templates)

    try:
        from langgraph.graph import END, START, StateGraph
    except ModuleNotFoundError as exc:
        if exc.name != "langgraph":
            raise
        state = initial.copy()
        if not is_mimic:
            state.update(await explore(state))
        state.update(await plan(state))
        while has_next(state):
            state.update(await generate(state))
        return state

    graph = StateGraph(QuizWorkflowState)
    graph.add_node("plan", plan)
    graph.add_node("generate_question", generate)
    graph.add_edge(START, "plan" if is_mimic else "explore")
    if not is_mimic:
        graph.add_node("explore", explore)
        graph.add_edge("explore", "plan")

    def next_node(state: QuizWorkflowState) -> str:
        return "generate_question" if has_next(state) else END

    graph.add_conditional_edges("plan", next_node)
    graph.add_conditional_edges("generate_question", next_node)
    config = {"recursion_limit": 110, "configurable": {"thread_id": thread_id}}
    mysql_option_file = (
        os.environ.get("DEEPTUTOR_SESSION_MYSQL_OPTION_FILE")
        or os.environ.get("DEEPTUTOR_QUIZ_MYSQL_OPTION_FILE", "")
    ) if thread_id else ""
    if checkpoint_path is None and not mysql_option_file:
        return await graph.compile().ainvoke(initial, config=config)

    async with _open_quiz_checkpointer(checkpoint_path, mysql_option_file) as saver:
        workflow = graph.compile(checkpointer=saver)
        snapshot = await workflow.aget_state(config)
        if snapshot.values:
            if resume and snapshot.values.get("request_key") == initial.get("request_key"):
                if restore is not None:
                    await restore(snapshot.values)
                if not snapshot.next:
                    return snapshot.values
                return await workflow.ainvoke(None, config=config, durability="sync")
            await saver.adelete_thread(thread_id)
        return await workflow.ainvoke(initial, config=config, durability="sync")
