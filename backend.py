"""TripPolicy Copilot LangGraph workflow.

supervisor ─┬─ guardrail_blocked ─────────────────────────────────────────────── END
            ├─ policy_qa (corrective RAG) ─────────────────────────────────────── END
            ├─ direct_answer ──────────────────────────────────────────────────── END
            └─ Send ⇉ [flight | hotel | weather]* + policy ─ join ─┬ budget ─────┬ itinerary ─ human_approval ─┬ final ─ END
                                                                    └ compliance ┘                             └ supervisor (revise)
"""

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from agents import specialists as sp
from agents.state import SPECIALISTS, TravelState
from agents.supervisor import route_from_supervisor, supervisor_agent
from core.audit import get_audit
from core.config import get_settings
from core.telemetry import summarize_trace, traced

logger = logging.getLogger(__name__)

NODES = {
    "supervisor": supervisor_agent,
    "guardrail_blocked": sp.guardrail_blocked,
    "policy_qa": sp.policy_qa,
    "direct_answer": sp.direct_answer,
    "flight_agent": sp.flight_agent,
    "hotel_agent": sp.hotel_agent,
    "weather_agent": sp.weather_agent,
    "policy_agent": sp.policy_agent,
    "budget_agent": sp.budget_agent,
    "compliance_agent": sp.compliance_agent,
    "itinerary_agent": sp.itinerary_agent,
    "human_approval": sp.human_approval,
    "final_agent": sp.final_agent,
}


def build_graph(checkpointer: BaseCheckpointSaver | None = None, parallel: bool = True):
    g = StateGraph(TravelState)
    for name, fn in NODES.items():
        g.add_node(name, traced(name)(fn))
    g.add_node("join", sp.join)

    g.add_edge(START, "supervisor")
    fan_out = [*SPECIALISTS, "policy_agent"]
    if parallel:
        g.add_conditional_edges("supervisor", route_from_supervisor,
                                ["guardrail_blocked", "policy_qa", "direct_answer", *fan_out])
        for node in fan_out:
            g.add_edge(node, "join")
        g.add_edge("join", "budget_agent")
        g.add_edge("join", "compliance_agent")
        g.add_edge("budget_agent", "itinerary_agent")
        g.add_edge("compliance_agent", "itinerary_agent")
    else:
        _add_sequential_edges(g)

    g.add_edge("itinerary_agent", "human_approval")
    g.add_conditional_edges("human_approval", sp.route_after_review, ["final_agent", "supervisor"])
    for terminal in ("final_agent", "guardrail_blocked", "policy_qa", "direct_answer"):
        g.add_edge(terminal, END)
    return g.compile(checkpointer=checkpointer)


def _add_sequential_edges(g: StateGraph) -> None:
    """The original Travel-Agent topology (one specialist after another), kept for the latency benchmark."""
    order = [*SPECIALISTS, "policy_agent", "budget_agent", "compliance_agent", "itinerary_agent"]

    def first(state: TravelState) -> str:
        target = route_from_supervisor(state)
        if isinstance(target, str):
            return target
        return next(a for a in order if a in state.get("selected_agents", []) or a == "policy_agent")

    def after(current: str):
        def route(state: TravelState) -> str:
            later = order[order.index(current) + 1:]
            return next(a for a in later if a not in SPECIALISTS or a in state.get("selected_agents", []))
        return route

    g.add_conditional_edges("supervisor", first, ["guardrail_blocked", "policy_qa", "direct_answer", *order[:4]])
    for node in SPECIALISTS:
        g.add_conditional_edges(node, after(node), order)
    g.add_edge("policy_agent", "budget_agent")
    g.add_edge("budget_agent", "compliance_agent")
    g.add_edge("compliance_agent", "itinerary_agent")
    g.add_edge("join", "budget_agent")


class Runtime:
    """Owns the checkpointer connection and the compiled graph for the app's lifetime."""

    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self.graph = None
        self.checkpointer_kind = ""

    async def start(self, checkpointer: BaseCheckpointSaver | None = None) -> None:
        if checkpointer is None:
            checkpointer = await self._open_checkpointer()
        self.graph = build_graph(checkpointer)

    async def _open_checkpointer(self) -> BaseCheckpointSaver:
        s = get_settings()
        db_url = s.database_url_unpooled or s.database_url
        if db_url:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
            from psycopg.rows import dict_row
            from psycopg_pool import AsyncConnectionPool

            url = db_url if "sslmode=" in db_url else db_url + ("&" if "?" in db_url else "?") + "sslmode=require"
            # Serverless Postgres (Neon) suspends when idle and drops open connections: check each one before
            # use and recycle idle ones, so the first request after a pause doesn't fail with AdminShutdown.
            pool = AsyncConnectionPool(url, min_size=1, max_size=10, open=False, max_idle=120,
                                       check=AsyncConnectionPool.check_connection,
                                       kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
            await pool.open()
            self._stack.push_async_callback(pool.close)
            saver = AsyncPostgresSaver(pool)
            await saver.setup()
            self.checkpointer_kind = "postgres"
            return saver
        if s.app_env == "test":
            self.checkpointer_kind = "memory"
            return InMemorySaver()
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        s.checkpoint_sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(s.checkpoint_sqlite_path))
        self._stack.push_async_callback(conn.close)
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        self.checkpointer_kind = "sqlite"
        return saver

    async def close(self) -> None:
        await self._stack.aclose()


runtime = Runtime()


def _initial_state(user_input: str, requester: dict) -> dict:
    return {"user_query": user_input, "original_query": user_input, "requester": requester,
            "revision_count": 0, "citations": [], "trace": []}


def _interrupt_payload(result: dict[str, Any]) -> dict | None:
    interrupts = result.get("__interrupt__") or []
    if not interrupts:
        return None
    value = getattr(interrupts[0], "value", interrupts[0])
    return value if isinstance(value, dict) else {"value": value}


def _dedupe(citations: list[dict]) -> list[dict]:
    seen, out = set(), []
    for c in citations:
        key = (c.get("type"), c.get("ref") or c.get("url"))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def serialize(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
    pending = _interrupt_payload(result)
    trace = result.get("trace", [])
    if pending:
        status = "awaiting_approval"
    elif result.get("answer_source") == "blocked":
        status = "blocked"
    elif result.get("answer_source") == "rejected":
        status = "rejected"
    elif result.get("intent") == "plan_trip":
        status = "approved"
    else:
        status = "answered"
    return {
        "thread_id": thread_id,
        "status": status,
        "answer": (pending or {}).get("draft_itinerary") or result.get("final_response", ""),
        "requires_approval": pending is not None,
        "approval_request": (pending or {}).get("approval_request", ""),
        "intent": result.get("intent", ""),
        "answer_source": result.get("answer_source", ""),
        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "budget_results": result.get("budget_results", ""),
        "compliance": result.get("compliance", {}),
        "policy_retrieval": result.get("policy_retrieval", {}),
        "citations": _dedupe(result.get("citations", [])),
        "approved": result.get("approved"),
        "reviewer": result.get("reviewer", ""),
        "human_feedback": result.get("human_feedback", ""),
        "revision_count": result.get("revision_count", 0),
        "redactions": result.get("redactions", []),
        "trace": trace,
        "totals": summarize_trace(trace),
    }


def _record(payload: dict, wall_ms: float) -> None:
    get_audit().finish_step(
        payload["thread_id"], status=payload["status"], intent=payload["intent"],
        compliance=(payload["compliance"] or {}).get("overall", ""), totals=payload["totals"], wall_ms=wall_ms,
        reviewer=payload.get("reviewer", ""),
    )


async def run_travel_agent(user_input: str, requester: dict) -> dict[str, Any]:
    thread_id = f"trip_{uuid.uuid4().hex[:16]}"
    get_audit().start_run(thread_id, requester, user_input)
    t0 = time.perf_counter()
    try:
        result = await runtime.graph.ainvoke(_initial_state(user_input, requester),
                                             config={"configurable": {"thread_id": thread_id}})
    except Exception as exc:
        get_audit().mark_failed(thread_id, type(exc).__name__)
        raise
    payload = serialize(result, thread_id)
    payload["wall_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    _record(payload, payload["wall_ms"])
    return payload


async def resume_travel_agent(thread_id: str, approved: bool, feedback: str, reviewer: dict) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await runtime.graph.aget_state(config)
    if not snapshot.next or "human_approval" not in snapshot.next:
        raise LookupError("This trip is not waiting for approval")
    requester = snapshot.values.get("requester", {})
    if requester.get("sub") == reviewer["sub"]:
        raise PermissionError("Nobody may approve their own travel (AM §1.3)")
    get_audit().record_decision(thread_id, "approval", {"approved": approved, "feedback": feedback,
                                                        "reviewer": reviewer["sub"], "role": reviewer["role"]})
    t0 = time.perf_counter()
    result = await runtime.graph.ainvoke(
        Command(resume={"approved": approved, "feedback": feedback.strip(), "reviewer": reviewer["name"]}),
        config=config,
    )
    payload = serialize(result, thread_id)
    payload["wall_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    _record(payload, payload["wall_ms"])
    return payload


async def get_trip(thread_id: str) -> dict[str, Any] | None:
    snapshot = await runtime.graph.aget_state({"configurable": {"thread_id": thread_id}})
    if not snapshot.values:
        return None
    values = dict(snapshot.values)
    if snapshot.interrupts:
        values["__interrupt__"] = list(snapshot.interrupts)
    payload = serialize(values, thread_id)
    payload["requester"] = values.get("requester", {})
    return payload


STREAMED_NODES = {"final_agent", "generate", "generate_web", "direct_answer"}


async def stream_travel_agent(user_input: str, requester: dict) -> AsyncIterator[dict[str, Any]]:
    thread_id = f"trip_{uuid.uuid4().hex[:16]}"
    get_audit().start_run(thread_id, requester, user_input)
    config = {"configurable": {"thread_id": thread_id}}
    yield {"type": "start", "thread_id": thread_id}
    t0 = time.perf_counter()
    try:
        async for _ns, mode, chunk in runtime.graph.astream(
            _initial_state(user_input, requester), config=config, stream_mode=["custom", "messages"], subgraphs=True
        ):
            if mode == "custom":
                yield chunk
            elif mode == "messages":
                message, meta = chunk
                if meta.get("langgraph_node") in STREAMED_NODES and getattr(message, "content", ""):
                    yield {"type": "token", "node": meta["langgraph_node"], "text": message.content}
    except Exception as exc:
        get_audit().mark_failed(thread_id, type(exc).__name__)
        raise
    snapshot = await runtime.graph.aget_state(config)
    values = dict(snapshot.values)
    if snapshot.interrupts:
        values["__interrupt__"] = list(snapshot.interrupts)
    payload = serialize(values, thread_id)
    payload["wall_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    _record(payload, payload["wall_ms"])
    yield {"type": "result", "data": payload}
