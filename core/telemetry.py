"""Per-node tracing: latency, LLM calls, tokens and USD cost for every graph node."""

import contextlib
import json
import logging
import sys
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tracers.context import register_configure_hook
from langgraph.config import get_stream_writer
from langgraph.errors import GraphInterrupt

logger = logging.getLogger("trippolicy")

# USD per 1M tokens (input, output). Update when OpenAI pricing changes.
PRICES: dict[str, tuple[float, float]] = {
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
}


def price_for(model: str) -> tuple[float, float]:
    for name in sorted(PRICES, key=len, reverse=True):
        if model.startswith(name):
            return PRICES[name]
    return (0.0, 0.0)


class UsageHandler(BaseCallbackHandler):
    run_inline = True

    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        self.calls += 1
        for generations in response.generations:
            for gen in generations:
                message = getattr(gen, "message", None)
                usage = getattr(message, "usage_metadata", None) or {}
                model = (getattr(message, "response_metadata", None) or {}).get("model_name", "")
                tin, tout = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
                self.input_tokens += tin
                self.output_tokens += tout
                pin, pout = price_for(model)
                self.cost_usd += (tin * pin + tout * pout) / 1_000_000


_usage_var: ContextVar[UsageHandler | None] = ContextVar("node_usage", default=None)
register_configure_hook(_usage_var, inheritable=True)

EventSink = Callable[[dict[str, Any]], Awaitable[None]]
_event_sink: EventSink | None = None


def set_event_sink(sink: EventSink | None) -> None:
    global _event_sink
    _event_sink = sink


def _emit(event: dict[str, Any]) -> None:
    with contextlib.suppress(Exception):
        get_stream_writer()(event)


def traced(node: str):
    """Wrap a graph node. Not using functools.wraps: LangGraph inspects the signature to inject config."""

    def decorator(fn: Callable[[dict], Awaitable[dict]]):
        async def wrapper(state: dict, config: RunnableConfig) -> dict:
            thread_id = (config.get("configurable") or {}).get("thread_id", "")
            handler = UsageHandler()
            token = _usage_var.set(handler)
            started = time.perf_counter()
            _emit({"type": "node_start", "node": node})
            status, note = "ok", ""
            try:
                result = await fn(state) or {}
                note = result.pop("_note", "")
            except GraphInterrupt:
                status = "interrupted"
                raise
            except Exception as exc:
                status, note = "error", type(exc).__name__
                raise
            finally:
                _usage_var.reset(token)
                event = {
                    "node": node,
                    "status": status,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    "llm_calls": handler.calls,
                    "input_tokens": handler.input_tokens,
                    "output_tokens": handler.output_tokens,
                    "cost_usd": round(handler.cost_usd, 6),
                    "note": note,
                }
                if status != "interrupted":
                    _emit({"type": "node_end", **event})
                    log_event("node", thread_id=thread_id, **event)
                    if _event_sink:
                        await _event_sink({"thread_id": thread_id, **event})
            return {**result, "trace": [event]}

        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        return wrapper

    return decorator


def summarize_trace(trace: list[dict]) -> dict[str, Any]:
    return {
        "nodes_run": len(trace),
        "llm_calls": sum(e.get("llm_calls", 0) for e in trace),
        "input_tokens": sum(e.get("input_tokens", 0) for e in trace),
        "output_tokens": sum(e.get("output_tokens", 0) for e in trace),
        "cost_usd": round(sum(e.get("cost_usd", 0.0) for e in trace), 6),
        "node_latency_ms_sum": round(sum(e.get("latency_ms", 0.0) for e in trace), 1),
    }


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    # httpx logs full URLs at INFO; some providers (OpenWeather, AviationStack) put the API key in the query string
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def log_event(msg: str, **fields: Any) -> None:
    logger.info(msg, extra={"fields": fields})
