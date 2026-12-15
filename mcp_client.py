"""MCP tool access: Tavily (remote HTTP), custom weather + aviation servers (stdio).

Each server gets one long-lived session owned by a background task. The previous version opened a new
session (and for stdio, a new Python process) on every tool call; see EXPERIMENTS.md, E5.
"""

import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any, Literal

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from core.cache import TTLCache
from core.config import get_settings

logger = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parent
SessionMode = Literal["persistent", "per_call"]


class ToolNotConfigured(RuntimeError):
    pass


REQUIRED_KEY = {"tavily": "tavily_api_key", "weather": "openweather_api_key", "aviation": "aviationstack_api_key"}


def server_connections() -> dict[str, dict[str, Any]]:
    s = get_settings()
    child_env = {"PATH": "/usr/bin:/bin", "PYTHONUNBUFFERED": "1"}
    return {
        "tavily": {
            "transport": "streamable_http",
            "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={s.tavily_api_key}",
        },
        "weather": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(PROJECT_DIR / "custom_weather_mcp_server.py")],
            "env": {**child_env, "OPENWEATHER_API_KEY": s.openweather_api_key},
        },
        "aviation": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(PROJECT_DIR / "custom_aviation_mcp_server.py")],
            "env": {**child_env, "AVIATIONSTACK_API_KEY": s.aviationstack_api_key,
                    "AVIATIONSTACK_BASE_URL": s.aviationstack_base_url},
        },
    }


class _ServerSession:
    """Owns one MCP session inside a dedicated task (anyio cancel scopes must exit in the task that entered)."""

    def __init__(self, client: MultiServerMCPClient, name: str) -> None:
        self.client, self.name = client, name
        self.tools: dict[str, Any] = {}
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._error: BaseException | None = None
        self._task: asyncio.Task | None = None

    async def start(self, wait_s: float = 30) -> None:
        self._task = asyncio.create_task(self._run(), name=f"mcp-{self.name}")
        await asyncio.wait_for(self._ready.wait(), wait_s)
        if self._error:
            raise self._error

    async def _run(self) -> None:
        try:
            async with self.client.session(self.name) as session:
                self.tools = {t.name: t for t in await load_mcp_tools(session)}
                self._ready.set()
                await self._stop.wait()
        except BaseException as exc:
            self._error = exc
            self._ready.set()

    @property
    def alive(self) -> bool:
        return self._task is not None and not self._task.done() and self._error is None

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)


class MCPHub:
    def __init__(self, mode: SessionMode = "persistent") -> None:
        self.mode = mode
        self.client = MultiServerMCPClient(server_connections())
        self._sessions: dict[str, _ServerSession] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._per_call_tools: dict[str, dict[str, Any]] = {}

    async def _session(self, server: str) -> _ServerSession:
        lock = self._locks.setdefault(server, asyncio.Lock())
        async with lock:
            current = self._sessions.get(server)
            if current is None or not current.alive:
                current = _ServerSession(self.client, server)
                await current.start()
                self._sessions[server] = current
            return current

    async def call(self, server: str, tool: str, args: dict) -> str:
        if not getattr(get_settings(), REQUIRED_KEY[server]):
            raise ToolNotConfigured(f"{REQUIRED_KEY[server].upper()} is not set")
        if self.mode == "per_call":
            # Original behaviour: tool list cached once, but every invocation opens a fresh session.
            if server not in self._per_call_tools:
                self._per_call_tools[server] = {t.name: t for t in await self.client.get_tools(server_name=server)}
            return _to_text(await self._per_call_tools[server][tool].ainvoke(args))
        for attempt in (1, 2):
            session = await self._session(server)
            try:
                return _to_text(await session.tools[tool].ainvoke(args))
            except Exception:
                if attempt == 2 or session.alive:
                    raise
                logger.warning("MCP session %s died; reconnecting", server)
        raise RuntimeError("unreachable")

    async def close(self) -> None:
        await asyncio.gather(*(s.stop() for s in self._sessions.values()), return_exceptions=True)
        self._sessions.clear()


def _to_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(result, list):
        parts = [b.get("text", "") if isinstance(b, dict) else getattr(b, "text", str(b)) for b in result]
        return "\n".join(p for p in parts if p)
    return json.dumps(result, default=str) if isinstance(result, dict) else str(result)


def parse_search_results(text: str) -> list[dict]:
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return [{"title": "Web search", "url": "", "content": (text or "")[:4000]}] if text else []
    items = data.get("results", []) if isinstance(data, dict) else data if isinstance(data, list) else []
    return [
        {"title": i.get("title", ""), "url": i.get("url", ""), "content": (i.get("content") or "")[:2000]}
        for i in items if isinstance(i, dict)
    ]


_hub: MCPHub | None = None
_cache = TTLCache(ttl_s=get_settings().search_cache_ttl_s)


def get_hub() -> MCPHub:
    global _hub
    if _hub is None:
        _hub = MCPHub()
    return _hub


async def close_hub() -> None:
    global _hub
    if _hub is not None:
        await _hub.close()
        _hub = None


async def web_search(query: str) -> list[dict]:
    async def run() -> list[dict]:
        text = await get_hub().call("tavily", "tavily_search", {"query": query, "max_results": 8})
        return parse_search_results(text)

    return await _cache.get_or_compute(("search", query.strip().lower()), run)


async def current_weather(city: str) -> dict:
    async def run() -> dict:
        return json.loads(await get_hub().call("weather", "get_current_weather", {"city": city}))

    return await _cache.get_or_compute(("weather", city.lower()), run)


async def weather_forecast(city: str) -> dict:
    async def run() -> dict:
        return json.loads(await get_hub().call("weather", "get_forecast", {"city": city}))

    return await _cache.get_or_compute(("forecast", city.lower()), run)


async def route_flights(dep_iata: str, arr_iata: str) -> dict:
    async def run() -> dict:
        text = await get_hub().call("aviation", "route_flights", {"dep_iata": dep_iata, "arr_iata": arr_iata})
        return json.loads(text)

    return await _cache.get_or_compute(("route", dep_iata.upper(), arr_iata.upper()), run)


def search_cache() -> TTLCache:
    return _cache
