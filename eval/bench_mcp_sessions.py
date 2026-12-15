"""MCP transport overhead: new stdio session per tool call (original design) vs one persistent session.

Calls the local aviation MCP server with an input that is rejected before any network request, so the timing is
pure MCP overhead (process start, initialize handshake, tool listing, JSON-RPC round trip).

    python eval/bench_mcp_sessions.py --calls 10
"""

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["AVIATIONSTACK_API_KEY"] = "benchmark-dummy-key"

from mcp_client import MCPHub  # noqa: E402


async def measure(mode: str, calls: int) -> list[float]:
    hub = MCPHub(mode=mode)
    timings = []
    try:
        for _ in range(calls):
            t0 = time.perf_counter()
            out = await hub.call("aviation", "route_flights", {"dep_iata": "XX", "arr_iata": "YY"})
            timings.append((time.perf_counter() - t0) * 1000)
            assert "IATA" in out
    finally:
        await hub.close()
    return timings


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--calls", type=int, default=10)
    a = p.parse_args()
    result = {"calls": a.calls}
    for mode in ("per_call", "persistent"):
        t = await measure(mode, a.calls)
        result[mode] = {"first_call_ms": round(t[0], 1), "median_ms": round(statistics.median(t), 1),
                        "median_after_first_ms": round(statistics.median(t[1:]), 1), "total_ms": round(sum(t), 1)}
        print(mode, result[mode], flush=True)
    result["per_call_overhead_saved_pct"] = round(
        100 * (1 - result["persistent"]["total_ms"] / result["per_call"]["total_ms"]), 1)
    print(json.dumps(result, indent=2))
    (ROOT / "eval/results/mcp_session_bench.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
