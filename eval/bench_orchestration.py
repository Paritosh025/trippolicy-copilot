"""Parallel fan-out vs the original sequential topology, with simulated LLM/tool latency.

Same agents, same prompts, same simulated per-call latency; only the graph wiring differs. Measures wall time until
the plan reaches the manager-approval interrupt.

    python eval/bench_orchestration.py --llm-ms 1200 --tool-ms 800 --runs 3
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
os.environ.update({"APP_ENV": "test", "EMBEDDING_PROVIDER": "hash", "RERANKER": "lexical", "VECTOR_BACKEND": "memory",
                   "LOCAL_INDEX_DIR": str(ROOT / "data" / "index_bench")})

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

import agents.policy_rag as pr  # noqa: E402
import agents.specialists as sp  # noqa: E402
import backend  # noqa: E402
from core.auth import DEMO_USERS  # noqa: E402
from core.llm import set_llm  # noqa: E402
from rag.ingestion import seed_if_empty  # noqa: E402
from tests.fakes import FakeLLM, FakeTools  # noqa: E402


async def run_once(parallel: bool, llm_s: float, tool_s: float, run: int) -> tuple[float, int]:
    llm, tools = FakeLLM(delay_s=llm_s), FakeTools(delay_s=tool_s)
    set_llm(llm)
    for module in (sp, pr):
        module.web_search = tools.web_search
    sp.current_weather, sp.weather_forecast, sp.route_flights = (tools.current_weather, tools.weather_forecast,
                                                                 tools.route_flights)
    graph = backend.build_graph(InMemorySaver(), parallel=parallel)
    t0 = time.perf_counter()
    out = await graph.ainvoke(backend._initial_state("Plan Dortmund to Tokyo, 4 nights", DEMO_USERS["employee"]),
                              {"configurable": {"thread_id": f"b-{parallel}-{run}"}})
    assert "__interrupt__" in out
    return time.perf_counter() - t0, len(llm.calls)


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--llm-ms", type=float, default=1200)
    p.add_argument("--tool-ms", type=float, default=800)
    p.add_argument("--runs", type=int, default=3)
    a = p.parse_args()
    await seed_if_empty()
    result = {"simulated_llm_ms": a.llm_ms, "simulated_tool_ms": a.tool_ms, "runs": a.runs}
    for parallel in (False, True):
        times, calls = [], 0
        for i in range(a.runs):
            wall, calls = await run_once(parallel, a.llm_ms / 1000, a.tool_ms / 1000, i)
            times.append(wall)
        key = "parallel" if parallel else "sequential"
        result[key] = {"mean_s": round(statistics.fmean(times), 2), "llm_calls_to_approval": calls}
        print(key, result[key], flush=True)
    result["speedup_x"] = round(result["sequential"]["mean_s"] / result["parallel"]["mean_s"], 2)
    result["latency_reduction_pct"] = round(100 * (1 - result["parallel"]["mean_s"] / result["sequential"]["mean_s"]), 1)
    print(json.dumps(result, indent=2))
    (ROOT / "eval/results/orchestration_bench.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
