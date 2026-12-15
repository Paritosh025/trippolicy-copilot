"""LIVE end-to-end eval of the full multi-agent graph (needs OPENAI_API_KEY; Tavily/OpenWeather/AviationStack optional).

Each scenario runs to the manager-approval pause, then a demo manager approves it. Reports compliance accuracy,
violation-clause recall, false violations on clean trips, LLM calls, tokens, cost, p50/p95 latency.
About 10 scenarios x ~8 LLM calls; roughly $0.05-0.15 with gpt-4.1-mini/nano.

    python eval/run_e2e_eval.py                 # parallel fan-out (production topology)
    python eval/run_e2e_eval.py --sequential    # original sequential topology, for the latency comparison
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

import backend  # noqa: E402
from core.auth import DEMO_USERS  # noqa: E402
from mcp_client import close_hub  # noqa: E402
from rag.ingestion import seed_if_empty  # noqa: E402


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, round(p / 100 * (len(xs) - 1)))], 1) if xs else 0.0


async def main(sequential: bool, limit: int | None) -> None:
    await seed_if_empty()
    backend.runtime.graph = backend.build_graph(InMemorySaver(), parallel=not sequential)
    rows = [json.loads(x) for x in (ROOT / "eval/e2e_scenarios.jsonl").read_text().splitlines() if x.strip()][:limit]
    per = []
    try:
        for r in rows:
            first = await backend.run_travel_agent(r["request"], DEMO_USERS["employee"])
            comp = first.get("compliance") or {}
            violated = {ref for c in comp.get("checks", []) if c.get("status") == "violation" for ref in c.get("clause_refs", [])}
            final = None
            if first["status"] == "awaiting_approval":
                final = await backend.resume_travel_agent(first["thread_id"], True, "", DEMO_USERS["manager"])
            expected = set(r["expected_violation_refs"])
            per.append({
                "id": r["id"], "status": first["status"], "overall": comp.get("overall", ""),
                "overall_ok": comp.get("overall", "") in r["expected_overall"],
                "violated_refs": sorted(violated), "expected_refs": sorted(expected),
                "violation_caught": (bool(violated & expected) if expected else None),
                "false_violation": (bool(violated) if not expected else None),
                "agents": first["selected_agents"], "llm_calls": first["totals"]["llm_calls"],
                "tokens": first["totals"]["input_tokens"] + first["totals"]["output_tokens"],
                "cost_usd": first["totals"]["cost_usd"], "to_approval_ms": first["wall_ms"],
                "after_approval_ms": final["wall_ms"] if final else None, "final_status": (final or first)["status"],
            })
            p = per[-1]
            print(f"{p['id']} overall={p['overall']:<13} ok={p['overall_ok']!s:<5} violated={p['violated_refs']} "
                  f"{p['to_approval_ms']:.0f}ms {p['llm_calls']} calls ${p['cost_usd']:.4f}")
    finally:
        await close_hub()

    bad = [p for p in per if p["expected_refs"]]
    clean = [p for p in per if not p["expected_refs"]]
    lat = [p["to_approval_ms"] for p in per]
    summary = {
        "topology": "sequential" if sequential else "parallel", "scenarios": len(per),
        "overall_label_accuracy": round(sum(p["overall_ok"] for p in per) / max(1, len(per)), 3),
        "violation_recall": round(sum(bool(p["violation_caught"]) for p in bad) / max(1, len(bad)), 3),
        "violation_detected_any_clause": round(sum(p["overall"] == "violations" for p in bad) / max(1, len(bad)), 3),
        "false_violation_rate_on_clean_trips": round(sum(bool(p["false_violation"]) for p in clean) / max(1, len(clean)), 3),
        "to_approval_latency_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95)},
        "avg_llm_calls": round(sum(p["llm_calls"] for p in per) / max(1, len(per)), 1),
        "avg_tokens": round(sum(p["tokens"] for p in per) / max(1, len(per))),
        "avg_cost_usd": round(sum(p["cost_usd"] for p in per) / max(1, len(per)), 5),
    }
    name = "e2e_eval_sequential.json" if sequential else "e2e_eval.json"
    (ROOT / "eval/results" / name).write_text(json.dumps({"summary": summary, "per_scenario": per}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequential", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    asyncio.run(main(a.sequential, a.limit))
