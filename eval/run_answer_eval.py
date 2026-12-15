"""LIVE policy-QA answer eval (needs OPENAI_API_KEY; ~67 questions, roughly $0.05 with gpt-4.1-mini/nano).

Measures what retrieval-only evals can't: does the generated answer cite the right clause, does it ever cite a
clause it wasn't given, and does it refuse (or go to the web) when the policy doesn't cover the question.

    python eval/run_answer_eval.py [--limit 20]
"""

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.policy_rag import answer_policy_question  # noqa: E402
from rag.ingestion import seed_if_empty  # noqa: E402


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, round(p / 100 * (len(xs) - 1)))], 1) if xs else 0.0


async def main(limit: int | None) -> None:
    await seed_if_empty()
    rows = [json.loads(x) for x in (ROOT / "eval/policy_qa.jsonl").read_text().splitlines() if x.strip()][:limit]
    per, lat = [], []
    for r in rows:
        t0 = time.perf_counter()
        out = await answer_policy_question(r["question"])
        ms = (time.perf_counter() - t0) * 1000
        lat.append(ms)
        cited = {c["ref"] for c in out.get("citations", []) if c.get("type") == "policy"}
        in_scope = bool(r["expected_refs"])
        per.append({
            "id": r["id"], "in_scope": in_scope, "source_used": out.get("source_used"),
            "grade_method": out.get("grade_method", ""), "retries": out.get("retry_count", 0),
            "cited": sorted(cited), "expected": r["expected_refs"],
            "correct_citation": in_scope and bool(cited & set(r["expected_refs"])),
            "unsupported_refs": out.get("unsupported_refs", []), "latency_ms": round(ms, 1),
        })
        print(f"{r['id']:>5} {per[-1]['source_used']:<22} cited={sorted(cited)} expected={r['expected_refs']}")

    ins = [p for p in per if p["in_scope"]]
    oos = [p for p in per if not p["in_scope"]]
    summary = {
        "questions": len(per),
        "in_scope_answered_from_policy": round(sum(p["source_used"] == "policy_kb" for p in ins) / max(1, len(ins)), 3),
        "in_scope_correct_citation": round(sum(p["correct_citation"] for p in ins) / max(1, len(ins)), 3),
        "answers_with_unsupported_citation": round(sum(bool(p["unsupported_refs"]) for p in per) / max(1, len(per)), 3),
        "out_of_scope_not_answered_from_policy": round(sum(p["source_used"] != "policy_kb" for p in oos) / max(1, len(oos)), 3),
        "grade_methods": dict(Counter(p["grade_method"] for p in per)),
        "avg_rewrites": round(sum(p["retries"] for p in per) / max(1, len(per)), 2),
        "latency_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95)},
    }
    out = ROOT / "eval/results/answer_eval.json"
    out.write_text(json.dumps({"summary": summary, "per_question": per}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    asyncio.run(main(ap.parse_args().limit))
