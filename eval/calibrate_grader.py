"""Calibrate the no-LLM grading thresholds on odd question ids, report on held-out even ids.

Decision rule (agents/policy_rag.grade):
  accept  if rerank_score >= ACCEPT
  reject  if rerank_score <  REJECT_RERANK and max dense cosine < REJECT_VECTOR
  else    ask the LLM judge

Objective on the calibration split: zero wrong auto-accepts (out-of-scope or wrong top-1), at most one
in-scope auto-reject, then maximise the share of questions decided without an LLM call.

    python eval/calibrate_grader.py
"""

import asyncio
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.config import get_settings  # noqa: E402
from eval.run_retrieval_eval import build_store, clause_signatures, relevant  # noqa: E402
from rag.embeddings import LocalEmbedder  # noqa: E402
from rag.rerank import CrossEncoderReranker, rerank  # noqa: E402


async def collect() -> list[dict]:
    s = get_settings()
    rows = [json.loads(line) for line in (ROOT / "eval" / "policy_qa.jsonl").read_text().splitlines()]
    sigs = clause_signatures(s.policy_dir)
    embedder, reranker = LocalEmbedder(), CrossEncoderReranker()
    store = await build_store(embedder, {"strategy": "clause"}, s.policy_dir)
    out = []
    for row in rows:
        hits = await store.search(await embedder.embed_query(row["question"]), s.retrieval_k)
        vector_top = max(h.score for h in hits)
        hits = await rerank(row["question"], hits, reranker, s.rerank_top_n)
        top_ok = relevant(hits[0].chunk.text, row["expected_refs"], sigs) if row["expected_refs"] else False
        out.append({"id": row["id"], "in_scope": bool(row["expected_refs"]), "top_ok": top_ok,
                    "rerank": hits[0].best_score, "vector": vector_top})
    return out


def decide(r: dict, accept: float, rej_rr: float, rej_vec: float) -> str:
    if r["rerank"] >= accept:
        return "accept"
    if r["rerank"] < rej_rr and r["vector"] < rej_vec:
        return "reject"
    return "judge"


def score(rows: list[dict], params: tuple) -> dict:
    d = [(r, decide(r, *params)) for r in rows]
    ins = [x for x in d if x[0]["in_scope"]]
    oos = [x for x in d if not x[0]["in_scope"]]
    return {
        "n": len(rows),
        "wrong_accept": sum(1 for r, x in d if x == "accept" and not r["top_ok"]),
        "in_scope_auto_reject": sum(1 for _, x in ins if x == "reject"),
        "in_scope_auto_accept_rate": round(sum(1 for _, x in ins if x == "accept") / len(ins), 3),
        "oos_auto_reject_rate": round(sum(1 for _, x in oos if x == "reject") / len(oos), 3),
        "llm_judge_avoided_rate": round(sum(1 for _, x in d if x != "judge") / len(d), 3),
    }


async def main() -> None:
    data = await collect()
    calib = [r for r in data if int(r["id"][1:]) % 2 == 1]
    test = [r for r in data if int(r["id"][1:]) % 2 == 0]
    grid = itertools.product([0.5, 0.6, 0.7, 0.8, 0.9, 0.95], [0.001, 0.005, 0.01, 0.02, 0.05, 0.1],
                             [round(0.50 + i * 0.01, 2) for i in range(21)])
    best, best_key = None, None
    for params in grid:
        m = score(calib, params)
        if m["wrong_accept"] or m["in_scope_auto_reject"] > 1:
            continue
        key = (m["llm_judge_avoided_rate"], -m["in_scope_auto_reject"], params[0])
        if best_key is None or key > best_key:
            best, best_key = params, key
    report = {
        "chosen": {"grade_accept_score": best[0], "grade_reject_score": best[1], "grade_reject_vector": best[2]},
        "calibration_split": score(calib, best),
        "held_out_split": score(test, best),
        "previous_guess_held_out": score(test, (0.80, 0.10, 2.0)),
        "per_question": data,
    }
    (ROOT / "eval" / "results" / "grader_calibration.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "per_question"}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
