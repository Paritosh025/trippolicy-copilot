"""Same cross-encoder (ms-marco-MiniLM-L-6-v2), two CPU runtimes: PyTorch (sentence-transformers) vs ONNX Runtime (fastembed).

Two steps because the app venv has no PyTorch:
    .venv/bin/python eval/bench_onnx_vs_pytorch.py dump        # writes the real (question, top-5 chunks) pairs
    .venv-bench/bin/python eval/bench_onnx_vs_pytorch.py compare
"""

import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "eval/results/rerank_pairs.json"
OUT = ROOT / "eval/results/onnx_vs_pytorch.json"
CACHE = ROOT / ".cache/models"
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/hf-bench"))  # keep downloads inside the project


async def dump() -> None:
    sys.path.insert(0, str(ROOT))
    from core.config import get_settings
    from eval.run_retrieval_eval import build_store, clause_signatures, relevant
    from rag.embeddings import LocalEmbedder

    s = get_settings()
    rows = [r for r in (json.loads(x) for x in (ROOT / "eval/policy_qa.jsonl").read_text().splitlines()) if r["expected_refs"]]
    sigs = clause_signatures(s.policy_dir)
    embedder = LocalEmbedder()
    store = await build_store(embedder, {"strategy": "clause"}, s.policy_dir)
    out = []
    for r in rows:
        hits = await store.search(await embedder.embed_query(r["question"]), 5)
        out.append({"id": r["id"], "question": r["question"], "docs": [h.chunk.text for h in hits],
                    "relevant": [relevant(h.chunk.text, r["expected_refs"], sigs) for h in hits]})
    PAIRS.write_text(json.dumps(out, indent=1))
    print(f"wrote {len(out)} queries to {PAIRS}")


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(p / 100 * (len(xs) - 1)))]


def _measure(name: str, load, score, rows: list[dict]) -> dict:
    t0 = time.perf_counter()
    model = load()
    load_s = time.perf_counter() - t0
    score(model, rows[0]["question"], rows[0]["docs"])  # warm-up
    lat, all_scores, hit1 = [], [], 0
    for r in rows:
        t = time.perf_counter()
        sc = score(model, r["question"], r["docs"])
        lat.append((time.perf_counter() - t) * 1000)
        all_scores.append(sc)
        best = max(range(len(sc)), key=sc.__getitem__)
        hit1 += bool(r["relevant"][best])
    return {"runtime": name, "load_s": round(load_s, 2), "p50_ms": round(_pct(lat, 50), 1),
            "p95_ms": round(_pct(lat, 95), 1), "mean_ms": round(statistics.mean(lat), 1),
            "hit@1": round(hit1 / len(rows), 3), "_scores": all_scores}


def compare() -> None:
    import numpy as np
    import torch
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    from sentence_transformers import CrossEncoder

    torch.set_num_threads(os.cpu_count() or 2)
    rows = json.loads(PAIRS.read_text())
    pt = _measure("pytorch (sentence-transformers)",
                  lambda: CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu"),
                  lambda m, q, d: [float(x) for x in m.predict([(q, t) for t in d], show_progress_bar=False,
                                                                  activation_fct=torch.nn.Identity())], rows)
    ox = _measure("onnxruntime (fastembed)",
                  lambda: TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2", cache_dir=str(CACHE)),
                  lambda m, q, d: [float(x) for x in m.rerank(q, d)], rows)
    a = np.concatenate([np.array(s) for s in pt.pop("_scores")])
    b = np.concatenate([np.array(s) for s in ox.pop("_scores")])
    same_top = sum(int(np.argmax(x)) == int(np.argmax(y)) for x, y in zip(
        [np.array(s) for s in _split(a, rows)], [np.array(s) for s in _split(b, rows)], strict=True))
    result = {"queries": len(rows), "candidates_per_query": 5, "cpu": "Intel i5-5350U (2 cores), macOS 12",
              "torch": torch.__version__, "runs": [pt, ox],
              "score_pearson": round(float(np.corrcoef(a, b)[0, 1]), 5),
              "max_abs_score_diff": round(float(np.max(np.abs(a - b))), 5),
              "same_top1": f"{same_top}/{len(rows)}",
              "onnx_speedup_p50": round(pt["p50_ms"] / ox["p50_ms"], 2)}
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def _split(flat, rows):
    out, i = [], 0
    for r in rows:
        out.append(flat[i:i + len(r["docs"])])
        i += len(r["docs"])
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["dump"]:
        asyncio.run(dump())
    elif sys.argv[1:] == ["compare"]:
        compare()
    else:
        sys.exit(__doc__)
