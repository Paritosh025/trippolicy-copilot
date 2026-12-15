"""Reranker latency/quality trade-off: model choice x number of candidates, on CPU via ONNX Runtime.

    python eval/bench_reranker.py
"""

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastembed.rerank.cross_encoder import TextCrossEncoder  # noqa: E402

from core.config import get_settings  # noqa: E402
from eval.run_retrieval_eval import build_store, clause_signatures, pct, relevant  # noqa: E402
from rag.embeddings import LocalEmbedder  # noqa: E402

MODELS = ["Xenova/ms-marco-MiniLM-L-6-v2", "jinaai/jina-reranker-v1-tiny-en", "jinaai/jina-reranker-v1-turbo-en"]
CANDIDATES = [8, 5]


async def main() -> None:
    s = get_settings()
    rows = [r for r in (json.loads(x) for x in (ROOT / "eval/policy_qa.jsonl").read_text().splitlines())
            if r["expected_refs"]]
    sigs = clause_signatures(s.policy_dir)
    embedder = LocalEmbedder()
    store = await build_store(embedder, {"strategy": "clause"}, s.policy_dir)
    candidates = {r["id"]: await store.search(await embedder.embed_query(r["question"]), max(CANDIDATES)) for r in rows}

    results = []
    for model_name in MODELS:
        t0 = time.perf_counter()
        model = TextCrossEncoder(model_name, cache_dir=str(s.model_cache_dir))
        load_s = time.perf_counter() - t0
        for n in CANDIDATES:
            list(model.rerank("warm up", ["a", "b"]))
            hit1 = rr = 0.0
            latencies = []
            for row in rows:
                hits = candidates[row["id"]][:n]
                t1 = time.perf_counter()
                scores = list(model.rerank(row["question"], [h.chunk.text for h in hits], batch_size=16))
                latencies.append((time.perf_counter() - t1) * 1000)
                ranked = [h for _, h in sorted(zip(scores, hits, strict=True), key=lambda x: x[0], reverse=True)]
                ranks = [i for i, h in enumerate(ranked, 1) if relevant(h.chunk.text, row["expected_refs"], sigs)]
                if ranks:
                    hit1 += ranks[0] == 1
                    rr += 1 / ranks[0]
            res = {"model": model_name, "candidates": n, "load_s": round(load_s, 2),
                   "hit@1": round(hit1 / len(rows), 3), "mrr": round(rr / len(rows), 3),
                   "rerank_p50_ms": round(pct(latencies, 50), 1), "rerank_p95_ms": round(pct(latencies, 95), 1)}
            results.append(res)
            print(res, flush=True)
    (ROOT / "eval/results/reranker_bench.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
