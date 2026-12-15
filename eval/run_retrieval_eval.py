"""Offline retrieval ablation: chunking x embedder x reranker on eval/policy_qa.jsonl.

Measures hit@1, hit@k, MRR and warm retrieval latency (embed + search + rerank) over the in-scope questions.
Runs fully offline for hash/local embedders; add --openai to include OpenAI embeddings (needs key).
Grading thresholds are evaluated separately in eval/calibrate_grader.py.

    python eval/run_retrieval_eval.py [--openai] [--k 4]
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.config import get_settings  # noqa: E402
from rag.embeddings import HashEmbedder, LocalEmbedder, OpenAIEmbedder  # noqa: E402
from rag.ingestion import _sections, chunk_text, doc_code  # noqa: E402
from rag.rerank import CrossEncoderReranker, LexicalReranker, NoReranker, rerank  # noqa: E402
from rag.vectorstore import MemoryStore  # noqa: E402

CHUNKINGS = {
    "fixed-900/120 (IT-Support original)": dict(strategy="fixed", chunk_size=900, chunk_overlap=120),
    "clause-aware + header path": dict(strategy="clause"),
}


def clause_signatures(policy_dir: Path) -> dict[str, str]:
    """ref -> normalised opening of the clause body, used to judge relevance for any chunking strategy."""
    sigs = {}
    for path in policy_dir.glob("*.md"):
        for sec in _sections(path.read_text()):
            if sec.clause_id:
                sigs[f"{doc_code(path.name)} §{sec.clause_id}"] = " ".join(sec.body.split())[:70]
    return sigs


def relevant(chunk_text_: str, refs: list[str], sigs: dict[str, str]) -> bool:
    flat = " ".join(chunk_text_.split())
    return any(sigs[r] in flat for r in refs)


def pct(values: list[float], p: int) -> float:
    return statistics.quantiles(values, n=100, method="inclusive")[p - 1] if len(values) > 1 else values[0]


async def build_store(embedder, chunking: dict, policy_dir: Path) -> MemoryStore:
    store = MemoryStore(None, embedder.dim)
    for path in sorted(policy_dir.glob("*.md")):
        chunks = chunk_text(path.read_text(), path.name, **chunking)
        await store.upsert(chunks, await embedder.embed_documents([c.text for c in chunks]))
    return store


async def evaluate(store, embedder, reranker, rows, sigs, k: int) -> dict:
    in_scope = [r for r in rows if r["expected_refs"]]
    hit1 = hitk = rr = 0.0
    latencies = []
    for row in in_scope:
        t0 = time.perf_counter()
        hits = await store.search(await embedder.embed_query(row["question"]), 8)
        hits = await rerank(row["question"], hits, reranker, k)
        latencies.append((time.perf_counter() - t0) * 1000)
        ranks = [i for i, h in enumerate(hits, 1) if relevant(h.chunk.text, row["expected_refs"], sigs)]
        if ranks:
            hit1 += ranks[0] == 1
            hitk += 1
            rr += 1 / ranks[0]
    n = len(in_scope)
    return {"hit@1": round(hit1 / n, 3), f"hit@{k}": round(hitk / n, 3), "mrr": round(rr / n, 3),
            "p50_ms": round(pct(latencies, 50), 1), "p95_ms": round(pct(latencies, 95), 1)}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openai", action="store_true")
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()
    s = get_settings()
    rows = [json.loads(line) for line in (ROOT / "eval" / "policy_qa.jsonl").read_text().splitlines()]
    sigs = clause_signatures(s.policy_dir)

    embedders = {"hash (bag-of-words baseline)": HashEmbedder(), "local bge-small (ONNX)": LocalEmbedder()}
    if args.openai:
        embedders["openai text-embedding-3-small"] = OpenAIEmbedder()
    rerankers = {"none": NoReranker(), "lexical BM25": LexicalReranker(), "cross-encoder MiniLM (ONNX)":
                 CrossEncoderReranker()}

    results = []
    for chunk_name, chunking in CHUNKINGS.items():
        for emb_name, embedder in embedders.items():
            store = await build_store(embedder, chunking, s.policy_dir)
            for rr_name, reranker in rerankers.items():
                await evaluate(store, embedder, reranker, rows[:3], sigs, args.k)  # warm-up
                metrics = await evaluate(store, embedder, reranker, rows, sigs, args.k)
                results.append({"chunking": chunk_name, "embedder": emb_name, "reranker": rr_name, **metrics})
                print(f"{chunk_name:38} | {emb_name:32} | {rr_name:28} | " +
                      " ".join(f"{k}={v}" for k, v in metrics.items()), flush=True)

    out = ROOT / "eval" / "results" / "retrieval_eval.json"
    out.write_text(json.dumps({"k": args.k, "n_questions": len(rows),
                               "n_in_scope": sum(1 for r in rows if r["expected_refs"]),
                               "results": results}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    asyncio.run(main())
