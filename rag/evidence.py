"""Relevance-filter web search results before they reach a prompt (no LLM call)."""

from core.config import get_settings
from rag.rerank import get_reranker


async def filter_evidence(query: str, snippets: list[dict], keep: int | None = None) -> tuple[list[dict], dict]:
    keep = keep or get_settings().web_snippets_kept
    chars_in = sum(len(s.get("content", "")) for s in snippets)
    scores = await get_reranker().score(query, [f"{s.get('title', '')}\n{s.get('content', '')}" for s in snippets])
    if scores:
        for snip, score in zip(snippets, scores, strict=True):
            snip["score"] = round(score, 4)
        snippets = sorted(snippets, key=lambda s: s["score"], reverse=True)
    kept = snippets[:keep]
    chars_out = sum(len(s.get("content", "")) for s in kept)
    return kept, {"results": len(snippets), "kept": len(kept), "chars_in": chars_in, "chars_out": chars_out}


def format_evidence(snippets: list[dict]) -> str:
    blocks = [f"[{i + 1}] {s.get('title', '')} ({s.get('url', '')})\n{s.get('content', '')}" for i, s in enumerate(snippets)]
    return "<web_evidence>\n" + "\n\n".join(blocks) + "\n</web_evidence>"


def web_citations(snippets: list[dict], agent: str) -> list[dict]:
    return [{"type": "web", "agent": agent, "title": s.get("title", ""), "url": s.get("url", "")}
            for s in snippets if s.get("url")]
