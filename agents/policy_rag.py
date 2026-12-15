"""Corrective RAG over the company travel policy.

retrieve -> rerank -> grade (calibrated score thresholds first, LLM judge only for the borderline band)
  good -> generate (qa) | return clauses (context)
  weak -> rewrite query (bounded) -> retrieve
       -> web fallback (qa only, for external facts such as visas) -> grade -> generate_web | insufficient

Internal policy is authoritative, so rewrites are tried before the web. The original IT-Support
workflow went to the web first; see EXPERIMENTS.md, E3.
"""

import asyncio
import contextlib
import operator
import re
import time
from typing import Annotated, Any, Literal

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from agents.state import EvidenceGrade
from core.config import get_settings
from core.llm import get_llm
from mcp_client import ToolNotConfigured, web_search
from rag.embeddings import get_embedder
from rag.rerank import get_reranker, rerank
from rag.vectorstore import Hit, get_store

REF_PATTERN = re.compile(r"\b([A-Z]{1,6}) ?§ ?(\d+(?:\.\d+)*)")


class PolicyState(TypedDict, total=False):
    question: str
    mode: Literal["qa", "context"]
    facets: list[str]
    current_query: str
    retry_count: int
    hits: list[dict[str, Any]]
    top_score: float
    top_vector: float
    grade: str
    grade_method: str
    web_snippets: list[dict[str, Any]]
    answer: str
    source_used: str
    citations: list[dict[str, Any]]
    unsupported_refs: list[str]
    steps: Annotated[list[dict[str, Any]], operator.add]


def _step(name: str, started: float, **info: Any) -> list[dict]:
    step = {"step": name, "latency_ms": round((time.perf_counter() - started) * 1000, 1), **info}
    with contextlib.suppress(Exception):
        get_stream_writer()({"type": "rag_step", **step})
    return [step]


def _hit_dict(h: Hit) -> dict[str, Any]:
    meta = h.chunk.metadata
    return {
        "id": h.chunk.id, "ref": meta.get("ref", ""), "source": meta.get("source", ""),
        "section": meta.get("section", ""), "text": h.chunk.text,
        "vector_score": round(h.score, 4), "score": round(h.best_score, 4),
    }


async def search_policy(query: str, k: int | None = None, top_n: int | None = None) -> list[Hit]:
    s = get_settings()
    vector = await get_embedder().embed_query(query)
    hits = await get_store().search(vector, k or s.retrieval_k)
    return await rerank(query, hits, get_reranker(), top_n or s.rerank_top_n)


async def retrieve(state: PolicyState) -> dict:
    t0 = time.perf_counter()
    queries = [state["current_query"]]
    if state.get("mode") == "context" and state.get("retry_count", 0) == 0:
        queries += state.get("facets", [])
    results = await asyncio.gather(*(search_policy(q) for q in queries))
    merged: dict[str, Hit] = {}
    for hits in results:
        for h in hits:
            if h.chunk.id not in merged or h.best_score > merged[h.chunk.id].best_score:
                merged[h.chunk.id] = h
    ranked = sorted(merged.values(), key=lambda h: h.best_score, reverse=True)
    limit = get_settings().rerank_top_n * (2 if state.get("mode") == "context" else 1)
    hits = [_hit_dict(h) for h in ranked[:limit]]
    top = hits[0]["score"] if hits else 0.0
    top_vector = max((h["vector_score"] for h in hits), default=0.0)
    return {"hits": hits, "top_score": top, "top_vector": top_vector,
            "steps": _step("retrieve", t0, queries=len(queries), kept=len(hits), top_score=round(top, 3))}


async def grade(state: PolicyState) -> dict:
    t0 = time.perf_counter()
    s = get_settings()
    top, top_vector = state.get("top_score", 0.0), state.get("top_vector", 0.0)
    # Auto-accept only on the first retrieval. A rewrite adds policy vocabulary on purpose, so a high score after it
    # can mean "the rewrite matched the policy", not "the policy answers the question" (measured live: 11 of 20
    # out-of-scope questions, e.g. "What is the capital of Australia?", were accepted this way). After a rewrite,
    # the LLM judge checks the clauses against the user's original question.
    if top >= s.grade_accept_score and state.get("retry_count", 0) == 0:
        verdict, method = "good", "heuristic_accept"
    elif top < s.grade_reject_score and top_vector < s.grade_reject_vector:
        verdict, method = "weak", "heuristic_reject"
    else:
        context = "\n\n".join(f"[{h['ref']}] {h['text']}" for h in state["hits"])
        result = await get_llm().structured(
            EvidenceGrade,
            "You grade retrieved company travel-policy clauses. Answer 'good' only if they contain the specific "
            "rule needed to answer the question; otherwise 'weak'.",
            f"Question: {state['question']}\n\nClauses:\n{context}",
            fast=True,
        )
        verdict, method = result.grade, "llm_judge"
    hits = state.get("hits", [])
    if state.get("mode") == "context":
        hits = [h for h in hits if h["score"] >= s.grade_reject_score or h["vector_score"] >= s.grade_reject_vector]
    return {"grade": verdict, "grade_method": method, "hits": hits,
            "steps": _step("grade", t0, grade=verdict, method=method, top_score=round(top, 3))}


def after_grade(state: PolicyState) -> str:
    s = get_settings()
    if state["grade"] == "good":
        return "generate" if state.get("mode") == "qa" else "done"
    if state.get("retry_count", 0) < s.max_rewrites:
        return "rewrite"
    if state.get("mode") == "qa" and s.web_fallback_enabled:
        return "search_web"
    return "insufficient" if state.get("mode") == "qa" else "done"


async def rewrite(state: PolicyState) -> dict:
    t0 = time.perf_counter()
    query = await get_llm().text(
        "Rewrite the user's question as a short search query for a corporate travel policy. Use policy vocabulary "
        "(cabin class, nightly hotel limit, per diem, approval, risk level, reimbursement). Return only the query.",
        f"Question: {state['question']}\nPrevious query: {state['current_query']}",
        fast=True,
    )
    query = query.strip().strip('"')[:300] or state["question"]
    return {"current_query": query, "retry_count": state.get("retry_count", 0) + 1,
            "steps": _step("rewrite", t0, query=query)}


async def search_web(state: PolicyState) -> dict:
    t0 = time.perf_counter()
    try:
        snippets = await web_search(state["question"])
    except ToolNotConfigured:
        return {"web_snippets": [], "grade": "weak", "steps": _step("search_web", t0, skipped="tavily not configured")}
    reranker = get_reranker()
    scores = await reranker.score(state["question"], [f"{s['title']}\n{s['content']}" for s in snippets])
    if scores:
        for snip, score in zip(snippets, scores, strict=True):
            snip["score"] = round(score, 4)
        snippets = sorted(snippets, key=lambda x: x["score"], reverse=True)
    kept = snippets[: get_settings().web_snippets_kept]
    top = kept[0].get("score", 0.5) if kept else 0.0
    verdict = "good" if kept and top >= get_settings().grade_reject_score else "weak"
    return {"web_snippets": kept, "grade": verdict,
            "steps": _step("search_web", t0, results=len(snippets), kept=len(kept), top_score=round(top, 3))}


def after_web(state: PolicyState) -> str:
    return "generate_web" if state.get("grade") == "good" else "insufficient"


def check_citations(answer: str, hits: list[dict]) -> tuple[list[dict], list[str]]:
    allowed = {h["ref"]: h for h in hits if h.get("ref")}
    cited = {f"{m.group(1)} §{m.group(2)}" for m in REF_PATTERN.finditer(answer)}
    supported = [allowed[r] for r in sorted(cited) if r in allowed]
    unsupported = sorted(r for r in cited if r not in allowed)
    return [{"type": "policy", "ref": h["ref"], "title": h["section"], "source": h["source"]} for h in supported], unsupported


async def generate(state: PolicyState) -> dict:
    t0 = time.perf_counter()
    context = "\n\n".join(f"[{h['ref']}] {h['text']}" for h in state["hits"])
    answer = await get_llm().text(
        "You are the corporate travel-policy assistant of Aurelia Logistics GmbH. Answer ONLY from the policy "
        "clauses provided. Cite every rule you use with its reference in square brackets exactly as given, e.g. "
        "[TP §3.2]. If the clauses do not fully answer the question, say what is missing. Be concise.",
        f"Question: {state['question']}\n\nPolicy clauses:\n{context}",
    )
    citations, unsupported = check_citations(answer, state["hits"])
    for ref in unsupported:
        answer = answer.replace(ref, f"{ref} (unverified)")
    return {"answer": answer, "source_used": "policy_kb", "citations": citations, "unsupported_refs": unsupported,
            "steps": _step("generate", t0, citations=len(citations), unsupported=len(unsupported))}


async def generate_web(state: PolicyState) -> dict:
    t0 = time.perf_counter()
    evidence = "\n\n".join(f"[{i + 1}] {s['title']} ({s['url']})\n{s['content']}" for i, s in enumerate(state["web_snippets"]))
    answer = await get_llm().text(
        "The company travel policy does not cover this question. Answer from the external web evidence only, cite "
        "sources as [1], [2], and state clearly that this is external information the traveller should verify.",
        f"Question: {state['question']}\n\nWeb evidence:\n{evidence}",
    )
    citations = [{"type": "web", "title": s["title"], "url": s["url"]} for s in state["web_snippets"]]
    return {"answer": answer, "source_used": "web", "citations": citations, "steps": _step("generate_web", t0)}


async def insufficient(state: PolicyState) -> dict:
    t0 = time.perf_counter()
    return {
        "answer": "I couldn't find a policy clause that answers this reliably. Please contact the travel team "
                  "(travel@aurelia.example) or rephrase the question.",
        "source_used": "insufficient_evidence", "citations": [],
        "steps": _step("insufficient", t0),
    }


async def done(state: PolicyState) -> dict:
    return {}


def build_policy_graph():
    g = StateGraph(PolicyState)
    for name, fn in {"retrieve": retrieve, "grade": grade, "rewrite": rewrite, "search_web": search_web,
                     "generate": generate, "generate_web": generate_web, "insufficient": insufficient,
                     "done": done}.items():
        g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "search_web", "insufficient", "done"])
    g.add_edge("rewrite", "retrieve")
    g.add_conditional_edges("search_web", after_web, ["generate_web", "insufficient"])
    for terminal in ("generate", "generate_web", "insufficient", "done"):
        g.add_edge(terminal, END)
    return g.compile()


policy_graph = build_policy_graph()


async def answer_policy_question(question: str) -> dict:
    return await policy_graph.ainvoke(
        {"question": question, "mode": "qa", "current_query": question, "retry_count": 0, "steps": []}
    )


async def retrieve_policy_context(question: str, facets: list[str]) -> dict:
    return await policy_graph.ainvoke(
        {"question": question, "mode": "context", "facets": facets, "current_query": question, "retry_count": 0,
         "steps": []}
    )
