"""Second-stage relevance scoring. All scores are normalised to 0..1 so grading thresholds are model-agnostic."""

import asyncio
import logging
import math
import re
from collections import Counter
from typing import Protocol

from core.config import get_settings
from rag.vectorstore import Hit

logger = logging.getLogger(__name__)
_TOKEN = re.compile(r"[a-z0-9€$]+")
_STOP = set("a an the of to in on for and or is are be with at by from as it this that what which how can do i my me "
            "we our you your per".split())


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class Reranker(Protocol):
    name: str

    async def score(self, query: str, texts: list[str]) -> list[float]: ...


class NoReranker:
    name = "none"

    async def score(self, query: str, texts: list[str]) -> list[float]:
        return []


class LexicalReranker:
    """BM25-style overlap with IDF computed over the candidate set; squashed to 0..1."""

    name = "lexical"

    async def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(_tokens(query))
        if not q or not texts:
            return [0.0] * len(texts)
        docs = [Counter(_tokens(t)) for t in texts]
        avg_len = sum(sum(d.values()) for d in docs) / len(docs) or 1.0
        n = len(docs)
        scores = []
        for d in docs:
            length = sum(d.values()) or 1
            s = 0.0
            for term in q:
                tf = d.get(term, 0)
                if not tf:
                    continue
                df = sum(1 for other in docs if term in other)
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                s += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / avg_len))
            coverage = sum(1 for term in q if d.get(term)) / len(q)
            scores.append(coverage * (1 - math.exp(-s / 2)))
        return scores


class CrossEncoderReranker:
    """MS-MARCO MiniLM cross-encoder on ONNX Runtime; logits mapped through a sigmoid."""

    name = "cross-encoder"

    def __init__(self) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        s = get_settings()
        self._model = TextCrossEncoder(s.reranker_model, cache_dir=str(s.model_cache_dir))

    async def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        logits = await asyncio.to_thread(lambda: list(self._model.rerank(query, texts, batch_size=16)))
        return [1 / (1 + math.exp(-x)) for x in logits]


async def rerank(query: str, hits: list[Hit], reranker: Reranker, top_n: int) -> list[Hit]:
    scores = await reranker.score(query, [h.chunk.text for h in hits])
    if scores:
        for hit, s in zip(hits, scores, strict=True):
            hit.rerank_score = float(s)
    return sorted(hits, key=lambda h: h.best_score, reverse=True)[:top_n]


_reranker: Reranker | None = None


def get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        choice = get_settings().reranker
        if choice == "cross-encoder":
            try:
                _reranker = CrossEncoderReranker()
            except Exception as exc:
                logger.warning("Cross-encoder unavailable (%s); falling back to lexical reranker", exc)
                _reranker = LexicalReranker()
        elif choice == "lexical":
            _reranker = LexicalReranker()
        else:
            _reranker = NoReranker()
    return _reranker


def set_reranker(reranker: Reranker | None) -> None:
    global _reranker
    _reranker = reranker
