"""Vector stores: Pinecone (serverless) for deployment, a persisted NumPy store for local runs and tests."""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from tenacity import retry, stop_after_attempt, wait_random_exponential

from core.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rerank_score: float | None = None

    @property
    def best_score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.score


class VectorStore(Protocol):
    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int: ...

    async def search(self, vector: list[float], k: int) -> list[Hit]: ...

    async def count(self) -> int: ...

    async def sources(self) -> dict[str, int]: ...


class MemoryStore:
    def __init__(self, path: Path | None, dim: int) -> None:
        self.path = path
        self.dim = dim
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._matrix: np.ndarray | None = None
        self._ids: list[str] = []
        if path and path.with_suffix(".json").exists():
            self._load()

    def _load(self) -> None:
        meta = json.loads(self.path.with_suffix(".json").read_text())
        if meta["dim"] != self.dim:
            logger.warning("Local index dim %s != embedder dim %s; ignoring stale index", meta["dim"], self.dim)
            return
        vectors = np.load(self.path.with_suffix(".npy"))
        for row, item in zip(vectors, meta["chunks"], strict=True):
            self._chunks[item["id"]] = Chunk(**item)
            self._vectors[item["id"]] = row
        self._rebuild()

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.path.with_suffix(".npy"), self._matrix if self._matrix is not None else np.zeros((0, self.dim)))
        payload = {"dim": self.dim, "chunks": [self._chunks[i].__dict__ for i in self._ids]}
        self.path.with_suffix(".json").write_text(json.dumps(payload))

    def _rebuild(self) -> None:
        self._ids = list(self._chunks)
        if self._ids:
            m = np.vstack([self._vectors[i] for i in self._ids]).astype(np.float32)
            self._matrix = m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)
        else:
            self._matrix = None

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        for chunk, vec in zip(chunks, vectors, strict=True):
            self._chunks[chunk.id] = chunk
            self._vectors[chunk.id] = np.asarray(vec, dtype=np.float32)
        self._rebuild()
        await asyncio.to_thread(self._save)
        return len(chunks)

    async def search(self, vector: list[float], k: int) -> list[Hit]:
        if self._matrix is None:
            return []
        q = np.asarray(vector, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-9)
        scores = self._matrix @ q
        top = np.argsort(-scores)[:k]
        return [Hit(self._chunks[self._ids[i]], float(scores[i])) for i in top]

    async def count(self) -> int:
        return len(self._ids)

    async def sources(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for chunk in self._chunks.values():
            src = chunk.metadata.get("source", "unknown")
            out[src] = out.get(src, 0) + 1
        return out


_retry = retry(stop=stop_after_attempt(4), wait=wait_random_exponential(multiplier=0.5, max=8), reraise=True)


class PineconeStore:
    def __init__(self, dim: int) -> None:
        from pinecone import Pinecone, ServerlessSpec

        s = get_settings()
        self.namespace = s.pinecone_namespace
        pc = Pinecone(api_key=s.pinecone_api_key)
        names = {ix["name"] for ix in pc.list_indexes()}
        if s.pinecone_index_name not in names:
            pc.create_index(
                name=s.pinecone_index_name, dimension=dim, metric="cosine",
                spec=ServerlessSpec(cloud=s.pinecone_cloud, region=s.pinecone_region),
            )
        existing_dim = pc.describe_index(s.pinecone_index_name).dimension
        if existing_dim != dim:
            raise RuntimeError(
                f"Pinecone index '{s.pinecone_index_name}' has dim {existing_dim} but the embedder produces {dim}. "
                "Use a different PINECONE_INDEX_NAME or EMBEDDING_PROVIDER."
            )
        self._index = pc.Index(s.pinecone_index_name)

    @_retry
    def _upsert_sync(self, items: list[dict]) -> None:
        self._index.upsert(vectors=items, namespace=self.namespace)

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        items = [
            {"id": c.id, "values": v, "metadata": {**c.metadata, "text": c.text}} for c, v in zip(chunks, vectors, strict=True)
        ]
        for i in range(0, len(items), 100):
            await asyncio.to_thread(self._upsert_sync, items[i:i + 100])
        return len(items)

    @_retry
    def _query_sync(self, vector: list[float], k: int):
        return self._index.query(vector=vector, top_k=k, namespace=self.namespace, include_metadata=True)

    async def search(self, vector: list[float], k: int) -> list[Hit]:
        res = await asyncio.to_thread(self._query_sync, vector, k)
        hits = []
        for m in res.matches:
            meta = dict(m.metadata or {})
            text = meta.pop("text", "")
            hits.append(Hit(Chunk(m.id, text, meta), float(m.score)))
        return hits

    async def count(self) -> int:
        stats = await asyncio.to_thread(self._index.describe_index_stats)
        ns = (stats.namespaces or {}).get(self.namespace)
        return int(ns.vector_count) if ns else 0

    async def sources(self) -> dict[str, int]:
        return {"(pinecone)": await self.count()}


_store: VectorStore | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        from rag.embeddings import get_embedder

        s = get_settings()
        embedder = get_embedder()
        if s.use_pinecone:
            _store = PineconeStore(embedder.dim)
        else:
            _store = MemoryStore(s.local_index_dir / f"policies_{embedder.name}", embedder.dim)
    return _store


def set_store(store: VectorStore | None) -> None:
    global _store
    _store = store
