"""Embedding providers: local ONNX (default), OpenAI, and a deterministic hash embedder for tests/CI."""

import asyncio
import hashlib
import math
import re
from typing import Protocol

from core.cache import TTLCache
from core.config import get_settings

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str
    dim: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class HashEmbedder:
    """Feature-hashed bag of words. No network, no model; only for tests and CI."""

    name = "hash"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _TOKEN.findall(text.lower()):
            h = int(hashlib.md5(tok.encode(), usedforsecurity=False).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class LocalEmbedder:
    """BGE-small via fastembed (ONNX Runtime, CPU). 384 dims, no API cost, no network per query."""

    name = "local"
    dim = 384

    def __init__(self) -> None:
        from fastembed import TextEmbedding

        settings = get_settings()
        self._model = TextEmbedding(settings.local_embedding_model, cache_dir=str(settings.model_cache_dir))

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(lambda: [v.tolist() for v in self._model.embed(texts, batch_size=32)])

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(lambda: next(iter(self._model.query_embed(text))).tolist())


class OpenAIEmbedder:
    name = "openai"
    dim = 1536

    def __init__(self) -> None:
        from openai import AsyncOpenAI

        settings = get_settings()
        self._client = AsyncOpenAI(api_key=settings.openai_api_key, max_retries=3)
        self._model = settings.openai_embedding_model
        self.dim = 3072 if "large" in self._model else 1536

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 128):
            resp = await self._client.embeddings.create(model=self._model, input=texts[i:i + 128])
            out.extend(d.embedding for d in resp.data)
        return out

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]


class CachedEmbedder:
    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self.cache = TTLCache(ttl_s=3600, max_items=2048)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self.inner.embed_documents(texts)

    async def embed_query(self, text: str) -> list[float]:
        return await self.cache.get_or_compute(text.strip().lower(), lambda: self.inner.embed_query(text))


_embedder: CachedEmbedder | None = None


def get_embedder() -> CachedEmbedder:
    global _embedder
    if _embedder is None:
        provider = get_settings().embedding_provider
        inner: Embedder = {"local": LocalEmbedder, "openai": OpenAIEmbedder, "hash": HashEmbedder}[provider]()
        _embedder = CachedEmbedder(inner)
    return _embedder


def set_embedder(embedder: Embedder | None) -> None:
    global _embedder
    _embedder = CachedEmbedder(embedder) if embedder else None
