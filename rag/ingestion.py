"""Load policy documents, split them on clause boundaries, embed and upsert idempotently."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.config import get_settings
from rag.embeddings import get_embedder
from rag.vectorstore import Chunk, get_store

SUPPORTED = {".md", ".txt", ".pdf"}
_HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
_CLAUSE_ID = re.compile(r"^(\d+(?:\.\d+)*)\b")

Strategy = Literal["clause", "fixed"]


@dataclass
class Section:
    path: list[str]
    clause_id: str
    body: str


def load_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    raise ValueError(f"Unsupported file type: {suffix}")


def _sections(text: str) -> list[Section]:
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if content and stack:
            title = stack[-1][1]
            match = _CLAUSE_ID.match(title)
            sections.append(Section([t for _, t in stack], match.group(1) if match else "", content))
        body.clear()

    for line in text.splitlines():
        heading = _HEADING.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            stack = [(lvl, t) for lvl, t in stack if lvl < level] + [(level, heading.group(2).strip())]
        else:
            body.append(line)
    flush()
    return sections


def chunk_text(text: str, source: str, strategy: Strategy = "clause", chunk_size: int | None = None,
               chunk_overlap: int | None = None) -> list[Chunk]:
    s = get_settings()
    size, overlap = chunk_size or s.chunk_size, chunk_overlap or s.chunk_overlap
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks: list[Chunk] = []

    if strategy == "fixed":
        for i, piece in enumerate(splitter.split_text(text)):
            found = re.findall(r"^#+\s+(\d+(?:\.\d+)+)", piece, re.M)
            clause = found[0] if found else ""
            meta = {"source": source, "clause_id": clause, "section": "",
                    "clauses": ",".join(found), "ref": f"{doc_code(source)} §{clause}" if clause else doc_code(source)}
            chunks.append(Chunk(_chunk_id(source, i), piece, meta))
        return chunks

    sections = _sections(text) or [Section([Path(source).stem], "", text)]
    code = doc_code(source)
    i = 0
    for sec in sections:
        header = " > ".join(sec.path)
        for piece in splitter.split_text(sec.body):
            meta = {"source": source, "clause_id": sec.clause_id, "section": header,
                    "ref": f"{code} §{sec.clause_id}" if sec.clause_id else code}
            chunks.append(Chunk(_chunk_id(source, i), f"{header}\n{piece}", meta))
            i += 1
    return chunks


def doc_code(source: str) -> str:
    """travel_policy.md -> TP, per_diem_and_hotel_rates.md -> PDHR: short, stable citation prefixes."""
    words = [w for w in re.split(r"[_\-\s]+", Path(source).stem) if w and w.lower() not in {"and", "of", "the"}]
    return "".join(w[0] for w in words).upper() or "DOC"


def _chunk_id(source: str, index: int) -> str:
    digest = hashlib.sha1(source.encode(), usedforsecurity=False).hexdigest()[:10]
    return f"{digest}-{index:04d}"


async def ingest_text(text: str, source: str, strategy: Strategy = "clause") -> dict:
    chunks = chunk_text(text, source, strategy)
    if not chunks:
        return {"source": source, "chunks": 0}
    vectors = await get_embedder().embed_documents([c.text for c in chunks])
    await get_store().upsert(chunks, vectors)
    return {"source": source, "chunks": len(chunks), "clauses": len({c.metadata["clause_id"] for c in chunks})}


async def ingest_paths(paths: list[Path]) -> list[dict]:
    results = []
    for path in paths:
        if path.suffix.lower() in SUPPORTED:
            results.append(await ingest_text(load_text(path), path.name))
    return results


async def seed_if_empty() -> list[dict]:
    if await get_store().count() > 0:
        return []
    return await ingest_paths(sorted(get_settings().policy_dir.glob("*.md")))
