"""(Re-)index policy documents into the configured vector store (local index or Pinecone).

    python scripts/ingest_policies.py                 # every .md/.txt/.pdf in data/policies
    python scripts/ingest_policies.py path/to/new.pdf
"""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.config import get_settings  # noqa: E402
from rag.ingestion import ingest_paths  # noqa: E402
from rag.vectorstore import get_store  # noqa: E402


async def main(args: list[str]) -> None:
    s = get_settings()
    paths = [Path(a) for a in args] or sorted(p for p in s.policy_dir.iterdir() if p.is_file())
    store = get_store()
    print(f"vector store: {type(store).__name__}, chunks before: {await store.count()}")
    for r in await ingest_paths(paths):
        print(f"  {r['source']}: {r['chunks']} chunks")
    print(f"chunks after: {await store.count()}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
