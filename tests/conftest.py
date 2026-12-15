import asyncio
import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="trippolicy-tests-"))
os.environ.update({
    "APP_ENV": "test", "EMBEDDING_PROVIDER": "hash", "RERANKER": "lexical", "VECTOR_BACKEND": "memory",
    "DATABASE_URL": "", "DATABASE_URL_UNPOOLED": "", "OPENAI_API_KEY": "", "TAVILY_API_KEY": "", "OPENWEATHER_API_KEY": "",
    "AVIATIONSTACK_API_KEY": "", "PINECONE_API_KEY": "", "JWT_SECRET": "test-secret-not-for-production-use-0123456789",
    "AUDIT_DB_PATH": str(_TMP / "audit.db"), "LOCAL_INDEX_DIR": str(_TMP / "index"),
    "CHECKPOINT_SQLITE_PATH": str(_TMP / "checkpoints.db"), "RATE_LIMIT_PER_MINUTE": "1000", "LANGSMITH_TRACING": "false",
})

import pytest  # noqa: E402

from core.llm import set_llm  # noqa: E402
from rag.ingestion import seed_if_empty  # noqa: E402
from tests.fakes import FakeLLM, FakeTools  # noqa: E402

asyncio.run(seed_if_empty())


@pytest.fixture
def fake_llm():
    llm = FakeLLM()
    set_llm(llm)
    yield llm
    set_llm(None)


@pytest.fixture
def fake_tools(monkeypatch):
    tools = FakeTools()
    tools.install(monkeypatch)
    return tools


@pytest.fixture
def settings():
    from core.config import get_settings

    return get_settings()
