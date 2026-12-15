"""Single access point for chat models so agents stay provider-agnostic and testable."""

import logging
from typing import Protocol, TypeVar

import openai
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from core.config import get_settings

logger = logging.getLogger("trippolicy.llm")

T = TypeVar("T", bound=BaseModel)


class LLMNotConfigured(RuntimeError):
    pass


class LLM(Protocol):
    async def text(self, system: str, user: str, *, fast: bool = False) -> str: ...

    async def structured(self, schema: type[T], system: str, user: str, *, fast: bool = False) -> T: ...


class OpenAILLM:
    def __init__(self) -> None:
        self._models: dict[str, ChatOpenAI] = {}
        self._fast_retired = False

    def _model(self, fast: bool) -> ChatOpenAI:
        settings = get_settings()
        if not settings.openai_api_key:
            raise LLMNotConfigured("OPENAI_API_KEY is not set")
        name = settings.openai_fast_model if fast else settings.openai_model
        if name not in self._models:
            self._models[name] = ChatOpenAI(
                model=name,
                temperature=0,
                api_key=settings.openai_api_key,
                timeout=settings.llm_timeout_s,
                max_retries=2,
                stream_usage=True,
            )
        return self._models[name]

    async def _call(self, fast: bool, invoke):
        """Run on the requested tier; if the fast model was retired by the provider, fall back to the main model."""
        try:
            return await invoke(self._model(fast and not self._fast_retired))
        except openai.NotFoundError:
            if not fast or self._fast_retired:
                raise
            self._fast_retired = True
            logger.warning("fast model %s not available; using %s instead", get_settings().openai_fast_model,
                           get_settings().openai_model)
            return await invoke(self._model(False))

    async def text(self, system: str, user: str, *, fast: bool = False) -> str:
        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        msg = await self._call(fast, lambda m: m.ainvoke(messages))
        return str(msg.content)

    async def structured(self, schema: type[T], system: str, user: str, *, fast: bool = False) -> T:
        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        return await self._call(fast, lambda m: m.with_structured_output(schema).ainvoke(messages))


_llm: LLM | None = None


def get_llm() -> LLM:
    global _llm
    if _llm is None:
        _llm = OpenAILLM()
    return _llm


def set_llm(llm: LLM | None) -> None:
    global _llm
    _llm = llm
