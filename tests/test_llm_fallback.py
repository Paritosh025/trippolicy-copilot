import httpx
import openai
import pytest

from core.llm import OpenAILLM


class _Model:
    def __init__(self, name, fail):
        self.name, self.fail = name, fail

    async def ainvoke(self, messages):
        if self.fail:
            req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            raise openai.NotFoundError("model retired", response=httpx.Response(404, request=req), body=None)
        return type("Msg", (), {"content": f"answer from {self.name}"})()


@pytest.mark.asyncio
async def test_retired_fast_model_falls_back_to_main_model(monkeypatch):
    llm = OpenAILLM()
    monkeypatch.setattr(llm, "_model", lambda fast: _Model("fast" if fast else "main", fail=fast))
    assert await llm.text("s", "u", fast=True) == "answer from main"
    assert llm._fast_retired  # later calls skip the retired model
    assert await llm.text("s", "u", fast=True) == "answer from main"


@pytest.mark.asyncio
async def test_main_model_errors_are_not_swallowed(monkeypatch):
    llm = OpenAILLM()
    monkeypatch.setattr(llm, "_model", lambda fast: _Model("main", fail=True))
    with pytest.raises(openai.NotFoundError):
        await llm.text("s", "u")
