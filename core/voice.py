"""Speech-to-text and text-to-speech via OpenAI audio APIs (ported from Medical-Agentic-Chatbot)."""

from openai import AsyncOpenAI

from core.config import get_settings
from core.llm import LLMNotConfigured

ALLOWED_AUDIO_TYPES = {"audio/webm", "audio/ogg", "audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp4", "audio/m4a"}
MAX_TTS_CHARS = 4000

_client: AsyncOpenAI | None = None


def _openai() -> AsyncOpenAI:
    global _client
    settings = get_settings()
    if not settings.openai_api_key:
        raise LLMNotConfigured("OPENAI_API_KEY is not set")
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.openai_api_key, timeout=60, max_retries=2)
    return _client


async def transcribe(audio: bytes, filename: str, content_type: str) -> str:
    result = await _openai().audio.transcriptions.create(
        model=get_settings().stt_model, file=(filename, audio, content_type)
    )
    return result.text.strip()


async def speak(text: str) -> bytes:
    settings = get_settings()
    response = await _openai().audio.speech.create(
        model=settings.tts_model, voice=settings.tts_voice, input=text[:MAX_TTS_CHARS], response_format="mp3"
    )
    return response.content
