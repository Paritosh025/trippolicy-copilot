import asyncio
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

import backend
from agents.policy_rag import answer_policy_question
from core import voice
from core.audit import get_audit
from core.auth import DEMO_USERS, Principal, current_user, issue_token, rate_limited, require_role
from core.config import BASE_DIR, get_settings
from core.guardrails import screen_input
from core.llm import LLMNotConfigured
from core.telemetry import configure_logging, log_event, set_event_sink
from mcp_client import close_hub
from rag.embeddings import get_embedder
from rag.ingestion import SUPPORTED, ingest_text, load_text, seed_if_empty
from rag.rerank import get_reranker
from rag.vectorstore import get_store

logger = logging.getLogger("trippolicy.api")
settings = get_settings()


async def _warmup() -> dict:
    t0 = time.perf_counter()
    await asyncio.to_thread(get_embedder)
    await asyncio.to_thread(get_reranker)
    await asyncio.to_thread(get_store)
    seeded = await seed_if_empty() if settings.auto_seed_policies else []
    info = {"seconds": round(time.perf_counter() - t0, 2), "seeded": seeded,
            "embedder": get_embedder().name, "reranker": get_reranker().name}
    log_event("warmup_complete", **info)
    return info


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level)
    if not settings.is_dev and len(settings.jwt_secret) < 32:
        raise RuntimeError("JWT_SECRET must be set to at least 32 characters when APP_ENV=production")
    audit = get_audit()
    set_event_sink(lambda event: asyncio.to_thread(audit.record_node, event))
    await backend.runtime.start()
    app.state.warmup = asyncio.create_task(_warmup())
    log_event("startup", checkpointer=backend.runtime.checkpointer_kind, config=settings.readiness())
    yield
    app.state.warmup.cancel()
    await close_hub()
    await backend.runtime.close()


app = FastAPI(title="TripPolicy Copilot", version="3.0.0", lifespan=lifespan,
              description="Policy-aware multi-agent business travel planning with manager approval.")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
                   allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"])
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    if request.url.path.startswith("/api"):
        log_event("http", request_id=request_id, method=request.method, path=request.url.path,
                  status=response.status_code, ms=round((time.perf_counter() - t0) * 1000, 1))
    return response


@app.exception_handler(LLMNotConfigured)
async def llm_not_configured(request: Request, exc: LLMNotConfigured):
    return JSONResponse(status_code=503, content={"error": f"{exc}. Add it to .env and restart.",
                                                  "request_id": request.state.request_id})


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    logger.exception("Unhandled error", extra={"fields": {"request_id": request.state.request_id}})
    return JSONResponse(status_code=500, content={"error": "Internal error", "request_id": request.state.request_id})


class TravelRequest(BaseModel):
    message: str = Field(min_length=2, max_length=4000)


class ApprovalRequest(BaseModel):
    thread_id: str = Field(pattern=r"^trip_[0-9a-f]{16}$")
    approved: bool
    feedback: str = Field("", max_length=2000)


class PolicyQuestion(BaseModel):
    question: str = Field(min_length=2, max_length=2000)


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


class DevLogin(BaseModel):
    role: Literal["employee", "manager", "admin"]


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html",
                                      context={"dev_login": settings.is_dev and settings.enable_dev_login})


@app.get("/health")
async def health():
    return {"status": "ok", "version": app.version, "env": settings.app_env,
            "checkpointer": backend.runtime.checkpointer_kind, "configured": settings.readiness()}


@app.get("/ready")
async def ready():
    warm = app.state.warmup
    checks = {"graph": backend.runtime.graph is not None, "warmup_done": warm.done() and not warm.cancelled()}
    if checks["warmup_done"] and warm.exception() is None:
        checks["policy_chunks"] = await get_store().count()
        checks["reranker"] = get_reranker().name
    ok = checks["graph"] and checks["warmup_done"] and checks.get("policy_chunks", 0) > 0
    return JSONResponse(status_code=200 if ok else 503, content={"ready": ok, **checks})


@app.post("/api/auth/dev-login")
async def dev_login(body: DevLogin):
    if not (settings.is_dev and settings.enable_dev_login):
        raise HTTPException(404)
    user = DEMO_USERS[body.role]
    return {"token": issue_token(user), "user": user}


@app.get("/api/auth/me")
async def me(user: Principal = Depends(current_user)):
    return user.as_dict()


async def _ensure_warm() -> None:
    await asyncio.shield(app.state.warmup)


@app.post("/api/travel")
async def plan_trip(body: TravelRequest, user: Principal = Depends(rate_limited)):
    await _ensure_warm()
    return await backend.run_travel_agent(body.message.strip(), user.as_dict())


@app.post("/api/travel/stream")
async def plan_trip_stream(body: TravelRequest, request: Request, user: Principal = Depends(rate_limited)):
    await _ensure_warm()
    if not settings.openai_api_key and screen_input(body.message).allowed:
        raise LLMNotConfigured("OPENAI_API_KEY is not set")

    async def events():
        try:
            async for event in backend.stream_travel_agent(body.message.strip(), user.as_dict()):
                yield f"data: {json.dumps(event, default=str)}\n\n"
        except Exception:
            logger.exception("Stream failed", extra={"fields": {"request_id": request.state.request_id}})
            yield f"data: {json.dumps({'type': 'error', 'error': 'Internal error', 'request_id': request.state.request_id})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/travel/approve")
async def approve(body: ApprovalRequest, user: Principal = Depends(require_role("manager", "admin"))):
    if not body.approved and not body.feedback.strip():
        raise HTTPException(400, "Revision feedback is required when requesting changes")
    try:
        return await backend.resume_travel_agent(body.thread_id, body.approved, body.feedback, user.as_dict())
    except LookupError as exc:
        raise HTTPException(409, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc


@app.get("/api/travel/{thread_id}")
async def get_trip(thread_id: str, user: Principal = Depends(current_user)):
    if not re.fullmatch(r"trip_[0-9a-f]{16}", thread_id):
        raise HTTPException(404, "Trip not found")
    trip = await backend.get_trip(thread_id)
    if not trip or (user.role == "employee" and trip["requester"].get("sub") != user.sub):
        raise HTTPException(404, "Trip not found")
    return trip


@app.post("/api/policy/ask")
async def policy_ask(body: PolicyQuestion, user: Principal = Depends(rate_limited)):
    guard = screen_input(body.question)
    if not guard.allowed:
        raise HTTPException(400, guard.reason)
    await _ensure_warm()
    t0 = time.perf_counter()
    result = await answer_policy_question(body.question)
    return {"answer": result.get("answer", ""), "source_used": result.get("source_used"),
            "citations": result.get("citations", []), "grade_method": result.get("grade_method"),
            "rewrites": result.get("retry_count", 0), "steps": result.get("steps", []),
            "wall_ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.get("/api/policy/documents")
async def policy_documents(user: Principal = Depends(current_user)):
    await _ensure_warm()
    return {"documents": await get_store().sources(), "embedder": get_embedder().name, "reranker": get_reranker().name}


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


@app.post("/api/policy/ingest")
async def policy_ingest(file: UploadFile = File(...), user: Principal = Depends(require_role("admin"))):
    name = _SAFE_NAME.sub("_", Path(file.filename or "upload").name)[:120]
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(400, f"Supported types: {', '.join(sorted(SUPPORTED))}")
    data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
    if not data:
        raise HTTPException(400, "Empty file")
    upload_dir = BASE_DIR / "data" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / name
    dest.write_bytes(data)
    await _ensure_warm()
    text = await asyncio.to_thread(load_text, dest)
    result = await ingest_text(text, name)
    get_audit().record_decision("policy", "policy_ingest", {**result, "by": user.sub})
    return result


@app.post("/api/voice/transcribe")
async def transcribe(audio: UploadFile = File(...), user: Principal = Depends(rate_limited)):
    content_type = (audio.content_type or "").split(";")[0].strip()
    if content_type not in voice.ALLOWED_AUDIO_TYPES:
        raise HTTPException(415, f"Unsupported audio type: {content_type or 'unknown'}")
    data = await audio.read(settings.max_audio_mb * 1024 * 1024 + 1)
    if len(data) > settings.max_audio_mb * 1024 * 1024:
        raise HTTPException(413, f"Audio larger than {settings.max_audio_mb} MB")
    return {"text": await voice.transcribe(data, audio.filename or "speech.webm", content_type)}


@app.post("/api/voice/speak")
async def speak(body: SpeakRequest, user: Principal = Depends(rate_limited)):
    return Response(content=await voice.speak(body.text), media_type="audio/mpeg")


@app.get("/api/runs")
async def list_runs(user: Principal = Depends(current_user)):
    owner = None if user.role in ("manager", "admin") else user.sub
    return {"runs": await asyncio.to_thread(get_audit().list_runs, owner)}


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str, user: Principal = Depends(current_user)):
    run = await asyncio.to_thread(get_audit().get_run, run_id)
    if not run or (user.role == "employee" and run["requester_sub"] != user.sub):
        raise HTTPException(404, "Run not found")
    return run


@app.get("/api/metrics")
async def metrics(user: Principal = Depends(require_role("manager", "admin"))):
    from mcp_client import search_cache

    cache = search_cache()
    return {**(await asyncio.to_thread(get_audit().metrics)),
            "search_cache": {"hits": cache.hits, "misses": cache.misses}}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=settings.is_dev)
