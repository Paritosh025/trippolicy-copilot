# TripPolicy Copilot: Multi-Agent Travel Policy Assistant

**Policy-aware corporate travel planning with multi-agent orchestration, corrective RAG and manager approval.**

[![CI](https://img.shields.io/badge/CI-lint%20%7C%20tests%20%7C%20guardrail%20gate%20%7C%20secret%20scan-2ea44f)](.github/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-3%20servers-6E56CF)

<p align="center">
  <a href="http://13.53.245.236:8001"><img src="https://img.shields.io/badge/%E2%96%B6%20Live%20demo-Open%20app-FF9900?style=for-the-badge&logo=amazonwebservices&logoColor=white" alt="Open the live demo"></a>
</p>

> Deployed on **AWS EC2** by GitHub Actions on every push to `main` (tests → Amazon ECR → EC2). The server is IP-restricted and started
> on demand, so the demo may be offline; a live walkthrough is available on request.

## The problem

In a mid-sized company, business trips are planned in one tool, checked against a 20-page travel policy by hand, and
approved by email. Off-policy bookings (business class on a short flight, a hotel above the city limit, a late
booking) are usually found only when the expense report comes in, weeks after the money is spent.

TripPolicy Copilot moves that check to the moment of planning:

1. An employee describes a trip in plain language, by typing or by voice.
2. Specialist agents research flights, hotels and weather **in parallel**, through MCP tool servers.
3. A **policy agent** retrieves the relevant clauses from the company's own policy documents with a corrective-RAG
   loop and flags every violation **with the clause it comes from** (e.g. `TP §3.2`).
4. The run **pauses** (LangGraph `interrupt`) until a manager approves, rejects or asks for a revision.
   Nobody can approve their own trip.
5. Every step, decision, token and cent is written to an **audit trail** with p50/p95 metrics.

The bundled policy belongs to a fictional company, *Aurelia Logistics GmbH* (3 documents, 56 clause chunks).
Admins can upload their own PDF, Markdown or text policies from the UI.

## Architecture

```
                         ┌──────────────── regex guardrail (0 LLM calls, ~1 ms)
user (text / voice) ──► supervisor ── 1 structured call: topic guard + intent + agents + trip constraints
                         │
           ┌─────────────┼───────────────┬──────────────┐   LangGraph Send fan-out
           ▼             ▼               ▼              ▼
     flight_agent   hotel_agent    weather_agent    policy_agent ──► corrective-RAG subgraph
     (Tavily +      (Tavily)       (OpenWeather,                     retrieve → rerank → grade
      AviationStack                 no LLM)                           ├─ confident → keep
      MCP)                                                            ├─ borderline → LLM judge
           └─────────────┴───────────────┴──────────────┘            └─ weak → rewrite (≤2) → web (QA only)
                                   ▼
                                  join
                         ┌─────────┴─────────┐
                    budget_agent      compliance_agent  (each violation must cite a retrieved clause,
                         └─────────┬─────────┘           otherwise it is downgraded to needs_review)
                                   ▼
                            itinerary_agent
                                   ▼
                     human_approval  ◄── interrupt / Command(resume)   (manager role, no self-approval)
                       │approve          │revise (≤3 rounds, back to supervisor)      │reject
                       ▼                 ▼                                             ▼
                  final_agent (PII redaction)                                      closed
```

Policy questions ("Can I fly business to Singapore?") skip the trip agents and go straight to the RAG subgraph.

| Layer | What it uses |
|---|---|
| Orchestration | LangGraph 1.2: `StateGraph`, `Send` fan-out, subgraph, `interrupt`/`Command(resume)` |
| State | Postgres checkpointer (`AsyncPostgresSaver` + connection pool) when `DATABASE_URL` is set, otherwise SQLite |
| Tools | 3 MCP servers: Tavily (remote HTTP), custom OpenWeather and AviationStack servers (stdio), persistent sessions |
| Retrieval | clause-aware chunking, local `bge-small-en-v1.5` embeddings, `ms-marco-MiniLM-L-6` cross-encoder, both on ONNX Runtime (CPU); Pinecone or a local index |
| LLMs | `gpt-4.1-mini` for reasoning and short calls (`gpt-4.1-nano` was retired by OpenAI; a fallback switches models on a 404); Whisper + TTS for voice |
| API | FastAPI with SSE token streaming, JWT roles (employee / manager / admin), rate limiting, request ids |
| Observability | per-node latency, LLM calls, tokens and USD cost; JSON logs; SQLite audit trail; `/api/metrics` |
| Quality gates | 61 offline tests, guardrail red-team gate, retrieval and grader evals, gitleaks, Docker smoke test in CI |

## Measured results

All numbers come from scripts in [`eval/`](eval) and are saved in [`eval/results/`](eval/results).
The decision log with what was tried and rejected is in [EXPERIMENTS.md](EXPERIMENTS.md).

| What | Before | After |
|---|---|---|
| Retrieval hit@1, 47 policy questions | 0.766 (fixed 900-char chunks, no reranker) | **0.957** (clause chunks + cross-encoder) |
| Reranker latency p50, by candidate count (E2) | 390 ms (8 candidates) | **222 ms** (5 candidates, same hit@1) |
| Questions graded without an LLM call | 0 % (judge every time) | **57.6 %** on a held-out split, 0 wrong accepts |
| Time to approval-ready plan (simulated LLM/tool latency) | 9.66 s sequential | **5.63 s** parallel (−41.7 %) |
| **Live** time to approval-ready plan, sequential vs parallel agents (10 scenarios) | 28.9 s p50, 39.2 s p95 | **20.5 s** p50 (−29 %), **23.9 s** p95, same cost |
| MCP tool call overhead | 1,492 ms (new session per call) | **5.9 ms** (persistent session) |
| Prompt-injection block rate (regex layer) | 74.3 % (26/35) | **97.7 %** (42/43), 8/8 on unseen holdout, 0 false positives |
| Same reranker, PyTorch vs ONNX Runtime (E3, separate benchmark run) | 390 ms p50, 13.6 s load | **268 ms** p50, 1.1 s load, identical scores |
| **Live** trip plan, time to approval (10 scenarios, real APIs) | 42.4 s p50, $0.0088 | **20.5 s** p50 (−52 %), **$0.0059** (−33 %) |
| **Live** final plan after manager approval | 16.4 s | **0.01 s** (approved draft reused, no LLM rewrite) |
| **Live** compliance check, 10 scenarios (7 with violations) | recall 0.29, accuracy 0.80 | **recall 1.0 (7/7)**, accuracy 1.0; a re-run on 2026-12-15 gave recall 7/7 again, accuracy 0.9 (one borderline clean trip flagged) |
| **Live** policy Q&A, 67 questions: off-topic questions kept off the policy path | 0.45 (rewrite bypassed the judge) | **1.0**, 0 answers citing an unretrieved clause; in-scope correct citation 0.957 |

Live numbers (answer quality, end-to-end compliance accuracy, cost per trip) need an OpenAI key; run the commands
under [Evaluation](#evaluation) and they are written to `eval/results/`.

## Run it locally

Requirements: Python 3.12. No Docker needed for local runs.

```bash
python3.12 -m venv .venv
.venv/bin/pip install --no-cache-dir -r requirements.txt -r requirements-dev.txt
cp .env.example .env        # then fill in the keys below
.venv/bin/uvicorn app:app --reload
# open http://127.0.0.1:8000  (the first start downloads ~150 MB of ONNX models into .cache/models)
```

Use the role selector in the top bar to switch between employee (Anna), manager (Markus) and admin (Sara).
The dev login exists only when `APP_ENV=development`.

| Variable | Needed for | Without it |
|---|---|---|
| `OPENAI_API_KEY` | every LLM call, voice | API returns 503 with a clear message |
| `TAVILY_API_KEY` | flight/hotel web research, QA web fallback | agents say web research is unavailable |
| `OPENWEATHER_API_KEY` | weather agent | weather section skipped |
| `AVIATIONSTACK_API_KEY` | real airline routes | flight agent uses web search only |
| `DATABASE_URL` | Postgres checkpoints (use a fresh, empty database) | SQLite file in `data/` |
| `PINECONE_API_KEY` | managed vector index | local index in `data/index` |
| `JWT_SECRET` | required when `APP_ENV=production` (≥32 chars) | random per-process secret in development |
| `LANGSMITH_API_KEY` | optional tracing | not traced |

Generate a JWT secret with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.

## Trip approval by email (n8n)

An optional n8n workflow runs the approval step by email, using only the app's REST API (the app itself is unchanged):
an employee fills in a form, TripPolicy plans the trip and checks the policy, the manager gets every violation with its
clause by email and approves or asks for changes (a change request loops back for a new version), and the result is
emailed to the employee and saved in an n8n table as an audit log. It runs locally with a test inbox; setup and limits
are in [n8n/README.md](n8n/README.md).

![The n8n approval workflow](n8n/workflow.png)

## Security model

- **Prompt injection:** a normalising regex screen (catches spaced letters, leetspeak, German/Spanish/French
  overrides, fraud and approval-spoofing) runs before any LLM call. Web evidence is wrapped and marked as untrusted
  data in every prompt.
- **Grounding:** a compliance violation must cite a clause that was actually retrieved, otherwise it becomes
  `needs_review`. Citations the model invents are marked `(unverified)`.
- **Authorisation:** JWT roles. Employees see only their own trips, managers approve, admins upload policies.
  Self-approval is blocked in the backend, not only in the UI (approval matrix §1.3).
- **Data:** PII (Luhn-checked card numbers, IBANs, emails, API keys) is redacted from final plans. Uploads are
  checked for name, extension and size.
- **Secrets:** nothing is hard-coded; CI runs gitleaks on every push.

## Evaluation

Offline (no keys, runs in CI):

```bash
.venv/bin/pytest -q                              # 61 tests: graph, RAG, rules, API, auth, guardrails
.venv/bin/python eval/run_guardrail_eval.py      # red-team set + unseen holdout
.venv/bin/python eval/run_retrieval_eval.py      # chunking x embedder x reranker ablation
.venv/bin/python eval/calibrate_grader.py        # threshold search on odd ids, report on even ids
.venv/bin/python eval/bench_reranker.py
.venv/bin/python eval/bench_orchestration.py     # sequential vs parallel graph
```

Live (needs keys, a few cents each):

```bash
.venv/bin/python eval/run_answer_eval.py                 # citation accuracy, refusals, judge use
.venv/bin/python eval/run_e2e_eval.py                    # 10 trip scenarios: compliance accuracy, cost, latency
.venv/bin/python eval/run_e2e_eval.py --sequential       # same, original topology
.venv/bin/python eval/run_guardrail_eval.py --live       # adds the LLM topic guard as a second layer
.venv/bin/python eval/bench_mcp_sessions.py              # needs OPENWEATHER_API_KEY
.venv/bin/python eval/load_test.py --endpoint policy     # against a running server
```

## Deployment

`Dockerfile` builds a slim, non-root image with the ONNX models baked in (no download at start-up) and a health
check. CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) lints, tests, enforces the guardrail gate
(block rate ≥ 0.9, zero false positives), scans for secrets and smoke-tests the container.
Set `APP_ENV=production`, `JWT_SECRET` and `DATABASE_URL` in the target environment; the dev login is disabled there
unless `DEMO_MODE=true` (used for the private demo, so the role switcher keeps working).

On every push to `main`, after those checks pass, CI pushes the image to **Amazon ECR** using a CI user that can
push to this one repository only. A self-hosted runner on the **EC2** host then pulls it with the instance role
(no AWS keys on the server), replaces the container on port 8001 and waits for `/health` and `/ready`. Runtime
settings live in `/opt/trippolicy/.env` on the host; audit data sits on a Docker volume so it survives redeploys.

## Known limitations

- The eval sets are small and written by the builder: 10 live trip scenarios (one label corrected during the work),
  47 policy questions, 43 red-team prompts plus an 8-prompt holdout. They show direction and are reproducible, not
  general accuracy.
- The audit trail is a local SQLite file and the rate limiter is in-process, so both assume one server instance.
  Workflow state (checkpoints) already lives in Postgres; moving the audit log there is the next step for scaling out.
- The demo runs on one small EC2 host (t3.small, shared with NeedToKnow) with plain HTTP, restricted to one IP.
  A public deployment would add HTTPS (needed for the browser microphone) and a load balancer.
- Web research depends on Tavily and AviationStack free tiers; flight data is indicative, not bookable fares.

## Project layout

```
agents/     supervisor, specialists, corrective-RAG policy subgraph, shared state
core/       config, LLM wrapper, telemetry, audit store, auth, guardrails, cache, voice
rag/        ingestion + clause chunking, embeddings, vector store, reranker, web-evidence filter
eval/       eval sets, benchmarks and their saved results
n8n/        optional email approval workflow (n8n) with a local test setup
tests/      offline test suite with a scripted fake LLM and fake tools
backend.py  graph assembly, runtime, run/resume/stream
app.py      FastAPI app
custom_*_mcp_server.py   weather and aviation MCP servers
```

## Origin

This project merges two earlier projects of mine: a multi-agent travel planner (supervisor routing, MCP tools,
human approval, Postgres state) and an IT-support corrective-RAG copilot (evidence grading, web fallback, bounded
query rewrites, audit log). Voice input and output come from a third, a medical chatbot.

## License

MIT, see [LICENSE](LICENSE).
