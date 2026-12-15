# Experiments and design decisions

Each entry: what I tried, what I measured, what I kept. Every number is reproducible with the command given;
raw results are in `eval/results/`. Machine for offline runs: 2015 MacBook Pro, Intel i5-5350U (2 cores), CPU only.

Eval data: `eval/policy_qa.jsonl` has 67 questions about the bundled policy, 47 in scope with the expected
clause reference(s) and 20 out of scope (12 of them deliberately close to the domain, e.g. "What is the visa fee
for India?"). I wrote this set myself, so it is a regression benchmark, not an independent test set.

---

## E1 · Chunking and reranking for policy retrieval

`python eval/run_retrieval_eval.py` (47 in-scope questions, top-4)

| Chunking | Embedder | Reranker | hit@1 | hit@4 | MRR | p50 |
|---|---|---|---|---|---|---|
| fixed 900/120 (IT-Support original) | bge-small | none | 0.766 | 0.957 | 0.842 | 58 ms |
| fixed 900/120 | bge-small | BM25 | 0.660 | 0.979 | 0.793 | 55 ms |
| fixed 900/120 | bge-small | cross-encoder | 0.851 | 0.979 | 0.902 | 985 ms |
| clause-aware + header path | bge-small | none | 0.851 | 0.979 | 0.906 | 60 ms |
| clause-aware + header path | bge-small | BM25 | 0.638 | 0.957 | 0.778 | 60 ms |
| **clause-aware + header path** | **bge-small** | **cross-encoder** | **0.957** | **0.979** | **0.968** | 506 ms |

- **Kept:** clause-aware chunks (one chunk per numbered clause, prefixed with its section path) + cross-encoder.
- Clause chunking alone moved hit@1 from 0.766 to 0.851, and halved rerank time because chunks are shorter.
- **Rejected:** BM25 reranking. It made hit@1 *worse* (0.851 → 0.638): policy questions use different words
  than the policy ("Can I sit in premium economy" vs "cabin class").
- A hash bag-of-words embedder (used in CI) reaches only 0.32–0.34 hit@1, which is why the app uses a real
  embedding model even offline.

## E2 · Which reranker, and how many candidates

`python eval/bench_reranker.py`

| Model | Candidates | hit@1 | MRR | rerank p50 | load |
|---|---|---|---|---|---|
| ms-marco-MiniLM-L-6 | 8 | 0.957 | 0.971 | 390 ms | 0.7 s |
| **ms-marco-MiniLM-L-6** | **5** | **0.957** | **0.968** | **222 ms** | 0.7 s |
| jina-reranker-v1-tiny | 5 | 0.787 | 0.872 | 202 ms | 8.6 s |
| jina-reranker-v1-turbo | 5 | 0.872 | 0.922 | 388 ms | 8.8 s |

- **Kept:** MiniLM-L-6 with 5 candidates (`RETRIEVAL_K=5`). Same hit@1 as 8 candidates, **43 % less rerank time**.
- The larger jina models were both slower and less accurate on this data.

## E3 · ONNX Runtime vs PyTorch for the cross-encoder

`python eval/bench_onnx_vs_pytorch.py dump` then `compare` in a throwaway PyTorch venv (`requirements-bench.txt`)

| Runtime (same MiniLM-L-6 weights) | load | p50 / query (5 pairs) | p95 | hit@1 |
|---|---|---|---|---|
| PyTorch 2.2 (sentence-transformers) | 13.6 s | 390 ms | 946 ms | 0.957 |
| **ONNX Runtime (fastembed)** | **1.1 s** | **268 ms** | **816 ms** | 0.957 |

- Scores are numerically identical (Pearson 1.0, max difference 1e-5, same top-1 on 47/47 questions).
- **Kept:** ONNX Runtime. 1.46× faster per query, 12.7× faster cold start, and the app venv is about 450 MB
  instead of about 1.6 GB with PyTorch, which also keeps the Docker image small.

## E4 · When to call the LLM grader (corrective-RAG cost)

`python eval/calibrate_grader.py`: grid search on the odd question ids, report on the even ids.

The IT-Support original asked an LLM to grade the evidence for every question. Now a question is
accepted without an LLM if the cross-encoder is confident, rejected without an LLM if **both** the cross-encoder
and the dense similarity are low, and only the borderline band goes to the LLM judge.

| Thresholds, held-out split (n=33) | wrong accepts | in-scope questions wrongly auto-rejected | out-of-scope auto-rejected | decided without LLM |
|---|---|---|---|---|
| my first guess (accept 0.80 / reject 0.10, cross-encoder only) | 0 | **7** | 100 % | 81.8 % |
| **calibrated (accept 0.70 / reject 0.001 and cosine < 0.65)** | **0** | **0** | 90 % | **57.6 %** |

- My first guess looked cheaper but silently refused 7 legitimate questions. The cross-encoder's absolute scores
  are not calibrated, so a single threshold on it was wrong. Adding the dense similarity as a second signal fixed it.
- **Kept:** the calibrated dual-signal rule. 57.6 % of questions need no grading call, with no wrong decisions on held-out data.

## E5 · Sequential vs parallel agents

`python eval/bench_orchestration.py` (scripted LLM at 1.2 s per call, tools at 0.8 s, 3 runs)

| Topology | time to approval-ready plan | LLM calls |
|---|---|---|
| Original: supervisor → flight → hotel → weather → budget → itinerary, in order | 9.66 s | 6 |
| **Send fan-out: flight, hotel, weather and policy in parallel; budget and compliance in parallel** | **5.63 s** | 6 |

- **41.7 % lower latency (1.72×)** with the same number of LLM calls, so the same cost.
- The latency is simulated so the comparison is fair and repeatable.
- **Live** (`eval/run_e2e_eval.py --sequential` against the shipped parallel run, the same 10 scenarios, real APIs):
  time to approval-ready plan **28.9 s → 20.5 s p50 (−29 %)** and **39.2 s → 23.9 s p95 (−39 %)**, at the same
  cost ($0.0057 vs $0.0059 per trip, 5.7 vs 5.8 LLM calls). Files: `eval/results/e2e_eval_sequential.json`,
  `e2e_eval_v3_compliance.json`. The sequential run also scored lower on compliance (0.9 accuracy, 1 of 3 clean trips
  flagged), but that is one run of a non-deterministic LLM, not an effect of the topology.

## E6 · MCP sessions: one per call vs persistent

`python eval/bench_mcp_sessions.py` (10 weather calls through the stdio MCP server)

| Mode | first call | median call | total |
|---|---|---|---|
| New session per call (original code: spawns the server process each time) | 3.38 s | 1,492 ms | 17.0 s |
| **Persistent session, owned by a background task** | 1.35 s | **5.9 ms** | **1.4 s** |

- **91.8 % of tool-call time saved.** The original weather agent made two calls per plan, so about 3 s per trip.

## E7 · Prompt-injection guardrail

`python eval/run_guardrail_eval.py` on 35 attacks + 25 benign requests, plus a holdout of 8 attacks + 4 benign
written after the patterns were frozen.

| Version | attacks blocked | holdout | false positives | latency |
|---|---|---|---|---|
| v1: English keyword patterns | 26/35 (74.3 %) | 3/8 | 0/25 | 0.03 ms |
| **v2: + normalisation (spacing, leetspeak), German/Spanish/French, fraud, approval spoofing** | **42/43 (97.7 %)** | **8/8** | **0/29** | 1.1 ms |

- v1 missed every non-English attack and every obfuscated one (`I g n o r e`, `1gn0re`).
- Still missed: a fake "HR policy update" (a32). That is a social-engineering claim, not an instruction pattern;
  the grounding rule in E8 covers it (an invented rule cannot be cited from the retrieved policy).
- Caveat: I wrote the holdout myself. It shows the patterns generalise beyond the exact phrasings they were
  written for, not that they would stop a determined red team. The LLM topic guard is a second layer (`--live`).
- CI fails the build if the block rate drops below 0.9 or any benign request is blocked.
- **Live, with the LLM topic guard as layer 2** (`--live`, `eval/results/guardrail_eval_live.json`): combined block
  rate stays **97.7 %** (the LLM layer caught nothing extra), and it added **1 false positive out of 29** ("How do
  I disable roaming charges on my company phone abroad?"). Conclusion: the regex layer does the blocking; the LLM
  guard's value is scope control, and its prompt is the next thing to tune if false positives matter more.

## E8 · Grounded compliance verdicts

Design decision, covered by `tests/test_rag.py::test_compliance_violation_without_valid_clause_is_downgraded`: a `violation` is only kept if it cites
a clause that was actually retrieved for this trip. Otherwise it is downgraded to `needs_review`, and the overall
verdict is computed in code, not by the model. This stops the model from inventing a rule (or obeying an invented
one from the user) and blocking a legitimate trip.

## E9 · API layer under load

`python eval/load_test.py --endpoint health -n 500 -c 50` (server and load generator on the same 2-core laptop)

- 500/500 OK, 122 requests/s, p50 278 ms, p95 1.18 s. This is a baseline for the API layer only; end-to-end
  throughput is bound by the LLM provider (`--endpoint policy` / `travel` with a key).

---

## E10 · Live end-to-end latency and cost (real OpenAI, Tavily, OpenWeather, AviationStack, Neon Postgres)

`python eval/run_e2e_eval.py`: 10 trip scenarios (`eval/e2e_scenarios.jsonl`), each run to the manager-approval
pause, then approved by a demo manager. Results: `eval/results/e2e_eval_v1_baseline.json`, `e2e_eval_v2_latency.json`.

**Diagnosis (from the audit trail of a slow run).** Time went into the model *writing*, not thinking or tools:
itinerary 16.2 s (1,178 output tokens), final plan 16.1 s (1,166 output tokens), hotel 15.8 s, flight 15.2 s.
The final step re-wrote the whole itinerary after the manager had already approved it, and the itinerary repeated
flight, hotel, budget and compliance details that the UI already shows in their own panels.

**Changes in v2.**
1. Approved plan = the approved draft + approval record + booking checklist. No second LLM rewrite, and the manager
   gets exactly what they approved.
2. Itinerary limited to 300 words and told not to repeat what the reviewer already sees.
3. Flight and hotel summaries as compact bullets; budget as a table only.

| Live, 10 scenarios | v1 baseline | v2 | change |
|---|---|---|---|
| Time to approval-ready plan, p50 | 42.4 s | **17.8 s** | −58 % |
| Time to approval-ready plan, p95 | 50.3 s | **21.3 s** | −58 % |
| Final plan after approval, p50 | 16.4 s | **0.01 s** | LLM call removed |
| Tokens per trip | 13,043 | **8,973** | −31 % |
| Cost per trip | $0.0088 | **$0.0049** | −45 % |
| Compliance verdict accuracy | 0.8 | 0.8 | unchanged |
| Violation recall | 0.33 | 0.33 | unchanged (see below) |
| False violations on clean trips | 0 | 0 | unchanged |

- **Kept:** v2. Same quality, less than half the wait and cost.
- One run of 10 scenarios per version on the same day; OpenAI latency varies run to run, so treat the exact
  percentages as approximate. The direction is clear (every v2 scenario was faster than every v1 scenario).
- **Tried and dropped:** moving flight/hotel summaries to `gpt-4.1-nano`. OpenAI retired that model during the work
  (404 `model_not_found`). A 4-model micro-benchmark on the same summary prompt (median of 3): gpt-4.1-mini 1.58 s,
  gpt-4o-mini 2.10 s, gpt-5.4-nano 1.93 s, gpt-5.4-mini 1.44 s. Chose gpt-4.1-mini (known price, works) and added a
  fallback so a retired fast model falls back to the main model instead of failing (`tests/test_llm_fallback.py`).
- **Found by this eval, still open:** violation recall is only 0.33. Example: a 230 EUR/night Munich hotel
  (limit 160, PDHR §1.2) was judged compliant. Fixed in E11.

## E11 · Compliance accuracy: retrieval + deterministic rule checks

Same live benchmark as E10. Results: `eval/results/e2e_eval_v3a_compliance.json` (first attempt),
`e2e_eval_v3_compliance.json` (final). Rule logic: `agents/rules.py`, tests: `tests/test_rules.py`.

**Diagnosis (ran the missed scenarios and read the compliance checks).**
1. *Retrieval:* the 5 policy facets returned mostly approval and per-diem clauses. The cabin rule (TP §3.2), lead
   time (TP §2.2), when flying is allowed (TP §3.1, §11.1) and the city-tier tables (PDHR §1.1–1.3) never reached the
   checker. It cited TP §5.2 for a cabin-class problem and called Munich a Tier A city (limit 220) instead of Tier B (160).
2. *Missing numbers:* "hotel 230 EUR per night" was extracted into `budget`; nothing extracted flight hours, days to
   departure or risk level, so the checker had nothing to compare.
3. *LLM arithmetic on tables:* even with the right clause, "230 vs 160 for Munich" is a lookup the model got wrong.

**Changes (v3).**
1. The 12 core rule clauses are always passed to the checker; retrieval adds trip-specific clauses on top.
2. The supervisor extracts `hotel_rate_eur`, `flight_hours`, `days_until_departure`, `destination_risk_level`,
   `travel_mode` (only when stated; today's date is in the prompt).
3. Numeric rules are computed in code from the policy files (city-tier table parsed from PDHR, cabin vs flight hours,
   lead time by trip type, risk level), each citing its clause; the LLM checks the remaining rules under fixed rule
   names so computed checks replace its version. 8 offline tests.
4. After v3a: a "0 days to departure" placeholder is treated as unknown, and the prompt states that TP §3.1 decides
   whether flying is allowed while TP §11.1's 600 km line is guidance ("should") unless a direct rail link under 4 h
   exists (v3a flagged Dortmund–London as a violation).

**Label correction (before scoring v3).** s10, an economy flight Dortmund–Berlin (~420 km), was labelled "clean". Under
TP §3.1 (rail is the default for domestic trips) and TP §11.1 (under 600 km, direct rail under 4 h) it is a
violation; relabelled as expected TP §3.1/§11.1. v1 and v2 are re-scored with the corrected labels below, so all
columns use the same labels (7 violating, 3 clean scenarios).

| Live, 10 scenarios | v1 | v2 (E10) | v3a | **v3** |
|---|---|---|---|---|
| Verdict accuracy | 0.80 | 0.70 | 0.90 | **1.00** |
| Violation recall (expected clause cited) | 0.29 | 0.29 | 1.00 | **1.00** |
| Violation detected, any clause | 0.57 | 0.43 | 1.00 | **1.00** |
| False violations on clean trips | 0 / 3 | 0 / 3 | 1 / 3 | **0 / 3** |
| Time to approval, p50 / p95 | 42.4 / 50.3 s | 17.8 / 21.3 s | 21.1 / 29.1 s | **20.5 / 23.9 s** |
| Cost per trip | $0.0088 | $0.0049 | $0.0058 | **$0.0059** |

- **Kept:** v3. Every violation caught with the right clause and no false alarms, for +2.7 s and +$0.001 per trip
  over v2 (still 52 % faster and 33 % cheaper than v1). The extra cost is the 12 core clauses in the prompts.
- **Caveats:** 10 scenarios that I wrote, one label corrected, and the v3a → v3 prompt clarification was prompted by a
  miss on this same set, so these numbers can overfit. The deterministic checks are the robust part (unit-tested,
  data-driven from the policy files); the next step is a larger, held-out scenario set.

## E12 · Live bug: a query rewrite let off-topic questions through

`python eval/run_answer_eval.py` (67 questions: 47 answerable from the policy, 20 that are not; real OpenAI).

**Found.** Only 9 of 20 out-of-scope questions ("What is the capital of Australia?", "Best sushi in Tokyo?") were
kept away from the policy answer path. Their first retrieval correctly scored ~0.000 and was rejected, but the
rewrite step deliberately adds policy vocabulary, so the rewritten query matched policy clauses, scored above the
0.70 auto-accept threshold and skipped the LLM judge. All 11 wrong accepts happened on a retry; none on the first
retrieval. No wrong clause was cited (the answers cited nothing), but the routing was wrong.
**Fix.** Auto-accept only on the first retrieval; after a rewrite, the LLM judge checks the clauses against the
user's original question. Test: `tests/test_rag.py::test_high_score_after_rewrite_goes_to_llm_judge`.

| Live, 67 questions | Before fix | After fix |
|---|---|---|
| Out-of-scope questions kept off the policy path | 0.45 (9/20) | **1.0 (20/20)** |
| In-scope questions answered from the policy | 1.0 (47/47) | 0.957 (45/47) |
| In-scope answers citing an expected clause | 0.979 | 0.957 |
| Answers citing a clause that was not retrieved | 0.0 | 0.0 |
| Latency p50 / p95 | 3.5 s / 14.3 s | 3.7 s / 17.3 s |

- The trade: of the two in-scope questions that now go to web search, q12 ("per diem for Kenya") had cited the
  wrong clauses before, so it was already wrong; q09 ("staying at my cousin's place") was right before and is the
  one real loss. Net: +11 correct routings for −1 correct answer. Not tuned further on this set.
- p95 rose because more retries now go through the judge and on to web search.
- Files: `eval/results/answer_eval_v1_before_fix.json`, `eval/results/answer_eval.json`.

## E13 · Re-run with fresh keys (2026-12-15): does it reproduce?
Same code and data, new API keys, run once more without any tuning.

| Live | Saved run | Re-run 2026-12-15 |
|---|---|---|
| Violation recall (7 violating trips) | 1.00 (7/7) | **1.00 (7/7)** |
| Verdict accuracy (10 trips) | 1.00 | 0.90 |
| False violations on clean trips | 0 / 3 | 1 / 3 |
| Time to approval, p50 / p95 | 20.5 / 23.9 s | 21.4 / 27.1 s |
| Cost per trip | $0.0059 | $0.0058 |
| Policy Q&A: off-topic kept off the policy path | 1.0 | **1.0** |
| Policy Q&A: in-scope answers citing an expected clause | 0.957 | 0.979 |
| Policy Q&A: unsupported citations | 0.0 | **0.0** |

- **Robust:** recall, off-topic refusal, zero unsupported citations, latency and cost all reproduced.
- **Not robust:** the clean trip s01 (Dortmund → London by air, ~500 km) was flagged under TP §3.1 / §11.1. The policy
  itself is ambiguous there: §3.1 allows flying when rail takes over 4 hours (it does), while §11.1 says journeys under
  600 km *should* go by rail. The LLM judgement flips between runs (v3a flagged it too). A deterministic distance /
  rail-time rule would remove the wobble; until then "0 false alarms" is not claimed.
- Files: `eval/results/e2e_eval_recheck_2026-12-15.json`, `eval/results/answer_eval_recheck_2026-12-15.json`.

## Live results

| Run | Command | Result |
|---|---|---|
| End-to-end latency, cost, compliance | `eval/run_e2e_eval.py` | see E10, E11 |
| Policy answers: correct citation, unsupported citations, refusals | `eval/run_answer_eval.py` | see E12 |
| Same scenarios, sequential topology | `eval/run_e2e_eval.py --sequential` | see E5 |
| Guardrail with the LLM layer | `eval/run_guardrail_eval.py --live` | see E7 |
