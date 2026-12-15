import pytest

from agents import policy_rag
from agents.specialists import finalize_compliance
from agents.state import ComplianceCheck, ComplianceReport
from core.cache import TTLCache
from rag.ingestion import chunk_text, doc_code
from rag.rerank import LexicalReranker


def test_clause_chunking_keeps_ids_and_headers(settings):
    text = (settings.policy_dir / "travel_policy.md").read_text()
    chunks = chunk_text(text, "travel_policy.md")
    refs = {c.metadata["ref"] for c in chunks}
    assert "TP §3.2" in refs and "TP §5.2" in refs
    cabin = next(c for c in chunks if c.metadata["clause_id"] == "3.2")
    assert cabin.text.startswith("Aurelia") and "3. Air travel > 3.2 Cabin class" in cabin.text
    assert len({c.id for c in chunks}) == len(chunks)
    assert [c.id for c in chunk_text(text, "travel_policy.md")] == [c.id for c in chunks]


def test_doc_codes():
    assert doc_code("travel_policy.md") == "TP"
    assert doc_code("per_diem_and_hotel_rates.md") == "PDHR"


async def test_lexical_reranker_prefers_relevant():
    scores = await LexicalReranker().score("hotel nightly limit Munich",
                                           ["Munich is a Tier B city with a hotel limit of 160 EUR per night",
                                            "Economy class is the standard cabin"])
    assert scores[0] > scores[1]


def test_citation_check_flags_unknown_refs():
    hits = [{"ref": "TP §3.2", "section": "Cabin class", "source": "travel_policy.md"}]
    cites, unsupported = policy_rag.check_citations("Economy only [TP §3.2], see also [TP §9.9].", hits)
    assert [c["ref"] for c in cites] == ["TP §3.2"] and unsupported == ["TP §9.9"]


def test_compliance_violation_without_valid_clause_is_downgraded():
    report = ComplianceReport(overall="violations", checks=[
        ComplianceCheck(rule="Cabin", status="violation", detail="", clause_refs=["XX §1.1"]),
        ComplianceCheck(rule="Hotel", status="compliant", detail="", clause_refs=["TP §5.2"]),
    ])
    out = finalize_compliance(report, [{"ref": "TP §5.2"}])
    assert out["checks"][0]["status"] == "needs_review" and out["overall"] == "needs_review"


async def test_qa_high_score_skips_llm_judge(fake_llm, settings, monkeypatch):
    monkeypatch.setattr(settings, "grade_accept_score", 0.0)
    result = await policy_rag.answer_policy_question("What is the hotel nightly limit in Munich?")
    assert result["grade_method"] == "heuristic_accept"
    assert fake_llm.count("You grade") == 0
    assert result["source_used"] == "policy_kb" and result["citations"]
    assert result["unsupported_refs"] == ["ZZ §1.1"] and "(unverified)" in result["answer"]


async def test_borderline_uses_llm_judge_then_rewrites_bounded(fake_llm, fake_tools, settings, monkeypatch):
    monkeypatch.setattr(settings, "grade_accept_score", 1.01)
    monkeypatch.setattr(settings, "grade_reject_score", -1.0)
    monkeypatch.setattr(settings, "grade_reject_vector", -1.0)
    monkeypatch.setattr(settings, "max_rewrites", 2)
    fake_llm.grade = "weak"
    result = await policy_rag.answer_policy_question("Can my dog come along?")
    assert fake_llm.count("You grade") == 3
    assert result["retry_count"] == 2
    assert [s["step"] for s in result["steps"]].count("rewrite") == 2
    assert result["source_used"] == "web" and fake_tools.calls == ["web_search"]


async def test_low_score_rejected_without_llm_and_no_web_in_context_mode(fake_llm, settings, monkeypatch):
    monkeypatch.setattr(settings, "grade_accept_score", 1.01)
    monkeypatch.setattr(settings, "grade_reject_score", 1.0)
    monkeypatch.setattr(settings, "grade_reject_vector", 1.01)
    monkeypatch.setattr(settings, "max_rewrites", 1)
    result = await policy_rag.retrieve_policy_context("anything", ["facet"])
    assert result["grade_method"] == "heuristic_reject" and fake_llm.count("You grade") == 0
    assert result["hits"] == [] and "answer" not in result


async def test_single_flight_cache_dedupes_parallel_calls():
    cache, calls = TTLCache(ttl_s=60), []

    async def compute():
        import asyncio

        calls.append(1)
        await asyncio.sleep(0.05)
        return 42

    import asyncio

    results = await asyncio.gather(*(cache.get_or_compute("k", compute) for _ in range(5)))
    assert results == [42] * 5 and len(calls) == 1


@pytest.mark.parametrize("question,expected", [
    ("Which cabin class is allowed on a 7 hour flight?", "TP §3.2"),
    ("What is the per diem for a full day in Germany?", "TP §7.1"),
    ("Who approves a trip above 10,000 EUR?", "TP §8.2"),
])
async def test_retrieval_finds_expected_clause_even_with_hash_embeddings(question, expected):
    hits = await policy_rag.search_policy(question, k=20, top_n=4)
    assert expected in {h.chunk.metadata["ref"] for h in hits}


async def test_reject_needs_both_signals_weak(fake_llm, settings, monkeypatch):
    monkeypatch.setattr(settings, "grade_accept_score", 1.01)
    monkeypatch.setattr(settings, "grade_reject_score", 1.0)
    monkeypatch.setattr(settings, "grade_reject_vector", -1.0)
    monkeypatch.setattr(settings, "max_rewrites", 0)
    result = await policy_rag.retrieve_policy_context("hotel limit Munich", [])
    assert result["grade_method"] == "llm_judge" and fake_llm.count("You grade") == 1


async def test_high_score_after_rewrite_goes_to_llm_judge(fake_llm, settings, monkeypatch):
    """A rewrite injects policy vocabulary, so a high score after it must not skip the judge (live bug: off-topic
    questions such as 'What is the capital of Australia?' were auto-accepted after one rewrite)."""
    monkeypatch.setattr(settings, "grade_accept_score", 0.70)
    hits = [{"ref": "TP §3.2", "text": "Economy is the standard cabin.", "score": 0.95, "vector_score": 0.8}]
    state = {"question": "What is the capital of Australia?", "mode": "qa", "hits": hits,
             "top_score": 0.95, "top_vector": 0.8}
    fake_llm.grade = "weak"
    first = await policy_rag.grade({**state, "retry_count": 0})
    assert first["grade_method"] == "heuristic_accept" and fake_llm.count("You grade") == 0
    after_rewrite = await policy_rag.grade({**state, "retry_count": 1})
    assert after_rewrite["grade_method"] == "llm_judge" and after_rewrite["grade"] == "weak"
    assert fake_llm.count("You grade") == 1
