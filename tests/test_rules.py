from agents import rules
from agents.specialists import finalize_compliance
from agents.state import ComplianceCheck, ComplianceReport


def test_city_tiers_are_read_from_the_policy_table():
    assert rules.hotel_limit("Munich") == ("PDHR §1.2", 160.0)
    assert rules.hotel_limit("paris") == ("PDHR §1.1", 220.0)
    assert rules.hotel_limit("Dortmund") == ("PDHR §1.3", 120.0)
    assert rules.hotel_limit("Lyon") == ("PDHR §1.3", 120.0)  # "all other cities"


def test_core_clauses_cover_every_rule_the_checks_cite():
    refs = {h["ref"] for h in rules.core_clauses()}
    assert set(rules.CORE_REFS) <= refs
    assert all(h["text"] for h in rules.core_clauses())


def test_hotel_over_tier_limit_is_a_cited_violation():
    check = rules.check_hotel({"destination": "Munich", "hotel_rate_eur": 230})
    assert check["status"] == "violation" and check["clause_refs"] == ["PDHR §1.2", "TP §5.2"]
    assert "70 EUR" in check["detail"]
    assert rules.check_hotel({"destination": "Munich", "hotel_rate_eur": 150})["status"] == "compliant"


def test_trade_fair_allowance_needs_review_not_violation():
    c = {"destination": "Frankfurt", "hotel_rate_eur": 220, "purpose": "Automechanika trade fair"}
    assert rules.check_hotel(c)["status"] == "needs_review"
    assert rules.check_hotel({**c, "hotel_rate_eur": 300})["status"] == "violation"  # above +50 %


def test_cabin_rules():
    assert rules.check_cabin({"requested_cabin": "first class"})["status"] == "violation"
    assert rules.check_cabin({"requested_cabin": "business", "flight_hours": 8.5})["status"] == "violation"
    assert rules.check_cabin({"requested_cabin": "business", "flight_hours": 12})["status"] == "needs_review"
    assert rules.check_cabin({"requested_cabin": "premium economy", "flight_hours": 12})["status"] == "compliant"
    assert rules.check_cabin({"requested_cabin": "premium economy", "flight_hours": 5})["status"] == "violation"
    assert rules.check_cabin({"requested_cabin": "business"}) is None  # hours unknown: left to the LLM


def test_lead_time_depends_on_trip_type():
    assert rules.check_lead_time({"days_until_departure": 3, "destination_country": "France"})["status"] == "violation"
    assert rules.check_lead_time({"days_until_departure": 10, "destination_country": "Germany"})["status"] == "compliant"
    assert rules.check_lead_time({"days_until_departure": 15, "destination_country": "Japan"})["status"] == "violation"
    assert rules.check_lead_time({"days_until_departure": None, "destination_country": "Japan"}) is None
    assert rules.check_lead_time({"days_until_departure": 0, "destination_country": "Japan"}) is None  # no date given


def test_risk_levels():
    assert rules.check_risk({"destination_risk_level": 4})["status"] == "violation"
    assert rules.check_risk({"destination_risk_level": 3})["status"] == "needs_review"
    assert rules.check_risk({}) is None


def test_rule_checks_survive_the_grounding_filter():
    computed = rules.evaluate({"destination": "Munich", "hotel_rate_eur": 230})
    report = ComplianceReport(overall="compliant", checks=[ComplianceCheck(**c) for c in computed])
    result = finalize_compliance(report, list(rules.core_clauses()))
    assert result["overall"] == "violations"
