"""The offline demo reads the trip facts from the form text, so the real policy rules run on real input."""

from agents import rules
from n8n.offline_app import OfflineLLM, read_trip

FORM_TEXT = ("Business trip from Dortmund to Munich, Germany. Purpose: customer visit. "
             "Departure in 3 days (2027-01-20). Nights: 2. Hotel price per night: 230 EUR. Cabin: first.")


def statuses(constraints: dict) -> dict:
    return {c["rule"]: c["status"] for c in rules.evaluate(constraints)}


def test_reads_the_facts_from_the_form_text():
    c = read_trip(FORM_TEXT)
    assert (c.origin, c.destination, c.destination_country, c.nights) == ("Dortmund", "Munich", "Germany", 2)
    assert (c.hotel_rate_eur, c.requested_cabin, c.days_until_departure) == (230.0, "first", 3)


def test_real_policy_rules_find_the_violations():
    found = statuses(read_trip(FORM_TEXT).model_dump())
    assert found == {"Hotel nightly limit": "violation", "Cabin class": "violation", "Booking lead time": "violation"}


def test_manager_feedback_changes_the_plan():
    text = FORM_TEXT + "\n\nManager revision feedback (round 1): Please take a hotel for 120 EUR and fly economy."
    c = read_trip(text)
    assert (c.hotel_rate_eur, c.requested_cabin) == (120.0, "economy")
    assert statuses(c.model_dump())["Hotel nightly limit"] == "compliant"


def test_earlier_facts_after_the_feedback_are_ignored():
    """The supervisor appends the old constraints to the prompt; they must not override the manager's feedback."""
    text = (FORM_TEXT + "\n\nManager revision feedback (round 1): Economy class please."
            "\n\nEarlier constraints: {'requested_cabin': 'first', 'budget': '900 EUR'}")
    c = read_trip(text)
    assert (c.requested_cabin, c.hotel_rate_eur) == ("economy", 230.0)


def test_missing_facts_stay_empty():
    c = read_trip("I need to go to Paris")
    assert c.hotel_rate_eur is None and c.days_until_departure is None and c.requested_cabin == ""


async def test_offline_texts_are_marked_as_sample_data():
    text = await OfflineLLM().text("You are an expert corporate travel planner.", f"Trip request: {FORM_TEXT}")
    assert "sample data" in text.lower() and "Munich" in text
