"""Deterministic policy checks for the rules that are pure arithmetic or table lookups.

The LLM is good at reading a trip and judging fuzzy rules (is this flight justified, are approvals in place). It is
bad at "is 230 EUR above the Munich limit": in the live eval it guessed the wrong city tier and cited the wrong
clause. These checks are computed from the policy documents themselves, cite the clause they come from, and are
unit-tested. They only fire when the trip states the number; otherwise the LLM checks that rule.
"""

import re
from functools import lru_cache
from pathlib import Path

from core.config import get_settings
from rag.ingestion import chunk_text, doc_code, load_text

# Clauses every compliance check needs, whatever the retrieval returns for this particular trip.
CORE_REFS = ("TP §2.2", "TP §3.1", "TP §3.2", "TP §5.2", "TP §8.1", "TP §8.2", "TP §9.2", "TP §11.1",
             "PDHR §1.1", "PDHR §1.2", "PDHR §1.3", "PDHR §1.4")

# Names the LLM must use for its checks, so a rule computed here replaces the LLM's version of the same rule.
RULE_NAMES = {"hotel": "Hotel nightly limit", "cabin": "Cabin class", "lead_time": "Booking lead time",
              "risk": "Travel risk"}

EUROPE = {"germany", "france", "united kingdom", "uk", "england", "switzerland", "netherlands", "austria", "italy",
          "spain", "poland", "czech republic", "czechia", "sweden", "norway", "denmark", "belgium", "ireland",
          "portugal", "hungary", "finland", "greece", "luxembourg", "slovakia", "slovenia", "croatia", "romania"}


def _policy_files() -> list[Path]:
    return sorted(get_settings().policy_dir.glob("*.md"))


@lru_cache
def core_clauses() -> tuple[dict, ...]:
    """The CORE_REFS clauses as policy hits (same shape as retrieval hits), read from the bundled policy files."""
    texts: dict[str, list[str]] = {}
    meta: dict[str, dict] = {}
    for path in _policy_files():
        for ch in chunk_text(load_text(path), path.name):
            ref = ch.metadata.get("ref", "")
            if ref in CORE_REFS:
                texts.setdefault(ref, []).append(ch.text)
                meta.setdefault(ref, {"source": ch.metadata["source"], "section": ch.metadata["section"]})
    return tuple({"id": f"core:{ref}", "ref": ref, "text": "\n".join(texts[ref]), "score": 1.0, "vector_score": 1.0,
                  "pinned": True, **meta[ref]} for ref in CORE_REFS if ref in texts)


@lru_cache
def city_tiers() -> tuple[dict[str, tuple[str, float]], tuple[str, float]]:
    """Parse the hotel-tier table: city -> (clause ref, nightly limit EUR), plus the default tier for other cities."""
    cities: dict[str, tuple[str, float]] = {}
    default = ("", 0.0)
    for path in _policy_files():
        code = doc_code(path.name)
        text = load_text(path)
        for m in re.finditer(r"^#+\s+(\d+\.\d+)\s+Tier\s+\w+\s+cities\s+\((\d+)\s*EUR[^)]*\)\s*\n(.+)$", text, re.M):
            ref, limit, body = f"{code} §{m.group(1)}", float(m.group(2)), m.group(3)
            if body.lower().startswith("all other cities"):
                default = (ref, limit)
                body = body.split("including", 1)[-1]
            for city in body.rstrip(".").split(","):
                if city.strip():
                    cities[city.strip().lower()] = (ref, limit)
    return cities, default


def hotel_limit(city: str) -> tuple[str, float]:
    cities, default = city_tiers()
    return cities.get(city.strip().lower(), default)


def _check(rule: str, status: str, detail: str, refs: list[str]) -> dict:
    return {"rule": RULE_NAMES[rule], "status": status, "detail": f"Computed: {detail}", "clause_refs": refs}


def check_hotel(c: dict) -> dict | None:
    rate, city = c.get("hotel_rate_eur"), (c.get("destination") or "").strip()
    if not rate or not city:
        return None
    tier_ref, limit = hotel_limit(city)
    if not limit:
        return None
    if rate <= limit:
        return _check("hotel", "compliant", f"{rate:.0f} EUR/night is within the {city} limit of {limit:.0f} EUR.",
                      [tier_ref, "TP §5.2"])
    if "fair" in (c.get("purpose") or "").lower() and rate <= limit * 1.5:
        return _check("hotel", "needs_review", f"{rate:.0f} EUR/night exceeds the {city} limit of {limit:.0f} EUR but is "
                      "within the 50 % trade-fair allowance, which needs prior manager approval.",
                      [tier_ref, "PDHR §1.4", "TP §5.2"])
    return _check("hotel", "violation", f"{rate:.0f} EUR/night exceeds the {city} limit of {limit:.0f} EUR "
                  f"by {rate - limit:.0f} EUR.", [tier_ref, "TP §5.2"])


def _cabin(c: dict) -> str:
    raw = (c.get("requested_cabin") or "").lower()
    for name in ("premium economy", "first", "business", "economy"):
        if name in raw:
            return name
    return ""


def check_cabin(c: dict) -> dict | None:
    cabin, hours = _cabin(c), c.get("flight_hours")
    if not cabin:
        return None
    if cabin == "first":
        return _check("cabin", "violation", "First class is never reimbursed.", ["TP §3.2"])
    if cabin == "economy":
        return _check("cabin", "compliant", "Economy is the standard cabin.", ["TP §3.2"])
    need = 9 if cabin == "business" else 6
    if hours is None:
        return None  # flight time unknown here: the LLM judges it from the flight research
    if hours <= need:
        return _check("cabin", "violation", f"{cabin.title()} requires a flight over {need} h; this flight is "
                      f"{hours:g} h.", ["TP §3.2"])
    if cabin == "business":
        return _check("cabin", "needs_review", f"Business class is allowed for {hours:g} h but needs prior "
                      "Vice President approval.", ["TP §3.2"])
    return _check("cabin", "compliant", f"Premium economy is allowed for {hours:g} h.", ["TP §3.2"])


def required_lead_days(c: dict) -> int:
    country = (c.get("destination_country") or "").strip().lower()
    if country in ("germany", "deutschland"):
        return 7
    return 14 if country in EUROPE else 21


def check_lead_time(c: dict) -> dict | None:
    days = c.get("days_until_departure")
    # 0 or negative is what the extractor returns when no date was given; nobody plans a trip departing today here
    if days is None or days <= 0 or not (c.get("destination_country") or "").strip():
        return None
    need = required_lead_days(c)
    kind = {7: "domestic", 14: "international", 21: "intercontinental"}[need]
    if days >= need:
        return _check("lead_time", "compliant", f"Booked {days} days ahead; {kind} trips need {need}.", ["TP §2.2"])
    return _check("lead_time", "violation", f"Booked {days} days ahead; {kind} trips must be booked at least {need} "
                  "days before departure, so a written justification is required.", ["TP §2.2"])


def check_risk(c: dict) -> dict | None:
    level = c.get("destination_risk_level")
    if level is None:
        return None
    if level >= 4:
        return _check("risk", "violation", "Travel to risk level 4 destinations is prohibited.", ["TP §9.2"])
    if level == 3:
        return _check("risk", "needs_review", "Risk level 3 needs Head of Corporate Security approval and a "
                      "pre-travel security briefing.", ["TP §9.2"])
    return _check("risk", "compliant", f"Risk level {level} has no extra restrictions.", ["TP §9.2"])


def evaluate(constraints: dict) -> list[dict]:
    """All deterministic checks that the trip's stated facts allow."""
    checks = (check_hotel(constraints), check_cabin(constraints), check_lead_time(constraints), check_risk(constraints))
    return [c for c in checks if c]
