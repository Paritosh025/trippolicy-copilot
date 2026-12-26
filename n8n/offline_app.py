"""TripPolicy for local n8n tests: the real API, graph, policy search, policy rules and audit trail, but no internet.

Only the paid or external parts are replaced: the language model and the flight, hotel and weather lookups return
sample data. Run it from the project folder:  .venv/bin/python -m n8n.offline_app
"""

import os
import re

PORT = int(os.environ.get("TRIPPOLICY_PORT", "8000"))

if __name__ == "__main__":
    # Set before the app is imported: these values win over .env, so no key or cloud database can be used here.
    os.environ.update({
        "APP_ENV": "development", "ENABLE_DEV_LOGIN": "true", "VECTOR_BACKEND": "memory", "EMBEDDING_PROVIDER": "local",
        "OPENAI_API_KEY": "", "TAVILY_API_KEY": "", "OPENWEATHER_API_KEY": "", "AVIATIONSTACK_API_KEY": "",
        "PINECONE_API_KEY": "", "DATABASE_URL": "", "DATABASE_URL_UNPOOLED": "", "LANGSMITH_API_KEY": "",
        "LANGSMITH_TRACING": "false", "HF_HUB_OFFLINE": "1",
        "AUDIT_DB_PATH": "data/n8n_demo_audit.db", "CHECKPOINT_SQLITE_PATH": "data/n8n_demo_checkpoints.db",
    })

from agents.state import (  # noqa: E402
    ComplianceCheck,
    ComplianceReport,
    EvidenceGrade,
    SupervisorDecision,
    TripConstraints,
)

CABINS = ("premium economy", "first", "business", "economy")


def _find(pattern: str, text: str) -> str:
    match = re.search(pattern, text, re.I)
    return match.group(1).strip() if match else ""


def _cabin(text: str) -> str:
    return next((c for c in CABINS if re.search(rf"\b{c}\b", text, re.I)), "")


def read_trip(text: str) -> TripConstraints:
    """Read the facts from the fixed sentence the n8n form builds. Manager feedback overrides hotel and cabin."""
    request, _, feedback = text.partition("Manager revision feedback")
    feedback = feedback.partition("\n\nEarlier constraints")[0]  # added by the supervisor, not by the manager
    rate = _find(r"hotel price per night:\s*(\d+(?:\.\d+)?)\s*EUR", request)
    new_rate = _find(r"(\d+(?:\.\d+)?)\s*(?:EUR|€)", feedback)
    nights = _find(r"nights:\s*(\d+)", request)
    days = _find(r"departure in (-?\d+) days", request)
    return TripConstraints(
        origin=_find(r"trip from ([^.,]+?) to ", request),
        destination=_find(r"trip from [^.,]+? to ([^.,]+)", request),
        destination_country=_find(r"trip from [^.,]+? to [^.,]+, ([^.]+)\.", request),
        purpose=_find(r"purpose: ([^.]+)\.", request),
        nights=int(nights) if nights else None,
        days_until_departure=int(days) if days else None,
        hotel_rate_eur=float(new_rate or rate) if (new_rate or rate) else None,
        requested_cabin=_cabin(feedback) or _cabin(_find(r"cabin: ([^.]+)\.", request)),
    )


class OfflineLLM:
    """Answers every model call with fixed logic. Nothing leaves this computer."""

    async def text(self, system: str, user: str, *, fast: bool = False) -> str:
        c = read_trip(user)
        city = c.destination or "the destination"
        if "flight specialist" in system:
            return f"- Sample airline, {c.origin or 'origin'} to {city}, direct, {c.requested_cabin or 'economy'} (sample data)"
        if "hotel specialist" in system:
            price = f"{c.hotel_rate_eur:.0f} EUR per night" if c.hotel_rate_eur else "price not stated"
            return f"- Sample Business Hotel, {city}, {price} (sample data)"
        if "budget analyst" in system:
            total = (c.hotel_rate_eur or 0) * (c.nights or 0)
            return f"Hotel total: {total:.0f} EUR. Flight cost is not estimated offline (sample data)."
        if "travel planner" in system:
            hotel = f"{c.hotel_rate_eur:.0f} EUR per night" if c.hotel_rate_eur else "price not stated"
            return (f"## Trip summary\n{c.origin} to {city}, {c.nights or '?'} nights, cabin: "
                    f"{c.requested_cabin or 'economy'}, hotel: {hotel}.\n\n"
                    "Offline test: flights and hotels are sample data. The policy checks are real.")
        return "Offline test answer (sample data)."

    async def structured(self, schema, system: str, user: str, *, fast: bool = False):
        if schema is SupervisorDecision:
            return SupervisorDecision(
                allowed=True, intent="plan_trip", selected_agents=["flight_agent", "hotel_agent", "weather_agent"],
                constraints=read_trip(user), reasoning="Offline test: every specialist runs.")
        if schema is EvidenceGrade:
            return EvidenceGrade(grade="good")
        if schema is ComplianceReport:
            checks = []
            if read_trip(user).requested_cabin in ("business", "premium economy"):
                checks.append(ComplianceCheck(rule="Cabin class", status="needs_review", clause_refs=["TP §3.2"],
                                              detail="The flight time decides if this cabin is allowed; not known offline."))
            return ComplianceReport(overall="compliant", checks=checks)
        raise TypeError(f"Unexpected schema: {schema}")


async def _sample_search(query: str) -> list[dict]:
    return [{"title": query, "url": "https://example.com/sample", "content": f"Sample result for: {query}"}]


async def _sample_weather(city: str) -> dict:
    return {"city": city, "temperature_c": 8.0, "humidity": 70, "condition": "cloudy (sample data)"}


async def _sample_forecast(city: str) -> dict:
    return {"city": city, "forecast": []}


async def _no_route(dep: str, arr: str) -> dict:
    return {"error": "offline"}


def create_app():
    import agents.policy_rag as policy_rag
    import agents.specialists as specialists
    from app import app
    from core.llm import set_llm

    set_llm(OfflineLLM())
    specialists.web_search = policy_rag.web_search = _sample_search
    specialists.current_weather = _sample_weather
    specialists.weather_forecast = _sample_forecast
    specialists.route_flights = _no_route
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=PORT)
