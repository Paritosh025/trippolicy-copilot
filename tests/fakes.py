"""Deterministic stand-ins for the LLM and MCP tools, shared by tests and offline benchmarks."""

import asyncio
import re

from agents.state import ComplianceCheck, ComplianceReport, EvidenceGrade, SupervisorDecision, TripConstraints

REF = re.compile(r"\[([A-Z]{1,6} §\d+(?:\.\d+)*)\]")


def default_decision() -> SupervisorDecision:
    return SupervisorDecision(
        allowed=True, intent="plan_trip",
        selected_agents=["flight_agent", "hotel_agent", "weather_agent"],
        constraints=TripConstraints(origin="Dortmund", destination="Tokyo", origin_airport_iata="DUS",
                                    destination_airport_iata="HND", destination_country="Japan", nights=4,
                                    budget="4000 EUR", purpose="customer visit", requested_cabin="business"),
        reasoning="International trip needs flights, hotel and weather.",
    )


class FakeLLM:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls: list[tuple[str, str]] = []
        self.decision = default_decision()
        self.grade = "good"
        self.compliance = ComplianceReport(
            overall="violations",
            checks=[ComplianceCheck(rule="Cabin class", status="violation",
                                    detail="Business class requested; flight time 14 h needs VP approval.",
                                    clause_refs=["TP §3.2"]),
                    ComplianceCheck(rule="Hotel limit", status="compliant", detail="180 EUR < 220 EUR",
                                    clause_refs=["PDHR §1.1"]),
                    ComplianceCheck(rule="Invented rule", status="violation", detail="x", clause_refs=["XX §9.9"])],
            approvals_required=["Direct manager", "Vice President"],
        )

    async def _tick(self, kind: str, system: str) -> None:
        self.calls.append((kind, system[:60]))
        if self.delay_s:
            await asyncio.sleep(self.delay_s)

    def count(self, needle: str) -> int:
        return sum(needle in s for _, s in self.calls)

    async def text(self, system: str, user: str, *, fast: bool = False) -> str:
        await self._tick("text", system)
        if system.startswith("Rewrite"):
            return "nightly hotel limit per city tier"
        if "travel-policy assistant" in system:
            refs = REF.findall(user)
            return f"Per the policy, {refs[0] if refs else 'no clause'} applies [{refs[0]}] and [ZZ §1.1]." if refs \
                else "No clause."
        if "external web evidence" in system:
            return "External info [1]."
        return f"FAKE OUTPUT for: {system[:40]}"

    async def structured(self, schema, system: str, user: str, *, fast: bool = False):
        await self._tick(f"structured:{schema.__name__}", system)
        if schema is SupervisorDecision:
            return self.decision
        if schema is EvidenceGrade:
            return EvidenceGrade(grade=self.grade)
        if schema is ComplianceReport:
            return self.compliance
        raise AssertionError(f"unexpected schema {schema}")


class FakeTools:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls: list[str] = []

    async def _tick(self, name: str) -> None:
        self.calls.append(name)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)

    async def web_search(self, query: str) -> list[dict]:
        await self._tick("web_search")
        return [
            {"title": "Lufthansa Dusseldorf Tokyo flights", "url": "https://example.com/a",
             "content": "Direct flights Dusseldorf to Tokyo Haneda take about 14 hours, economy fares 900-1300 EUR."},
            {"title": "Tokyo business hotels", "url": "https://example.com/b",
             "content": "Business hotels in Tokyo Shinagawa cost 150-210 EUR per night."},
            {"title": "Unrelated recipe", "url": "https://example.com/c", "content": "How to bake bread at home."},
        ]

    async def current_weather(self, city: str) -> dict:
        await self._tick("current_weather")
        return {"city": city, "temperature_c": 12.0, "humidity": 60, "condition": "light rain"}

    async def weather_forecast(self, city: str) -> dict:
        await self._tick("weather_forecast")
        return {"city": city, "forecast": [{"date": "2026-03-02", "min_c": 6, "max_c": 13, "condition": "clear sky"}]}

    async def route_flights(self, dep: str, arr: str) -> dict:
        await self._tick("route_flights")
        return {"route": f"{dep}-{arr}", "direct_flights_observed": 2,
                "airlines": [{"airline": "ANA", "flights_observed": 2, "example_flights": ["NH210"]}]}

    def install(self, monkeypatch) -> None:
        import agents.policy_rag as pr
        import agents.specialists as sp

        for module in (sp, pr):
            monkeypatch.setattr(module, "web_search", self.web_search, raising=False)
        monkeypatch.setattr(sp, "current_weather", self.current_weather)
        monkeypatch.setattr(sp, "weather_forecast", self.weather_forecast)
        monkeypatch.setattr(sp, "route_flights", self.route_flights)
