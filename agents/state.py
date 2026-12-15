import operator
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

SPECIALISTS = ("flight_agent", "hotel_agent", "weather_agent")
Specialist = Literal["flight_agent", "hotel_agent", "weather_agent"]
Intent = Literal["plan_trip", "policy_question", "smalltalk"]


class TripConstraints(BaseModel):
    origin: str = ""
    destination: str = Field("", description="Main destination city")
    origin_airport_iata: str = Field("", description="3-letter IATA code of the main origin airport, if flying")
    destination_airport_iata: str = Field("", description="3-letter IATA code of the main destination airport")
    destination_country: str = ""
    start_date: str = Field("", description="ISO date if given, else empty")
    nights: int | None = None
    travellers: int = 1
    budget: str = Field("", description="Budget with currency exactly as the user stated it")
    purpose: str = Field("", description="Business purpose, e.g. customer visit, trade fair, conference")
    requested_cabin: str = Field("", description="Cabin class the user asked for, if any")
    requested_hotel: str = Field("", description="Hotel name or star level the user asked for, if any")
    preferences: list[str] = Field(default_factory=list)
    # Numbers the deterministic policy checks need. Only fill them when the user states them.
    travel_mode: str = Field("", description="flight, train or car if the user said how they travel, else empty")
    hotel_rate_eur: float | None = Field(None, description="Hotel price per night in EUR the user stated, else null")
    flight_hours: float | None = Field(None, description="Flight duration in hours if the user stated it, else null")
    days_until_departure: int | None = Field(
        None, description="Days from today until departure, from a stated date or phrases like 'in 3 days' or "
                          "'booked 30 days ahead'; null if not stated or only vague ('next month')")
    destination_risk_level: int | None = Field(
        None, description="Corporate travel risk level 1-4 of the destination, only if the user stated it")


class SupervisorDecision(BaseModel):
    allowed: bool = Field(description="False for requests unrelated to business travel or that are harmful")
    block_reason: str = ""
    intent: Intent
    selected_agents: list[Specialist] = Field(
        default_factory=list, description="Specialists needed for a trip plan; empty for policy questions"
    )
    constraints: TripConstraints = Field(default_factory=TripConstraints)
    reasoning: str = Field("", description="One sentence explaining the plan")


class EvidenceGrade(BaseModel):
    grade: Literal["good", "weak"]
    reason: str = ""


class ComplianceCheck(BaseModel):
    rule: str = Field(description="Short name of the policy rule, e.g. 'Cabin class'")
    status: Literal["compliant", "violation", "needs_review"]
    detail: str = Field(description="What in the proposed trip triggers this status, with numbers")
    clause_refs: list[str] = Field(default_factory=list, description="Policy references exactly as given, e.g. 'TP §3.2'")


class ComplianceReport(BaseModel):
    overall: Literal["compliant", "violations", "needs_review"]
    checks: list[ComplianceCheck]
    approvals_required: list[str] = Field(default_factory=list, description="Approver roles required by the policy")


class TravelState(TypedDict, total=False):
    user_query: str
    original_query: str
    requester: dict[str, Any]

    guardrail_allowed: bool
    guardrail_reason: str
    intent: Intent
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    supervisor_reasoning: str

    flight_results: str
    hotel_results: str
    weather_results: str
    policy_clauses: list[dict[str, Any]]
    policy_retrieval: dict[str, Any]
    citations: Annotated[list[dict[str, Any]], operator.add]

    budget_results: str
    compliance: dict[str, Any]
    itinerary: str
    approval_request: str

    approved: bool
    human_feedback: str
    reviewer: str
    revision_count: int

    answer_source: str
    final_response: str
    redactions: list[str]
    trace: Annotated[list[dict[str, Any]], operator.add]
