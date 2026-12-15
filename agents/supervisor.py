"""Supervisor: deterministic guardrail, then ONE structured LLM call for topic guard + intent + routing + slots.

The original version made two sequential LLM calls (guardrail, then routing); see EXPERIMENTS.md, E2.
"""

import logging
from datetime import date

from langgraph.types import Send

from agents.state import SPECIALISTS, SupervisorDecision, TravelState
from core.guardrails import screen_input
from core.llm import LLMNotConfigured, get_llm

logger = logging.getLogger(__name__)

SYSTEM = """You are the supervisor of TripPolicy Copilot, the business-travel assistant of Aurelia Logistics GmbH \
(headquarters: Dortmund, Germany).

Decide in one step:
1. allowed: false ONLY if the request is unrelated to business travel or company travel policy, or asks for something \
harmful or illegal. Missing details are never a reason to block.
2. intent:
   - plan_trip: the user wants a trip planned, estimated or prepared for approval.
   - policy_question: the user asks what the travel policy allows, reimburses or requires.
   - smalltalk: greetings, thanks, questions about what you can do.
3. selected_agents (plan_trip only): flight_agent if flying could be involved, hotel_agent if there is at least one \
overnight stay, weather_agent if the destination's weather matters for the trip. A policy agent and a budget agent \
always run automatically; do not list them.
4. constraints: extract what the user stated. Fill IATA airport codes for the main origin and destination airports \
when you are confident. Put a stated hotel price per night in hotel_rate_eur (not in budget). Never invent dates, prices or budgets.

When manager revision feedback is present, keep the earlier constraints unless the feedback changes them, and select \
only the specialists whose results must change."""


async def supervisor_agent(state: TravelState) -> dict:
    query = state["user_query"]
    guard = screen_input(query)
    if not guard.allowed:
        return {"guardrail_allowed": False, "guardrail_reason": guard.reason, "intent": "plan_trip",
                "selected_agents": [], "supervisor_reasoning": f"Blocked by deterministic guardrail ({guard.rule}).",
                "_note": f"blocked:{guard.rule}"}

    prompt = f"Today is {date.today().isoformat()}.\nUser request:\n{query}"
    if state.get("revision_count"):
        prompt += (f"\n\nEarlier constraints: {state.get('trip_constraints', {})}"
                   f"\nEarlier specialists: {state.get('selected_agents', [])}")

    try:
        decision = await get_llm().structured(SupervisorDecision, SYSTEM, prompt)
    except LLMNotConfigured:
        raise
    except Exception as exc:
        logger.warning("Supervisor structured output failed, using full plan fallback: %s", exc)
        decision = SupervisorDecision(allowed=True, intent="plan_trip", selected_agents=list(SPECIALISTS),
                                      reasoning="Fallback: routing failed, so every specialist runs.")

    if not decision.allowed:
        reason = decision.block_reason or "TripPolicy Copilot only helps with business travel and travel policy."
        return {"guardrail_allowed": False, "guardrail_reason": reason, "intent": decision.intent,
                "selected_agents": [], "supervisor_reasoning": reason, "_note": "blocked:llm_topic_guard"}

    selected = [a for a in SPECIALISTS if a in decision.selected_agents]
    constraints = decision.constraints.model_dump()
    if state.get("revision_count") and state.get("trip_constraints"):
        constraints = {**state["trip_constraints"], **{k: v for k, v in constraints.items() if v not in ("", None, [])}}
    return {
        "guardrail_allowed": True, "guardrail_reason": "", "intent": decision.intent,
        "selected_agents": selected, "trip_constraints": constraints, "supervisor_reasoning": decision.reasoning,
        "_note": f"{decision.intent}:{','.join(selected) or '-'}",
    }


def route_from_supervisor(state: TravelState):
    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"
    if state.get("intent") == "policy_question":
        return "policy_qa"
    if state.get("intent") == "smalltalk":
        return "direct_answer"
    return [Send(agent, state) for agent in state.get("selected_agents", [])] + [Send("policy_agent", state)]
