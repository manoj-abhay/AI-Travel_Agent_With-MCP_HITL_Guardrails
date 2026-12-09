import os
from pathlib import Path

import certifi
from dotenv import load_dotenv

# FIX #13: load the .env next to this file. Before, load_dotenv() searched
# from the folder the app was started in, while mcp_client.py used the
# project folder, so starting the app from another folder lost DATABASE_URL.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from typing import Any, TypedDict, Annotated
from datetime import date
import atexit
import operator
import uuid
import asyncio
import json

import groq
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command, interrupt
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)

# FIX #15: one shared LLM for the whole project (see llm_setup.py).
from llm_setup import llm

from mcp_client import (
    tavily_mcp_search,
    airport_lookups,
    extract_destination,
    weather_bundle,
)


class TravelAgentError(Exception):
    """
    FIX #10: an error whose message is safe to show to the user.

    app.py shows the message of these errors. Every other error is logged
    on the server and the user only sees a general message, so database
    URLs, API keys and stack traces never reach the browser.
    """

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. "
            "Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


# =========================
# State - original fields kept, new control fields added
# =========================
class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str

    # Supervisor + guardrail state
    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    supervisor_reasoning: str

    # Original specialist results
    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str

    # New budget + HITL state
    budget_results: str
    approval_request: str
    approved: bool
    human_feedback: str
    revision_count: int  # FIX #4: how many times the draft was revised
    final_response: str

    llm_calls: int


# =========================
# Shared helpers
# =========================
KNOWN_AGENTS = {
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
}

# AviationStack airport search needs a paid AviationStack plan (Basic or
# higher). On the free plan every lookup fails with
# "function_access_restricted", so it is off unless .env says
# AVIATIONSTACK_AIRPORT_SEARCH=true.
AIRPORT_SEARCH_ENABLED = os.getenv(
    "AVIATIONSTACK_AIRPORT_SEARCH", "false"
).strip().lower() in ("1", "true", "yes", "on")

AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]

# FIX #7: maximum characters each section may take inside an LLM prompt.
# Groq's free tier has a low tokens-per-minute limit. Before this fix the raw
# Tavily JSON and every earlier result were pasted into the budget, itinerary
# and final prompts, which could fail with 413/429 right after approval.
# Roughly 4 characters = 1 token.
PROMPT_LIMITS = {
    "flight": 1500,
    "hotel": 2000,
    "weather": 1200,
    "budget": 1800,
    # The itinerary is never cut short in practice: it must stay complete
    # when it is revised (a 10-day compact plan is about 6,000-9,000 chars).
    "itinerary": 12000,
}


def _llm_text(system_prompt: str, user_prompt: str) -> str:
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    return str(response.content)


def _json_from_llm(text: str) -> dict[str, Any]:
    """Extract the first complete JSON object returned by the model."""
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("The model did not return a JSON object.")

    return json.loads(text[start : end + 1])


def _empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }


def _clip(text: Any, limit: int) -> str:
    """FIX #7: shorten long text so prompts stay inside the token budget."""
    text = "" if text is None else str(text)

    if len(text) <= limit:
        return text

    return text[:limit].rstrip() + "\n...[shortened]"


def _tool_text(result: Any) -> str:
    """
    Turn an MCP tool result into plain text.

    Depending on the langchain-mcp-adapters version, a tool can return a
    string, a list of content blocks ({"type": "text", "text": ...}) or a dict.
    """
    if result is None:
        return ""

    if isinstance(result, str):
        return result

    if isinstance(result, list):
        parts = []
        for block in result:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            elif hasattr(block, "text"):
                parts.append(str(block.text))
            elif isinstance(block, (dict, list)):
                parts.append(json.dumps(block, ensure_ascii=False, default=str))
            else:
                parts.append(str(block))
        return "\n".join(parts)

    if isinstance(result, dict):
        return json.dumps(result, ensure_ascii=False, default=str)

    return str(result)


def _tool_text_or_raise(result: Any) -> str:
    """
    Like _tool_text, but raises when the MCP tool reported an error.

    langchain-mcp-adapters returns tool errors as text
    ("Error executing tool ...") instead of raising, so without this check
    the error message would end up inside the travel plan.
    """
    text = _tool_text(result)

    if text.strip().startswith("Error executing tool"):
        raise RuntimeError(text.strip()[:300])

    return text


def _parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _compact_search_results(raw: Any, max_results: int = 5) -> str:
    """
    FIX #7: keep only title, URL and a short excerpt of each Tavily result
    instead of the full raw JSON.
    """
    text = _tool_text_or_raise(raw)
    data = _parse_json(text)
    results = data.get("results") if isinstance(data, dict) else None

    if not isinstance(results, list) or not results:
        return _clip(text, PROMPT_LIMITS["hotel"])

    lines = []
    for number, item in enumerate(results[:max_results], start=1):
        if not isinstance(item, dict):
            continue
        title = item.get("title", "Untitled")
        url = item.get("url", "")
        content = _clip(item.get("content", ""), 350)
        lines.append(f"{number}. {title}\n   {url}\n   {content}")

    return _clip("\n\n".join(lines), PROMPT_LIMITS["hotel"])


def _search_term(place: str) -> str:
    """'Paris, France' -> 'Paris' (APIs match a city name better)."""
    return (place or "").split(",")[0].strip()


# =========================
# Supervisor Agent + Input Guardrail
# =========================
def supervisor_agent(state: TravelState):
    query = state["user_query"]
    llm_calls = state.get("llm_calls", 0)

    guardrail_prompt = f"""
Determine whether the following request belongs to travel planning or travel
information. Valid requests can include destinations, flights, hotels, weather,
budgets, visas, transportation, sightseeing, food, packing, or itineraries.

Block clearly unrelated requests and requests asking for harmful or illegal
instructions. Do not block a valid travel request merely because some details
are missing.

Return strict JSON only:
{{
  "allowed": true,
  "reason": ""
}}

User request:
{query}
"""

    # The LLM call is OUTSIDE the try: if the model itself fails (wrong model
    # name, rate limit, bad key), the run stops with a clear error instead of
    # silently letting every request through the safety check.
    guardrail_raw = _llm_text(
        "You are the input guardrail for a travel-planning application. "
        "Return strict JSON only.",
        guardrail_prompt,
    )
    llm_calls += 1  # FIX #8

    # Fail open only on a badly formatted answer, so a temporary JSON-format
    # issue does not break the original travel-planning behavior.
    try:
        guardrail_result = _json_from_llm(guardrail_raw)
        allowed = bool(guardrail_result.get("allowed", True))
        guardrail_reason = str(guardrail_result.get("reason", "")).strip()
    except Exception as exc:
        print(f"Guardrail fallback used: {exc}")
        allowed = True
        guardrail_reason = "Guardrail validation fallback allowed the request."

    if not allowed:
        reason = guardrail_reason or (
            "AI Travel Agent can only help with travel-planning requests. "
            "Please ask about a destination, flight, hotel, weather, budget, "
            "or itinerary."
        )
        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [AIMessage(content=f"Guardrail blocked request: {reason}")],
            "llm_calls": llm_calls,
        }

    supervisor_prompt = f"""
You are the supervisor of a multi-agent travel-planning system.
Choose only the specialist agents needed for the request.

Available agents:
- flight_agent: flights, airports, airlines, routes, airfare, or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast, or packing advice
- budget_agent: cost, affordability, price limits, or budget feasibility
- itinerary_agent: creates the integrated travel plan and must always be included

Return strict JSON only using this schema:
{{
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": ""
}}

For "destination" and "origin", use the main city name when one is given,
for example "Paris, France".

User request:
{query}
"""

    # Same as the guardrail: model errors stop the run, format errors fall back.
    supervisor_raw = _llm_text(
        "You route work to travel specialist agents. Return strict JSON only.",
        supervisor_prompt,
    )
    llm_calls += 1  # FIX #8

    try:
        parsed = _json_from_llm(supervisor_raw)
        requested_agents = parsed.get("selected_agents", [])
        selected_agents = [
            name for name in AGENT_ORDER
            if name in requested_agents and name in KNOWN_AGENTS
        ]

        # The itinerary agent integrates whichever specialist results were selected.
        if "itinerary_agent" not in selected_agents:
            selected_agents.append("itinerary_agent")

        constraints = _empty_constraints()
        parsed_constraints = parsed.get("trip_constraints", {})
        if isinstance(parsed_constraints, dict):
            constraints.update(parsed_constraints)

        reasoning = str(parsed.get("reasoning", "")).strip()
    except Exception as exc:
        print(f"Supervisor fallback used: {exc}")
        # Original workflow behavior is preserved as the fallback.
        selected_agents = AGENT_ORDER.copy()
        constraints = _empty_constraints()
        reasoning = (
            "Supervisor parsing failed, so the original full travel workflow "
            "was selected as a safe fallback."
        )

    return {
        "guardrail_allowed": True,
        "guardrail_reason": guardrail_reason,
        "selected_agents": selected_agents,
        "trip_constraints": constraints,
        "supervisor_reasoning": reasoning,
        "messages": [AIMessage(content="Supervisor created the agent plan.")],
        "llm_calls": llm_calls,
    }


# =========================
# Guardrail blocked response
# =========================
def guardrail_blocked_agent(state: TravelState):
    reason = state.get("final_response") or state.get("guardrail_reason") or (
        "This request was blocked by the travel input guardrail."
    )
    return {
        "final_response": reason,
        "messages": [AIMessage(content=reason)],
    }


# =========================
# Flight Agent
# =========================
FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Origin: {origin}
Destination: {destination}

Live airport lookup for the origin:
{origin_airports}

Live airport lookup for the destination:
{destination_airports}

{data_note}

Generate:
1. Likely departure airport
2. Likely arrival airport
3. Airlines serving this route
4. Typical flight duration
5. Estimated airfare range
6. Peak season pricing warning
7. Booking advice

Return concise travel guidance.
"""


def _read_airport_result(search: str, raw: Any) -> tuple[str, bool]:
    """
    FIX #3: turn one AviationStack airport-search result into prompt text.

    Returns (text, live_data_ok). AviationStack-MCP reports API errors as
    {"ok": false, ...} text instead of raising, so the result is checked here.
    """
    if not search:
        return "No place given, so no lookup was made.", False

    if isinstance(raw, Exception):
        print(f"AIRPORT LOOKUP ERROR ({search}): {type(raw).__name__}: {raw}")
        return "Airport lookup failed.", False

    text = _tool_text(raw)

    if text.strip().startswith("Error executing tool"):
        print(f"AIRPORT LOOKUP TOOL ERROR ({search}): {text[:300]}")
        return "Airport lookup failed.", False

    data = _parse_json(text)

    if isinstance(data, dict) and data.get("ok") is False:
        print(f"AIRPORT LOOKUP API ERROR ({search}): {data.get('error')}")
        return f"Unavailable: {data.get('error', 'unknown error')}", False

    if isinstance(data, dict) and not data.get("data"):
        return f"No airports matched '{search}'.", False

    return _clip(text, 1500), True


def flight_agent(state: TravelState):
    print("\nINSIDE FLIGHT AGENT\n")
    query = state["user_query"]
    constraints = state.get("trip_constraints", {}) or {}
    origin = constraints.get("origin", "")
    destination = constraints.get("destination", "")
    llm_calls = state.get("llm_calls", 0)

    # FIX #3: before this fix, list_airports / list_airlines were called with
    # no search term, so they returned the first 10 airports/airlines in the
    # world catalog, which have nothing to do with the trip.
    # The list_airlines call was removed: its search only matches airline
    # names, so a city name would not find the airlines that fly there, and
    # removing it saves AviationStack quota.
    origin_search = _search_term(origin)
    destination_search = _search_term(destination)
    search_terms = [term for term in (origin_search, destination_search) if term]

    # FIX #12: both airport searches run on ONE AviationStack session
    # (one uvx process) instead of starting the server for every call.
    raw_by_term: dict[str, Any] = {}

    if not AIRPORT_SEARCH_ENABLED:
        # The free AviationStack plan does not include airport search, so the
        # lookup is skipped instead of starting the server for 2 failing calls.
        off = "Live airport search is turned off (AVIATIONSTACK_AIRPORT_SEARCH=false)."
        origin_airports, origin_ok = off, False
        destination_airports, destination_ok = off, False

    else:
        if search_terms:
            try:
                raw_results = asyncio.run(airport_lookups(search_terms))
                raw_by_term = dict(zip(search_terms, raw_results))
            except Exception as exc:
                raw_by_term = {term: exc for term in search_terms}

        origin_airports, origin_ok = _read_airport_result(
            origin_search, raw_by_term.get(origin_search)
        )
        destination_airports, destination_ok = _read_airport_result(
            destination_search, raw_by_term.get(destination_search)
        )

    print("\nORIGIN AIRPORTS:", origin_airports)
    print("\nDESTINATION AIRPORTS:", destination_airports)

    if origin_ok or destination_ok:
        data_note = (
            "Use the live airport data above for airport names and codes. "
            "Airlines, durations and fares are not in the live data: give "
            "them from general knowledge and label them as estimates."
        )
    else:
        data_note = (
            "No live airport data is available (the AviationStack plan may "
            "not include airport search). Use general knowledge and clearly "
            "label every detail as an estimate, not live data."
        )

    try:
        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            origin=origin or "not specified",
            destination=destination or "not specified",
            origin_airports=origin_airports,
            destination_airports=destination_airports,
            data_note=data_note,
        )

        response = llm.invoke(
            [
                SystemMessage(content="You are an expert travel flight planner."),
                HumanMessage(content=prompt),
            ]
        )
        llm_calls += 1  # FIX #8: only counted when the call really happened
        flight_data = response.content
    except Exception as exc:
        flight_data = f"Flight information unavailable: {exc}"

    return {
        "flight_results": flight_data,
        "messages": [AIMessage(content="Flight recommendations generated")],
        "llm_calls": llm_calls,
    }


# =========================
# Hotel Agent
# =========================
def hotel_agent(state: TravelState):
    query = (
        f"Best hotels for "
        f"{state['user_query']}"
    )

    try:
        raw_results = asyncio.run(
            tavily_mcp_search(query)
        )
        # FIX #7: keep title, URL and a short excerpt instead of raw JSON.
        hotel_results = _compact_search_results(raw_results)

    except Exception as exc:
        print(
            f"HOTEL AGENT MCP ERROR: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        hotel_results = (
            "Live hotel search is temporarily unavailable. "
            "Provide general accommodation and neighborhood "
            "guidance based on the destination and clearly "
            "label it as non-live advice."
        )

    # FIX #8: no llm_calls increment here. This agent only calls Tavily,
    # not the LLM.
    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(
                content="Hotel information processed."
            )
        ],
    }


# =========================
# Weather Agent
# =========================
def weather_agent(state: TravelState):
    llm_calls = state.get("llm_calls", 0)
    constraints = state.get("trip_constraints", {}) or {}

    # FIX #5: reuse the destination the supervisor already extracted.
    # The extra LLM call only happens when the supervisor found none.
    city = _search_term(constraints.get("destination", ""))

    # FIX #5: everything, including extract_destination(), is inside the try,
    # so a Groq or MCP error falls back instead of crashing the whole run.
    try:
        if not city:
            city = _search_term(extract_destination(state["user_query"]))
            llm_calls += 1  # FIX #8: extract_destination() is an LLM call

        # FIX #12: current weather + forecast on ONE weather-server session
        # (one Python process instead of four).
        current_raw, forecast_raw = asyncio.run(weather_bundle(city))

        for raw in (current_raw, forecast_raw):
            if isinstance(raw, Exception):
                raise raw

        # _tool_text_or_raise: a failed OpenWeather call now goes to the
        # fallback below instead of putting the error text into the plan.
        weather_data = _tool_text_or_raise(current_raw)
        forecast_data = _tool_text_or_raise(forecast_raw)

        # FIX #6: tell the LLM exactly what this weather data covers.
        weather_results = f"""
Today's date: {date.today().isoformat()}

Current weather in {city} (today):
{weather_data}

Live 5-day forecast starting today:
{forecast_data}

IMPORTANT: this live data only covers today and the next 5 days.
If the travel dates are outside this window, describe the typical seasonal
weather for the travel dates instead and label it as seasonal, not live.
"""

    except Exception as exc:
        print(
            f"WEATHER AGENT MCP ERROR: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        place = city or "the destination"
        weather_results = (
            f"Live weather information for {place} "
            "is temporarily unavailable. Give general "
            "seasonal guidance for the travel dates and advise "
            "the traveler to verify the forecast before departure."
        )

    return {
        "weather_results": _clip(weather_results, PROMPT_LIMITS["weather"]),
        "messages": [
            AIMessage(
                content="Weather information processed."
            )
        ],
        "llm_calls": llm_calls,
    }


# =========================
# Budget Agent
# =========================
def budget_agent(state: TravelState):
    # FIX #7: every section is clipped to its token budget.
    prompt = f"""
Analyze whether this trip is realistic for the user's budget.

User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Results:
{_clip(state.get('flight_results', ''), PROMPT_LIMITS['flight'])}

Hotel Results:
{_clip(state.get('hotel_results', ''), PROMPT_LIMITS['hotel'])}

Weather Results:
{_clip(state.get('weather_results', ''), PROMPT_LIMITS['weather'])}

Return:
1. Estimated cost categories
2. Budget risk areas
3. Money-saving suggestions
4. Overall feasibility

If exact live prices are unavailable, clearly label estimates as approximate.
"""

    response = llm.invoke(
        [
            SystemMessage(content="You are a practical travel budget analyst."),
            HumanMessage(content=prompt),
        ]
    )

    return {
        "budget_results": response.content,
        "messages": [AIMessage(content="Budget assessment generated.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Output size control
# =========================
# The free Groq tier allows about 8,000 tokens per minute for this model,
# shared by every call in one plan. A long trip (10+ days) written in full
# detail does not fit, and the answer gets cut off mid-sentence.
#
# So: the itinerary is written compactly with a fixed output budget, and the
# final agent never rewrites the approved itinerary (see final_agent).
ITINERARY_MAX_TOKENS = 4096
FINAL_MAX_TOKENS = 3000

# The final agent writes this line where the approved itinerary goes.
ITINERARY_MARKER = "[[DAY_BY_DAY_ITINERARY]]"

CUT_OFF_NOTE = (
    "\n\n> **Note:** this answer was cut off because it reached the length "
    "limit. Use *Request changes* and ask for a shorter plan (for example "
    "\"fewer activities per day\") to get every day."
)


def _invoke_with_limit(messages: list[AnyMessage], max_tokens: int) -> tuple[str, bool]:
    """
    Call the LLM with a maximum answer length.

    Returns (text, was_cut_off). Groq reports finish_reason "length" when the
    answer stopped because it reached the limit instead of finishing.
    """
    response = llm.bind(max_tokens=max_tokens).invoke(messages)
    metadata = getattr(response, "response_metadata", None) or {}
    was_cut_off = metadata.get("finish_reason") == "length"

    if was_cut_off:
        print(f"LLM ANSWER CUT OFF at max_tokens={max_tokens}", flush=True)

    return str(response.content), was_cut_off


def _day_headings(itinerary: str) -> str:
    """Only the day headings of an itinerary, e.g. '### Day 3: Mysore'."""
    headings = [
        line.strip().lstrip("#").strip()
        for line in itinerary.splitlines()
        if line.lstrip().startswith("#")
    ]
    return "\n".join(f"- {heading}" for heading in headings) or "(no headings)"


ITINERARY_FORMAT_RULES = """
Format rules (keep it compact, so the WHOLE trip fits in one answer):
- Write ONLY the day-by-day itinerary. Flights, hotels, weather and the full
  budget are covered in other parts of the plan, so do not write those
  sections, and do not write an introduction or a closing summary.
- One heading per day: "### Day N: <short title> (<date, if known>)".
- At most 6 bullets per day, or at most 4 if the trip is longer than 7 days.
  One line per bullet: time or part of day, the activity, approximate cost.
- Cover EVERY day of the trip, from the first day to the last. Never stop
  early. If space is tight, write shorter bullets instead of fewer days.
"""


# =========================
# Itinerary Agent - creates the first draft and revises it after feedback
# =========================
def itinerary_agent(state: TravelState):
    feedback = (state.get("human_feedback", "") or "").strip()
    previous_draft = state.get("itinerary", "") or ""
    revision_count = state.get("revision_count", 0)

    # FIX #4: when the reviewer rejected the draft, the graph comes back here.
    # In that case the existing draft is revised using the feedback.
    is_revision = bool(
        feedback and previous_draft and not state.get("approved", False)
    )

    if is_revision:
        revision_count += 1
        # A revision needs the previous draft (complete, not clipped: clipping
        # it would silently drop the last days) and the feedback. The raw
        # flight/hotel/weather notes are left out to stay inside the token limit.
        prompt = f"""
Revise the draft itinerary below. The traveler asked for these changes:
{feedback}

Apply the feedback carefully. Keep everything the feedback does not ask to
change, and keep every day of the trip.
{ITINERARY_FORMAT_RULES}
Today's date: {date.today().isoformat()}

User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Budget Notes (short):
{_clip(state.get('budget_results', ''), 1200)}

Previous Draft Itinerary:
{_clip(previous_draft, PROMPT_LIMITS['itinerary'])}
"""
    else:
        prompt = f"""
Create the day-by-day itinerary for this trip, ready for the traveler to review.
{ITINERARY_FORMAT_RULES}
Today's date: {date.today().isoformat()}

User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Results:
{_clip(state.get('flight_results', ''), PROMPT_LIMITS['flight'])}

Hotel Results:
{_clip(state.get('hotel_results', ''), PROMPT_LIMITS['hotel'])}

Weather Results:
{_clip(state.get('weather_results', ''), PROMPT_LIMITS['weather'])}

Budget Results:
{_clip(state.get('budget_results', ''), PROMPT_LIMITS['budget'])}

Make the itinerary practical, budget-aware, and easy to follow.
"""

    itinerary, was_cut_off = _invoke_with_limit(
        [
            SystemMessage(content="You are an expert travel planner."),
            HumanMessage(content=prompt),
        ],
        ITINERARY_MAX_TOKENS,
    )

    if was_cut_off:
        itinerary += CUT_OFF_NOTE

    if is_revision:
        approval_request = (
            f"Revision {revision_count}: your feedback has been applied. "
            "Approve this draft to create the final polished plan, or give "
            "more feedback for another revision."
        )
    else:
        approval_request = (
            "Please review the generated draft itinerary. Approve it to create "
            "the final polished plan, or provide feedback for revision."
        )

    return {
        "itinerary": itinerary,
        "approval_request": approval_request,
        "revision_count": revision_count,
        "messages": [AIMessage(content="Draft itinerary created for human review.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Human-in-the-Loop approval
# =========================
def human_approval_agent(state: TravelState):
    # Do not wrap interrupt() in try/except. LangGraph uses it to pause execution.
    review = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "revision_count": state.get("revision_count", 0),
            "expected_response": {
                "approved": True,
                "feedback": "Optional revision feedback",
            },
        }
    )

    approved = bool(review.get("approved", False))
    human_feedback = str(review.get("feedback", "")).strip()

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [AIMessage(content="Human approval step completed.")],
    }


# =========================
# Final Response Agent - runs only after the draft is approved
# =========================
def final_agent(state: TravelState):
    """
    Build the final plan around the APPROVED itinerary.

    The LLM writes only the surrounding sections (summary, flights, hotels,
    weather, budget, recommendations). The approved day-by-day itinerary is
    then inserted word for word by code. Before, the LLM rewrote the whole
    plan, which (1) could change what the traveler had just approved and
    (2) needed twice the tokens, so long trips were cut off.
    """
    approved_itinerary = (state.get("itinerary", "") or "").replace(CUT_OFF_NOTE, "").strip()

    final_prompt = f"""
Write the parts of the final travel plan that surround the itinerary the
traveler has already approved.

Today's date: {date.today().isoformat()}

User Request:
{state['user_query']}

Supervisor Constraints:
{state.get('trip_constraints', {})}

Flights:
{_clip(state.get('flight_results', ''), PROMPT_LIMITS['flight'])}

Hotels:
{_clip(state.get('hotel_results', ''), PROMPT_LIMITS['hotel'])}

Weather:
{_clip(state.get('weather_results', ''), PROMPT_LIMITS['weather'])}

Budget Analysis:
{_clip(state.get('budget_results', ''), PROMPT_LIMITS['budget'])}

The approved itinerary has these days (headings only):
{_day_headings(approved_itinerary)}

Write exactly these Markdown sections, in this order:
## 1. Trip Summary
## 2. Flight Information
## 3. Hotel Suggestions
## 4. Weather Information
{ITINERARY_MARKER}
## 6. Estimated Budget
## 7. Final Recommendations

Rules:
- Put the line {ITINERARY_MARKER} exactly once, on its own line, between
  sections 4 and 6. Do NOT write the day-by-day itinerary yourself: the
  approved itinerary is inserted at that line unchanged.
- Be clear, practical and concise.
- Mention that live flight APIs may not provide ticket prices when pricing is unavailable.
- Say clearly whether the weather is a live forecast or typical seasonal
  weather for the travel dates, and give weather-based advice.
"""

    sections, was_cut_off = _invoke_with_limit(
        [
            SystemMessage(
                content="You are a professional AI travel booking assistant."
            ),
            HumanMessage(content=final_prompt),
        ],
        FINAL_MAX_TOKENS,
    )

    itinerary_section = "## 5. Day-by-Day Itinerary\n\n" + approved_itinerary

    if ITINERARY_MARKER in sections:
        final_response = sections.replace(ITINERARY_MARKER, itinerary_section, 1)
    else:
        # The model forgot the marker: keep its sections, add the itinerary after.
        final_response = sections.rstrip() + "\n\n" + itinerary_section

    if was_cut_off:
        final_response += CUT_OFF_NOTE

    return {
        "final_response": final_response,
        "messages": [AIMessage(content=final_response)],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Dynamic Supervisor Routing
# =========================
ROUTE_MAP = {
    "guardrail_blocked": "guardrail_blocked",
    "flight_agent": "flight_agent",
    "hotel_agent": "hotel_agent",
    "weather_agent": "weather_agent",
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
}


def _selected_agents(state: TravelState) -> list[str]:
    selected = state.get("selected_agents", [])
    return [agent for agent in AGENT_ORDER if agent in selected]


def route_from_supervisor(state: TravelState) -> str:
    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"

    selected = _selected_agents(state)
    return selected[0] if selected else "itinerary_agent"


def route_after_agent(current_agent: str):
    def route(state: TravelState) -> str:
        selected = _selected_agents(state)
        current_index = AGENT_ORDER.index(current_agent)

        for next_agent in AGENT_ORDER[current_index + 1 :]:
            if next_agent in selected:
                return next_agent

        return "itinerary_agent"

    return route


def route_after_review(state: TravelState) -> str:
    """
    FIX #4: approved -> final_agent.
    Rejected -> back to itinerary_agent, which revises the draft and pauses
    for review again. Before this fix a rejected draft went straight to the
    final answer without the revision ever being reviewed.
    """
    return "final_agent" if state.get("approved", False) else "itinerary_agent"


# =========================
# Build Graph
# =========================
graph = StateGraph(TravelState)

graph.add_node("supervisor", supervisor_agent)
graph.add_node("guardrail_blocked", guardrail_blocked_agent)
graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("weather_agent", weather_agent)
graph.add_node("budget_agent", budget_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("human_approval", human_approval_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route_from_supervisor, ROUTE_MAP)

graph.add_conditional_edges(
    "flight_agent", route_after_agent("flight_agent"), ROUTE_MAP
)
graph.add_conditional_edges(
    "hotel_agent", route_after_agent("hotel_agent"), ROUTE_MAP
)
graph.add_conditional_edges(
    "weather_agent", route_after_agent("weather_agent"), ROUTE_MAP
)
graph.add_conditional_edges(
    "budget_agent", route_after_agent("budget_agent"), ROUTE_MAP
)

graph.add_edge("itinerary_agent", "human_approval")

# FIX #4: replaces the old fixed edge human_approval -> final_agent.
graph.add_conditional_edges(
    "human_approval",
    route_after_review,
    {
        "final_agent": "final_agent",
        "itinerary_agent": "itinerary_agent",
    },
)

graph.add_edge("final_agent", END)
graph.add_edge("guardrail_blocked", END)

# =========================
# PostgreSQL Checkpointer
# =========================
# FIX #2: a connection pool instead of one shared connection.
# - Each request gets its own connection, so two users at once don't clash.
# - check_connection tests a connection before handing it out, so connections
#   that Render closed while idle are replaced instead of raising
#   "the connection is closed".
DATABASE_URL = get_database_url()
db_pool = ConnectionPool(
    conninfo=DATABASE_URL,
    min_size=1,
    max_size=5,
    kwargs={
        "autocommit": True,
        "row_factory": dict_row,
        "prepare_threshold": 0,
    },
    check=ConnectionPool.check_connection,
    open=True,
)
# Close the pool cleanly when the server stops.
atexit.register(db_pool.close)

checkpointer = PostgresSaver(db_pool)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)


# =========================
# FastAPI-facing helpers
# =========================
def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None

    first_interrupt = interrupts[0]
    payload = getattr(first_interrupt, "value", first_interrupt)
    return payload if isinstance(payload, dict) else {"value": payload}


def _serialize_result(
    result: dict[str, Any],
    thread_id: str,
) -> dict[str, Any]:
    messages = result.get("messages", [])
    last_message = messages[-1].content if messages else ""
    answer = result.get("final_response") or last_message
    interrupt_payload = _interrupt_payload(result)

    if interrupt_payload:
        answer = interrupt_payload.get("draft_itinerary") or result.get(
            "itinerary", ""
        )

    return {
        "thread_id": thread_id,
        "answer": answer,
        "requires_approval": interrupt_payload is not None,
        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if interrupt_payload
            else result.get("approval_request", "")
        ),
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "budget_results": result.get("budget_results", ""),
        "itinerary": (
            interrupt_payload.get("draft_itinerary", "")
            if interrupt_payload
            else result.get("itinerary", "")
        ),
        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),
        "revision_count": result.get("revision_count", 0),
        "llm_calls": result.get("llm_calls", 0),
    }


def _invoke_graph(graph_input: Any, config: dict[str, Any]) -> dict[str, Any]:
    """
    Run the graph and turn Groq problems into clear, safe messages.

    The full error still goes to the server log (and LangSmith).
    """
    try:
        return travel_graph.invoke(graph_input, config=config)

    except groq.RateLimitError as exc:
        print(f"GROQ RATE LIMIT: {exc}", flush=True)
        raise TravelAgentError(
            "The AI model's free usage limit was reached for this minute. "
            "Wait about a minute, then try again.",
            status_code=429,
        ) from exc

    except (groq.NotFoundError, groq.AuthenticationError, groq.PermissionDeniedError) as exc:
        print(f"GROQ MODEL/KEY ERROR: {exc}", flush=True)
        raise TravelAgentError(
            "The AI model can't be used right now (Groq rejected the model or "
            "the API key). Check GROQ_MODEL and GROQ_API_KEY in the .env file.",
            status_code=503,
        ) from exc

    except (groq.APIConnectionError, groq.APITimeoutError, groq.InternalServerError) as exc:
        print(f"GROQ CONNECTION ERROR: {exc}", flush=True)
        raise TravelAgentError(
            "The AI model didn't respond. Check your internet connection and "
            "try again in a moment.",
            status_code=503,
        ) from exc


def _thread_has_history(thread_id: str) -> bool:
    """True when this thread already has saved checkpoints in Postgres."""
    snapshot = travel_graph.get_state(
        {"configurable": {"thread_id": thread_id}}
    )
    return bool(snapshot.values)


def run_travel_agent(user_input: str, thread_id: str | None = None):
    """
    Start a new travel-planning run and pause at human approval.

    FIX #9: every new trip gets its own thread. Before this fix, reusing a
    thread_id reset every field except `messages`, which kept piling up from
    old trips. If the given thread_id already has history, a fresh one is
    created. The response always contains the thread_id to use for approval.
    """
    if not thread_id or _thread_has_history(thread_id):
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {"configurable": {"thread_id": thread_id}}

    result = _invoke_graph(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "guardrail_allowed": True,
            "guardrail_reason": "",
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": "",
            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "budget_results": "",
            "itinerary": "",
            "approval_request": "",
            "approved": False,
            "human_feedback": "",
            "revision_count": 0,
            "final_response": "",
            "llm_calls": 0,
        },
        config,
    )

    return _serialize_result(result, thread_id)


def resume_travel_agent(
    thread_id: str,
    approved: bool,
    feedback: str = "",
):
    """
    Resume the paused LangGraph thread after human review.

    Approved -> final plan. Rejected -> revised draft that pauses for review
    again (requires_approval is true again in the response).
    """
    if not thread_id:
        raise TravelAgentError("thread_id is required to resume a travel plan.")

    config = {"configurable": {"thread_id": thread_id}}

    # FIX #10: clear, safe errors instead of a raw LangGraph exception.
    snapshot = travel_graph.get_state(config)

    if not snapshot.values:
        raise TravelAgentError(
            "This travel plan was not found. Please start a new plan.",
            status_code=404,
        )

    if "human_approval" not in snapshot.next:
        # e.g. the Approve button was clicked twice
        raise TravelAgentError(
            "This travel plan is not waiting for approval.",
            status_code=409,
        )

    result = _invoke_graph(
        Command(
            resume={
                "approved": approved,
                "feedback": feedback.strip(),
            }
        ),
        config,
    )

    return _serialize_result(result, thread_id)
