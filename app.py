from collections import deque
from pathlib import Path
import logging
import math
import os
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field

from backend import TravelAgentError, run_travel_agent, resume_travel_agent

# FIX #1: nest_asyncio removed.
# The two API endpoints below are plain `def` (not `async def`). FastAPI runs
# plain `def` endpoints in a worker thread, so:
#   - a 30-60 s travel plan no longer freezes the whole server, and
#   - the agents' asyncio.run(...) calls work normally (a worker thread has
#     no running event loop), so the nest_asyncio patch is no longer needed.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("ai_travel_agent")

BASE_DIR = Path(__file__).resolve().parent

# FIX #14: input limits. A travel request rarely needs more than a few
# sentences; the limits stop someone from pasting a huge text and burning
# through the Groq token quota.
MAX_MESSAGE_CHARS = 2000
MAX_FEEDBACK_CHARS = 1000
THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{1,100}$"

app = FastAPI(
    title="AI Travel Agent",
    description=(
        "LangGraph Multi-Agent Travel Planner with Supervisor, Guardrails, "
        "Human-in-the-Loop, and FastAPI Frontend"
    ),
    version="2.0.0",
)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class TravelRequest(BaseModel):
    # Strip spaces before checking the length, so "   " counts as empty.
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    thread_id: str | None = Field(default=None, pattern=THREAD_ID_PATTERN)


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    thread_id: str = Field(pattern=THREAD_ID_PATTERN)
    approved: bool
    feedback: str = Field(default="", max_length=MAX_FEEDBACK_CHARS)


# =========================
# Usage limits for the public link
# =========================
# Every plan costs Groq and Tavily free-tier quota (Groq allows roughly
# 15 full plans a day on the free plan). Without a limit, one visitor
# clicking repeatedly could use up the day's quota for everyone.
#
# Two limits, both set in .env / env.yaml:
#   RATE_LIMIT_PER_IP_PER_HOUR  requests per visitor per hour
#   RATE_LIMIT_PER_DAY          requests for the whole app per day
#                               (protects the quota even if someone hides
#                               their IP address)
# The counters live in memory, which works because Cloud Run runs at most
# one instance (--max-instances 1). They reset when the app restarts.
RATE_LIMIT_PER_IP_PER_HOUR = int(os.getenv("RATE_LIMIT_PER_IP_PER_HOUR", "10"))
RATE_LIMIT_PER_DAY = int(os.getenv("RATE_LIMIT_PER_DAY", "40"))


class UsageLimiter:
    def __init__(self, per_ip_per_hour: int, per_day: int):
        self.per_ip_per_hour = per_ip_per_hour
        self.per_day = per_day
        self._lock = threading.Lock()
        self._by_ip: dict[str, deque] = {}
        self._all: deque = deque()

    def check(self, client_ip: str) -> str | None:
        """Record one request. Returns an error message if over a limit."""
        now = time.time()

        with self._lock:
            while self._all and now - self._all[0] > 86400:
                self._all.popleft()

            requests = self._by_ip.setdefault(client_ip, deque())
            while requests and now - requests[0] > 3600:
                requests.popleft()

            if len(self._all) >= self.per_day:
                return (
                    "The planner has reached its daily limit. "
                    "Please try again tomorrow."
                )

            if len(requests) >= self.per_ip_per_hour:
                minutes = max(1, math.ceil((requests[0] + 3600 - now) / 60))
                return (
                    f"You've reached the limit of {self.per_ip_per_hour} "
                    f"requests per hour. Try again in about {minutes} minutes."
                )

            requests.append(now)
            self._all.append(now)

            # Forget visitors with no requests in the last hour.
            for ip in [ip for ip, q in self._by_ip.items() if not q]:
                del self._by_ip[ip]

            return None


limiter = UsageLimiter(RATE_LIMIT_PER_IP_PER_HOUR, RATE_LIMIT_PER_DAY)


def _client_ip(request: Request) -> str:
    # Cloud Run puts the visitor's address first in X-Forwarded-For.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _limit_reached(request: Request) -> JSONResponse | None:
    message = limiter.check(_client_ip(request))
    if message:
        return JSONResponse(
            status_code=429,
            content={"success": False, "error": message},
        )
    return None


# =========================
# Error handling
# =========================
FIELD_LABELS = {
    "message": "Your travel request",
    "feedback": "Your feedback",
    "thread_id": "The plan ID",
    "approved": "The approval choice",
}


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """
    FIX #14: return invalid input in the same {"success": false, "error"}
    shape as every other error, with a readable message, instead of
    FastAPI's default 422 body.
    """
    first = exc.errors()[0] if exc.errors() else {}
    field = str(first.get("loc", ["", ""])[-1])
    label = FIELD_LABELS.get(field, "The request")
    error_type = first.get("type", "")

    if error_type == "string_too_short":
        message = f"{label} cannot be empty."
    elif error_type == "string_too_long":
        limit = (first.get("ctx") or {}).get("max_length")
        message = f"{label} is too long (maximum {limit} characters)."
    elif error_type == "string_pattern_mismatch":
        message = f"{label} is not valid."
    else:
        message = f"{label} is missing or invalid."

    return JSONResponse(
        status_code=422,
        content={"success": False, "error": message},
    )


def _server_error(context: str, exc: Exception) -> JSONResponse:
    """
    FIX #10: log the real error on the server, show a general message to
    the user.

    Before, str(exc) was sent to the browser. Errors can contain the
    database URL, API keys inside URLs, or internal file paths. The
    error_id connects what the user sees to the full traceback in the
    server log.
    """
    error_id = uuid.uuid4().hex[:8]
    logger.exception("%s failed [error_id=%s]", context, error_id)

    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": (
                "Something went wrong while planning your trip. "
                f"Please try again. (Error ID: {error_id})"
            ),
            "error_id": error_id,
        },
    )


def _known_error(exc: TravelAgentError) -> JSONResponse:
    """Errors raised on purpose by backend.py have safe, readable messages."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": exc.message},
    )


# =========================
# Routes
# =========================
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.post("/api/travel")
def travel_planner(request_data: TravelRequest, request: Request):
    blocked = _limit_reached(request)
    if blocked:
        return blocked

    try:
        result = run_travel_agent(
            user_input=request_data.message,
            thread_id=request_data.thread_id,
        )

        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except TravelAgentError as exc:
        return _known_error(exc)

    except Exception as exc:
        return _server_error("Travel planning", exc)


@app.post("/api/travel/approve")
def approve_travel_plan(request_data: ApprovalRequest, request: Request):
    # Checked first: an empty "Request changes" is refused without using
    # up the visitor's limit.
    if not request_data.approved and not request_data.feedback:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": "Please provide revision feedback when rejecting the draft.",
            },
        )

    blocked = _limit_reached(request)
    if blocked:
        return blocked

    try:
        result = resume_travel_agent(
            thread_id=request_data.thread_id,
            approved=request_data.approved,
            feedback=request_data.feedback,
        )

        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except TravelAgentError as exc:
        return _known_error(exc)

    except Exception as exc:
        return _server_error("Approval", exc)


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "AI Travel Agent API is running",
        "features": [
            "supervisor_agent",
            "input_guardrail",
            "human_in_the_loop",
        ],
    }


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    # FIX #15: "204 No Content" tells the browser there is no icon.
    # Before, it returned an empty JSON object, which is not an image.
    return Response(status_code=204)


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
