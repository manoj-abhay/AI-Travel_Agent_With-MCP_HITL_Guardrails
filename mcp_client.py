import os
import shutil
import sys
from pathlib import Path
from typing import Any

import certifi
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

# FIX #15: one shared LLM instead of a second ChatGroq client here.
from llm_setup import llm


# =========================================================
# Environment setup
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Support both environment-variable names.
AVIATION_STACK_API_KEY = (
    os.getenv("AVIATION_STACK_API_KEY")
    or os.getenv("AVIATIONSTACK_API_KEY")
)

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

WEATHER_SERVER_PATH = BASE_DIR / "custom_weather_mcp_server.py"
UVX_COMMAND = shutil.which("uvx") or "uvx"

# FIX #11: pin the third-party AviationStack MCP server to one version.
# Without a pin, uvx downloads whatever the newest release is, so the code
# that runs (and receives your API key) could change without you knowing.
# 1.8.1 is the newest release on PyPI (checked December 2026). To upgrade,
# change this value on purpose and test the flight agent again.
AVIATIONSTACK_MCP_VERSION = "1.8.1"


def _require_env(name: str, value: str | None) -> str:
    """Return an environment value or raise a readable setup error."""

    if not value:
        raise RuntimeError(
            f"{name} is missing. "
            f"Add {name}=your_key to the project .env file."
        )

    return value


def _only(**values: str | None) -> dict[str, str]:
    """
    FIX #11: build the environment for an MCP subprocess with ONLY the
    variables it needs.

    Before, the whole environment was copied in, so the third-party
    AviationStack server also received GROQ_API_KEY, DATABASE_URL and the
    other keys. The MCP library already adds a safe base environment
    (PATH, SYSTEMROOT, TEMP, USERPROFILE, ... on Windows), so uvx and Python
    still start normally.
    """

    env = _network_env()
    env.update({key: value for key, value in values.items() if value})
    return env


# Connection settings (not secrets) the subprocesses still need:
# uvx needs them to download aviationstack-mcp, and both servers need them
# to reach their APIs on networks that use a proxy or custom certificates.
NETWORK_ENV_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
)


def _network_env() -> dict[str, str]:
    env = {
        key: os.environ[key]
        for key in NETWORK_ENV_VARS
        if os.environ.get(key)
    }

    # uv's own settings (cache folder, TLS mode, ...), if you set any.
    env.update(
        {
            key: value
            for key, value in os.environ.items()
            if key.startswith("UV_")
        }
    )

    return env


# =========================================================
# MCP client
# =========================================================

client = MultiServerMCPClient(
    {
        # FIX #10: the Tavily key goes in an Authorization header instead of
        # the URL. A key in the URL shows up in error messages and logs
        # whenever a request fails. Tavily documents this header.
        "tavily": {
            "transport": "streamable_http",
            "url": "https://mcp.tavily.com/mcp/",
            "headers": {
                "Authorization": f"Bearer {TAVILY_API_KEY or ''}",
            },
        },

        "aviationstack": {
            "transport": "stdio",
            "command": UVX_COMMAND,
            "args": [
                f"aviationstack-mcp@{AVIATIONSTACK_MCP_VERSION}",
            ],
            "env": _only(
                AVIATION_STACK_API_KEY=AVIATION_STACK_API_KEY,
            ),
        },

        "weather": {
            "transport": "stdio",

            # Uses the Python executable from the active virtual environment.
            "command": sys.executable,

            # Uses the weather server inside the current project folder.
            "args": [
                str(WEATHER_SERVER_PATH),
            ],

            "env": _only(
                OPENWEATHER_API_KEY=OPENWEATHER_API_KEY,
            ),
        },
    }
)


def _check_server_setup(server_name: str) -> None:
    """Raise a readable error when a server's key or program is missing."""

    if server_name == "tavily":
        _require_env(
            "TAVILY_API_KEY",
            TAVILY_API_KEY,
        )

    elif server_name == "aviationstack":
        _require_env(
            "AVIATION_STACK_API_KEY",
            AVIATION_STACK_API_KEY,
        )

        if shutil.which("uvx") is None:
            raise RuntimeError(
                "uvx was not found. Install uv, reopen the terminal, "
                "activate the project environment, and run "
                "`uvx --version`."
            )

    elif server_name == "weather":
        _require_env(
            "OPENWEATHER_API_KEY",
            OPENWEATHER_API_KEY,
        )

        if not WEATHER_SERVER_PATH.is_file():
            raise FileNotFoundError(
                f"Weather MCP server not found: "
                f"{WEATHER_SERVER_PATH}"
            )


async def call_server_tools(
    server_name: str,
    calls: list[tuple[str, dict[str, Any]]],
) -> list[Any]:
    """
    FIX #12: run several tool calls on ONE MCP session.

    Before, every step opened its own session: client.get_tools() started
    the server once to list the tools, and every tool call started it again.
    For a stdio server that means a new process each time, so the weather
    agent started 4 Python processes and the flight agent 4 uvx processes.

    Now each agent opens one session, which starts the server once, lists
    the tools once and runs all of its calls on it.

    Returns one entry per call, in order. If a single call fails, its entry
    is the Exception and the other calls still run.
    """

    _check_server_setup(server_name)

    async with client.session(server_name) as session:
        tools = await load_mcp_tools(session)
        tools_by_name = {tool.name: tool for tool in tools}

        results: list[Any] = []

        for tool_name, tool_args in calls:
            tool = tools_by_name.get(tool_name)

            if tool is None:
                available = ", ".join(sorted(tools_by_name)) or "none"
                results.append(
                    RuntimeError(
                        f"MCP tool '{tool_name}' was not found on server "
                        f"'{server_name}'. Available tools: {available}"
                    )
                )
                continue

            try:
                results.append(await tool.ainvoke(tool_args))
            except Exception as exc:
                results.append(exc)

        return results


def _first_or_raise(results: list[Any]) -> Any:
    """Unwrap a single-call result, raising it if it was an error."""

    result = results[0]

    if isinstance(result, Exception):
        raise result

    return result


# =========================================================
# MCP connection test
# =========================================================

async def get_all_tools() -> None:
    """
    Test every MCP server independently.

    One failed server will not stop the remaining tests.
    """

    for server_name in (
        "tavily",
        "aviationstack",
        "weather",
    ):
        try:
            _check_server_setup(server_name)

            tools = await client.get_tools(
                server_name=server_name,
            )

            tool_names = (
                ", ".join(
                    tool.name
                    for tool in tools
                )
                or "no tools"
            )

            print(
                f"{server_name}: OK -> {tool_names}"
            )

        except Exception as exc:
            print(
                f"{server_name}: FAILED -> "
                f"{type(exc).__name__}: {exc}"
            )


# =========================================================
# Tavily MCP
# =========================================================

async def tavily_mcp_search(query: str):
    results = await call_server_tools(
        "tavily",
        [("tavily_search", {"query": query})],
    )
    return _first_or_raise(results)


# =========================================================
# AviationStack MCP
# =========================================================

async def aviation_mcp_call(
    tool_name: str,
    tool_args: dict[str, Any] | None = None,
):
    """Run one AviationStack tool (kept for testing and other uses)."""

    results = await call_server_tools(
        "aviationstack",
        [(tool_name, tool_args or {})],
    )
    return _first_or_raise(results)


async def airport_lookups(
    search_terms: list[str],
) -> list[Any]:
    """
    Search airports for several places on ONE AviationStack session.

    Returns one entry per search term; a failed lookup is an Exception.
    """

    return await call_server_tools(
        "aviationstack",
        [
            ("list_airports", {"search": term, "limit": 5})
            for term in search_terms
        ],
    )


# =========================================================
# Weather MCP
# =========================================================

async def weather_bundle(city: str) -> list[Any]:
    """
    Current weather + 5-day forecast on ONE weather-server session.

    Returns [current_weather, forecast]; a failed call is an Exception.
    """

    return await call_server_tools(
        "weather",
        [
            ("get_current_weather", {"city": city}),
            ("get_forecast", {"city": city}),
        ],
    )


async def weather_mcp_search(city: str):
    results = await call_server_tools(
        "weather",
        [("get_current_weather", {"city": city})],
    )
    return _first_or_raise(results)


async def forecast_mcp_search(city: str):
    results = await call_server_tools(
        "weather",
        [("get_forecast", {"city": city})],
    )
    return _first_or_raise(results)


# =========================================================
# Destination extractor
# =========================================================

def extract_destination(query: str) -> str:
    prompt = f"""
Extract only the destination city or country from the travel request.

Travel request:
{query}

Return only the destination name.
Do not add any explanation.
"""

    response = llm.invoke(prompt)

    destination = str(
        response.content
    ).strip()

    if not destination:
        raise ValueError(
            "The destination could not be extracted."
        )

    return destination
