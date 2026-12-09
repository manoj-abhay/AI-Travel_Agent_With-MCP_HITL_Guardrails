import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

mcp = FastMCP("Weather MCP Server")

OPENWEATHER_API_KEY = os.getenv(
    "OPENWEATHER_API_KEY"
)

REQUEST_TIMEOUT_SECONDS = 20


def _get_api_key() -> str:
    if not OPENWEATHER_API_KEY:
        raise RuntimeError(
            "OPENWEATHER_API_KEY is missing "
            "from the project .env file."
        )

    return OPENWEATHER_API_KEY


def _request_json(
    url: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    try:
        response = requests.get(
            url,
            params=params,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as exc:
        details = ""

        failed_response = getattr(
            exc,
            "response",
            None,
        )

        if failed_response is not None:
            details = (
                f" Response: "
                f"{failed_response.text[:500]}"
            )

        raise RuntimeError(
            f"OpenWeather request failed: "
            f"{exc}.{details}"
        ) from exc


@mcp.tool()
def get_current_weather(
    city: str,
) -> dict[str, Any]:
    """Return the current weather for a city."""

    city = city.strip()

    if not city:
        raise ValueError(
            "city cannot be empty"
        )

    data = _request_json(
        "https://api.openweathermap.org/data/2.5/weather",
        {
            "q": city,
            "appid": _get_api_key(),
            "units": "metric",
        },
    )

    return {
        "city": data["name"],
        "temperature_c": data["main"]["temp"],
        "feels_like_c": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "condition": data["weather"][0]["description"],
        "wind_speed": data["wind"]["speed"],
    }


@mcp.tool()
def get_forecast(
    city: str,
) -> dict[str, Any]:
    """
    Return a day-by-day forecast summary for a city,
    covering the next 5 days (the most the free
    OpenWeather forecast API provides).
    """

    city = city.strip()

    if not city:
        raise ValueError(
            "city cannot be empty"
        )

    data = _request_json(
        "https://api.openweathermap.org/data/2.5/forecast",
        {
            "q": city,
            "appid": _get_api_key(),
            "units": "metric",
        },
    )

    # FIX #6: the old version returned only the first 5 three-hour slots,
    # i.e. the next ~15 hours. Now all 40 slots (5 days) are grouped into
    # one summary per day: min/max temperature + most common condition.
    days: dict[str, dict[str, Any]] = {}

    for item in data.get("list", []):
        day = item["dt_txt"][:10]  # "YYYY-MM-DD"
        entry = days.setdefault(
            day,
            {"temps": [], "conditions": []},
        )
        entry["temps"].append(item["main"]["temp"])
        entry["conditions"].append(
            item["weather"][0]["description"]
        )

    forecast = [
        {
            "date": day,
            "min_temp_c": round(min(entry["temps"]), 1),
            "max_temp_c": round(max(entry["temps"]), 1),
            "condition": max(
                set(entry["conditions"]),
                key=entry["conditions"].count,
            ),
        }
        for day, entry in days.items()
    ]

    first_day = forecast[0]["date"] if forecast else ""
    last_day = forecast[-1]["date"] if forecast else ""

    return {
        "city": data.get(
            "city",
            {},
        ).get(
            "name",
            city,
        ),
        "covers": f"{first_day} to {last_day}",
        "note": (
            "Live forecast for the next 5 days only. "
            "It is NOT a forecast for the travel dates "
            "unless the trip falls inside this window."
        ),
        "forecast": forecast,
    }


if __name__ == "__main__":
    # mcp_client.py launches this as a stdio subprocess.
    mcp.run(
        transport="stdio",
    )