"""
Shared LLM setup for AI Travel Agent.

FIX #15: before, backend.py and mcp_client.py each created their own
ChatGroq client with the same model. Both now import `llm` from here, so the
model name and API key are configured in one place.

MODEL: Groq shut down llama-3.3-70b-versatile on 16 August 2026 (free and
developer tiers). Groq's recommended replacement is openai/gpt-oss-120b.
To try another model, set GROQ_MODEL in .env; no code change needed.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq


BASE_DIR = Path(__file__).resolve().parent

# FIX #13: always load the .env next to this file, no matter which folder
# the app is started from.
load_dotenv(BASE_DIR / ".env")

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# gpt-oss models "think" before answering. "low" keeps answers fast and uses
# fewer tokens of the free-tier per-minute limit; try "medium" for more
# careful plans.
REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Add GROQ_API_KEY=your_key to the "
        "project .env file."
    )

llm_options = {
    "model": MODEL_NAME,
    "api_key": GROQ_API_KEY,
}

# Only reasoning models accept reasoning_effort; other models reject it.
if MODEL_NAME.startswith("openai/gpt-oss"):
    llm_options["reasoning_effort"] = REASONING_EFFORT

llm = ChatGroq(**llm_options)
