"""Configuration for the article generator system.

Model and runtime settings come from environment variables with safe defaults:

- ``OLLAMA_MODEL`` (default ``qwen3:8b``) - a *local* Ollama model name that
  has been pulled with ``ollama pull <model>``. Earlier versions passed a
  Hugging Face URL here, which Ollama cannot load.
- ``OLLAMA_BASE_URL`` - optional Ollama server URL (defaults to Ollama's
  local endpoint).
- ``MAX_REVISIONS`` - positive integer cap on editor passes (default 3).
- ``SERPER_API_KEY`` - optional Serper key used by the ``search_web`` tool.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from .models import ManagerDecision, Review

load_dotenv()

DEFAULT_OLLAMA_MODEL = "qwen3:8b"
DEFAULT_MAX_REVISIONS = 3
MAX_RESEARCH_WORDS = 12000
MAX_SEARCH_RESULTS = 5


def _positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return value if value >= 1 else default


def _ollama_model() -> str:
    value = os.getenv("OLLAMA_MODEL", "").strip()
    if not value:
        return DEFAULT_OLLAMA_MODEL
    if value.startswith(("http://", "https://")):
        raise ValueError(
            "OLLAMA_MODEL must be a local Ollama model name (for example 'qwen3:8b'), "
            "not a URL. Pull the model first with `ollama pull <model>`."
        )
    return value


OLLAMA_MODEL = _ollama_model()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "").strip() or None

_llm_kwargs = {
    "model": OLLAMA_MODEL,
    "temperature": 0,
    "num_ctx": 32768,
}
if OLLAMA_BASE_URL:
    _llm_kwargs["base_url"] = OLLAMA_BASE_URL

llm = ChatOllama(**_llm_kwargs)

# LLM instances with structured outputs
manager_llm = llm.with_structured_output(ManagerDecision)
reviewer_llm = llm.with_structured_output(Review)

# API keys
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

# Constants
MAX_REVISIONS = _positive_int_env("MAX_REVISIONS", DEFAULT_MAX_REVISIONS)
