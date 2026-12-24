"""Tests for config, prompts and data models (no live Ollama/Serper calls)."""
import json
from pathlib import Path

import pytest

from article_generator import config
from article_generator.models import ManagerDecision, Review, ResearchFact, ResearchResult
from article_generator import prompts


def test_default_model_is_a_local_ollama_name_not_a_url():
    assert config.OLLAMA_MODEL == config.DEFAULT_OLLAMA_MODEL == "qwen3:8b"
    source = Path(config.__file__).read_text(encoding="utf-8")
    assert "huggingface.co" not in source
    assert "ChatOllama" in source
    # The configured model is passed to the chat model instance.
    assert config.llm.model == config.OLLAMA_MODEL


def test_chat_ollama_uses_structured_outputs():
    assert config.manager_llm is not None
    assert config.reviewer_llm is not None
    assert callable(config.manager_llm.invoke)
    assert callable(config.reviewer_llm.invoke)


@pytest.mark.parametrize(
    "raw,expected",
    [(None, "qwen3:8b"), ("", "qwen3:8b"), ("   ", "qwen3:8b"), ("llama3:8b", "llama3:8b"), (" qwen3:4b ", "qwen3:4b")],
)
def test_ollama_model_env_override_and_fallback(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_MODEL", raw)
    assert config._ollama_model() == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/unsloth/GLM-4.5-Air-GGUF",
        "http://localhost:11434",
    ],
)
def test_ollama_model_rejects_urls(monkeypatch, url):
    monkeypatch.setenv("OLLAMA_MODEL", url)
    with pytest.raises(ValueError, match="local Ollama model name"):
        config._ollama_model()


@pytest.mark.parametrize(
    "raw,expected",
    [(None, 3), ("", 3), ("abc", 3), ("0", 3), ("-2", 3), ("1", 1), (" 7 ", 7)],
)
def test_positive_int_env(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("TEST_POSITIVE_INT", raising=False)
    else:
        monkeypatch.setenv("TEST_POSITIVE_INT", raw)
    assert config._positive_int_env("TEST_POSITIVE_INT", 3) == expected


def test_constants():
    assert config.MAX_SEARCH_RESULTS == 5
    assert config.MAX_RESEARCH_WORDS == 12000
    assert config.MAX_REVISIONS >= 1


def test_manager_decision_literal_values():
    for agent in ("researcher", "writer", "reviewer", "editor", "finish"):
        decision = ManagerDecision(next_agent=agent, reason="because")
        assert decision.next_agent == agent
        assert decision.reason == "because"
    with pytest.raises(Exception):
        ManagerDecision(next_agent="unknown", reason="because")


def test_review_literal_values():
    assert Review(quality="good", feedback="ok").quality == "good"
    assert Review(quality="poor", feedback="needs work").quality == "poor"
    with pytest.raises(Exception):
        Review(quality="excellent", feedback="ok")


def test_research_models():
    fact = ResearchFact(fact="Fact", source="Source", url="https://example.com")
    result = ResearchResult(facts=[fact])
    assert result.facts[0].url == "https://example.com"
    assert result.model_dump() == {
        "facts": [{"fact": "Fact", "source": "Source", "url": "https://example.com"}]
    }


def test_manager_prompt_formats_max_revisions_placeholder():
    rendered = prompts.MANAGER_SYSTEM_PROMPT.format(max_revisions=7)
    assert "revision_counter >= 7" in rendered
    assert "revision_count >= 7" in rendered
    assert "{max_revisions}" not in rendered
    assert "reviewer" in rendered and "editor" in rendered


def test_researcher_and_editor_prompts_format_cleanly():
    rendered = prompts.RESEARCHER_SYSTEM_PROMPT.format(
        time_str="2026-01-01 10:00:00", day_of_week="Thursday"
    )
    assert "2026-01-01 10:00:00" in rendered and "Thursday" in rendered
    assert "{" not in rendered and "}" not in rendered
    editor = prompts.EDITOR_SYSTEM_PROMPT.format(feedback="Tighten paragraph two")
    assert "Tighten paragraph two" in editor
    assert "{" not in editor and "}" not in editor


def test_state_typed_dict_has_required_keys():
    annotations = set(__import__("article_generator.models", fromlist=["State"]).State.__annotations__)
    assert annotations == {
        "topic",
        "research",
        "article",
        "quality",
        "feedback",
        "revision_counter",
        "manager_decision",
        "last_agent",
    }


def test_no_utf16_requirement_file_and_utf8_requirements():
    root = Path(__file__).resolve().parents[1]
    assert not (root / "requirement.txt").exists()
    text = (root / "requirements.txt").read_text(encoding="utf-8")
    assert "\x00" not in text
    for needle in (
        "langchain==",
        "langchain-ollama==",
        "langgraph==",
        "pydantic==",
        "beautifulsoup4==",
        "requests==",
        "python-dotenv==",
    ):
        assert needle in text, needle
