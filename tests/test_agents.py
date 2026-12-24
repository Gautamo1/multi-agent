"""Agent node behavior tests with fake LLM/agent objects (no Ollama/Serper)."""
from types import SimpleNamespace

from langchain_core.messages import AIMessage

from article_generator import config
from article_generator.agents import editor as editor_module
from article_generator.agents import manager as manager_module
from article_generator.agents import researcher as researcher_module
from article_generator.agents import reviewer as reviewer_module
from article_generator.agents import writer as writer_module
from article_generator.graph import initial_state
from article_generator.models import ManagerDecision, ResearchFact, ResearchResult, Review


def _messages(content):
    return {"messages": [AIMessage(content=content)]}


def test_manager_invokes_structured_llm_with_state_and_formatted_prompt(monkeypatch):
    captured = {}
    monkeypatch.setattr(config, "MAX_REVISIONS", 4)

    class FakeManagerLLM:
        def invoke(self, messages):
            captured["messages"] = messages
            return ManagerDecision(next_agent="researcher", reason="no research")

    monkeypatch.setattr(manager_module, "manager_llm", FakeManagerLLM())
    state = initial_state("Fusion energy")
    result = manager_module.manager(state)

    assert result["manager_decision"] == ManagerDecision(next_agent="researcher", reason="no research")
    system = captured["messages"][0]
    user = captured["messages"][1]
    assert system["role"] == "system" and user["role"] == "user"
    assert "revision_counter >= 4" in system["content"]
    assert "revision_count >= 4" in system["content"]
    for fragment in ("Fusion energy", "Revision count:", "Last agent:"):
        assert fragment in user["content"]


def test_writer_returns_article_and_last_agent(monkeypatch):
    captured = {}

    class FakeAgent:
        def invoke(self, payload):
            captured["payload"] = payload
            return _messages("A clear article.")

    monkeypatch.setattr(writer_module, "writer_agent", FakeAgent())
    state = initial_state("Topic")
    state["research"] = "Fact: one"
    result = writer_module.writer(state)

    assert result == {"article": "A clear article.", "last_agent": "writer"}
    user_prompt = captured["payload"]["messages"][1]["content"]
    assert "Topic" in user_prompt and "Fact: one" in user_prompt


def test_reviewer_returns_quality_feedback_and_last_agent(monkeypatch):
    captured = {}

    class FakeReviewerLLM:
        def invoke(self, messages):
            captured["messages"] = messages
            return Review(quality="poor", feedback="Needs citations")

    monkeypatch.setattr(reviewer_module, "reviewer_llm", FakeReviewerLLM())
    state = initial_state("Topic")
    state["article"] = "Draft body"
    result = reviewer_module.reviewer(state)

    assert result == {
        "quality": "poor",
        "feedback": "Needs citations",
        "last_agent": "reviewer",
    }
    assert "Draft body" in captured["messages"][1]["content"]


def test_editor_revises_and_increments_revision_counter(monkeypatch):
    captured = {}

    class FakeAgent:
        def invoke(self, payload):
            captured["payload"] = payload
            return _messages("Revised body")

    monkeypatch.setattr(editor_module, "editor_agent", FakeAgent())
    state = initial_state("Topic")
    state.update(article="Draft body", feedback="Add data", revision_counter=2)
    result = editor_module.editor(state)

    assert result == {
        "article": "Revised body",
        "revision_counter": 3,
        "last_agent": "editor",
    }
    system_prompt = captured["payload"]["messages"][0]["content"]
    user_prompt = captured["payload"]["messages"][1]["content"]
    assert "Add data" in system_prompt and "{" not in system_prompt
    assert "Draft body" in user_prompt and "Add data" in user_prompt


def test_researcher_formats_parsed_facts_and_logs_tool_usage(monkeypatch, capsys):
    captured = {}

    class FakeResearcherAgent:
        def invoke(self, payload):
            captured["agent_payload"] = payload
            message = AIMessage(
                content="Raw research text",
                tool_calls=[{"name": "search_web", "args": {"query": "topic"}, "id": "call_1"}],
            )
            return {"messages": [message]}

    class FakeParser:
        def invoke(self, messages):
            captured["parser_messages"] = messages
            return ResearchResult(
                facts=[
                    ResearchFact(fact="Fact one", source="Source A", url="https://a.example"),
                    ResearchFact(fact="Fact two", source="Source B", url="https://b.example"),
                ]
            )

    monkeypatch.setattr(researcher_module, "researcher_agent", FakeResearcherAgent())
    monkeypatch.setattr(researcher_module, "research_parser", FakeParser())

    state = initial_state("Solar power")
    result = researcher_module.researcher(state)

    assert result == {
        "research": (
            "Fact: Fact one\nSource: Source A\nURL: https://a.example\n\n"
            "Fact: Fact two\nSource: Source B\nURL: https://b.example"
        ),
        "last_agent": "researcher",
    }
    system_prompt = captured["agent_payload"]["messages"][0]["content"]
    assert "CURRENT TIME:" in system_prompt and "{" not in system_prompt
    assert "Solar power" in captured["agent_payload"]["messages"][1]["content"]
    assert captured["parser_messages"][1]["content"] == "Raw research text"
    output = capsys.readouterr().out
    assert "[RESEARCHER]" in output
    assert "Tool: search_web" in output
    assert "topic" in output


def test_logging_utils_handles_plain_values(capsys):
    from article_generator.logging_utils import log_agent, log_manager_decision, log_tool_usage

    log_agent("manager")
    log_manager_decision(SimpleNamespace(next_agent="writer", reason="ready"))
    log_tool_usage({"name": "fetch_page", "args": {"url": "https://example.com"}})
    log_tool_usage("non-dict")

    out = capsys.readouterr().out
    assert "[MANAGER]" in out
    assert "Decision: writer" in out
    assert "Reason: ready" in out
    assert "Tool: fetch_page" in out
    assert "non-dict" in out
