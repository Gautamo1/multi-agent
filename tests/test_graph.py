"""Workflow routing and graph structure tests (all agents stubbed, no network)."""
import importlib
from types import SimpleNamespace

import pytest
from langgraph.graph import END

from article_generator import config
from article_generator.graph import build_graph, initial_state, manager_router, recursion_limit

graph_module = importlib.import_module("article_generator.graph")
_ = graph_module  # module (package attribute ``graph`` is the compiled graph)
from article_generator.models import ManagerDecision


def _state(**overrides):
    state = initial_state("Test topic")
    state.update(overrides)
    return state


def _decision(next_agent, reason="test"):
    return ManagerDecision(next_agent=next_agent, reason=reason)


def test_router_stops_when_revision_counter_reaches_max_revisions(monkeypatch):
    monkeypatch.setattr(config, "MAX_REVISIONS", 3)
    state = _state(
        research="facts",
        article="draft",
        quality="poor",
        feedback="fix",
        revision_counter=3,
        last_agent="reviewer",
        manager_decision=_decision("editor"),
    )
    assert manager_router(state) == END


def test_router_reads_max_revisions_from_config_not_hardcoded(monkeypatch):
    # Regression: old code hardcoded `revision_counter >= 3` in path_router.
    monkeypatch.setattr(config, "MAX_REVISIONS", 5)
    state = _state(
        research="facts",
        article="draft",
        quality="poor",
        feedback="fix",
        revision_counter=4,
        last_agent="reviewer",
        manager_decision=_decision("editor"),
    )
    assert manager_router(state) == "editor"

    monkeypatch.setattr(config, "MAX_REVISIONS", 2)
    assert manager_router(state) == END


def test_router_finish_none_and_unknown_route_to_end():
    assert manager_router(_state(manager_decision=_decision("finish"))) == END
    assert manager_router(_state(manager_decision=None)) == END
    bogus = SimpleNamespace(next_agent="not-an-agent")
    assert manager_router(_state(manager_decision=bogus)) == END


def test_router_never_allows_editor_immediately_after_editor(monkeypatch):
    monkeypatch.setattr(config, "MAX_REVISIONS", 5)
    state = _state(
        research="facts",
        article="revised draft",
        quality="poor",
        feedback="still needs work",
        revision_counter=1,
        last_agent="editor",
        manager_decision=_decision("editor"),
    )
    assert manager_router(state) == "reviewer"


def test_router_happy_path_sequence(monkeypatch):
    monkeypatch.setattr(config, "MAX_REVISIONS", 3)
    assert manager_router(_state(manager_decision=_decision("researcher"))) == "researcher"
    with_research = _state(research="facts", manager_decision=_decision("writer"))
    assert manager_router(with_research) == "writer"
    with_article = _state(
        research="facts", article="draft", manager_decision=_decision("reviewer")
    )
    assert manager_router(with_article) == "reviewer"
    assert manager_router(_state(manager_decision=_decision("finish"))) == END


def test_router_blocks_agents_with_missing_inputs(monkeypatch):
    monkeypatch.setattr(config, "MAX_REVISIONS", 5)
    # Editor requires poor quality + feedback + article.
    for overrides in (
        {"article": "draft", "quality": "good", "feedback": "ok"},
        {"article": "draft", "quality": "poor", "feedback": ""},
        {"article": "", "quality": "poor", "feedback": "fix"},
    ):
        state = _state(last_agent="reviewer", manager_decision=_decision("editor"), **overrides)
        assert manager_router(state) == END
    # Reviewer requires article.
    assert manager_router(_state(manager_decision=_decision("reviewer"))) == END
    # Writer requires research and should not overwrite an existing article.
    assert manager_router(_state(manager_decision=_decision("writer"))) == END
    assert (
        manager_router(
            _state(research="facts", article="draft", manager_decision=_decision("writer"))
        )
        == "reviewer"
    )
    # Researcher is skipped when research already exists.
    assert (
        manager_router(
            _state(research="facts", manager_decision=_decision("researcher"))
        )
        == "writer"
    )
    assert (
        manager_router(
            _state(
                research="facts",
                article="draft",
                manager_decision=_decision("researcher"),
            )
        )
        == END
    )


def test_compiled_graph_registers_all_agents_and_reviewer_return_edge():
    graph = build_graph()
    nodes = set(graph.get_graph().nodes)
    assert {"manager", "researcher", "writer", "reviewer", "editor"} <= nodes
    edges = {(edge.source, edge.target) for edge in graph.get_graph().edges}
    # Regression: reviewer had no outgoing edge back to manager (dead-end).
    assert ("reviewer", "manager") in edges
    assert ("researcher", "manager") in edges
    assert ("writer", "manager") in edges
    assert ("editor", "manager") in edges
    assert ("__start__", "manager") in edges


def test_recursion_limit_scales_with_max_revisions(monkeypatch):
    monkeypatch.setattr(config, "MAX_REVISIONS", 4)
    assert recursion_limit() == 26


def test_router_stops_instead_of_re_reviewing_unchanged_article(monkeypatch):
    monkeypatch.setattr(config, "MAX_REVISIONS", 3)
    reviewed = _state(
        research="facts",
        article="draft",
        quality="good",
        feedback="ok",
        last_agent="reviewer",
        manager_decision=_decision("reviewer"),
    )
    # Regression: manager -> reviewer -> manager -> reviewer ... looped until
    # LangGraph raised GraphRecursionError.
    assert manager_router(reviewed) == END
    asks_writer = _state(
        research="facts",
        article="draft",
        quality="good",
        feedback="ok",
        last_agent="reviewer",
        manager_decision=_decision("writer"),
    )
    assert manager_router(asks_writer) == END
    asks_researcher = _state(
        research="facts",
        article="draft",
        quality="good",
        feedback="ok",
        last_agent="reviewer",
        manager_decision=_decision("researcher"),
    )
    assert manager_router(asks_researcher) == END
    # A revision still gets reviewed once; then the reviewer may not repeat.
    after_editor = _state(
        research="facts",
        article="revised",
        quality="poor",
        feedback="fix",
        revision_counter=1,
        last_agent="editor",
        manager_decision=_decision("reviewer"),
    )
    assert manager_router(after_editor) == "reviewer"


@pytest.mark.parametrize("stubborn_choice", ["reviewer", "writer", "researcher"])
def test_full_graph_terminates_when_manager_keeps_looping_after_review(
    monkeypatch, stubborn_choice
):
    monkeypatch.setattr(config, "MAX_REVISIONS", 3)
    executed = []

    def stub_manager(state):
        executed.append("manager")
        if not state["research"]:
            next_agent = "researcher"
        elif not state["article"]:
            next_agent = "writer"
        elif state["last_agent"] == "reviewer":
            next_agent = stubborn_choice
        else:
            next_agent = "reviewer"
        return {"manager_decision": _decision(next_agent)}

    def stub_researcher(state):
        executed.append("researcher")
        return {"research": "Fact: one", "last_agent": "researcher"}

    def stub_writer(state):
        executed.append("writer")
        return {"article": "draft", "last_agent": "writer"}

    def stub_reviewer(state):
        executed.append("reviewer")
        return {"quality": "good", "feedback": "Great", "last_agent": "reviewer"}

    def stub_editor(state):
        executed.append("editor")
        return {"article": "revised", "revision_counter": state["revision_counter"] + 1, "last_agent": "editor"}

    monkeypatch.setattr(graph_module, "manager", stub_manager)
    monkeypatch.setattr(graph_module, "researcher", stub_researcher)
    monkeypatch.setattr(graph_module, "writer", stub_writer)
    monkeypatch.setattr(graph_module, "reviewer", stub_reviewer)
    monkeypatch.setattr(graph_module, "editor", stub_editor)

    compiled = graph_module.build_graph()
    result = compiled.invoke(
        initial_state("Topic"), config={"recursion_limit": recursion_limit()}
    )
    assert executed == ["manager", "researcher", "manager", "writer", "manager", "reviewer", "manager"]
    assert result["quality"] == "good"
    assert result["article"] == "draft"


def test_full_graph_happy_path_with_stubbed_agents(monkeypatch):
    calls = []
    decisions = iter(
        [
            _decision("researcher", "no research yet"),
            _decision("writer", "research ready"),
            _decision("reviewer", "article needs review"),
            _decision("finish", "article approved"),
        ]
    )

    def stub_manager(state):
        calls.append("manager")
        return {"manager_decision": next(decisions), "last_agent": "manager"}

    def stub_researcher(state):
        calls.append("researcher")
        return {"research": "Fact: evs are quiet", "last_agent": "researcher"}

    def stub_writer(state):
        calls.append("writer")
        return {"article": "Final article body", "last_agent": "writer"}

    def stub_reviewer(state):
        calls.append("reviewer")
        return {"quality": "good", "feedback": "Great", "last_agent": "reviewer"}

    def stub_editor(state):
        calls.append("editor")
        return {"article": "revised", "revision_counter": state["revision_counter"] + 1}

    monkeypatch.setattr(graph_module, "manager", stub_manager)
    monkeypatch.setattr(graph_module, "researcher", stub_researcher)
    monkeypatch.setattr(graph_module, "writer", stub_writer)
    monkeypatch.setattr(graph_module, "reviewer", stub_reviewer)
    monkeypatch.setattr(graph_module, "editor", stub_editor)

    compiled = graph_module.build_graph()
    result = compiled.invoke(
        initial_state("Electric vehicles"),
        config={"recursion_limit": recursion_limit()},
    )

    assert calls == ["manager", "researcher", "manager", "writer", "manager", "reviewer", "manager"]
    assert result["quality"] == "good"
    assert result["article"] == "Final article body"
    assert result["research"] == "Fact: evs are quiet"
    assert result["revision_counter"] == 0


@pytest.mark.parametrize("max_revisions", [1, 2, 3])
def test_revision_loop_reviews_after_every_edit_and_stops_at_limit(monkeypatch, max_revisions):
    monkeypatch.setattr(config, "MAX_REVISIONS", max_revisions)
    executed = []

    def stub_manager(state):
        executed.append("manager")
        if not state["research"]:
            next_agent = "researcher"
        elif not state["article"]:
            next_agent = "writer"
        elif state["last_agent"] == "reviewer" and state["quality"] == "poor":
            next_agent = "editor"
        elif state["last_agent"] == "editor":
            # Deliberately try to re-run the editor to prove the router forces review.
            next_agent = "editor"
        else:
            next_agent = "reviewer"
        return {"manager_decision": _decision(next_agent)}

    def stub_researcher(state):
        executed.append("researcher")
        return {"research": "Fact: one", "last_agent": "researcher"}

    def stub_writer(state):
        executed.append("writer")
        return {"article": "draft v0", "last_agent": "writer"}

    def stub_reviewer(state):
        executed.append("reviewer")
        return {"quality": "poor", "feedback": "needs work", "last_agent": "reviewer"}

    def stub_editor(state):
        executed.append("editor")
        return {
            "article": f"draft v{state['revision_counter'] + 1}",
            "revision_counter": state["revision_counter"] + 1,
            "last_agent": "editor",
        }

    monkeypatch.setattr(graph_module, "manager", stub_manager)
    monkeypatch.setattr(graph_module, "researcher", stub_researcher)
    monkeypatch.setattr(graph_module, "writer", stub_writer)
    monkeypatch.setattr(graph_module, "reviewer", stub_reviewer)
    monkeypatch.setattr(graph_module, "editor", stub_editor)

    compiled = graph_module.build_graph()
    result = compiled.invoke(
        initial_state("Topic"), config={"recursion_limit": recursion_limit()}
    )

    assert result["revision_counter"] == max_revisions
    assert executed.count("editor") == max_revisions
    # Initial review + one review after every editor revision.
    assert executed.count("reviewer") == max_revisions + 1
    assert result["article"] == f"draft v{max_revisions}"
    # No editor ever runs immediately after another editor, and every editor
    # pass (including the final capped one) is followed by manager -> reviewer.
    for previous, current in zip(executed, executed[1:]):
        assert not (previous == "editor" and current == "editor")
    editor_positions = [i for i, name in enumerate(executed) if name == "editor"]
    assert len(editor_positions) == max_revisions
    for position in editor_positions:
        assert executed[position + 1 : position + 3] == ["manager", "reviewer"]


def test_real_agents_are_registered_by_default():
    graph = build_graph()
    nodes = graph.get_graph().nodes
    for name in ("manager", "researcher", "writer", "reviewer", "editor"):
        assert name in nodes
