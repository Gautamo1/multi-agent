"""LangGraph workflow definition for the multi-agent article generator."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from . import config
from .agents.editor import editor
from .agents.manager import manager
from .agents.researcher import researcher
from .agents.reviewer import reviewer
from .agents.writer import writer
from .models import State

VALID_NEXT_AGENTS = frozenset({"researcher", "writer", "reviewer", "editor"})


def manager_router(state: State) -> str:
    """Route to the next agent based on the manager's decision.

    Safeguards:
    - After an editor pass the reviewer always runs next (even if the revision
      cap was just reached), so every revised article is evaluated and the
      editor can never run twice in a row.
    - Stop once ``config.MAX_REVISIONS`` editor passes have run and been
      reviewed (constant read at call time, not duplicated as a literal).
    - Stop when the manager produced no decision.
    - Sending work back to an agent whose required input is missing ends the
      run instead of letting an agent crash.
    - Stop instead of re-running the reviewer (or routing writer -> reviewer)
      when nothing changed since the last review, which previously looped
      until LangGraph raised ``GraphRecursionError``.
    """
    if state.get("last_agent") == "editor":
        return "reviewer" if state.get("article") else END

    if state.get("revision_counter", 0) >= config.MAX_REVISIONS:
        return END

    decision = state.get("manager_decision")
    if decision is None:
        return END

    next_agent = decision.next_agent
    if next_agent == "finish":
        return END

    if next_agent not in VALID_NEXT_AGENTS:
        return END

    last_agent = state.get("last_agent")

    if next_agent == "editor":
        if (
            state.get("quality") != "poor"
            or not state.get("feedback")
            or not state.get("article")
        ):
            return END
        return "editor"

    if next_agent == "reviewer":
        # Never run the reviewer twice in a row without an intervening edit.
        if not state.get("article") or last_agent == "reviewer":
            return END
        return "reviewer"

    if next_agent == "writer":
        if not state.get("research"):
            return END
        if state.get("article"):
            # Do not rewrite an existing article; send it for review, unless
            # it was just reviewed (asking for a writer again would loop).
            if last_agent == "reviewer":
                return END
            return "reviewer"
        return "writer"

    if next_agent == "researcher":
        if state.get("research"):
            # Research already exists; move forward instead of re-researching.
            return "writer" if not state.get("article") else END
        return "researcher"

    return END


def build_graph():
    """Build and compile the workflow graph."""
    graph_builder = StateGraph(State)

    # Add all nodes
    graph_builder.add_node("manager", manager)
    graph_builder.add_node("researcher", researcher)
    graph_builder.add_node("writer", writer)
    graph_builder.add_node("reviewer", reviewer)
    graph_builder.add_node("editor", editor)

    # Every worker returns to the manager for the next routing decision.
    graph_builder.add_edge(START, "manager")
    graph_builder.add_edge("researcher", "manager")
    graph_builder.add_edge("writer", "manager")
    graph_builder.add_edge("reviewer", "manager")
    graph_builder.add_edge("editor", "manager")

    # Router from manager to next agent (or END)
    graph_builder.add_conditional_edges(
        "manager",
        manager_router,
        {
            "researcher": "researcher",
            "writer": "writer",
            "reviewer": "reviewer",
            "editor": "editor",
            END: END,
        },
    )

    return graph_builder.compile()


def initial_state(topic: str) -> dict:
    """Return a complete initial workflow state for ``topic``."""
    return {
        "topic": topic,
        "research": "",
        "article": "",
        "quality": "",
        "feedback": "",
        "revision_counter": 0,
        "manager_decision": None,
        "last_agent": "",
    }


def recursion_limit() -> int:
    """LangGraph recursion limit large enough for the bounded workflow.

    Worst case: manager + initial research/write/review + per revision
    (editor, manager, forced reviewer, manager) plus the final manager step.
    """
    return 4 * config.MAX_REVISIONS + 10


# Default graph instance imported by ``article_generator`` and ``lesson_04``.
graph = build_graph()
