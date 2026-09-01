"""Graph construction for the multi-agent article writing workflow."""

from langgraph.graph import StateGraph, START, END
from models import State
from agents.manager import manager
from agents.researcher import researcher
from agents.writer import writer
from agents.editor import editor
from agents.reviewer import reviewer
from config import MAX_REVISIONS


def manager_router(state: State) -> str:
    """Route to the next agent based on manager's decision."""
    
    # Safeguard: Stop if max revisions reached
    if state["revision_counter"] >= 3:
        print(f"⚠️  Max revisions (3) reached - terminating")
        return END
    
    if state.get("manager_decision") is None:
        return END
    
    return state["manager_decision"].next_agent


def build_graph() -> object:
    """Build and compile the workflow graph."""
    
    graph_builder = StateGraph(State)
    
    # Add all nodes
    graph_builder.add_node("manager", manager)
    graph_builder.add_node("researcher", researcher)
    graph_builder.add_node("writer", writer)
    graph_builder.add_node("reviewer", reviewer)
    graph_builder.add_node("editor", editor)
    
    # Add edges
    graph_builder.add_edge(START, "manager")
    graph_builder.add_edge("researcher", "manager")
    graph_builder.add_edge("writer", "manager")
    graph_builder.add_edge("editor", "manager")
    
    # Router from manager to next agent
    graph_builder.add_conditional_edges(
        "manager",
        manager_router,
        {
            "researcher": "researcher",
            "writer": "writer",
            "reviewer": "reviewer",
            "editor": "editor",
            "finish": END
        }
    )
    
    return graph_builder.compile()


# Create the graph instance
graph = build_graph()
