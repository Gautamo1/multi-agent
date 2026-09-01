"""Logging utilities for the article generator system."""


def log_agent(agent: str):
    """Log that an agent is starting."""
    print(f"\n[{agent.upper()}]")


def log_manager_decision(decision):
    """Log the manager's routing decision."""
    print(f"    Decision: {decision.next_agent}")
    print(f"    Reason: {decision.reason}")


def log_tool_usage(tool_call):
    """Log tool usage by an agent."""
    print(f"    🔧 Tool: {tool_call['name']}")
    print(f"       Args: {tool_call['args']}")
