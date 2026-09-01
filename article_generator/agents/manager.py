"""Manager agent - decides which agent should work next."""

from models import State, ManagerDecision
from config import manager_llm
from prompts import MANAGER_SYSTEM_PROMPT
from logging_utils import log_agent, log_manager_decision


def manager(state: State) -> dict:
    """Decide which agent should work next based on workflow state."""
    
    log_agent("manager")
    
    decision = manager_llm.invoke([
        {
            "role": "system",
            "content": MANAGER_SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": f"""
            Current workflow state:

            Topic:
            {state["topic"]}

            Research:
            {state["research"]}

            Article:
            {state["article"]}

            Quality:
            {state["quality"]}

            Feedback:
            {state["feedback"]}

            Revision count:
            {state["revision_counter"]}
            """
        }
    ])
    
    log_manager_decision(decision)
    
    return {
        "manager_decision": decision
    }
