"""Manager agent - decides which agent should work next."""

from __future__ import annotations

from .. import config
from ..config import manager_llm
from ..logging_utils import log_agent, log_manager_decision
from ..models import State
from ..prompts import MANAGER_SYSTEM_PROMPT


def manager(state: State) -> dict:
    """Decide which agent should work next based on workflow state."""
    log_agent("manager")

    system_prompt = MANAGER_SYSTEM_PROMPT.format(max_revisions=config.MAX_REVISIONS)
    decision = manager_llm.invoke(
        [
            {"role": "system", "content": system_prompt},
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

            Last agent:
            {state.get("last_agent", "")}
            """,
            },
        ]
    )

    log_manager_decision(decision)

    return {"manager_decision": decision}
