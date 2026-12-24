"""Editor agent - revises articles based on reviewer feedback."""

from __future__ import annotations

from langchain.agents import create_agent

from ..config import llm
from ..logging_utils import log_agent
from ..models import State
from ..prompts import EDITOR_SYSTEM_PROMPT

editor_agent = create_agent(model=llm)


def editor(state: State) -> dict:
    """Revise an article based on reviewer feedback."""
    log_agent("editor")

    editor_prompt = EDITOR_SYSTEM_PROMPT.format(feedback=state["feedback"])

    response = editor_agent.invoke(
        {
            "messages": [
                {"role": "system", "content": editor_prompt},
                {
                    "role": "user",
                    "content": f"""
                ARTICLE:
                {state["article"]}

                REVIEWER FEEDBACK:
                {state["feedback"]}
                """,
                },
            ]
        }
    )

    article = response["messages"][-1].content

    return {
        "article": article,
        "revision_counter": state["revision_counter"] + 1,
        "last_agent": "editor",
    }
