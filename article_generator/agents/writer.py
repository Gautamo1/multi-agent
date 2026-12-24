"""Writer agent - creates articles based on research."""

from __future__ import annotations

from langchain.agents import create_agent

from ..config import llm
from ..logging_utils import log_agent
from ..models import State
from ..prompts import WRITER_SYSTEM_PROMPT

writer_agent = create_agent(model=llm)


def writer(state: State) -> dict:
    """Write an article based on research."""
    log_agent("writer")

    response = writer_agent.invoke(
        {
            "messages": [
                {"role": "system", "content": WRITER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"""
                Write an article about:

                {state["topic"]}

                Use this research:

                {state["research"]}
                """,
                },
            ]
        }
    )

    article = response["messages"][-1].content

    return {"article": article, "last_agent": "writer"}
