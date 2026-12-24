"""Researcher agent - gathers information from the web."""

from __future__ import annotations

from datetime import datetime

from langchain.agents import create_agent

from ..config import llm
from ..logging_utils import log_agent, log_tool_usage
from ..models import ResearchResult, State
from ..prompts import RESEARCHER_SYSTEM_PROMPT, RESEARCH_PARSER_PROMPT
from ..tools import fetch_page, search_web

researcher_agent = create_agent(model=llm, tools=[search_web, fetch_page])

research_parser = llm.with_structured_output(ResearchResult)


def researcher(state: State) -> dict:
    """Research the topic and gather verified facts."""
    log_agent("researcher")

    current_time = datetime.now()
    time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
    day_of_week = current_time.strftime("%A")

    researcher_prompt = RESEARCHER_SYSTEM_PROMPT.format(
        time_str=time_str,
        day_of_week=day_of_week,
    )

    response = researcher_agent.invoke(
        {
            "messages": [
                {"role": "system", "content": researcher_prompt},
                {
                    "role": "user",
                    "content": f"""
                Research the topic:
                {state["topic"]}

                Provide verified facts with sources.
                """,
                },
            ]
        }
    )

    for message in response["messages"]:
        for tool_call in getattr(message, "tool_calls", None) or []:
            if isinstance(tool_call, dict):
                log_tool_usage(tool_call)

    research = response["messages"][-1].content

    parsed_research = research_parser.invoke(
        [
            {"role": "system", "content": RESEARCH_PARSER_PROMPT},
            {"role": "user", "content": research},
        ]
    )

    formatted_research = "\n\n".join(
        f"Fact: {fact.fact}\nSource: {fact.source}\nURL: {fact.url}"
        for fact in parsed_research.facts
    )

    return {"research": formatted_research, "last_agent": "researcher"}
