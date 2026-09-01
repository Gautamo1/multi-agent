"""Researcher agent - gathers information from the web."""

from datetime import datetime
from langchain.agents import create_agent
from models import State, ResearchResult
from config import llm
from tools import search_web, fetch_page
from prompts import RESEARCHER_SYSTEM_PROMPT, RESEARCH_PARSER_PROMPT
from logging_utils import log_agent


researcher_agent = create_agent(
    model=llm,
    tools=[search_web, fetch_page]
)

research_parser = llm.with_structured_output(ResearchResult)


def researcher(state: State) -> dict:
    """Research the topic and gather verified facts."""
    
    log_agent("researcher")
    
    # Get current time and date
    current_time = datetime.now()
    time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
    day_of_week = current_time.strftime("%A")
    
    # Generate researcher prompt
    researcher_prompt = RESEARCHER_SYSTEM_PROMPT.format(
        time_str=time_str,
        day_of_week=day_of_week
    )
    
    # Run researcher agent
    response = researcher_agent.invoke({
        "messages": [
            {
                "role": "system",
                "content": researcher_prompt
            },
            {
                "role": "user",
                "content": f"""
                Research the topic:
                {state["topic"]}
                
                Provide verified facts with sources.
                """
            }
        ]
    })
    
    # Log tool usage
    for message in response["messages"]:
        if hasattr(message, "tool_calls") and message.tool_calls:
            print("    🔧 Used tools to research the topic")
    
    research = response["messages"][-1].content
    
    # Parse research into structured facts
    parsed_research = research_parser.invoke([
        {
            "role": "system",
            "content": RESEARCH_PARSER_PROMPT
        },
        {
            "role": "user",
            "content": research
        }
    ])
    
    # Format research with sources
    formatted_research = "\n\n".join(
        f"Fact: {fact.fact}\n"
        f"Source: {fact.source}\n"
        f"URL: {fact.url}"
        for fact in parsed_research.facts
    )
    
    return {
        "research": formatted_research,
        "last_agent": "researcher"
    }
