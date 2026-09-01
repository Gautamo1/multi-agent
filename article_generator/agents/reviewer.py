"""Reviewer agent - evaluates articles for quality."""

from models import State, Review
from config import reviewer_llm
from prompts import REVIEWER_SYSTEM_PROMPT
from logging_utils import log_agent


def reviewer(state: State) -> dict:
    """Review an article and provide quality feedback."""
    
    log_agent("reviewer")
    
    response = reviewer_llm.invoke([
        {
            "role": "system",
            "content": REVIEWER_SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": f"""
            Review this article:
            
            ARTICLE:
            {state['article']}
            """
        }
    ])
    
    return {
        "quality": response.quality,
        "feedback": response.feedback,
        "last_agent": "reviewer"
    }
