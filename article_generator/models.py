"""Data models for the article generator system."""

from typing import TypedDict, Literal
from pydantic import BaseModel


class ManagerDecision(BaseModel):
    """Manager's decision on which agent should work next."""
    next_agent: Literal[
        "researcher",
        "writer",
        "reviewer",
        "editor",
        "finish"
    ]
    reason: str


class Review(BaseModel):
    """Article review result."""
    quality: Literal["good", "poor"]
    feedback: str


class ResearchFact(BaseModel):
    """A single fact from research."""
    fact: str
    source: str
    url: str


class ResearchResult(BaseModel):
    """Parsed research results."""
    facts: list[ResearchFact]


class State(TypedDict):
    """Workflow state shared across all agents."""
    topic: str
    research: str
    article: str
    quality: str
    feedback: str
    revision_counter: int
    manager_decision: ManagerDecision | None
    last_agent: str
