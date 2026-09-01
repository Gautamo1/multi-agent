"""Configuration and initialization for the article generator system."""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from pydantic import BaseModel

load_dotenv()

# Initialize LLM
llm = ChatOllama(
    model="https://huggingface.co/unsloth/GLM-4.5-Air-GGUF",
    temperature=0,
    num_ctx=32768
)

# LLM instances with structured outputs
from models import ManagerDecision, Review

manager_llm = llm.with_structured_output(ManagerDecision)
reviewer_llm = llm.with_structured_output(Review)

# API Keys
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

# Constants
MAX_REVISIONS = 3
MAX_RESEARCH_WORDS = 12000
MAX_SEARCH_RESULTS = 5
