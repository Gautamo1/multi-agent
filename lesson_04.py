import os
import requests
import time
from datetime import datetime
from dotenv import load_dotenv
from typing import TypedDict, Literal
from pydantic import BaseModel

from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool

from langgraph.graph import StateGraph, START, END

load_dotenv()


llm = ChatOllama(
    model="https://huggingface.co/unsloth/GLM-4.5-Air-GGUF",
    temperature=0,
    num_ctx=32768
)

class ManagerDecision(BaseModel):
    next_agent: Literal[
        "researcher",
        "writer",
        "reviewer",
        "editor",
        "finish"
    ]
    reason: str

manager_llm = llm.with_structured_output(ManagerDecision)



@tool
def search_web(query: str) -> str:
    """Search the web for current information about a topic."""

    api_key = os.getenv("SERPER_API_KEY")

    response = requests.post(
        "https://google.serper.dev/search",
        headers={
            "X-API-KEY": api_key,
            "Content-Type": "application/json"
        },
        json={
            "q": query
        }
    )

    response.raise_for_status()

    data = response.json()

    results = []

    for result in data.get("organic", [])[:5]:
        results.append(
            f"""
            Title: {result.get('title')}
            URL: {result.get('link')}
            Snippet: {result.get('snippet')}
            """
        )

    return "\n".join(results) 

@tool
def fetch_page(url: str) -> str:
    """Fetch and extract readable text from a web page."""

    try:
        response = requests.get(
            url,
            timeout=10,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        response.raise_for_status()

        from bs4 import BeautifulSoup

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove things that aren't useful to the researcher
        for element in soup(["script", "style", "nav", "footer"]):
            element.decompose()

        text = soup.get_text(separator=" ", strip=True)

        # Prevent enormous pages from being sent to Qwen
        return text[:12000]

    except Exception as e:
        return f"Error fetching page: {e}"

researcher_agent = create_agent(
    model=llm,
    tools=[search_web, fetch_page]
)
writer_agent = create_agent(
    model=llm
)
editor_agent = create_agent(
    model=llm
)
# reviewer_agent = create_agent(
#     model=llm
# )



class Review(BaseModel):
    quality: Literal["good", "poor"]
    feedback: str

reviewer_llm = llm.with_structured_output(Review)

class State(TypedDict):
    topic: str
    research: str
    article: str
    quality: str
    feedback: str
    revision_counter: int

class ResearchFact(BaseModel):
    fact: str
    source: str
    url: str

class ResearchResult(BaseModel):
    facts: list[ResearchFact]

research_parser = llm.with_structured_output(ResearchResult)

def manager(state: State):
    print("Manager is running...")

    response = manager_llm.invoke([
        {
            "role": "system",
            "content": """
            You are the manager of a multi-agent article-writing system.

            Available agents:

            researcher:
            Research the topic and gather information.

            writer:
            Write an article using the available research.

            reviewer:
            Evaluate the article.

            editor:
            Revise the article using reviewer feedback.

            finish:
            End the workflow when the article is approved.

            Examine the current workflow state and decide which agent
            should work next.

            RULES:
            Never select editor if revision_count is 3 or greater.
            If the maximum revision count has been reached, select finish.
            """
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

    print("Manager decision:", response)

    return response

def researcher(state: State):
    print("Researcher Agent running...")
    
    # Get current time and date
    current_time = datetime.now()
    time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
    day_of_week = current_time.strftime("%A")

    response = researcher_agent.invoke({
        "messages": [
            {
                "role": "system",
                "content": f"""
                You are a research assistant.
                
                CURRENT TIME: {time_str} ({day_of_week})
                
                Important: You have access to the current date and time. Use this information when researching topics that are time-sensitive or time-dependent.

                Your job is to gather reliable information from the web
                before producing research for another agent.

                You have two tools:

                1. search_web
                   Use this to discover relevant sources and candidate pages.
                   When researching time-sensitive topics, search for "current" or "latest" information.
            
                2. fetch_page
                   Use this to read the full content of the most relevant pages.
            
                Mandatory workflow:
                - Start with search_web to find relevant sources.
                - For time-sensitive topics, include "current" or "latest" in your search queries.
                - Then use fetch_page on the most promising URLs before writing conclusions.
                - Do not rely only on search-result snippets or metadata.
                - Read the actual page content to verify claims.
                - Cross-check important claims when possible.
                - Produce 5 concise facts supported by the fetched sources.
                - Include the source URL with each fact.
                - If search results are weak, do another search before finalizing.
                Source selection:

                Prefer sources in this order:

                1. Government agencies and official institutions
                2. International organizations
                3. Peer-reviewed academic research
                4. Established research organizations
                5. Reputable industry organizations
                6. Company sources for company-specific information
                7. General reference sites such as Wikipedia only when stronger sources are unavailable

                When multiple relevant sources are available, choose the highest-priority credible source rather than simply choosing the first search result.

                Do not describe a source as "the most authoritative" unless you have
                actually compared it with the available alternatives.
                """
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

    for message in response["messages"]:
        if hasattr(message, "tool_calls") and message.tool_calls:
            print("🔧 Researcher used:")
            for tool_call in message.tool_calls:
                print(tool_call)

    research = response["messages"][-1].content

    parsed_research = research_parser.invoke([
        {
            "role": "system",
            "content": """
            Parse the research into exactly 5 facts.

            For each fact extract:
            - fact
            - source
            - url

            Do not invent information.
            """
        },
        {
            "role": "user",
            "content": research
        }
    ])
    
    formatted_research = "\n\n".join(
        f"Fact: {fact.fact}\n"
        f"Source: {fact.source}\n"
        f"URL: {fact.url}"
        for fact in parsed_research.facts
    )
    return {
        "research": formatted_research
    }

def writer(state: State):
    print("Writer is running...")
                # Write clear, accurate, well-structured articles.
                # Use the research provided by the user.
    response = writer_agent.invoke({
        "messages": [
            {
                "role": "system",
                "content": """
                You are a professional article writer.

                REQUIREMENTS:
                1. Write clear, well-structured articles with 3-4 paragraphs
                2. Use the research provided—every fact must be supported
                3. Structure: Introduction (hook + topic overview) → Body (detailed facts with context) → Conclusion (summary)
                4. Use simple, precise language. Avoid jargon.
                5. Ensure logical flow between sentences and paragraphs
                6. Grammar and spelling must be perfect

                Output ONLY the article text, no extra commentary.
                """
            },
            {
                "role": "user",
                "content": f"""
                Write an article about:

                {state["topic"]}

                Use this research:

                {state["research"]}
                """
            }
        ]
    })

    article = response['messages'][-1].content

    return {
        "article": article
    }

def editor(state: State):
    print("editor is running...")

    response = editor_agent.invoke({
        "messages": [
            {
                "role": "system",
                "content": f"""
                You are an expert editor with deep subject matter knowledge.

                REVISION INSTRUCTIONS:
                1. Review the article against this feedback: {state["feedback"]}
                2. Fix identified issues while preserving accurate information
                3. Improve clarity, structure, and flow
                4. Check grammar, spelling, and punctuation
                5. Ensure all facts remain accurate and properly supported
                6. Make the article more engaging and professional

                Output ONLY the revised article text.
                """
            },
            {
                "role": "user",
                "content": f"""
                ARTICLE:
                {state["article"]}

                REVIEWER FEEDBACK:
                {state["feedback"]}
                """
            }
        ]
    })
    

    article = response['messages'][-1].content

    return {
        "article": article,
        "revision_counter": state['revision_counter'] + 1
    }

def reviewer(state: State):
    print("Reviewer is running...")

    response = reviewer_llm.invoke(
        [
            {
            "role": "system",
            "content": """
            You are an extremely strict and meticulous article reviewer.

            EVALUATION CRITERIA (ALL MUST BE MET FOR "good"):
            1. CLARITY: Every sentence must be clear, concise, and understandable without ambiguity.
            2. STRUCTURE: Must have proper introduction, body with logical flow, and conclusion.
            3. ACCURACY: All facts must be factually correct and verifiable. Flag contradictions immediately.
            4. GRAMMAR: Zero grammatical errors, typos, or spelling mistakes allowed.
            5. RELEVANCE: Content must directly relate to the topic. No irrelevant information.
            6. COMPLETENESS: Should cover the topic comprehensively with sufficient detail.
            7. COHERENCE: Paragraphs and sentences must connect logically. No random jumps.
            8. TONE: Professional and consistent tone throughout. No confusing jargon or poor word choice.

            REJECTION CRITERIA (Mark as "poor" if ANY apply):
            - Contradictory statements
            - Factual inaccuracies
            - Poor grammar or spelling errors
            - Vague or unclear explanations
            - Irrelevant information included
            - Lack of structure or organization
            - Run-on sentences or poor punctuation
            - Insufficient detail or incomplete coverage
            - Confusing or inconsistent tone

            Your output must follow this exact format:
            Rating: [Insert only "good" or "poor"]
            Feedback: [Be specific about which criteria failed, under 25 words]
            """
        },
        {
            "role": "user",
            "content": f"""
            Review this article:
            
            ARTICLE:
            {state['article']}
            """
        }
        ]
    )

    return {
        "quality": response.quality,
        "feedback": response.feedback
    }


def decide_next_step(state: State):
    if state['quality'] == "good":
        return END
    
    if state['revision_counter'] >= 3:
        return END

    return "editor"

def manager_router(state: State):
    decision = manager(state)

    return decision.next_agent

# This graph uses the State structure we defined.
graph_builder = StateGraph(State)

graph_builder.add_node("manager", manager)
graph_builder.add_node("researcher", researcher)
graph_builder.add_node("writer", writer)
graph_builder.add_node("reviewer", reviewer)
graph_builder.add_node("editor", editor)


graph_builder.add_edge(START, "manager")
graph_builder.add_edge("researcher", "manager")
graph_builder.add_edge("writer", "manager")
graph_builder.add_edge("editor", "manager")
graph_builder.add_conditional_edges(
    "manager",
    manager_router,
    {
        "researcher": "researcher",
        "writer": "writer",
        "reviewer": "reviewer",
        "editor": "editor",
        "finish": END
    }
)

graph = graph_builder.compile()

topic = str(input("Enter the topic of the article: "))

result = graph.invoke({
    "topic": topic,
    "research": "",
    "article": "",
    "quality": "",
    "feedback": "",
    "revision_counter": 0,
})

# print(result)
# print(result['article'])
# print(result['quality'])
# print(result['feedback'])
# print(result['revision_counter'])
# print(result['research'])
