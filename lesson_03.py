from typing import TypedDict

from langchain_ollama import ChatOllama
from langchain.agents import create_agent

from langgraph.graph import StateGraph, START, END

llm = ChatOllama(
    model="qwen3:8b",
    temperature=0
)

researcher_agent = create_agent(
    model=llm
)
writer_agent = create_agent(
    model=llm
)
editor_agent = create_agent(
    model=llm
)


class State(TypedDict):
    topic: str
    research: str
    article: str
    edited_article: str

def researcher(state: State):
    print("Researcher Agent running...")

    response = researcher_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": f"""
                You are a research assistant.

                Research the topic:
                {state["topic"]}

                Give me 5 important facts that another
                writer can use to write an article.

                Format:
                Fact 1: ...
                Fact 2: ...
                Fact 3: ...
                Fact 4: ...
                Fact 5: ...
                """
            }
        ]
    })

    research = response["messages"][-1].content

    return {
        "research": research
    }

def writer(state: State):
    print("Writer is running...")

    response = writer_agent.invoke({
        "messages":[{
            "role": "user",
            "content": f"you are a writer assistant. Write an article on {state['topic']} Use the below given Research to write the article. Research: {state['research']}"
        }]
    })

    article = response['messages'][-1].content

    return {
        "article": article
    }

def editor(state: State):
    print("editor is running...")

    response = editor_agent.invoke({
        "messages":[{
            "role": "user",
            "content": f"You are an editor assistant.\
                Rewrite the below given article.\
                article:\
                {state['article']}"
        }]
    })

    edited_article = response['messages'][-1].content

    return {
        "edited_article": edited_article
    }


# This graph uses the State structure we defined.
graph_builder = StateGraph(State)

graph_builder.add_node("researcher", researcher)
graph_builder.add_node("writer", writer)
graph_builder.add_node("editor", editor)

graph_builder.add_edge(START, "researcher")
graph_builder.add_edge("researcher", "writer")
graph_builder.add_edge("writer", "editor")
graph_builder.add_edge("editor", END)

graph = graph_builder.compile()

result = graph.invoke({
    "topic": "Electric Vehicles",
    "research": "",
    "article": "",
    "edited_article": ""
})

print(result)