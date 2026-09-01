from langchain_ollama import ChatOllama
from langchain.agents import create_agent


MODEL_NAME = 'qwen3:8b'
TEMPERATURE = 0


researcher_llm = ChatOllama(
    model= MODEL_NAME,
    temperature=TEMPERATURE
)

writer_llm = ChatOllama(
    model=MODEL_NAME,
    temperature=TEMPERATURE
)

researcher = create_agent(
    model=researcher_llm
)

writer = create_agent(
    model=writer_llm
)

researcher_response = researcher.invoke({
    "messages": [{
        "role": "user",
        "content": """
    You are a research assistant.

         Research the topic:
         "Electric Vehicles
    
         Give me 5 important facts that another writer
         can use to write an article.
         Response Format:
         Fact1: fact......
         Fact2: fact.....
"""
    }]
})


# researcher_response = researcher_llm.invoke(
#     """You are a research assistant.
    
#     Research the topic:
#     "Electric Vehicles
    
#     Give me 5 important facts that another writer
#     can use to write an article.

#     Response Format:
#     Fact1: fact......
#     Fact2: fact.....
#     """
# )

# print("RESEARCH:")
# print(researcher_response.content)

# writer_response = writer_llm.invoke(
#     f"""
#     You are a professional writer.

#     Write a short explanation about electric vehicles
#     using the research below.

#     RESEARCH:
#     Hello Writer
#     """
# )

# print("\nWRITER:")
# print(writer_response.content)

research = researcher_response["messages"][-1].content

writer_response = writer.invoke({
    "messages": [{
        "role": "user",
        "content": f"""
        You are a professional writer.
        write a short explanation about electric vehicles
        using the research below.

        RESEARCH:
        {research}"""
    }]
})

print("\nWRITER:")
print(writer_response["messages"][-1].content)