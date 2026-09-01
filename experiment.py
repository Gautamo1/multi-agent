import asyncio
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_experimental.tools.python.tool import PythonREPLTool

async def main():
    # 1. Initialize your model
    llm = ChatOllama(
        model="qwen3:8b", 
        temperature=0,
        reasoning=True # Keeps streaming <think> tokens clean
    )

    # 2. Provide the workspace tool
    tools = [PythonREPLTool()]

    # 3. Use the modern unified builder (Replaces agent + executor)
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="You are an AI assistant with a Python workspace. Use your tool to calculate answers."
    )

    query = "Find the sum of all prime numbers between 20 and 60 using Python."
    print("--- Starting Agent Execution ---")
    
    # 4. Stream tokens cleanly using the updated structure
    async for event in agent.astream_events({"messages": [("user", query)]}, version="v2"):
        kind = event["event"]
        
        if kind == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            
            # Print streaming thought tokens
            if hasattr(chunk, 'additional_kwargs') and "reasoning_content" in chunk.additional_kwargs:
                thinking_token = chunk.additional_kwargs["reasoning_content"]
                if thinking_token:
                    print(f"\033[90m{thinking_token}\033[0m", end="", flush=True)
            
            # Print output content tokens
            elif chunk.content:
                print(chunk.content, end="", flush=True)

        elif kind == "on_tool_start":
            print(f"\n\n\033[93m[Tool Action] Executing: {event['name']}\033[0m\n")
            
        elif kind == "on_tool_end":
            print(f"\033[92m[Workspace Output]: {event['data'].get('output')}\033[0m\n")

if __name__ == "__main__":
    asyncio.run(main())
