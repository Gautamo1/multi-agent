"""Optional experiment: stream an Ollama agent that uses a Python REPL tool.

Requires extra packages not in ``requirements.txt``::

    pip install langchain-experimental

Run from the repository root::

    python examples/experiment.py

The model can be overridden with ``OLLAMA_MODEL`` (default ``qwen3:8b``) and
the server with ``OLLAMA_BASE_URL``. Phase 2 did not run this example against a
live Ollama server.
"""

from __future__ import annotations

import asyncio
import os
import sys

from langchain.agents import create_agent
from langchain_ollama import ChatOllama


async def main() -> int:
    try:
        from langchain_experimental.tools.python.tool import PythonREPLTool
    except ImportError:
        print(
            "This optional example requires `pip install langchain-experimental`.",
            file=sys.stderr,
        )
        return 1

    model = os.getenv("OLLAMA_MODEL", "").strip() or "qwen3:8b"
    if model.startswith(("http://", "https://")):
        print("OLLAMA_MODEL must be a local model name, not a URL.", file=sys.stderr)
        return 1

    llm_kwargs = {"model": model, "temperature": 0, "reasoning": True}
    base_url = os.getenv("OLLAMA_BASE_URL", "").strip()
    if base_url:
        llm_kwargs["base_url"] = base_url
    llm = ChatOllama(**llm_kwargs)

    tools = [PythonREPLTool()]
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are an AI assistant with a Python workspace. "
            "Use your tool to calculate answers."
        ),
    )

    query = "Find the sum of all prime numbers between 20 and 60 using Python."
    print("--- Starting Agent Execution ---")

    async for event in agent.astream_events(
        {"messages": [("user", query)]}, version="v2"
    ):
        kind = event["event"]

        if kind == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            if hasattr(chunk, "additional_kwargs") and "reasoning_content" in chunk.additional_kwargs:
                thinking_token = chunk.additional_kwargs["reasoning_content"]
                if thinking_token:
                    print(f"\033[90m{thinking_token}\033[0m", end="", flush=True)
            elif chunk.content:
                print(chunk.content, end="", flush=True)

        elif kind == "on_tool_start":
            print(f"\n\n\033[93m[Tool Action] Executing: {event['name']}\033[0m\n")

        elif kind == "on_tool_end":
            print(f"\033[92m[Workspace Output]: {event['data'].get('output')}\033[0m\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
