"""Run the article generation workflow interactively.

Usage (from the repository root)::

    python -m article_generator.lesson_04
    python -m article_generator
"""

from __future__ import annotations

from langgraph.errors import GraphRecursionError

from . import config
from .graph import graph, initial_state, recursion_limit


def main(input_fn=input, print_fn=print) -> dict | None:
    """Run the article generation workflow and return the final state."""
    print_fn("=== Article Generator System ===\n")

    topic = input_fn("Enter the topic of the article: ").strip()

    if not topic:
        print_fn("Error: Topic cannot be empty.")
        return None

    print_fn(f"\nGenerating article about: {topic}\n")
    print_fn("-" * 50)

    state = initial_state(topic)

    try:
        result = graph.invoke(
            state,
            config={"recursion_limit": recursion_limit()},
        )
    except GraphRecursionError:
        # Defensive: the router is bounded, but never dump a raw traceback if
        # a custom/overridden graph still exceeds its recursion limit.
        print_fn(
            "Error: the workflow stopped early after reaching its step limit. "
            "Check the workflow routing or try again with a larger MAX_REVISIONS."
        )
        return None

    print_fn("-" * 50)
    print_fn("\n=== Results ===\n")
    print_fn(f"Model: {config.OLLAMA_MODEL}")
    print_fn(f"Final Quality: {result.get('quality', '')}")
    print_fn(f"Total Revisions: {result.get('revision_counter', 0)}")
    print_fn("\n=== Article ===\n")
    print_fn(result.get("article", ""))

    if result.get("feedback"):
        print_fn(f"\n=== Feedback ===\n{result['feedback']}")
    return result


if __name__ == "__main__":
    main()
