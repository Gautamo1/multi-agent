"""Main entry point for the article generator system."""

from graph import graph


def main():
    """Run the article generation workflow."""
    
    print("=== Article Generator System ===\n")
    
    topic = input("Enter the topic of the article: ").strip()
    
    if not topic:
        print("Error: Topic cannot be empty.")
        return
    
    print(f"\nGenerating article about: {topic}\n")
    print("-" * 50)
    
    # Initialize workflow state
    initial_state = {
        "topic": topic,
        "research": "",
        "article": "",
        "quality": "",
        "feedback": "",
        "revision_counter": 0,
        "manager_decision": None
    }
    
    # Run the workflow
    result = graph.invoke(initial_state)
    
    print("-" * 50)
    print("\n=== Results ===\n")
    print(f"Final Quality: {result['quality']}")
    print(f"Total Revisions: {result['revision_counter']}")
    print("\n=== Article ===\n")
    print(result['article'])
    
    if result['feedback']:
        print(f"\n=== Feedback ===\n{result['feedback']}")


if __name__ == "__main__":
    main()
