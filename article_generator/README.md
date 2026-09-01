# Article Generator - Multi-Agent System

A multi-agent system for researching, writing, reviewing, and improving articles using LangChain and LangGraph.

## Project Structure

```text
article_generator/
├── __init__.py
├── config.py              # LLM configuration and project settings
├── models.py              # Pydantic models and state definitions
├── tools.py               # Web search and page fetching tools
├── prompts.py             # Prompts used by the agents
├── logging_utils.py       # Logging helpers
├── graph.py               # LangGraph workflow
├── lesson_04.py           # Main entry point
└── agents/
    ├── __init__.py
    ├── manager.py         # Decides which agent should run next
    ├── researcher.py      # Collects information and sources
    ├── writer.py          # Writes the article
    ├── editor.py          # Revises the article
    └── reviewer.py        # Reviews the article
```

## How the Workflow Works

The system uses several agents, with the manager controlling the order in which they run.

```text
START
  |
  v
MANAGER
  |
  +-- RESEARCHER  (topic exists and no research is available)
  |
  +-- WRITER      (research exists and no article has been written)
  |
  +-- REVIEWER    (article exists and has not been reviewed)
  |
  +-- EDITOR      (article has poor quality and reviewer feedback exists)
  |
  +-- FINISH      (quality is good or revision limit is reached)
```

The basic flow is:

1. The researcher collects information about the topic.
2. The writer uses that research to create an article.
3. The reviewer checks the article and gives it a quality rating.
4. If the article needs work, the editor revises it using the review feedback.
5. The revised article is sent back to the reviewer.
6. The process continues until the article is approved or the revision limit is reached.

One important rule is that an article must be reviewed after every editor pass. The manager cannot send the article directly from the editor back to the editor.

## Main Features

### Separate Agents

Each part of the process has its own agent. This makes the code easier to maintain and also makes individual agents easier to reuse or replace.

### Stored Manager Decisions

The manager's decision is stored in the graph state. This prevents the same decision from being calculated and executed more than once during a workflow cycle.

### Revision Limit

The workflow has a hard revision limit. By default, the editor can run a maximum of three times. This prevents the graph from getting stuck in an endless review and editing loop.

### Structured Output

Pydantic models are used for things such as manager decisions, reviews, and research facts. This keeps the data returned by the LLMs in a predictable format.

### Centralized Prompts

All agent prompts are kept in `prompts.py`. This makes it easier to change the behavior of an agent without having to search through multiple files.

### Web Research

The researcher can use search and page-fetching tools to collect information and sources for the article.

### Input Checks

Agents only run when the information they need is available. For example, the writer should not run before research has been collected.

### Logging

All agents use the same logging functions so that the workflow is easier to follow while the program is running.

## Example Output

A typical run might look like this:

```text
=== Article Generator System ===

Enter the topic of the article: Climate change effects

Generating article about: Climate change effects

--------------------------------------------------

[MANAGER]
    Decision: researcher
    Reason: No research exists yet, must gather facts

[RESEARCHER]

[MANAGER]
    Decision: writer
    Reason: Research is complete, so the article can be written

[WRITER]

[MANAGER]
    Decision: reviewer
    Reason: The article has been written and needs to be reviewed

[REVIEWER]

[MANAGER]
    Decision: finish
    Reason: Article quality is good

--------------------------------------------------

=== Results ===

Final Quality: good
Total Revisions: 0

=== Article ===

Climate change affects global temperatures...
```

## Configuration

Most of the basic settings can be changed in `config.py`.

For example:

```python
MAX_REVISIONS = 3
MAX_RESEARCH_WORDS = 12000
MAX_SEARCH_RESULTS = 5
```

The configuration file is also where the LLM and other project settings can be adjusted.

If web search is being used, make sure the required API key is available in the `.env` file.

For example:

```text
SERPER_API_KEY=your_api_key
```

## State and Data Models

The workflow state is defined using a `TypedDict`.

The main fields are:

* `topic` - The topic the article should be about.
* `research` - Research collected by the researcher.
* `article` - The current article draft.
* `quality` - The review result, either `"good"` or `"poor"`.
* `feedback` - Feedback from the reviewer.
* `revision_counter` - Number of times the editor has revised the article.
* `manager_decision` - The manager's current routing decision.
* `last_agent` - The agent that ran most recently.

### ManagerDecision

The manager returns a structured decision containing:

* `next_agent` - The agent that should run next.
* `reason` - The reason for choosing that agent.

Possible values for `next_agent` are:

```text
researcher
writer
reviewer
editor
finish
```

### Review

The reviewer returns:

* `quality` - Either `"good"` or `"poor"`.
* `feedback` - A short explanation of what needs to be improved.

The feedback is limited to 25 words.

### ResearchFact

Each research result contains:

* `fact` - The information found during research.
* `source` - The name of the source.
* `url` - The source URL.

## Workflow Safeguards

There are several checks in place to keep the workflow predictable.

### Revision Limit

If:

```python
revision_counter >= 3
```

the workflow stops.

### Good Quality

If the reviewer marks the article as `"good"`, there is no reason to edit it again, so the workflow finishes.

### State Validation

Before choosing an agent, the manager checks the current state. This prevents agents from being called without the information they need.

### No Duplicate Manager Decisions

The manager's decision is stored in the state rather than being recalculated unnecessarily.

### Editor to Reviewer

After the editor finishes a revision, the next step must always be the reviewer.

This is important because the revised article needs to be checked before another revision is allowed.

### No Editor-to-Editor Loop

The manager never sends the workflow directly from the editor back to the editor.

The correct sequence is:

```text
EDITOR -> MANAGER -> REVIEWER -> MANAGER
```

If the reviewer still finds problems, the manager can then send the article to the editor again.

## Logging

The project has a few helper functions in `logging_utils.py` for keeping the terminal output consistent.

### `log_agent(agent: str)`

Prints the name of the agent that is currently running.

```python
from logging_utils import log_agent

log_agent("manager")
```

Output:

```text
[MANAGER]
```

### `log_manager_decision(decision)`

Prints the manager's decision and the reason behind it.

```python
from logging_utils import log_manager_decision

log_manager_decision(decision)
```

Example:

```text
Decision: researcher
Reason: No research exists yet, must gather facts
```

### `log_tool_usage(tool_call)`

Logs a tool call made during the workflow.

```python
from logging_utils import log_tool_usage

log_tool_usage(tool_call)
```

Example output:

```text
Tool: search_web
Args: {"query": "climate change effects"}
```

## Adding a New Agent

If you want to add another agent, create a new file inside the `agents` directory.

For example:

```python
def your_agent(state: State) -> dict:
    """Process the current workflow state."""
    print("Your agent is running...")

    # Agent logic goes here

    return {"key": "value"}
```

Then register the agent in `graph.py`:

```python
graph_builder.add_node("your_agent", your_agent)
```

You will also need to update the manager's prompt in `prompts.py` so it knows when the new agent should be used.

## Changing Agent Prompts

The prompts for all agents are kept in `prompts.py`.

The main prompts are:

```text
MANAGER_SYSTEM_PROMPT
RESEARCHER_SYSTEM_PROMPT
WRITER_SYSTEM_PROMPT
REVIEWER_SYSTEM_PROMPT
EDITOR_SYSTEM_PROMPT
```

You can change these prompts to adjust how each part of the system behaves.

For example, the writer prompt can include requirements for article length, tone, structure, or formatting.

## Running the Project

Install the required dependencies first:

```bash
pip install -r ../requirement.txt
```

Then move into the project directory:

```bash
cd article_generator
```

Run the application:

```bash
python lesson_04.py
```

The program will ask for an article topic.

After you enter the topic, the system will:

1. Research the topic.
2. Write an article based on the research.
3. Review the article.
4. Revise it if necessary.
5. Review the revised version.
6. Stop when the article is approved or the revision limit is reached.

## Dependencies

The project uses the following packages:

```text
langchain
langchain-ollama
langgraph
pydantic
requests
beautifulsoup4
python-dotenv
```

## Troubleshooting

### The workflow stops after reaching the revision limit

The default maximum is three revisions.

If you need more attempts, increase the value in `config.py`:

```python
MAX_REVISIONS = 5
```

You can also make the review criteria less strict in `prompts.py`.

### The researcher cannot find useful sources

First, check that the `SERPER_API_KEY` is correctly set in `.env`.

If the key is correct, try making the search instructions more specific in the researcher prompt.

It can also help to adjust the search queries generated by the researcher.

### Articles are too short or too long

Article length is mainly controlled by the writer prompt.

Update `WRITER_SYSTEM_PROMPT` in `prompts.py` with clearer requirements for the desired length and structure.

You can also change how research is collected and formatted in `researcher.py`.

### The manager keeps looping

If the workflow does not stop correctly, check the following:

* Make sure `revision_counter` increases after every editor run.
* Make sure `last_agent` is set to `"editor"` after an edit.
* Make sure the manager sends the workflow to the reviewer after an editor pass.
* Check that `MAX_REVISIONS` is being enforced.
* Make sure the manager prompt contains the editor-to-reviewer rule.

The expected flow after an edit is:

```text
EDITOR
  |
  v
MANAGER
  |
  v
REVIEWER
  |
  v
MANAGER
```

The manager can then choose `editor` again if the reviewer still marks the article as poor.

## Using Logging in Custom Agents

If you create another agent, use the existing logging functions so that its output follows the same format as the rest of the system.

```python
from logging_utils import log_agent, log_tool_usage

def my_agent(state: State) -> dict:
    log_agent("my_agent")

    # Agent logic
    result = do_something()

    return {"key": result}
```

This keeps the terminal output consistent and makes it easier to see which agent is running at each stage.

## Summary

The project separates article generation into five main responsibilities:

```text
Manager
   |
   +-- Researcher
   |
   +-- Writer
   |
   +-- Reviewer
   |
   +-- Editor
```

The manager controls the workflow, while each agent focuses on one specific task.

The main goal is to keep the workflow simple and predictable:

```text
Research
   ↓
Write
   ↓
Review
   ↓
Edit if needed
   ↓
Review again
   ↓
Finish
```

The revision limit and state checks make sure the process does not continue indefinitely, while the structured Pydantic models keep communication between the agents consistent.
