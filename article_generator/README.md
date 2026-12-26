# Article Generator — Multi-Agent System

A multi-agent editorial workflow built with **LangGraph**, **LangChain** and **Ollama**: a manager routes work between a researcher (Serper web search and page fetching), a writer, a strict reviewer and an editor until the article is approved or the revision cap is reached.

See the [root README](../README.md) for the quick start, architecture overview, configuration and full testing notes.

## Package structure

```text
article_generator/
├── __init__.py        # Exports graph + State
├── __main__.py        # `python -m article_generator`
├── config.py          # Env-driven ChatOllama / structured LLMs / constants
├── models.py          # Pydantic models (ManagerDecision, Review, ResearchResult) + State
├── tools.py           # search_web (Serper) and fetch_page (BeautifulSoup)
├── prompts.py         # Prompt templates for all agents
├── logging_utils.py   # Console logging helpers
├── graph.py           # Routing safeguards + graph builder + initial_state
├── lesson_04.py       # Interactive entry point (`main`)
└── agents/
    ├── manager.py     # Decides which agent runs next
    ├── researcher.py  # Collects facts with web tools
    ├── writer.py      # Writes the article from research
    ├── reviewer.py    # Rates quality good/poor with feedback
    └── editor.py      # Revises using feedback; increments revision_counter
```

Tests live in `../tests/`; the optional streaming experiment is in `../examples/experiment.py`.

## How the workflow works

```text
START
  |
  v
MANAGER ──▶ researcher ──┐
   │      ├▶ writer ─────┤
   │      ├▶ reviewer ───┤
   │      ├▶ editor ─────┤
   │      └▶ END         │
   └─────────────────────┘   (every worker returns to manager)
```

1. **manager** chooses the next role using a structured `ManagerDecision(next_agent, reason)`.
2. **researcher** gathers sources with `search_web`/`fetch_page`, then extracts structured facts (fact, source, URL).
3. **writer** drafts the article from the research.
4. **reviewer** evaluates quality and returns `Review(quality, feedback)`; quality is `"good"` or `"poor"`.
5. If quality is `"poor"`, the **manager** routes to **editor**, which revises using the feedback and increments `revision_counter`.
6. After every editor pass the reviewer runs next (enforced by the router), regardless of what the model asked for.
7. The run ends when quality is `"good"`, the manager chooses `"finish"`, or `revision_counter >= MAX_REVISIONS` after a final review.

### Routing safeguards (`graph.py`)

- `last_agent == "editor"` → always `"reviewer"` (if an article exists), so the editor cannot run twice in a row and each revision is evaluated, even the last allowed one.
- `revision_counter >= config.MAX_REVISIONS` → `END`, checked after the final review; the value is read from config at call time.
- `manager_decision is None` or `next_agent == "finish"` or unknown → `END`.
- Repeated reviewer, writer or researcher loops after a review are ended instead of cycling to the recursion limit.
- Missing inputs are rejected: editor needs a poor review plus feedback and an article; reviewer and writer need their respective inputs; writer does not overwrite an existing article; researcher is skipped when research already exists.
- LangGraph recursion limit: `4 * MAX_REVISIONS + 10` (set in `lesson_04.main`), with `GraphRecursionError` caught and reported as a step limit.

## Configuration

Settings come from environment variables (`.env` is optional and gitignored):

| Variable | Default | Notes |
| --- | --- | --- |
| `OLLAMA_MODEL` | `qwen3:8b` | Must be a local Ollama model name (pull with `ollama pull qwen3:8b`). An `http(s)://` URL raises `ValueError`. |
| `OLLAMA_BASE_URL` | Ollama local default | Optional remote Ollama server URL |
| `MAX_REVISIONS` | `3` | Positive integer; invalid values fall back to 3; read at import time |
| `SERPER_API_KEY` | — | Required for `search_web`; a missing key produces an error string returned to the agent |

Constants in `config.py`: `MAX_SEARCH_RESULTS = 5` (top organic results) and `MAX_RESEARCH_WORDS = 12000` (character cap applied to fetched page text). The manager prompt contains `{max_revisions}`, filled from `config.MAX_REVISIONS` on each call.

## Running

From the repository root:

```bash
pip install -r requirements.txt
cp .env.example .env    # add SERPER_API_KEY, optionally OLLAMA_MODEL / MAX_REVISIONS
ollama pull qwen3:8b
ollama serve            # in another terminal if not already running

python -m article_generator
# or
python -m article_generator.lesson_04
```

The program asks for a topic, runs the graph and prints the model, final quality, revision count and article under an `=== Results ===` heading.

## State and data models

`State` (`TypedDict`): `topic`, `research`, `article`, `quality`, `feedback`, `revision_counter`, `manager_decision`, `last_agent`. `graph.initial_state(topic)` returns all keys initialized.

| Model | Fields |
| --- | --- |
| `ManagerDecision` | `next_agent`: `researcher` \| `writer` \| `reviewer` \| `editor` \| `finish`; `reason: str` |
| `Review` | `quality`: `good` \| `poor`; `feedback: str` |
| `ResearchFact` | `fact: str`, `source: str`, `url: str` |
| `ResearchResult` | `facts: list[ResearchFact]` |

## Tools

- **`search_web(query)`** — posts to `https://google.serper.dev/search` with `X-API-KEY`, a 10-second timeout, and returns up to `MAX_SEARCH_RESULTS` formatted result blocks. Request, network, JSON and malformed-payload failures return a short error string; the key and raw exception text are not echoed.
- **`fetch_page(url)`** — accepts only `http`/`https` URLs without embedded credentials, control characters or invalid ports. Hosts must be IP literals or resolve exclusively to public addresses; redirects are followed manually (max 3) and re-validated on every hop; responses are streamed up to 2 MiB with a 10-second overall deadline and closed on every path; `script`/`style`/`nav`/`footer` elements are removed, whitespace is collapsed and text is truncated to `MAX_RESEARCH_WORDS` characters.
- The page fetcher has no retries or egress proxy, and DNS is resolved just before each request, so rebinding between validation and connect remains a residual risk. Prompt injection from fetched page text is not mitigated. Do not expose these tools to untrusted callers.

## Prompt templates

All prompts live in `prompts.py`:

- `MANAGER_SYSTEM_PROMPT` (uses `{max_revisions}`)
- `RESEARCHER_SYSTEM_PROMPT` (uses `{time_str}`, `{day_of_week}`)
- `WRITER_SYSTEM_PROMPT`
- `REVIEWER_SYSTEM_PROMPT`
- `EDITOR_SYSTEM_PROMPT` (uses `{feedback}`)
- `RESEARCH_PARSER_PROMPT`

Edit these to tune research quality, article structure, review strictness or revision behaviour.

## Logging

`logging_utils.py` provides `log_agent(name)`, `log_manager_decision(decision)` and `log_tool_usage(tool_call)`; the agents use them for consistent console output.

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

The root README lists the per-file coverage. In the recorded local run on Python 3.12 (Windows, pinned requirements) the suite reported **111 passed** without Ollama, network or DNS access; the LLM, HTTP, DNS and Serper boundaries are replaced by fakes.

## Adding a new agent

1. Create `agents/your_agent.py` with `def your_agent(state: State) -> dict:` returning the state keys it updates.
2. Register it in `graph.py` (`add_node`), add a return edge to `"manager"`, extend `VALID_NEXT_AGENTS` and the conditional edge mapping.
3. Add the new name to `ManagerDecision.next_agent` in `models.py`, update `MANAGER_SYSTEM_PROMPT`, and add routing guards and tests.

## Limitations

- Live Ollama structured-output calls and live Serper/page fetching are not exercised by the test suite; those boundaries are faked.
- End-to-end article quality and how reliably a given model follows the manager prompt are unmeasured; the deterministic router enforces the hard rules.
- No persistence, resume, parallel agents, web UI or tool caching.
- `MAX_REVISIONS` is read when the package is imported.
- `python examples/experiment.py` needs `pip install langchain-experimental` and a live Ollama server; it is not covered by the tests.

## License

MIT — see [`../LICENSE`](../LICENSE).
