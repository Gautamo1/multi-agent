# Article Generator — Multi-Agent System

A multi-agent editorial workflow built with **LangGraph**, **LangChain** and **Ollama**: a manager routes work between a researcher (Serper web search + page fetching), a writer, a strict reviewer and an editor until the article is approved or the revision cap is reached.

> New in Phase 2: valid local Ollama configuration, enforced `MAX_REVISIONS`, reviewer return edge, package-relative imports, tolerant tools with timeouts, 68 mocked unit tests and CI. See the [root README](../README.md) for the quick start and verification status. A live Ollama/Serper run was **not** verified in the remediation environment.

---

## Project structure

```text
article_generator/
├── __init__.py        # Exports graph + State (importable from repo root)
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

---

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

1. **researcher** gathers sources with `search_web`/`fetch_page`, then extracts structured facts (fact, source, URL).
2. **writer** drafts the article from the research.
3. **reviewer** evaluates quality and returns `Review(quality, feedback)`; quality is `"good"` or `"poor"`.
4. If quality is `"poor"`, the **manager** routes to **editor**, which revises using the feedback and increments `revision_counter`.
5. After every editor pass the reviewer runs next (enforced by the router), regardless of what the model asked for.
6. The run ends when quality is `"good"`, the manager chooses `"finish"`, or `revision_counter >= MAX_REVISIONS` after a final review.

### Routing safeguards (`graph.py`)

- `last_agent == "editor"` → always `"reviewer"` (if an article exists), so the editor can never run twice in a row and each revision is evaluated, even the last allowed one.
- `revision_counter >= config.MAX_REVISIONS` → `END` (checked after the final review; the constant is read at call time).
- `manager_decision is None` or `next_agent == "finish"` or unknown → `END`.
- Missing inputs are rejected: editor needs poor quality + feedback + article; reviewer/writer need article/research respectively; writer does not overwrite an existing article (routed to reviewer); researcher is skipped if research exists.
- LangGraph recursion limit: `4 * MAX_REVISIONS + 10` (set in `lesson_04.main`).

---

## Configuration

Settings come from environment variables (`.env` is optional and gitignored):

| Variable | Default | Notes |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3:8b` | Must be a local Ollama model name (pull with `ollama pull qwen3:8b`). Passing an `http(s)://` URL raises `ValueError`. |
| `OLLAMA_BASE_URL` | Ollama local default | Optional remote Ollama server URL. |
| `MAX_REVISIONS` | `3` | Positive integer; invalid values fall back to 3. |
| `SERPER_API_KEY` | – | Required for `search_web`; missing key produces `"Error: SERPER_API_KEY is not configured."` |

Constants in `config.py`: `MAX_SEARCH_RESULTS = 5` (top organic results) and `MAX_RESEARCH_WORDS = 12000` (character cap applied to fetched page text). The manager prompt contains `{max_revisions}`, filled from `config.MAX_REVISIONS` each call.

---

## Running the project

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

The program asks for a topic, runs the graph and prints:

```text
=== Results ===

Model: qwen3:8b
Final Quality: good
Total Revisions: 0

=== Article ===
...
```

(The old instructions `pip install -r ../requirement.txt` and `cd article_generator && python lesson_04.py` are obsolete: imports are now package-relative, `requirement.txt` was converted to UTF-8 `requirements.txt`, and the duplicate root lesson scripts were removed.)

---

## State and data models

`State` (`TypedDict`): `topic`, `research`, `article`, `quality`, `feedback`, `revision_counter`, `manager_decision`, `last_agent`. `graph.initial_state(topic)` returns all keys initialized.

| Model | Fields |
|---|---|
| `ManagerDecision` | `next_agent`: `researcher` \| `writer` \| `reviewer` \| `editor` \| `finish`; `reason: str` |
| `Review` | `quality`: `good` \| `poor`; `feedback: str` |
| `ResearchFact` | `fact: str`, `source: str`, `url: str` |
| `ResearchResult` | `facts: list[ResearchFact]` |

---

## Tools

- **`search_web(query)`** — `POST https://google.serper.dev/search` with `X-API-KEY`, 10 s timeout, returns up to `MAX_SEARCH_RESULTS` formatted result blocks. Request/network/JSON failures return a short `"Error: ..."` string; the key and raw exception text are not echoed.
- **`fetch_page(url)`** — only `http`/`https` URLs; `GET` with a 10 s timeout and a browser-like User-Agent; removes `script`/`style`/`nav`/`footer`; collapses whitespace; truncates to `MAX_RESEARCH_WORDS` characters; errors return `"Error fetching page: <Type>"`.
- These tools are research aids for local use; `fetch_page` has no SSRF allowlist/private-IP blocking. Do not expose it to untrusted callers.

---

## Prompt templates

All prompts live in `prompts.py`:

- `MANAGER_SYSTEM_PROMPT` (uses `{max_revisions}`)
- `RESEARCHER_SYSTEM_PROMPT` (uses `{time_str}`, `{day_of_week}`)
- `WRITER_SYSTEM_PROMPT`
- `REVIEWER_SYSTEM_PROMPT`
- `EDITOR_SYSTEM_PROMPT` (uses `{feedback}`)
- `RESEARCH_PARSER_PROMPT`

Edit these to tune research quality, article structure, review strictness or revision behavior.

---

## Logging

`logging_utils.py` provides `log_agent(name)`, `log_manager_decision(decision)` and `log_tool_usage(tool_call)`; all agents use them for consistent console output.

---

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

Result at Phase 2: **68 passed** on Python 3.12.14 without Ollama or network access. Tests cover config/env validation, graph routing and full stubbed runs (including revision caps), each agent node with fake LLMs, the tools with mocked HTTP responses, and the entry point/packaging hygiene. CI: `.github/workflows/ci.yml` (not yet executed on GitHub).

---

## Adding a new agent

1. Create `agents/your_agent.py` with `def your_agent(state: State) -> dict:` returning the state keys it updates.
2. Register it in `graph.py` (`add_node`), add a return edge to `"manager"`, extend `VALID_NEXT_AGENTS` and the conditional edge mapping.
3. Add the new name to `ManagerDecision.next_agent` in `models.py` and update `MANAGER_SYSTEM_PROMPT`, plus routing guards/tests.

---

## Not verified / limitations

- Live Ollama structured-output calls and live Serper/wikipedia/page fetches were not run (no Ollama server or keys in the remediation environment); tests use fakes.
- End-to-end article quality and how reliably a model follows the manager prompt is unmeasured; the deterministic router enforces the hard rules.
- No persistence, no parallel agents, no Streamlit UI in this repository, no retry/caching in tools, no license file.
- `python examples/experiment.py` needs `pip install langchain-experimental` and a live Ollama server; untested in Phase 2.
