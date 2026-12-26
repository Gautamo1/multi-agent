# Multi-Agent Research Workflow

**Portfolio:** [gautamo1.github.io](https://gautamo1.github.io) · **Entry point:** `python -m article_generator` · **Streaming experiment:** [`examples/experiment.py`](examples/experiment.py)

A multi-agent editorial workflow built with **LangGraph**, **LangChain** and **Ollama**. A manager agent routes work between a researcher (web search and page reading via Serper), a writer, a strict reviewer and an editor. The editor revises the draft until the reviewer approves it or the revision cap is reached, and every worker returns control to the manager.

**The problem it addresses.** A single prompt is poor at researching, drafting, critiquing and revising an article in one pass. Splitting the work across specialised agents only helps if the orchestration is correct: every worker needs a return path, revisions need a hard cap, a revision must actually be reviewed, and research tools must not hang or reach internal network addresses. Most of this repository is about those orchestration and tool-safety details rather than prompt cleverness.

**What makes it technically interesting.**

- A LangGraph `StateGraph` with one conditional entry edge from the manager and explicit return edges from all four workers.
- A deterministic router that enforces rules the model cannot override (reviewer after every editor pass, revision cap read at call time, termination of repeated reviewer/writer/researcher loops).
- Pydantic-validated structured outputs for the manager decision, the review verdict and parsed research facts.
- Guarded research tools: Serper search with bounded results and errors as text; a page fetcher that validates public IP addresses on every redirect hop, caps response size and enforces an overall deadline.
- A pytest suite that replaces the LLM, HTTP, DNS and Serper boundaries with fakes, so routing and safety logic are tested without network access.

## Workflow

```mermaid
flowchart LR
  S((START)) --> M["manager<br/>picks next role"]
  M -->|"research"| R["researcher<br/>search_web + fetch_page"]
  M -->|"write"| W["writer<br/>draft from research"]
  M -->|"review"| V["reviewer<br/>quality: good / poor"]
  M -->|"revise"| E["editor<br/>revise with feedback"]
  M -->|"finish / none"| X((END))
  R --> M
  W --> M
  V --> M
  E --> M
```

1. **manager** asks the configured Ollama model for a structured `ManagerDecision(next_agent, reason)`, using a summary of the shared state. The next role is one of `researcher`, `writer`, `reviewer`, `editor` or `finish`.
2. **researcher** runs a tool-calling agent with `search_web` and `fetch_page`, then parses the result into structured facts (fact, source, URL) and appends them to the research notes.
3. **writer** drafts the article from the research. It will not overwrite an article that already exists.
4. **reviewer** returns `Review(quality, feedback)` where `quality` is `"good"` or `"poor"`.
5. **editor** rewrites the article using the reviewer's feedback and increments `revision_counter`. Only runs when the review was `"poor"` with non-empty feedback and an article exists.

### Shared state

`article_generator/models.py` defines the LangGraph state as a `TypedDict` with `topic`, `research`, `article`, `quality`, `feedback`, `revision_counter`, `manager_decision` and `last_agent`. The same module holds the Pydantic models `ManagerDecision`, `Review`, `ResearchFact` and `ResearchResult`.

### Routing safeguards (`article_generator/graph.py`)

The router is deterministic and runs after every worker, before the manager's choice is honoured:

- **Review after every edit.** After the editor, the next node is always the reviewer (including on the final allowed revision), unless there is no article to review.
- **Revision cap.** Once `revision_counter >= config.MAX_REVISIONS` — checked before routing to another worker — the run ends. The value is read from `config` at call time, so changing `MAX_REVISIONS` actually changes behaviour.
- **No repeated loops after review.** If the last agent was the reviewer and the draft did not change, a decision to run the reviewer again (or go straight back to the writer or researcher without an intervening action) ends the run instead of cycling to the recursion limit.
- **Missing-input guards.** The editor needs a `"poor"` review, non-empty feedback and an article. The reviewer needs an article. The writer needs research and an existing article is not overwritten. The researcher is skipped when research already exists.
- **`finish` or no decision** ends the graph.
- **Recursion limit.** `lesson_04.main` invokes the graph with `recursion_limit = 4 * MAX_REVISIONS + 10` and catches `GraphRecursionError` with a readable step-limit message as a defensive fallback.

### Research tools (`article_generator/tools.py`)

- **`search_web(query)`** posts to `https://google.serper.dev/search` with the `SERPER_API_KEY` header, a 10-second timeout, and returns up to 5 formatted results (title, URL, snippet). A missing key, HTTP/network error, invalid JSON or malformed `organic` payload is returned as a short message; the API key and raw exception text are not included.
- **`fetch_page(url)`** accepts only `http`/`https` URLs without embedded credentials, control characters or invalid ports. The host must be an IP literal or resolve exclusively to public addresses (private, loopback, link-local/metadata, CGNAT, multicast, reserved, unspecified and IPv4-mapped private ranges are blocked). Redirects are followed manually (at most 3) and every hop is re-validated. Responses are streamed up to 2 MiB with a 10-second overall deadline, closed on every path, stripped of `script`, `style`, `nav` and `footer`, whitespace-collapsed and truncated to `MAX_RESEARCH_WORDS`.

**Residual tool risks:** `fetch_page` has no retries or egress filtering, and DNS is resolved just before each request, so a hostile resolver could rebind between validation and connect. Prompt injection from fetched pages is not mitigated. Use the tools with a trusted model and avoid exposing them to untrusted callers without a network-level allowlist or proxy.

## Stack

| Layer | Technology |
| --- | --- |
| Orchestration | LangGraph (`StateGraph`, conditional edges, recursion limit) |
| LLM access | LangChain with `ChatOllama` (local Ollama server), Pydantic structured outputs |
| Research | Serper search API (`requests`), BeautifulSoup for HTML text extraction |
| Config | `python-dotenv`, environment variables |
| Tests | pytest with fakes for LLM, HTTP, DNS and Serper |
| CI | GitHub Actions, Python 3.12 |

## Project structure

```text
.
├── README.md
├── article_generator/
│   ├── README.md                 # Detailed workflow, prompts and logging notes
│   ├── __init__.py               # Exports graph and State
│   ├── __main__.py               # Enables `python -m article_generator`
│   ├── config.py                 # Env-driven ChatOllama, structured LLMs, constants
│   ├── models.py                 # Pydantic models + State TypedDict
│   ├── prompts.py                # Prompt templates (manager prompt fills {max_revisions})
│   ├── tools.py                  # search_web (Serper) and fetch_page (BeautifulSoup)
│   ├── logging_utils.py          # Console logging helpers
│   ├── graph.py                  # Routing rules + graph builder + initial_state
│   ├── lesson_04.py              # Interactive CLI entry point (`main`)
│   └── agents/
│       ├── manager.py            # Chooses the next agent
│       ├── researcher.py         # Research + fact parsing
│       ├── writer.py             # Article drafting
│       ├── reviewer.py           # Quality review
│       └── editor.py             # Revision using feedback
├── examples/
│   └── experiment.py             # Optional streaming + Python REPL example (extra dependency)
├── tests/                        # pytest suite (faked external boundaries)
├── requirements.txt              # Runtime pins
├── requirements-dev.txt          # Test-only pins
├── .env.example                  # Configuration template
├── pytest.ini
└── .github/workflows/ci.yml      # CI: install pins, byte-compile, pytest
```

All package modules use package-relative imports, and `python -m article_generator` works from the repository root.

## Quick start

Requirements: **Python 3.12+**, a running [Ollama](https://ollama.com/) server with a tool-calling model, and a [Serper](https://serper.dev/) API key for web research.

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Pull a tool-capable local model and start Ollama (if not already running)
ollama pull qwen3:8b
ollama serve

# 3. Configure environment (copy and edit; .env is gitignored)
cp .env.example .env
#    SERPER_API_KEY=...
#    OLLAMA_MODEL=qwen3:8b        # optional override; must be a local model name
#    OLLAMA_BASE_URL=...          # optional remote Ollama server
#    MAX_REVISIONS=3              # optional revision cap

# 4. Run from the repository root
python -m article_generator
```

`python -m article_generator` prompts for a topic, runs the graph and prints the final quality, revision count and article.

### Configuration

All settings are environment variables, loaded from `.env` via `python-dotenv` when present:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_MODEL` | `qwen3:8b` | Local Ollama model name; must be pulled first. A URL is rejected by config validation. |
| `OLLAMA_BASE_URL` | Ollama default local endpoint | Optional URL of a remote Ollama server |
| `MAX_REVISIONS` | `3` | Positive integer cap on editor passes. Invalid or blank values fall back to 3. Read when the package is imported. |
| `SERPER_API_KEY` | — | Serper API key for `search_web`. A missing key returns a tool error message instead of crashing the agent. |

`MAX_SEARCH_RESULTS = 5` and `MAX_RESEARCH_WORDS = 12000` (used as a page-text character cap) are constants in `article_generator/config.py`. The optional `examples/experiment.py` also needs `langchain-experimental` and a running Ollama server; it is a separate streaming/REPL demonstration, not the main entry point.

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

Recorded local result (Python 3.12, Windows, pinned requirements): **111 passed**. No Ollama daemon, Serper key, network or DNS access is used.

| Test file | What is covered |
| --- | --- |
| `tests/test_config.py` | Default local model, env override and URL rejection, integer parsing, constants, structured-output wiring, prompt formatting with `{max_revisions}`, Pydantic literals |
| `tests/test_graph.py` | Router cap read dynamically from `config.MAX_REVISIONS`, finish/none/unknown decisions, editor-to-reviewer enforcement, missing-input guards, all worker-to-manager edges, recursion-limit scaling, repeated-loop termination, stubbed graph happy path, revision loops for caps 1–3 |
| `tests/test_agents.py` | Each agent node with fake LLM/agent objects: manager prompt/state/response, writer prompt, reviewer feedback, editor prompt and counter increment, researcher tool-call logging and fact formatting, logging helpers |
| `tests/test_tools.py` | Missing Serper key, request payload/timeout, result limit, malformed results, HTTP/network/JSON errors, HTML stripping and truncation, URL scheme/credential/control-character/port rejection, private/loopback/link-local/metadata/CGNAT/IPv6/IPv4-mapped blocking, DNS errors, redirect validation and cap, response size cap and deadline, response closing, error messages without internals |
| `tests/test_entrypoint.py` | `lesson_04.main` state completeness, recursion limit and printed results, friendly `GraphRecursionError` handling, empty topic, package import from the repository root |

CI (`.github/workflows/ci.yml`) runs on Python 3.12: installs `requirements.txt` and `requirements-dev.txt`, byte-compiles `article_generator`, `tests` and `examples`, and runs `python -m pytest`.

**Not covered by the automated suite:** live Ollama generation for the manager/reviewer structured outputs and writer/editor/researcher agents, real tool calling against an Ollama server, live Serper search and page fetching, end-to-end article quality, and the optional `examples/experiment.py` against a running model. Tests replace those boundaries with fakes.

## Limitations

- **Live model and search behaviour is untested here.** Whether a given local model reliably follows the manager prompt sequence, emits valid structured output, and uses the research tools well is not verified by the mocked suite. The deterministic router enforces the hard rules regardless.
- **CLI-only and in-memory.** There is no persistence, resume, web UI, or multi-run history; one invocation produces one article.
- **Prompt injection.** Fetched page text and search snippets are placed in prompts. A malicious page can try to steer the model; there is no content sanitisation against prompt injection and no egress allowlist beyond the public-IP check.
- **Research tools are deliberately small:** no retries, pagination or rate-limit handling; no caching; one search call and one page read per tool invocation; HTML extraction is text-only.
- **`MAX_REVISIONS` is read at package import**, so set it in the environment before starting the process.
- **Ollama must be reachable** and the configured model pulled; default `qwen3:8b` needs a machine that can run it.
- **The workflow can still end early** when the model chooses a role whose inputs are missing; the router guard ends the run rather than raising.

## Future improvements

- A pluggable model/tool configuration and a small evaluation harness with recorded runs so article quality can be compared across models and prompts.
- Persist run state (checkpointer) for resume and inspection of every routing decision.
- Structured citations tied to the research facts, and a final fact-check pass before publishing.
- Retries with backoff and a domain allowlist/denylist for page fetching, plus an outbound proxy option to close the DNS-rebinding window.
- A lightweight web UI or report export on top of the existing CLI.

## License

MIT — see [`LICENSE`](LICENSE).
