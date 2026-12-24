# multi-agent — LangGraph Article Generator
**Portfolio:** [gautamo1.github.io](https://gautamo1.github.io) — case studies, architecture diagrams and verification notes.

A small multi-agent editorial workflow built with **LangGraph**, **LangChain** and **Ollama**. A manager agent routes work between a researcher (web search + page fetching via Serper), a writer, a strict reviewer and an editor that revises the draft until it is approved or a revision cap is reached.

> **Phase 2 remediation status**
> - **111 tests pass locally on Python 3.12** with all LLM, HTTP, DNS and Serper calls replaced by fakes.
> - Fixed: the invalid Hugging Face URL previously passed to `ChatOllama`; the hardcoded revision cap (`>= 3`) that ignored `MAX_REVISIONS`; the missing `reviewer -> manager` edge that let a review dead-end the graph; top-level imports that only worked when `cd`-ing into `article_generator/`; missing HTTP timeouts/error handling in the search tools; committed `__pycache__`/`.pyc`; duplicate lesson scripts; UTF-16LE `requirement.txt`.
> - **Phase 3 follow-up:** the router now terminates repeated reviewer/writer/researcher loops after a review instead of hitting LangGraph recursion limits; `lesson_04.main` catches `GraphRecursionError` with a clean message; `search_web` rejects malformed `organic` payloads; `fetch_page` validates public-IP/DNS targets and every redirect hop, caps response bytes and total time, and closes responses.
> - **Not verified in Phase 2:** a live end-to-end run against an Ollama server and Serper API (neither is available in the remediation environment). The optional `examples/experiment.py` requires extra `langchain-experimental` and was not run against Ollama. See [Not verified](#-not-verified-in-phase-2).

---

## Quick start

Requirements: **Python 3.12+**, a running [Ollama](https://ollama.com/) server, and a [Serper](https://serper.dev/) API key for web research.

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

`python -m article_generator` (or `python -m article_generator.lesson_04`) prompts for a topic and prints the final quality, revision count and article. Earlier instructions (`cd article_generator && python lesson_04.py`, `pip install -r ../requirement.txt`) no longer apply; the duplicate root lesson scripts were removed.

---

## How it works

```text
START → manager ──┬─▶ researcher ─┐
                  ├─▶ writer ─────┤
                  ├─▶ reviewer ───┤
                  ├─▶ editor ─────┤
                  └─▶ END         │
                       ▲          │
                       └──────────┘   (every agent returns to manager)
```

1. **manager** asks the configured Ollama model (structured output `ManagerDecision`) which agent should run next, using the state summary. The prompt's revision-cap placeholder is filled with `MAX_REVISIONS` at call time.
2. **researcher** runs a LangChain tool agent with `search_web` and `fetch_page`, then parses the raw research into five `ResearchFact` entries (fact / source / URL).
3. **writer** drafts the article from the research.
4. **reviewer** returns structured `Review(quality, feedback)` with `quality` in `{"good", "poor"}`.
5. **editor** revises the article using the reviewer feedback and increments `revision_counter`.

### Routing safeguards (`article_generator/graph.py`)

The deterministic router protects the workflow even if the model chooses a bad next step:

- **After an editor pass the reviewer always runs next**, including on the final allowed revision (`last_agent == "editor"` → `reviewer`), unless there is no article.
- **Revision cap:** once `revision_counter >= config.MAX_REVISIONS` (checked before routing to another worker), the run ends. The constant is read from `config` at call time, so changing `MAX_REVISIONS` (env or `config.py`) actually takes effect.
- **Loop termination after review:** if the last agent was the reviewer and nothing changed, requests to run the reviewer again (or route straight back to the writer or researcher) end the run instead of cycling until the recursion limit.
- **`finish` / no decision** → `END`.
- **Missing inputs:** editor needs `quality == "poor"` + non-empty feedback + article; reviewer needs an article; writer needs research and will not overwrite an existing article; researcher is skipped when research already exists.
- **Recursion limit:** `lesson_04.main` invokes the graph with `recursion_limit=4 * MAX_REVISIONS + 10` and catches `GraphRecursionError` defensively with a readable step-limit message (no raw traceback), even though the router is bounded.

Every worker node (researcher, writer, reviewer, editor) has a return edge to `manager` — previously `reviewer` had none and ended the workflow after one review.

---

## Project structure

```text
.
├── README.md                     # This file (root overview + quick start)
├── article_generator/
│   ├── README.md                 # Detailed workflow, models, prompts, logging guide
│   ├── __init__.py               # Exports graph and State
│   ├── __main__.py               # Enables `python -m article_generator`
│   ├── config.py                 # Env-driven ChatOllama, structured LLMs, constants
│   ├── models.py                 # Pydantic models + State TypedDict
│   ├── prompts.py                # Prompt templates (manager cap is {max_revisions})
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
│   └── experiment.py             # Optional streaming + Python REPL example (extra dep)
├── tests/                        # pytest suite (111 tests, no network or Ollama)
├── requirements.txt              # Runtime pins (UTF-8; replaced UTF-16 requirement.txt)
├── requirements-dev.txt          # Test-only pins
├── .env.example                  # Configuration template
├── pytest.ini
└── .github/workflows/ci.yml      # CI: install pins, byte-compile, pytest
```

All package modules now use package-relative imports (`from .models import ...`, `from ..config import ...`), so the project works from the repository root on any working directory. Files that used to be duplicated at the root (`lesson_01.py`–`lesson_04.py`, `test_serper.py`) and committed bytecode were removed; the standalone streaming experiment lives in `examples/experiment.py`.

---

## Configuration

All settings are environment variables (loaded from `.env` via `python-dotenv` if present):

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3:8b` | Local Ollama model name; must be pulled first. A URL raises `ValueError` (previously the Hugging Face URL broke startup). |
| `OLLAMA_BASE_URL` | Ollama default local endpoint | Optional URL of a remote Ollama server. |
| `MAX_REVISIONS` | `3` | Positive integer cap on editor passes. Invalid/blank values fall back to 3. |
| `SERPER_API_KEY` | – | Serper API key for `search_web`. Missing key returns a tool error message instead of crashing the agent. |

`MAX_SEARCH_RESULTS = 5` and `MAX_RESEARCH_WORDS = 12000` (used as a page-text character cap) remain constants in `article_generator/config.py`.

---

## Tools

- **`search_web(query)`** posts to `https://google.serper.dev/search` with `X-API-KEY` from `SERPER_API_KEY`, a 10-second timeout, and returns up to 5 formatted results (title / URL / snippet). HTTP, network, JSON and malformed-response errors (including non-list `organic`) are returned as short messages; the API key and raw exception text are not included in the output.
- **`fetch_page(url)`** accepts only `http`/`https` URLs without embedded credentials, control characters, or invalid ports. The host must be an IP literal or resolve exclusively to public addresses (private, loopback, link-local/metadata, CGNAT, multicast, reserved, unspecified and IPv4-mapped private ranges are blocked). Redirects are followed manually (max 3) and every hop is re-validated; responses are streamed up to 2 MiB with a 10-second overall deadline, closed on every path, stripped of `script`/`style`/`nav`/`footer`, collapsed and truncated to `MAX_RESEARCH_WORDS`.
- **Security note:** `fetch_page` still has no retries or egress filtering, and DNS is resolved just before each request, so a hostile resolver could rebind between validation and connect. Prompt-injection from fetched pages is not mitigated; use only with a trusted model/workspace and avoid exposing these tools to untrusted callers without a network-level allowlist/proxy.

---

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

Local result (Python 3.12.14, Windows, pinned requirements): **111 passed in 6.11 s**. No Ollama daemon, Serper key, network or DNS access is used.

| Test file | What is covered |
|---|---|
| `tests/test_config.py` | Default local model (no URL), env model override/URL rejection, env int parsing, constants, structured-output wiring, prompt formatting with `{max_revisions}`, Pydantic literals, UTF-8 `requirements.txt` |
| `tests/test_graph.py` | Router cap read dynamically from `config.MAX_REVISIONS` (regression for hardcoded 3), finish/none/unknown decisions, editor→reviewer enforcement, missing-input guards, all worker→manager edges incl. reviewer, recursion-limit scaling, repeated review/writer/researcher loop termination, full stubbed graph happy path, revision-loop termination for caps 1–3 with forced review after every edit |
| `tests/test_agents.py` | Each agent node with fake LLM/agent objects: manager prompt/state/response, writer prompt, reviewer feedback, editor prompt + counter increment, researcher tool-call logging + fact formatting, logging helpers |
| `tests/test_tools.py` | Missing Serper key, request payload/timeout, result limit, malformed results including non-list organic, HTTP/network/JSON errors, HTML stripping/whitespace/truncation, URL scheme/credential/control-char/port rejection, private/loopback/link-local/metadata/CGNAT/IPv6/IPv4-mapped target blocking, DNS errors, safe/unsafe redirect hops and redirect cap, response size cap and deadline, response closing, error messages without internals |
| `tests/test_entrypoint.py` | `lesson_04.main` state completeness + recursion limit + printed results, GraphRecursionError friendly handling, empty topic, recursion-limit scaling, package import from repo root, no cwd-dependent imports, no committed bytecode/duplicates, prompt cap placeholder |

CI (`.github/workflows/ci.yml`) runs on Python 3.12: installs `requirements.txt` + `requirements-dev.txt`, byte-compiles `article_generator`, `tests` and `examples`, and runs `python -m pytest`. It has not run on GitHub yet because nothing was pushed.

---

## Not verified in Phase 2

- **Live Ollama generation** for the manager/reviewer structured outputs, writer/editor/researcher agents and tool calling. Tests substitute fakes at the agent/LLM boundary; `ChatOllama` objects themselves were created at import time but never invoked against a server.
- **Live Serper search and page fetching.** `tools.py` is tested with mocked `requests` responses only.
- **End-to-end article quality** and whether the model follows the manager prompt sequence reliably (the router enforces the hard rules regardless).
- **Optional `examples/experiment.py`** — not run; requires `pip install langchain-experimental` plus a running Ollama.
- **CI on GitHub** — workflow added, not executed.

---

## Security and limitations

- No secrets are stored in the repository. `SERPER_API_KEY` and Ollama settings come from the environment; `.env` is gitignored and `.env.example` contains placeholders only.
- Research text, page content and prompts are sent to the local Ollama server (and queries to Serper). Prompt-injection from fetched web pages is not mitigated; review output before using it.
- `search_web`/`fetch_page` are local research aids, not multi-tenant web clients: no retry/pagination/rate-limit policy, and `fetch_page` has SSRF validation but still no egress proxy and retains DNS-rebinding TOCTOU risk.
- The workflow is single-run, in-memory, and CLI-only; there is no Streamlit app or persistence in this repository despite older audit notes mentioning one.
- `MAX_REVISIONS` is read when the package is imported (`config.MAX_REVISIONS`); set the env var before running. Tests monkeypatch it at runtime.
- No license file is present.

---

## Author

Gautam — `kumargautam802108@gmail.com` · GitHub: [Gautamo1](https://github.com/Gautamo1)
