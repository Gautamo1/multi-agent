"""Entry-point, packaging and repository cleanliness tests."""
import subprocess
import sys
from pathlib import Path

import pytest

from article_generator import config, lesson_04
from article_generator.graph import recursion_limit

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lesson_04_main_invokes_graph_with_complete_initial_state(monkeypatch):
    captured = {}

    class FakeGraph:
        def invoke(self, state, config=None):
            captured["state"] = state
            captured["config"] = config
            return {
                **state,
                "quality": "good",
                "article": "Generated article",
                "revision_counter": 1,
                "feedback": "Looks good",
            }

    monkeypatch.setattr(lesson_04, "graph", FakeGraph())
    printed = []
    result = lesson_04.main(input_fn=lambda prompt: "  Quantum computing  ", print_fn=printed.append)

    state = captured["state"]
    assert state["topic"] == "Quantum computing"
    assert state["research"] == "" and state["article"] == ""
    assert state["quality"] == "" and state["feedback"] == ""
    assert state["revision_counter"] == 0
    assert state["manager_decision"] is None
    assert state["last_agent"] == ""
    assert set(state) == set(__import__("article_generator.models", fromlist=["State"]).State.__annotations__)
    assert captured["config"] == {"recursion_limit": recursion_limit()}
    assert result["article"] == "Generated article"
    joined = "\n".join(str(item) for item in printed)
    assert "Generated article" in joined
    assert "Final Quality: good" in joined
    assert "Total Revisions: 1" in joined
    assert "Looks good" in joined


def test_lesson_04_empty_topic_does_not_run_graph(monkeypatch):
    class FailGraph:
        def invoke(self, *a, **k):
            raise AssertionError("graph should not be invoked")

    monkeypatch.setattr(lesson_04, "graph", FailGraph())
    printed = []
    assert lesson_04.main(input_fn=lambda prompt: "   ", print_fn=printed.append) is None
    assert any("Topic cannot be empty" in str(line) for line in printed)


def test_lesson_04_main_handles_graph_recursion_error_without_traceback(monkeypatch):
    from langgraph.errors import GraphRecursionError

    class RecursingGraph:
        def invoke(self, *a, **k):
            raise GraphRecursionError("Recursion limit of 22 reached")

    monkeypatch.setattr(lesson_04, "graph", RecursingGraph())
    printed = []
    assert lesson_04.main(input_fn=lambda prompt: "topic", print_fn=printed.append) is None
    joined = "\n".join(str(item) for item in printed)
    assert "step limit" in joined
    assert "Recursion limit" not in joined


def test_recursion_limit_is_positive_and_dynamic(monkeypatch):
    monkeypatch.setattr(config, "MAX_REVISIONS", 3)
    assert recursion_limit() == 22
    monkeypatch.setattr(config, "MAX_REVISIONS", 5)
    assert recursion_limit() == 30


def test_package_imports_work_from_repo_root_without_cwd_tricks():
    code = (
        "import article_generator as ag; import article_generator.agents.manager; "
        "assert ag.graph is not None; print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")


def test_python_m_article_generator_help_import_does_not_require_running_model():
    # ``python -m article_generator`` calls main() which waits on stdin; just
    # confirm the module is importable and exposes main.
    import article_generator.__main__ as entry

    assert callable(entry.main)


def test_no_top_level_imports_that_require_cwd_inside_package():
    # Regression: modules used `from models import ...`, `from config import ...`.
    forbidden = ("\nfrom models import", "\nfrom config import", "\nfrom prompts import", "\nfrom tools import", "\nfrom logging_utils import", "\nfrom agents.")
    offenders = []
    for path in list((REPO_ROOT / "article_generator").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            if needle in text:
                offenders.append(f"{path.relative_to(REPO_ROOT)}: {needle.strip()}")
    assert offenders == []


def test_no_committed_bytecode_or_duplicate_lessons_in_tree():
    assert list(REPO_ROOT.glob("lesson_0*.py")) == []
    assert not (REPO_ROOT / "test_serper.py").exists()
    assert not (REPO_ROOT / "experiment.py").exists()
    assert (REPO_ROOT / "examples" / "experiment.py").exists()
    assert not (REPO_ROOT / "requirement.txt").exists()
    result = subprocess.run(
        ["git", "ls-files", "--", "*.pyc", "*__pycache__*"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode == 0:
        assert result.stdout.strip() == ""
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "__pycache__/" in gitignore


def test_prompts_do_not_contain_obsolete_hardcoded_cap_in_manager_instructions():
    from article_generator import prompts

    template = prompts.MANAGER_SYSTEM_PROMPT
    assert "{max_revisions}" in template
    assert "revision_counter >= 3" not in template
    assert "revision_count >= 3" not in template
    # The formatted prompt still carries the real cap via the placeholder.
    assert "revision_counter >= 3" in template.format(max_revisions=config.MAX_REVISIONS)


def test_experiment_example_uses_env_model_and_local_default():
    text = (REPO_ROOT / "examples" / "experiment.py").read_text(encoding="utf-8")
    assert "huggingface.co" not in text
    assert "OLLAMA_MODEL" in text
    assert "qwen3:8b" in text
