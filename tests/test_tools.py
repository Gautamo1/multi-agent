"""Tests for search_web and fetch_page with HTTP mocked (no network access)."""
import pytest
import requests

from article_generator import tools


class FakeResponse:
    def __init__(self, payload=None, text="", json_error=None, http_error=None):
        self._payload = payload
        self.text = text
        self._json_error = json_error
        self._http_error = http_error
        self.raised = False

    def raise_for_status(self):
        self.raised = True
        if self._http_error is not None:
            raise self._http_error

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._payload


@pytest.fixture
def serper_key(monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "dummy-serper-key")
    monkeypatch.setattr(tools, "SERPER_API_KEY", None)


def test_search_web_missing_key_returns_error_without_request(monkeypatch):
    calls = []
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.setattr(tools, "SERPER_API_KEY", None)
    monkeypatch.setattr(tools.requests, "post", lambda *a, **k: calls.append((a, k)))
    result = tools.search_web.invoke({"query": "evs"})
    assert result == "Error: SERPER_API_KEY is not configured."
    assert calls == []


def test_search_web_formats_results_and_passes_timeout_and_limit(monkeypatch, serper_key):
    captured = {}
    payload = {
        "organic": [
            {"title": f"Title {i}", "link": f"https://example.com/{i}", "snippet": f"Snippet {i}"}
            for i in range(8)
        ]
    }

    def fake_post(url, headers, json, timeout):
        captured.update(url=url, headers=headers, json=json, timeout=timeout)
        return FakeResponse(payload=payload)

    monkeypatch.setattr(tools.requests, "post", fake_post)
    result = tools.search_web.invoke({"query": "electric vehicles"})

    assert captured["url"] == "https://google.serper.dev/search"
    assert captured["headers"]["X-API-KEY"] == "dummy-serper-key"
    assert captured["headers"]["Content-Type"] == "application/json"
    assert captured["json"] == {"q": "electric vehicles"}
    assert captured["timeout"] == tools.REQUEST_TIMEOUT_SECONDS == 10

    blocks = result.split("\n\n")
    assert len(blocks) == tools.MAX_SEARCH_RESULTS == 5
    assert "Title: Title 0" in blocks[0]
    assert "URL: https://example.com/0" in blocks[0]
    assert "Snippet: Snippet 0" in blocks[0]
    assert "Title 6" not in result and "Title 5" not in result


def test_search_web_returns_message_when_no_results(monkeypatch, serper_key):
    monkeypatch.setattr(tools.requests, "post", lambda *a, **k: FakeResponse(payload={"organic": []}))
    assert tools.search_web.invoke({"query": "nothing"}) == "No search results found."
    monkeypatch.setattr(tools.requests, "post", lambda *a, **k: FakeResponse(payload={}))
    assert tools.search_web.invoke({"query": "nothing"}) == "No search results found."
    monkeypatch.setattr(tools.requests, "post", lambda *a, **k: FakeResponse(payload=["bad"]))
    assert tools.search_web.invoke({"query": "nothing"}) == "Error: unexpected web search response."


def test_search_web_handles_http_error_without_leaking_key(monkeypatch, serper_key):
    error = requests.HTTPError("401 Client Error for url ... key=dummy-serper-key")

    def fake_post(*a, **k):
        return FakeResponse(http_error=error)

    monkeypatch.setattr(tools.requests, "post", fake_post)
    result = tools.search_web.invoke({"query": "q"})
    assert result.startswith("Error: web search request failed")
    assert "dummy-serper-key" not in result


def test_search_web_handles_network_error_and_invalid_json(monkeypatch, serper_key):
    def timeout(*a, **k):
        raise requests.Timeout("timed out")

    monkeypatch.setattr(tools.requests, "post", timeout)
    assert tools.search_web.invoke({"query": "q"}) == "Error: web search request failed (Timeout)."

    monkeypatch.setattr(
        tools.requests, "post", lambda *a, **k: FakeResponse(json_error=ValueError("bad json"))
    )
    assert tools.search_web.invoke({"query": "q"}) == "Error: web search returned a non-JSON response."


def test_search_web_skips_non_dict_result_entries(monkeypatch, serper_key):
    payload = {"organic": ["oops", {"title": "T", "link": "L", "snippet": "S"}]}
    monkeypatch.setattr(tools.requests, "post", lambda *a, **k: FakeResponse(payload=payload))
    result = tools.search_web.invoke({"query": "q"})
    assert "Title: T" in result and "oops" not in result


def test_fetch_page_extracts_text_and_strips_scripts_nav_and_styles(monkeypatch):
    captured = {}
    html = """
    <html><head><style>.x{color:red}</style><script>alert('x')</script></head>
    <body><nav>Menu</nav><main><p>Electric vehicles</p> <p>emit no exhaust.</p></main>
    <footer>Copyright</footer></body></html>
    """

    def fake_get(url, timeout, headers):
        captured.update(url=url, timeout=timeout, headers=headers)
        return FakeResponse(text=html)

    monkeypatch.setattr(tools.requests, "get", fake_get)
    result = tools.fetch_page.invoke({"url": "https://example.com/article"})

    assert result == "Electric vehicles emit no exhaust."
    assert captured["url"] == "https://example.com/article"
    assert captured["timeout"] == 10
    assert captured["headers"] == {"User-Agent": "Mozilla/5.0"}
    for removed in ("alert", "color:red", "Menu", "Copyright"):
        assert removed not in result


@pytest.mark.parametrize(
    "url",
    [
        "",
        "ftp://example.com/file",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://",
        "not a url",
    ],
)
def test_fetch_page_rejects_unsupported_urls_before_request(monkeypatch, url):
    def fail(*a, **k):
        raise AssertionError("request should not be made")

    monkeypatch.setattr(tools.requests, "get", fail)
    assert tools.fetch_page.invoke({"url": url}) == (
        "Error fetching page: only http(s) URLs are supported."
    )


def test_fetch_page_handles_request_and_http_errors(monkeypatch):
    def timeout(*a, **k):
        raise requests.Timeout("secret internal url http://10.0.0.1")

    monkeypatch.setattr(tools.requests, "get", timeout)
    result = tools.fetch_page.invoke({"url": "https://example.com/page"})
    assert result == "Error fetching page: Timeout"
    assert "10.0.0.1" not in result

    monkeypatch.setattr(
        tools.requests,
        "get",
        lambda *a, **k: FakeResponse(text="", http_error=requests.HTTPError("404")),
    )
    assert tools.fetch_page.invoke({"url": "https://example.com/page"}) == (
        "Error fetching page: HTTPError"
    )


def test_fetch_page_reports_empty_text(monkeypatch):
    monkeypatch.setattr(
        tools.requests, "get", lambda *a, **k: FakeResponse(text="<html><script>x</script></html>")
    )
    assert tools.fetch_page.invoke({"url": "https://example.com/page"}) == (
        "Error fetching page: no readable text found."
    )


def test_fetch_page_truncates_to_max_research_words(monkeypatch):
    monkeypatch.setattr(tools, "MAX_RESEARCH_WORDS", 12)
    monkeypatch.setattr(
        tools.requests,
        "get",
        lambda *a, **k: FakeResponse(text="<html><body><p>abcdefghijklmnopqrstuvwxyz</p></body></html>"),
    )
    assert tools.fetch_page.invoke({"url": "https://example.com"}) == "abcdefghijkl"
