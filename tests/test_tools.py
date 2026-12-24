"""Tests for search_web and fetch_page with HTTP and DNS mocked (no network)."""
import time

import pytest
import requests

from article_generator import tools


class FakeResponse:
    def __init__(
        self,
        payload=None,
        text="",
        body=None,
        json_error=None,
        http_error=None,
        status_code=200,
        headers=None,
        encoding="utf-8",
        chunks=None,
    ):
        self._payload = payload
        self.text = text
        self._json_error = json_error
        self._http_error = http_error
        self.status_code = status_code
        self.headers = headers or {}
        self.encoding = encoding
        self.closed = False
        self.raised = False
        if chunks is not None:
            self._chunks = list(chunks)
        else:
            data = body if body is not None else text.encode("utf-8")
            self._chunks = [data[i : i + 16384] for i in range(0, len(data), 16384)]

    def raise_for_status(self):
        self.raised = True
        if self._http_error is not None:
            raise self._http_error

    def json(self):
        if self._json_error is not None:
            raise self._json_error
        return self._payload

    def iter_content(self, chunk_size=16384):
        yield from self._chunks

    def close(self):
        self.closed = True


@pytest.fixture
def serper_key(monkeypatch):
    monkeypatch.setenv("SERPER_API_KEY", "dummy-serper-key")
    monkeypatch.setattr(tools, "SERPER_API_KEY", None)


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    """Resolve every hostname to a public IP unless a test overrides it."""
    calls = []

    def fake_resolve(host, port):
        calls.append((host, port))
        return ["93.184.216.34"]

    monkeypatch.setattr(tools, "_resolve_host", fake_resolve)
    return calls


# --- search_web -----------------------------------------------------------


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
    monkeypatch.setattr(
        tools.requests, "post", lambda *a, **k: FakeResponse(payload={"organic": None})
    )
    assert tools.search_web.invoke({"query": "nothing"}) == "No search results found."
    monkeypatch.setattr(tools.requests, "post", lambda *a, **k: FakeResponse(payload=["bad"]))
    assert tools.search_web.invoke({"query": "nothing"}) == "Error: unexpected web search response."


@pytest.mark.parametrize("organic", ["oops", {"title": "T"}, 5, True, 0])
def test_search_web_handles_non_list_organic_without_crashing(
    monkeypatch, serper_key, organic
):
    # Regression: previous `(data.get("organic") or [])[:MAX]` raised TypeError
    # (uncaught) for truthy non-list values such as a string or dict.
    monkeypatch.setattr(
        tools.requests, "post", lambda *a, **k: FakeResponse(payload={"organic": organic})
    )
    assert (
        tools.search_web.invoke({"query": "q"}) == "Error: unexpected web search response."
    )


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


# --- fetch_page -----------------------------------------------------------


def _html_page(text="Electric vehicles emit no exhaust."):
    return f"""
    <html><head><style>.x{{color:red}}</style><script>alert('x')</script></head>
    <body><nav>Menu</nav><main><p>{text}</p></main>
    <footer>Copyright</footer></body></html>
    """


def test_fetch_page_extracts_text_and_strips_scripts_nav_and_styles(monkeypatch):
    captured = {}
    response = FakeResponse(text=_html_page("Electric vehicles emit no exhaust."))

    def fake_get(url, **kwargs):
        captured.update(url=url, **kwargs)
        return response

    monkeypatch.setattr(tools.requests, "get", fake_get)
    result = tools.fetch_page.invoke({"url": "https://example.com/article"})

    assert result == "Electric vehicles emit no exhaust."
    assert captured["url"] == "https://example.com/article"
    assert captured["timeout"] == 10
    assert captured["headers"] == {"User-Agent": "Mozilla/5.0"}
    assert captured["allow_redirects"] is False
    assert captured["stream"] is True
    assert response.closed is True
    for removed in ("alert", "color:red", "Menu", "Copyright"):
        assert removed not in result


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "ftp://example.com/file",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://",
        "not a url",
    ],
)
def test_fetch_page_rejects_unsupported_urls_before_request(monkeypatch, url, public_dns):
    def fail(*a, **k):
        raise AssertionError("request should not be made")

    monkeypatch.setattr(tools.requests, "get", fail)
    assert tools.fetch_page.invoke({"url": url}) == (
        "Error fetching page: only http(s) URLs are supported."
    )
    assert public_dns == []


def test_fetch_page_rejects_credentials_control_chars_and_bad_ports_before_request(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("request should not be made")

    monkeypatch.setattr(tools.requests, "get", fail)
    assert "credentials" in tools.fetch_page.invoke(
        {"url": "https://user:pass@example.com/page"}
    )
    assert "control characters" in tools.fetch_page.invoke(
        {"url": "https://example.com/a\r\nHost: internal"}
    )
    assert "invalid port" in tools.fetch_page.invoke({"url": "https://example.com:abc/page"})


@pytest.mark.parametrize(
    "addresses",
    [
        ["127.0.0.1"],
        ["10.0.0.5"],
        ["172.16.0.1"],
        ["192.168.1.1"],
        ["169.254.169.254"],
        ["100.64.0.1"],
        ["0.0.0.0"],
        ["224.0.0.1"],
        ["192.0.2.10"],
        ["::1"],
        ["fe80::1"],
        ["fd00::1"],
        ["::ffff:127.0.0.1"],
        ["93.184.216.34", "10.0.0.5"],  # any non-public address blocks the host
    ],
)
def test_fetch_page_blocks_non_public_resolution_before_request(monkeypatch, addresses):
    monkeypatch.setattr(tools, "_resolve_host", lambda host, port: addresses)

    def fail(*a, **k):
        raise AssertionError("request should not be made")

    monkeypatch.setattr(tools.requests, "get", fail)
    result = tools.fetch_page.invoke({"url": "https://internal.example/page"})
    assert result == "Error fetching page: URL resolves to a non-public address."


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/secret",
        "http://10.0.0.1/",
        "http://0.0.0.0/",
    ],
)
def test_fetch_page_blocks_ip_literal_targets_without_dns(monkeypatch, url):
    def fail_resolve(host, port):
        raise AssertionError("IP literals should not require DNS")

    def fail_get(*a, **k):
        raise AssertionError("request should not be made")

    monkeypatch.setattr(tools, "_resolve_host", fail_resolve)
    monkeypatch.setattr(tools.requests, "get", fail_get)
    result = tools.fetch_page.invoke({"url": url})
    assert result == "Error fetching page: URL resolves to a non-public address."


def test_fetch_page_reports_dns_failure(monkeypatch):
    def broken(host, port):
        raise OSError("NXDOMAIN")

    monkeypatch.setattr(tools, "_resolve_host", broken)
    monkeypatch.setattr(
        tools.requests, "get", lambda *a, **k: pytest.fail("should not request")
    )
    assert tools.fetch_page.invoke({"url": "https://missing.example/"}) == (
        "Error fetching page: could not resolve hostname."
    )


def test_fetch_page_empty_dns_result_is_blocked(monkeypatch):
    monkeypatch.setattr(tools, "_resolve_host", lambda host, port: [])
    monkeypatch.setattr(
        tools.requests, "get", lambda *a, **k: pytest.fail("should not request")
    )
    assert tools.fetch_page.invoke({"url": "https://empty.example/"}) == (
        "Error fetching page: hostname did not resolve to any address."
    )


def test_fetch_page_follows_validated_public_redirect(monkeypatch):
    first = FakeResponse(status_code=302, headers={"Location": "/final"})
    second = FakeResponse(text=_html_page("Final page text."))
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return first if len(calls) == 1 else second

    monkeypatch.setattr(tools.requests, "get", fake_get)
    result = tools.fetch_page.invoke({"url": "https://example.com/start"})

    assert result == "Final page text."
    assert calls == ["https://example.com/start", "https://example.com/final"]
    assert first.closed is True
    assert second.closed is True


@pytest.mark.parametrize(
    "location",
    [
        "https://internal.example/secret",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "https://user:pass@example.com/private",
    ],
)
def test_fetch_page_blocks_unsafe_redirect_before_following(monkeypatch, location):
    first = FakeResponse(status_code=307, headers={"Location": location})
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if len(calls) > 1:
            raise AssertionError("redirect target should not be requested")
        return first

    def resolver(host, port):
        return ["10.0.0.5"] if host.endswith("internal.example") else ["93.184.216.34"]

    monkeypatch.setattr(tools, "_resolve_host", resolver)
    monkeypatch.setattr(tools.requests, "get", fake_get)

    result = tools.fetch_page.invoke({"url": "https://example.com/start"})
    assert result.startswith("Error fetching page: ")
    assert calls == ["https://example.com/start"]
    assert first.closed is True


def test_fetch_page_reports_redirect_without_location(monkeypatch):
    first = FakeResponse(status_code=302, headers={})
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: first)
    assert tools.fetch_page.invoke({"url": "https://example.com/start"}) == (
        "Error fetching page: redirect is missing a Location header"
    )


def test_fetch_page_rejects_too_many_redirects(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse(status_code=302, headers={"Location": "/again"})

    monkeypatch.setattr(tools.requests, "get", fake_get)
    result = tools.fetch_page.invoke({"url": "https://example.com/start"})
    assert result == "Error fetching page: too many redirects"
    assert len(calls) == tools.MAX_REDIRECTS + 1


def test_fetch_page_handles_request_and_http_errors_and_closes(monkeypatch):
    def timeout(*a, **k):
        raise requests.Timeout("secret internal url http://10.0.0.1")

    monkeypatch.setattr(tools.requests, "get", timeout)
    result = tools.fetch_page.invoke({"url": "https://example.com/page"})
    assert result == "Error fetching page: Timeout"
    assert "10.0.0.1" not in result

    response = FakeResponse(text="", http_error=requests.HTTPError("404"))
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: response)
    assert tools.fetch_page.invoke({"url": "https://example.com/page"}) == (
        "Error fetching page: HTTPError"
    )
    assert response.closed is True


def test_fetch_page_reports_empty_text(monkeypatch):
    response = FakeResponse(text="<html><script>x</script></html>")
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: response)
    assert tools.fetch_page.invoke({"url": "https://example.com/page"}) == (
        "Error fetching page: no readable text found."
    )
    assert response.closed is True


def test_fetch_page_truncates_to_max_research_words(monkeypatch):
    monkeypatch.setattr(tools, "MAX_RESEARCH_WORDS", 12)
    monkeypatch.setattr(
        tools.requests,
        "get",
        lambda *a, **k: FakeResponse(text="<html><body><p>abcdefghijklmnopqrstuvwxyz</p></body></html>"),
    )
    assert tools.fetch_page.invoke({"url": "https://example.com"}) == "abcdefghijkl"


def test_fetch_page_caps_response_bytes_and_closes(monkeypatch):
    monkeypatch.setattr(tools, "MAX_PAGE_BYTES", 20)
    yielded = []

    class ChunkedResponse(FakeResponse):
        def iter_content(self, chunk_size=16384):
            for chunk in (b"<p>" + b"a" * 10, b"a" * 100, b"never-read"):
                yielded.append(chunk)
                yield chunk

    response = ChunkedResponse()
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: response)

    result = tools.fetch_page.invoke({"url": "https://example.com"})
    # First 20 bytes are b"<p>" + 17 "a"s; later chunks are never yielded.
    assert result == "a" * 17
    assert len(yielded) == 2
    assert response.closed is True


def test_fetch_page_enforces_total_deadline_during_stream(monkeypatch):
    monkeypatch.setattr(tools, "REQUEST_TIMEOUT_SECONDS", 0.05)

    class SlowResponse(FakeResponse):
        def iter_content(self, chunk_size=16384):
            time.sleep(0.1)
            yield b"<p>too late</p>"

    response = SlowResponse()
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: response)
    assert tools.fetch_page.invoke({"url": "https://example.com"}) == (
        "Error fetching page: Timeout"
    )
    assert response.closed is True
