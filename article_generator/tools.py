"""Tools for web research (Serper search + page text extraction).

``fetch_page`` only requests http(s) URLs that resolve exclusively to public
IPs, re-validates every redirect hop, ignores embedded URL credentials, and
bounds response size and total read time. Residual risk: DNS is resolved just
before each request, so a hostile resolver could rebind between validation and
connect (use egress filtering where that matters).
"""

from __future__ import annotations

import ipaddress
import os
import socket
import time
from urllib.parse import urljoin, urlparse

import requests
from langchain.tools import tool

from .config import MAX_RESEARCH_WORDS, MAX_SEARCH_RESULTS, SERPER_API_KEY

REQUEST_TIMEOUT_SECONDS = 10
SERPER_ENDPOINT = "https://google.serper.dev/search"
MAX_PAGE_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 3
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def _is_public_ip(value: str) -> bool:
    """True only for publicly routable unicast IPs."""
    try:
        ip = ipaddress.ip_address(value.split("%", 1)[0])
    except ValueError:
        return False
    if getattr(ip, "ipv4_mapped", None) is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _resolve_host(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses: list[str] = []
    for info in infos:
        try:
            address = info[4][0]
        except (IndexError, TypeError):
            continue
        if address not in addresses:
            addresses.append(address)
    return addresses


def _validate_public_url(url: str) -> str:
    """Return ``url`` if it is an http(s) URL on a public host, else raise ValueError."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("only http(s) URLs are supported")
    raw = url.strip()
    if any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise ValueError("URL contains control characters")
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("only http(s) URLs are supported")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URLs containing credentials are not allowed")
    hostname = (parsed.hostname or "").rstrip(".").lower()
    if not hostname:
        raise ValueError("only http(s) URLs are supported")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError("URL has an invalid port") from exc
    if not (1 <= port <= 65535):
        raise ValueError("URL has an invalid port")
    try:
        ipaddress.ip_address(hostname)
        is_literal = True
    except ValueError:
        is_literal = False
    if is_literal:
        # Never hand IP literals to the resolver; validate them directly.
        if not _is_public_ip(hostname):
            raise ValueError("URL resolves to a non-public address")
        return raw
    try:
        addresses = _resolve_host(hostname, port)
    except OSError as exc:
        raise ValueError("could not resolve hostname") from exc
    if not addresses:
        raise ValueError("hostname did not resolve to any address")
    if any(not _is_public_ip(address) for address in addresses):
        raise ValueError("URL resolves to a non-public address")
    return raw


@tool
def search_web(query: str) -> str:
    """Search the web for current information about a topic."""
    api_key = os.getenv("SERPER_API_KEY") or SERPER_API_KEY
    if not api_key:
        return "Error: SERPER_API_KEY is not configured."

    try:
        response = requests.post(
            SERPER_ENDPOINT,
            headers={
                "X-API-KEY": api_key,
                "Content-Type": "application/json",
            },
            json={"q": query},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        return f"Error: web search request failed ({type(exc).__name__})."
    except ValueError:
        return "Error: web search returned a non-JSON response."

    if not isinstance(data, dict):
        return "Error: unexpected web search response."

    organic = data.get("organic")
    if organic is None:
        organic = []
    if not isinstance(organic, list):
        return "Error: unexpected web search response."

    results = []
    for result in organic[:MAX_SEARCH_RESULTS]:
        if not isinstance(result, dict):
            continue
        results.append(
            "\n".join(
                [
                    f"Title: {result.get('title')}",
                    f"URL: {result.get('link')}",
                    f"Snippet: {result.get('snippet')}",
                ]
            )
        )

    return "\n\n".join(results) if results else "No search results found."


@tool
def fetch_page(url: str) -> str:
    """Fetch and extract readable text from a web page."""
    try:
        current = _validate_public_url(url)
    except ValueError as exc:
        return f"Error fetching page: {exc}."

    deadline = time.monotonic() + REQUEST_TIMEOUT_SECONDS
    response = None
    try:
        for _hop in range(MAX_REDIRECTS + 1):
            if time.monotonic() >= deadline:
                return "Error fetching page: Timeout"
            response = requests.get(
                current,
                timeout=REQUEST_TIMEOUT_SECONDS,
                headers={"User-Agent": "Mozilla/5.0"},
                allow_redirects=False,
                stream=True,
            )
            status_code = getattr(response, "status_code", 200)
            if status_code in REDIRECT_STATUSES:
                headers = getattr(response, "headers", None) or {}
                location = headers.get("Location")
                close = getattr(response, "close", None)
                if callable(close):
                    close()
                response = None
                if not location:
                    return "Error fetching page: redirect is missing a Location header"
                try:
                    current = _validate_public_url(urljoin(current, location))
                except ValueError as exc:
                    return f"Error fetching page: {exc}."
                continue
            break
        else:
            return "Error fetching page: too many redirects"

        response.raise_for_status()

        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=16384):
            if time.monotonic() >= deadline:
                return "Error fetching page: Timeout"
            if not chunk:
                continue
            remaining = MAX_PAGE_BYTES - total
            if remaining <= 0:
                break
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8")
            chunks.append(chunk[:remaining])
            total += min(len(chunk), remaining)
            if total >= MAX_PAGE_BYTES:
                break
        raw = b"".join(chunks)
        encoding = getattr(response, "encoding", None) or "utf-8"
        html = raw.decode(encoding, errors="replace")

        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for element in soup(["script", "style", "nav", "footer"]):
            element.decompose()

        text = soup.get_text(separator=" ", strip=True)
        text = " ".join(text.split())
        if not text:
            return "Error fetching page: no readable text found."

        # Prevent enormous pages (character cap; existing config name kept).
        return text[:MAX_RESEARCH_WORDS]
    except Exception as exc:  # tool boundary: errors are returned to the agent
        return f"Error fetching page: {type(exc).__name__}"
    finally:
        if response is not None:
            close = getattr(response, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
