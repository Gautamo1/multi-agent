"""Tools for web research (Serper search + page text extraction)."""

from __future__ import annotations

import os
from urllib.parse import urlparse

import requests
from langchain.tools import tool

from .config import MAX_RESEARCH_WORDS, MAX_SEARCH_RESULTS, SERPER_API_KEY

REQUEST_TIMEOUT_SECONDS = 10
SERPER_ENDPOINT = "https://google.serper.dev/search"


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

    results = []
    for result in (data.get("organic") or [])[:MAX_SEARCH_RESULTS]:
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
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "Error fetching page: only http(s) URLs are supported."

    try:
        response = requests.get(
            url,
            timeout=REQUEST_TIMEOUT_SECONDS,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()

        from bs4 import BeautifulSoup

        soup = BeautifulSoup(response.text, "html.parser")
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
