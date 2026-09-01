"""Tools for web research."""

import requests
from langchain.tools import tool
from config import SERPER_API_KEY, MAX_SEARCH_RESULTS, MAX_RESEARCH_WORDS


@tool
def search_web(query: str) -> str:
    """Search the web for current information about a topic."""
    
    response = requests.post(
        "https://google.serper.dev/search",
        headers={
            "X-API-KEY": SERPER_API_KEY,
            "Content-Type": "application/json"
        },
        json={"q": query}
    )
    
    response.raise_for_status()
    data = response.json()
    
    results = []
    for result in data.get("organic", [])[:MAX_SEARCH_RESULTS]:
        results.append(
            f"""
            Title: {result.get('title')}
            URL: {result.get('link')}
            Snippet: {result.get('snippet')}
            """
        )
    
    return "\n".join(results)


@tool
def fetch_page(url: str) -> str:
    """Fetch and extract readable text from a web page."""
    
    try:
        response = requests.get(
            url,
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        
        response.raise_for_status()
        
        from bs4 import BeautifulSoup
        
        soup = BeautifulSoup(response.text, "html.parser")
        
        # Remove elements that aren't useful
        for element in soup(["script", "style", "nav", "footer"]):
            element.decompose()
        
        text = soup.get_text(separator=" ", strip=True)
        
        # Prevent enormous pages
        return text[:MAX_RESEARCH_WORDS]
    
    except Exception as e:
        return f"Error fetching page: {e}"
