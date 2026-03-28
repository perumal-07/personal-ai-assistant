"""
tools/search_tools.py
Tavily-powered web search tool functions used by the Search Agent.
"""

import re
import httpx
from config.settings import TAVILY_API_KEY
from utils.logger import get_logger

logger = get_logger(__name__)


def normalize_search_query(query: str) -> str:
    """Normalize a user prompt into a concise search query.

    This helps when the model (or user) passes a full instruction or multi-step
    sentence instead of a focused search query.

    Examples:
        "Search the web for latest AI news today" -> "latest AI news today"
        "Please find me info on Python typing" -> "Python typing"
    """

    if not query or not isinstance(query, str):
        return ""

    q = query.strip()

    # Iteratively remove common leading instructions/prefixes.
    prefix_patterns = [
        r"^(?:please\s+)?(?:search(?:\s+the\s+web)?(?:\s+for)?|find|lookup|look\s+up|show\s+me|tell\s+me\s+about|what(?:'s|\s+is)?|who\s+is|give\s+me(?:\s+the)?)(?:\s+|:)",
        r"^(?:please\s+)?(?:find|search)\s+me\s+",
        r"^(?:please\s+)?(?:query|q)\s*[:\-]\s*",
        r"^(?:and|then|also|also,)\s+",
    ]

    for _ in range(5):  # repeat to strip nested prefixes
        prior = q
        for pat in prefix_patterns:
            q = re.sub(pat, "", q, flags=re.I)
        if q == prior:
            break

    # If the query contains multiple tasks, pick the most search-like part.
    if re.search(r"\band\b|\bthen\b|;|&", q, re.I):
        parts = [p.strip() for p in re.split(r"\b(?:and|then|also|&)\b", q, flags=re.I) if p.strip()]
        if len(parts) > 1:
            # Prefer the last segment, since queries often end with the search task.
            for part in reversed(parts):
                # Strip leading prefixes again for chosen part.
                part_clean = part
                for pat in prefix_patterns:
                    part_clean = re.sub(pat, "", part_clean, flags=re.I)
                if re.search(r"\b(news|latest|today|update|information|info|what|who|how|why|when)\b", part_clean, re.I):
                    q = part_clean
                    break
            else:
                q = parts[-1]

    # Remove remaining leading filler like "me"/"me info".
    q = re.sub(r"^me\s+(?:info(?:rmation)?\s+(?:on\s+)?)?", "", q, flags=re.I)

    # Trim trailing punctuation.
    q = q.strip(" ?!.,;:\n")

    return q or query.strip()


def web_search(query: str, max_results: int = 5, include_link: bool = False) -> str:
    """Search the web using Tavily API, scrape each result URL for full content, and return rich results."""

    query = normalize_search_query(query)

    if not query:
        return "No search query could be extracted from the input. Please try a shorter, focused query."

    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=TAVILY_API_KEY)
        raw = client.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
            include_answer=True,
        )

        answer = raw.get("answer", "").strip()
        results = raw.get("results", [])
        
        if not results and not answer:
            return "No results found."

        summary = f"Search Query: {query}\n"
        if answer:
            summary += f"Tavily AI Answer: {answer}\n\n"
        else:
            summary += "Tavily AI Answer: No specific AI answer was generated.\n\n"

        summary += "Top 5 Findings:\n"
        
        for i, r in enumerate(results[:5], 1):
            title = r.get("title", "No Title").strip()
            content = r.get("content", "").strip()
            
            # Clean up extreme noise (Image dumps, copyright, headers, timestamps)
            content = re.sub(r'[\w\-]+\.(?:jpg|png|jpeg|gif|webp)(?:\s+vrtc)?(?:\s+clean)?(?:\s+thumb)?', '', content, flags=re.I)
            content = re.sub(r'(?:©|Copyright).*?(?:\.|$)', '', content, flags=re.I)
            content = re.sub(r'(?:Download the CNN app|Scan the QR code|Live Updates|Subscriber briefings\b).*', '', content, flags=re.I)
            content = re.sub(r'^(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\s*[:\-]?\s*)+\s*(?:\.\.\.\s*)?', '', content, flags=re.I)
            content = re.sub(r'#{1,6}\s*', '', content)
            content = re.sub(r'\[.*?\]', '', content)
            content = re.sub(r'\s+', ' ', content).strip()
            
            # Extract sentences properly and ensure we ONLY show fully finished sentences
            raw_sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z])', content) if len(s.strip()) > 15]
            
            complete_sentences = []
            for s in raw_sentences:
                if re.search(r'[.!?](?:\s|”|")*$', s):
                    complete_sentences.append(s)
            
            if complete_sentences:
                # Show up to 2 fully complete sentences
                content = " ".join(complete_sentences[:2])
            elif raw_sentences:
                # Fallback to the first chunk and add a period if missing
                content = raw_sentences[0]
                if not content.endswith('.'):
                    content += "."
            else:
                # If no sentences could be parsed cleanly, truncate gracefully at the last full word
                if not content.endswith('.'):
                    content = content.rsplit(' ', 1)[0] + "."
            
            summary += f"**{i}. {title[:70]}**\n   - {content}\n\n"

        logger.info(f"Web search returned Tavily Answer and {len(results[:5])} items for: {query[:60]}")
        return summary.strip()

    except Exception as e:
        logger.error(f"Web search error: {e}")
        return f"Error: {str(e)}"


def get_page_content(url: str) -> str:
    """
    Fetch and clean text content from a specific URL.
    Returns plain text stripped of HTML tags (first 8000 chars).
    """
    try:
        response = httpx.get(
            url, timeout=15, follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        )
        response.raise_for_status()
        html = response.text

        # Remove script, style, nav, footer blocks
        html = re.sub(r"<(script|style|nav|footer|header|aside)[^>]*>[\s\S]*?</\1>", "", html, flags=re.I)
        # Strip all remaining HTML tags
        text = re.sub(r"<[^>]+>", " ", html)
        # Collapse whitespace
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        logger.info(f"Fetched page content from: {url}")
        return text[:8000]
    except Exception as e:
        logger.error(f"Page fetch error for {url}: {e}")
        return f"Error fetching page: {str(e)}"
