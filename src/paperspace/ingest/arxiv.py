"""
Ingest paper dari arXiv via RSS feed.

Setiap kategori (cs.AI, cs.LG, dll.) memiliki RSS feed harian:
  https://rss.arxiv.org/rss/cs.AI+cs.LG

Output: list[dict] dengan field standar paperspace.
"""
from __future__ import annotations

import feedparser
from loguru import logger
from datetime import datetime, timezone


ARXIV_RSS_BASE = "https://rss.arxiv.org/rss/{categories}"

PAPER_FIELDS = {
    "paper_id",
    "title",
    "abstract",
    "authors",
    "categories",
    "published_at",
    "url",
    "pdf_url",
    "source",
}


def fetch(categories: list[str], max_results: int = 50) -> list[dict]:
    """
    Fetch paper terbaru dari arXiv untuk kategori yang diberikan.

    Args:
        categories: list kategori arXiv, misal ["cs.AI", "cs.LG"]
        max_results: maksimal paper yang dikembalikan per kategori

    Returns:
        list[dict] — setiap dict mengikuti skema PAPER_FIELDS
    """
    cat_str = "+".join(categories)
    url = ARXIV_RSS_BASE.format(categories=cat_str)
    logger.info(f"Fetching arXiv RSS: {url}")

    feed = feedparser.parse(url)
    papers = []

    for entry in feed.entries[:max_results]:
        paper_id = entry.get("id", "").split("/abs/")[-1].strip()
        paper = {
            "paper_id":     f"arxiv:{paper_id}",
            "title":        entry.get("title", "").replace("\n", " ").strip(),
            "abstract":     entry.get("summary", "").replace("\n", " ").strip(),
            "authors":      [a.get("name", "") for a in entry.get("authors", [])],
            "categories":   [t.get("term", "") for t in entry.get("tags", [])],
            "published_at": _parse_date(entry.get("published", "")),
            "url":          f"https://arxiv.org/abs/{paper_id}",
            "pdf_url":      f"https://arxiv.org/pdf/{paper_id}",
            "source":       "arxiv",
        }
        papers.append(paper)

    logger.info(f"Fetched {len(papers)} papers from arXiv ({cat_str})")
    return papers


def _parse_date(date_str: str) -> str:
    """Parse tanggal RSS ke format ISO 8601."""
    try:
        import email.utils
        dt = email.utils.parsedate_to_datetime(date_str)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        return datetime.now(timezone.utc).isoformat()
