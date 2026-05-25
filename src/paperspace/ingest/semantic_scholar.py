"""
Enrich paper metadata dari Semantic Scholar API.

Digunakan untuk menambahkan:
- citation count
- reference list (untuk citation graph)
- venue / journal name
- external IDs (DOI, MAG, dll.)

Docs: https://api.semanticscholar.org/api-docs/
"""
from __future__ import annotations

import httpx
from loguru import logger

S2_BASE = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "title,abstract,authors,year,citationCount,references,externalIds,venue,publicationTypes"


def enrich(paper_id: str, api_key: str = "") -> dict | None:
    """
    Ambil metadata lengkap dari Semantic Scholar untuk satu paper.

    Args:
        paper_id: arXiv ID seperti "2310.12345" atau S2 paper ID
        api_key:  API key opsional — tingkatkan rate limit

    Returns:
        dict metadata dari S2, atau None jika tidak ditemukan
    """
    headers = {"x-api-key": api_key} if api_key else {}
    url = f"{S2_BASE}/paper/arXiv:{paper_id}"
    params = {"fields": S2_FIELDS}

    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url, headers=headers, params=params)
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as e:
        logger.warning(f"S2 API error for {paper_id}: {e.response.status_code}")
        return None
    except Exception as e:
        logger.error(f"Failed to fetch S2 data for {paper_id}: {e}")
        return None


def search(query: str, limit: int = 20, api_key: str = "") -> list[dict]:
    """
    Cari paper di Semantic Scholar berdasarkan query teks.

    Returns:
        list[dict] paper metadata
    """
    headers = {"x-api-key": api_key} if api_key else {}
    url = f"{S2_BASE}/paper/search"
    params = {"query": query, "limit": limit, "fields": S2_FIELDS}

    try:
        with httpx.Client(timeout=15.0) as client:
            response = client.get(url, headers=headers, params=params)
            response.raise_for_status()
            data = response.json()
            return data.get("data", [])
    except Exception as e:
        logger.error(f"S2 search failed: {e}")
        return []
