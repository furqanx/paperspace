"""
Script daily update — bisa dijalankan manual atau via scheduler.

Alur:
  1. Fetch paper baru dari arXiv (+ opsional Semantic Scholar)
  2. Insert ke SQLite — skip duplikat otomatis
  3. Embed paper yang belum di-embed
  4. Simpan vektor ke ChromaDB
  5. (Opsional) Build / update graph

Jalankan:
    uv run python scripts/daily_update.py
"""
from __future__ import annotations

import sys
from pathlib import Path
import yaml
from loguru import logger
from rich.console import Console
from rich.progress import track

# Tambahkan src ke path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from paperspace.ingest.arxiv import fetch as arxiv_fetch
from paperspace.storage.database import Database
from paperspace.storage.vector_store import VectorStore
from paperspace.embed.embedder import Embedder

console = Console()
ROOT = Path(__file__).parent.parent


def load_config():
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def run():
    config = load_config()
    console.rule("[bold cyan]Paperspace — Daily Update[/bold cyan]")

    # ── Init components ───────────────────────────────────────────────────
    db = Database(config["storage"]["sqlite_file"])
    vs = VectorStore(config["storage"]["chroma_dir"])
    embedder = Embedder(
        model_name=config["embedding"]["model"],
        device=config["embedding"]["device"],
        batch_size=config["embedding"]["batch_size"],
    )

    # ── Step 1: Fetch ──────────────────────────────────────────────────────
    console.print("\n[bold]Step 1:[/bold] Fetching papers from arXiv...")
    arxiv_cfg = config["sources"]["arxiv"]
    papers = arxiv_fetch(
        categories=arxiv_cfg["categories"],
        max_results=arxiv_cfg["max_results_per_category"],
    )
    new_count = db.insert_papers(papers)
    console.print(f"  → {len(papers)} fetched, [green]{new_count} new[/green]")

    # ── Step 2: Embed ──────────────────────────────────────────────────────
    console.print("\n[bold]Step 2:[/bold] Embedding unprocessed papers...")
    to_embed = db.get_unembedded(limit=500)
    if not to_embed:
        console.print("  → Semua paper sudah di-embed. Selesai.")
    else:
        texts = [p["abstract"] or p["title"] for p in to_embed]
        ids   = [p["paper_id"] for p in to_embed]
        metas = [{
            "title": p["title"],
            "published_at": p.get("published_at", ""),
            "categories": p.get("categories", ""),
            "source": p.get("source", ""),
        } for p in to_embed]

        console.print(f"  → Embedding {len(to_embed)} papers...")
        vectors = embedder.encode(texts)

        vs.add(
            paper_ids=ids,
            embeddings=vectors.tolist(),
            documents=texts,
            metadatas=metas,
        )
        db.mark_embedded(ids)
        console.print(f"  → [green]{len(ids)} papers embedded and stored.[/green]")

    # ── Summary ────────────────────────────────────────────────────────────
    console.rule()
    console.print(f"[bold]Total papers in DB:[/bold] {db.count()}")
    console.print(f"[bold]Total vectors in ChromaDB:[/bold] {vs.count()}")
    console.rule("[bold green]Done![/bold green]")


if __name__ == "__main__":
    run()
