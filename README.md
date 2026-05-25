# 🌌 Paperspace

Personal paper intelligence system — **fully local**, tidak perlu cloud.

## Features

| Feature | Status |
|---------|--------|
| 📡 Daily ingestion dari arXiv RSS | 🟡 Skeleton |
| 🧠 Embedding via `allenai-specter2` | 🟡 Skeleton |
| 🗄️ Storage: SQLite + ChromaDB | 🟡 Skeleton |
| 🌌 Latent space visualization (UMAP + Plotly) | 🔴 TODO |
| 🕸️ Citation + Similarity graph (NetworkX + pyvis) | 🔴 TODO |
| 🔍 Hybrid search (FTS5 + semantic) | 🟡 Skeleton |
| 📊 Streamlit dashboard | 🟡 Skeleton |
| 🤖 Local LLM Q&A via Ollama | 🔴 Optional |

## Quickstart

```bash
# 1. Install dependencies
uv sync

# 2. Edit konfigurasi (pilih kategori arXiv, model, dll.)
nano config.yaml

# 3. Jalankan update pertama
uv run python scripts/daily_update.py

# 4. Buka dashboard
uv run streamlit run src/paperspace/ui/app.py
```

## Struktur Project

```
paperspace/
├── config.yaml                  # ← edit di sini untuk kustomisasi
├── src/paperspace/
│   ├── ingest/
│   │   ├── arxiv.py             # fetch dari arXiv RSS
│   │   └── semantic_scholar.py  # enrich metadata (citation, venue)
│   ├── storage/
│   │   ├── database.py          # SQLite + FTS5
│   │   └── vector_store.py      # ChromaDB
│   ├── embed/
│   │   └── embedder.py          # sentence-transformers
│   ├── graph/
│   │   └── builder.py           # NetworkX + pyvis
│   ├── search/
│   │   └── searcher.py          # Hybrid RRF search
│   └── ui/
│       └── app.py               # Streamlit dashboard
├── scripts/
│   └── daily_update.py          # jalankan manual atau via scheduler
└── data/                        # dibuat otomatis saat pertama dijalankan
    ├── papers.db                # SQLite
    ├── chroma/                  # ChromaDB vectors
    └── pdfs/                    # PDF files (opsional)
```

## Optional Extras

```bash
# Kalau ingin parsing PDF
uv sync --extra pdf

# Kalau ingin local LLM via Ollama
uv sync --extra llm

# Kalau ingin auto-clustering topik (BERTopic)
uv sync --extra topics
```

## Model Embedding

Default: `allenai-specter2` — dilatih pada citation pairs dari scientific paper.
Bisa diganti di `config.yaml` → `embedding.model`.
