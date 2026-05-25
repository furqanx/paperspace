"""
paperspace — Personal Paper Intelligence System
================================================
Fully local tool untuk:
- Ingest paper harian dari arXiv, Semantic Scholar, Papers With Code
- Embed menggunakan sentence-transformers (allenai-specter2)
- Simpan di SQLite (metadata) + ChromaDB (vectors)
- Visualisasi latent space (UMAP + Plotly)
- Visualisasi graph (citation + similarity, via NetworkX + pyvis)
- Hybrid search (FTS5 keyword + semantic vector)
- Dashboard Streamlit
"""
__version__ = "0.1.0"
