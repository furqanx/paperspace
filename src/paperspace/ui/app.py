"""
Streamlit dashboard untuk paperspace.

Jalankan dengan:
    uv run streamlit run src/paperspace/ui/app.py

Views tersedia:
  🌌 Latent Space  — UMAP 2D scatter plot semua paper
  🕸️  Graph         — citation graph / similarity graph (pyvis HTML)
  🔍 Search        — hybrid keyword + semantic search
  📋 List          — daftar paper terbaru dengan filter
"""
from __future__ import annotations

import json
import yaml
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

# ─── Config ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.parent.parent   # project root
CONFIG_PATH = ROOT / "config.yaml"

@st.cache_resource
def load_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)

# ─── Page setup ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Paperspace",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

config = load_config()

st.title("🌌 Paperspace")
st.caption("Personal paper intelligence — fully local")

# ─── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Navigation")
    view = st.radio("View", ["🌌 Latent Space", "🕸️ Graph", "🔍 Search", "📋 List"])

    st.divider()
    st.header("Filters")
    categories = st.multiselect(
        "Categories",
        options=config["sources"]["arxiv"]["categories"],
        default=config["sources"]["arxiv"]["categories"],
    )
    # TODO: date range, venue filter

    st.divider()
    if st.button("🔄 Run Daily Update", use_container_width=True):
        st.info("Running ingestion... (belum diimplementasi)")

# ─── Views ──────────────────────────────────────────────────────────────────
if view == "🌌 Latent Space":
    st.subheader("Latent Space Visualization")
    st.info("💡 Setiap titik = satu paper. Titik yang berdekatan = paper semantically mirip.")
    # TODO: load embeddings → UMAP → plotly scatter
    st.warning("Belum ada data. Jalankan ingestion terlebih dahulu.")

elif view == "🕸️ Graph":
    st.subheader("Paper Graph")
    tab1, tab2 = st.tabs(["Similarity Graph", "Citation Graph"])
    with tab1:
        st.info("Similarity graph — hubungan berdasarkan kedekatan embedding.")
        # TODO: load pyvis HTML dan tampilkan via st.components.v1.html
    with tab2:
        st.info("Citation graph — siapa mengutip siapa.")

elif view == "🔍 Search":
    st.subheader("Search Papers")
    query = st.text_input("Query", placeholder="contoh: retrieval augmented generation")
    mode = st.radio("Mode", ["hybrid", "semantic", "keyword"], horizontal=True)
    if query:
        st.info(f"Mencari: '{query}' (mode: {mode}) — belum diimplementasi")
        # TODO: panggil Searcher.search(query, mode=mode)

elif view == "📋 List":
    st.subheader("Recent Papers")
    st.info("Daftar paper terbaru dari semua sumber.")
    # TODO: load dari Database.get_all() dan tampilkan sebagai tabel
