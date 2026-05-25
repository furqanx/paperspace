"""
Graph builder — membuat dua jenis graph:

1. Citation Graph   — edge dari paper yang mengutip ke paper yang dikutip
2. Similarity Graph — edge antara paper dengan cosine similarity tinggi

Output: NetworkX DiGraph / Graph yang bisa di-visualisasi dengan pyvis.
"""
from __future__ import annotations

from pathlib import Path
import networkx as nx
from loguru import logger


def build_similarity_graph(
    paper_ids: list[str],
    embeddings,           # np.ndarray shape (N, D)
    metadatas: list[dict],
    threshold: float = 0.82,
    max_edges_per_node: int = 10,
) -> nx.Graph:
    """
    Buat similarity graph dari embedding vectors.

    Edge dibuat antara dua paper jika cosine similarity > threshold.
    """
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    logger.info(f"Building similarity graph for {len(paper_ids)} papers...")
    sim_matrix = cosine_similarity(embeddings)

    G = nx.Graph()
    for i, pid in enumerate(paper_ids):
        meta = metadatas[i] if i < len(metadatas) else {}
        G.add_node(pid, label=meta.get("title", pid)[:60], **meta)

    for i in range(len(paper_ids)):
        # Ambil top-k neighbors berdasarkan similarity
        scores = sim_matrix[i].copy()
        scores[i] = 0   # hilangkan self-loop
        top_k_idx = np.argsort(scores)[::-1][:max_edges_per_node]
        for j in top_k_idx:
            if scores[j] >= threshold:
                G.add_edge(paper_ids[i], paper_ids[j], weight=float(scores[j]))

    logger.info(f"Similarity graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def build_citation_graph(citations: list[tuple[str, str]],
                          paper_meta: dict[str, dict]) -> nx.DiGraph:
    """
    Buat directed citation graph dari edge list.

    Args:
        citations: list of (source_paper_id, cited_paper_id)
        paper_meta: dict mapping paper_id → metadata dict
    """
    G = nx.DiGraph()
    for pid, meta in paper_meta.items():
        G.add_node(pid, label=meta.get("title", pid)[:60])
    for src, tgt in citations:
        G.add_edge(src, tgt)

    logger.info(f"Citation graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def export_html(graph: nx.Graph | nx.DiGraph, output_path: str | Path,
                title: str = "Paper Graph") -> Path:
    """
    Export graph ke file HTML interaktif menggunakan pyvis.
    Bisa langsung dibuka di browser.
    """
    from pyvis.network import Network

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    net = Network(height="800px", width="100%", bgcolor="#1a1a2e",
                  font_color="white", directed=isinstance(graph, nx.DiGraph))
    net.from_nx(graph)
    net.set_options("""
    {
      "physics": { "barnesHut": { "gravitationalConstant": -8000 } },
      "nodes": { "size": 8, "font": { "size": 10 } },
      "edges": { "width": 0.5, "color": { "opacity": 0.4 } }
    }
    """)
    net.write_html(str(output_path))
    logger.info(f"Graph exported to: {output_path}")
    return output_path
