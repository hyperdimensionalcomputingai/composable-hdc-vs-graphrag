"""Shared paths, text embedder and Lance graph configuration."""

from pathlib import Path

import lance_csr
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "lance_store"
MODEL = "nomic-ai/nomic-embed-text-v1.5-Q"

# The encoder and Cypher queries share the same direction for MENTORED.
GRAPH_CONFIG = (
    lance_csr.GraphConfig.builder()
    .node_table("Scholar", "id")
    .rel_table("MENTORED", "Scholar", "Scholar", "mentor_id", "mentee_id")
    .build()
)


def graph_engine(*, use_csr):
    return lance_csr.CypherEngine(GRAPH_CONFIG, lance_csr.DirNamespace(str(STORE)), use_csr=use_csr)


def embedder():
    return TextEmbedding(MODEL, cache_dir=str(ROOT / ".fastembed_cache"))
