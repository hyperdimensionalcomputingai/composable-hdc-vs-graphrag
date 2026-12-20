"""Shared paths, Nomic embedder, and Lance CSR graph configuration."""

from functools import lru_cache
from pathlib import Path

import lance_csr
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "nobel_network"
MODEL = "nomic-ai/nomic-embed-text-v1.5-Q"

# Both the structural encoder and Cypher queries use the same MENTORED direction.
GRAPH_CONFIG = (
    lance_csr.GraphConfig.builder()
    .node_table("Scholar", "id")
    .rel_table("MENTORED", "Scholar", "Scholar", "mentor_id", "mentee_id")
    .build()
)


def graph_engine(*, use_csr: bool):
    """Open a read-only lance-csr Cypher engine against the shared Lance store."""
    return lance_csr.CypherEngine(GRAPH_CONFIG, lance_csr.DirNamespace(str(STORE)), use_csr=use_csr)


@lru_cache(maxsize=1)
def embedder() -> TextEmbedding:
    """Return a cached local quantized Nomic text embedding model."""
    return TextEmbedding(MODEL, cache_dir=str(ROOT / ".fastembed_cache"))
