"""Build LanceDB tables Scholar and MENTORED once for both retrieval methods."""

import json

import lancedb
import polars as pl
import pyarrow as pa

from hdc import DIM, encode
from util import ROOT, STORE, embedder, graph_engine

SCHOLAR = pa.schema(
    [
        ("id", pa.int64()),
        ("source_id", pa.string()),
        ("name", pa.string()),
        ("is_laureate", pa.bool_()),
        ("profile_text", pa.string()),
        ("embedding", pa.list_(pa.float32(), 768)),
    ]
)
MENTORED = pa.schema([("mentor_id", pa.int64()), ("mentee_id", pa.int64())])


def profile_text(record: dict) -> str:
    """Build the concatenated node profile text for the Naive GraphRAG baseline."""
    if record["type"] != "laureate":
        return record["name"]

    prize_clauses: list[str] = []
    institutions: list[str] = []
    for p in record.get("prizes", []):
        prize_clauses.append(f"{p['category']} ({p['awardYear']}): {p.get('motivation', '')}")
        for aff in p.get("affiliations", []):
            inst_name = aff.get("nameNow") or aff.get("name")
            if inst_name and inst_name not in institutions:
                institutions.append(inst_name)

    bp = record.get("birthPlace") or {}
    birth_city = bp.get("cityNow") or bp.get("city")
    birth_country = bp.get("countryNow") or bp.get("country")

    parts = [record["name"]]
    if prize_clauses:
        parts.append("; ".join(prize_clauses))
    if institutions:
        parts.append(f"Affiliated with {', '.join(institutions)}")
    if birth_city and birth_country:
        parts.append(f"Born in {birth_city}, {birth_country}")
    elif birth_country:
        parts.append(f"Born in {birth_country}")
    return ". ".join(parts) + "."


def hv_column(vectors):
    # The small integer sums in this graph are exactly representable as float16.
    values = pa.array(vectors.half().flatten().numpy())
    return pa.FixedSizeListArray.from_arrays(values, DIM)


def main():
    scholars = json.loads((ROOT / "data/scholars.json").read_text())
    # The CSR index needs integer endpoints. Keep the original IDs for provenance.
    ids = {s["id"]: i for i, s in enumerate(scholars)}
    edges = pl.read_json(ROOT / "data/mentorship_edges.json").select(
        pl.col("mentor_id", "mentee_id").replace_strict(ids)
    )

    profiles = [profile_text(s) for s in scholars]
    embeddings = list(embedder().embed(["search_document: " + text for text in profiles]))
    nodes = pa.Table.from_pydict(
        {
            "id": list(ids.values()),
            "source_id": list(ids),
            "name": [s["name"] for s in scholars],
            "is_laureate": [s["type"] == "laureate" for s in scholars],
            "profile_text": profiles,
            "embedding": embeddings,
        },
        schema=SCHOLAR,
    )

    db = lancedb.connect(STORE)
    db.create_table("Scholar", nodes, mode="overwrite")
    db.create_table("MENTORED", edges.to_arrow().cast(MENTORED), mode="overwrite")

    # export_graph builds its own CSR arrays. Skip the separate Cypher traversal index.
    engine = graph_engine(use_csr=False)
    graph = engine.export_graph(["MENTORED"], directed=True)
    if len(graph.out_indices) != len(edges):
        raise ValueError("Expected one MENTORED row per distinct, valid mentor and mentee pair.")

    identities, structures = encode(graph)
    # The export maps dense CSR positions back to Scholar.id for both writes.
    engine.write_node_column(graph, "identity_hv", hv_column(identities))
    engine.write_node_column(graph, "structure_hv", hv_column(structures))
    print(f"Stored {len(nodes)} Scholars and {len(edges)} MENTORED relationships in {STORE}")


if __name__ == "__main__":
    main()
