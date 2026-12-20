"""Build the single-copy LanceDB tables (Scholar and MENTORED) for all retrieval lenses.

Scholar stores five searchable vector columns prefixed for easy discovery in DataProbe:
- t1_text_emb:  768-d Nomic embedding of concatenated node profile WITH scholar name.
- t2_text_emb:  768-d Nomic embedding of concatenated node profile WITHOUT scholar name.
- p1_cat_hv:    4096-d int16 MAP categorical property hypervector (stored losslessly as float16).
- p2_hybrid_hv: 4096-d int16 MAP hybrid property hypervector (p1 + Rademacher-projected motivation).
- s0_identity_hv / s1_structure_hv: paired 4096-d int16 MAP identity and directed neighbourhood HVs.
"""

import json

import lancedb
import polars as pl
import pyarrow as pa

from hdc import (
    DIM,
    EMB_DIM,
    Float16ColumnBuilder,
    encode_categorical_property,
    encode_hybrid_property,
    encode_structure_row,
    identity_hv,
    vectors_to_float16_column,
)
from util import ROOT, STORE, embedder, graph_engine

SCHOLAR_SCHEMA = pa.schema(
    [
        ("id", pa.int64()),
        ("source_id", pa.string()),
        ("name", pa.string()),
        ("is_laureate", pa.bool_()),
        ("birth_country", pa.string()),
        ("birth_city", pa.string()),
        ("prize_category", pa.string()),
        ("affiliations", pa.string()),
        ("motivation", pa.string()),
        ("t1_profile_text", pa.string()),
        ("t2_profile_text", pa.string()),
        ("t1_text_emb", pa.list_(pa.float32(), EMB_DIM)),
        ("t2_text_emb", pa.list_(pa.float32(), EMB_DIM)),
        ("p1_cat_hv", pa.list_(pa.float16(), DIM)),
        ("p2_hybrid_hv", pa.list_(pa.float16(), DIM)),
    ]
)
MENTORED_SCHEMA = pa.schema([("mentor_id", pa.int64()), ("mentee_id", pa.int64())])


def _affiliations(record: dict) -> list[str]:
    institutions: list[str] = []
    for prize in record.get("prizes", []):
        for aff in prize.get("affiliations", []):
            inst = aff.get("nameNow") or aff.get("name")
            if inst and inst not in institutions:
                institutions.append(inst)
    return institutions


def _motivation(record: dict) -> str:
    if record["type"] != "laureate":
        return ""
    return "; ".join(p["motivation"] for p in record.get("prizes", []) if p.get("motivation"))


def _birth_field(record: dict, primary: str, fallback: str) -> str:
    bp = record.get("birthPlace") or {}
    return bp.get(primary) or bp.get(fallback) or ""


def _prize_categories(record: dict) -> str:
    cats = [p["category"] for p in record.get("prizes", []) if p.get("category")]
    return ", ".join(dict.fromkeys(cats))


def build_profile_text(record: dict, *, include_name: bool) -> str:
    """Build the concatenated node text passed to the Nomic embedding model."""
    if record["type"] != "laureate":
        return record["name"] if include_name else ""

    prize_clauses = [
        f"{p['category']} ({p['awardYear']}): {p.get('motivation', '')}"
        for p in record.get("prizes", [])
    ]
    institutions = _affiliations(record)
    birth_city = _birth_field(record, "cityNow", "city")
    birth_country = _birth_field(record, "countryNow", "country")

    parts = [record["name"]] if include_name else []
    if prize_clauses:
        parts.append("; ".join(prize_clauses))
    if institutions:
        parts.append(f"Affiliated with {', '.join(institutions)}")
    if birth_city and birth_country:
        parts.append(f"Born in {birth_city}, {birth_country}")
    elif birth_country:
        parts.append(f"Born in {birth_country}")
    return ". ".join(parts) + "."


def _stream_structures(graph):
    """Yield one int16 structural hypervector per CSR node without materializing N x D."""
    in_offsets = graph.in_indptr.to_pylist()
    out_offsets = graph.out_indptr.to_pylist()
    incoming = graph.in_indices.to_pylist()
    outgoing = graph.out_indices.to_pylist()
    for u in range(graph.num_nodes):
        mentors = incoming[in_offsets[u] : in_offsets[u + 1]]
        mentees = outgoing[out_offsets[u] : out_offsets[u + 1]]
        yield encode_structure_row(mentors, mentees)


def main():
    scholars = json.loads((ROOT / "data/scholars.json").read_text())
    # Dense integer IDs are required by lance-csr; keep original IDs in source_id.
    ids = {s["id"]: i for i, s in enumerate(scholars)}
    edges = pl.read_json(ROOT / "data/mentorship_edges.json").select(
        pl.col("mentor_id", "mentee_id").replace_strict(ids)
    )

    t1_texts = [build_profile_text(s, include_name=True) for s in scholars]
    t2_texts = [build_profile_text(s, include_name=False) for s in scholars]
    motivations = [_motivation(s) for s in scholars]

    model = embedder()
    # Embed t1 for all scholars (non-laureates embed their bare name for entity resolution).
    t1_embs = list(model.embed(["search_document: " + text for text in t1_texts]))

    # Store NULL in t2_text_emb for the 2,721 non-laureates who have no non-name attributes.
    # Embedding an empty string for every non-laureate would stack 79% of rows on one identical
    # vector, hijacking PC1 in DataProbe's 3D SVD view and squishing the 726 laureates into a
    # thin cluster; both LanceDB search and DataProbe natively skip NULL vector rows.
    laureate_indices = [i for i, s in enumerate(scholars) if s["type"] == "laureate"]
    laureate_t2_embs = list(
        model.embed(["search_document: " + t2_texts[i] for i in laureate_indices])
    )
    t2_embs: list[object] = [None] * len(scholars)
    for idx, emb in zip(laureate_indices, laureate_t2_embs, strict=True):
        t2_embs[idx] = emb

    # Embed Nobel motivations only for laureates to feed p2_hybrid_hv's Rademacher projection.
    laureate_mot_embs = list(
        model.embed(["search_document: " + motivations[i] for i in laureate_indices])
    )
    mot_emb_by_idx = dict(zip(laureate_indices, laureate_mot_embs, strict=True))

    # Stream p1 and p2 in one pass into float16 Arrow columns without building an N x D tensor.
    p1_builder = Float16ColumnBuilder()
    p2_builder = Float16ColumnBuilder()
    for idx, record in enumerate(scholars):
        cat_hv = encode_categorical_property(record)
        p1_builder.append(cat_hv)
        p2_builder.append(encode_hybrid_property(cat_hv, mot_emb_by_idx.get(idx)))
    p1_col = p1_builder.finish()
    p2_col = p2_builder.finish()

    nodes = pa.Table.from_pydict(
        {
            "id": list(ids.values()),
            "source_id": list(ids),
            "name": [s["name"] for s in scholars],
            "is_laureate": [s["type"] == "laureate" for s in scholars],
            "birth_country": [_birth_field(s, "countryNow", "country") for s in scholars],
            "birth_city": [_birth_field(s, "cityNow", "city") for s in scholars],
            "prize_category": [_prize_categories(s) for s in scholars],
            "affiliations": [", ".join(_affiliations(s)) for s in scholars],
            "motivation": motivations,
            "t1_profile_text": t1_texts,
            "t2_profile_text": t2_texts,
            "t1_text_emb": t1_embs,
            "t2_text_emb": t2_embs,
            "p1_cat_hv": p1_col,
            "p2_hybrid_hv": p2_col,
        },
        schema=SCHOLAR_SCHEMA,
    )

    db = lancedb.connect(STORE)
    # on_bad_vectors="null" lets LanceDB preserve intentional Arrow NULLs on non-laureate rows.
    db.create_table("Scholar", nodes, mode="overwrite", on_bad_vectors="null")
    db.create_table("MENTORED", edges.to_arrow().cast(MENTORED_SCHEMA), mode="overwrite")

    # Export directed CSR arrays directly from MENTORED to encode s0 and s1 in place.
    engine = graph_engine(use_csr=False)
    graph = engine.export_graph(["MENTORED"], directed=True)
    if len(graph.out_indices) != len(edges):
        raise ValueError("Expected one MENTORED row per distinct, valid mentor and mentee pair.")

    s0_col = vectors_to_float16_column(identity_hv(u) for u in range(graph.num_nodes))
    s1_col = vectors_to_float16_column(_stream_structures(graph))
    engine.write_node_column(graph, "s0_identity_hv", s0_col)
    engine.write_node_column(graph, "s1_structure_hv", s1_col)

    print(
        f"Built {STORE}: {len(nodes)} Scholars ({len(laureate_indices)} laureates), "
        f"{len(edges)} MENTORED edges, 6 vector/hypervector columns."
    )


if __name__ == "__main__":
    main()
