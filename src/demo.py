"""Part 1 (3-lens exploration) and Part 2 (structural hypervector retrieval & supernode chunking).

All vector and hypervector similarity searches execute directly in LanceDB without
materializing an N x D matrix in TorchHD. Only anchor rows are fetched into Python.
"""

import json
import tempfile
from collections import defaultdict

import lancedb
import pyarrow as pa
import torchhd

from graph import (
    csr_degree_stats,
    mentors_and_mentees,
    resolve_names,
    run_naive_graphrag,
    shared_neighbourhood,
    three_hop_physics_from,
    verify_anchor_clues,
)
from hdc import (
    AFFILIATED_SCHOLAR,
    MENTEE,
    MENTOR,
    as_int16,
    bundle_all,
    dot_score,
    encode_structure_chunks,
    vectors_to_float16_column,
)
from util import ROOT, STORE, graph_engine

# Anchor scholars resolved via exact scalar filtering on Scholar.name.
ANCHOR_NAMES = {
    "thomson": "J.J. Thomson",
    "rutherford": "Ernest Rutherford",
    "bohr": "Niels Bohr",
    "aage_bohr": "Aage N. Bohr",
    "born": "Max Born",
    "sommerfeld": "Arnold Sommerfeld",
    "heisenberg": "Werner Heisenberg",
    "pauli": "Wolfgang Pauli",
    "second_mentee": "James Chadwick",
    "weisskopf": "Viktor Weisskopf",
}

# Unbinding threshold halfway between a true match (+1.0) and orthogonal crosstalk noise (~0.0).
# At D = 4096 and k <= 40 bundled terms, noise std is sqrt(k / 4096) <= 0.099 (> 5 sigma margin).
MATCH_THRESHOLD = 0.5

# Max combined relationships packed into one batched frontier query during multi-hop unbinding.
# Keeps crosstalk below 0.5 for exact 3-hop recovery at D = 4096 (at cap = 50, noise starts leaking).
BUNDLE_CAPACITY = 40

# Fixed chunk size for RAG-style structural chunking of supernodes at D = 4096.
# For unbinding (Q = 1), sigma = sqrt(32 / 4096) = 0.088 (~5.7 sigma margin at threshold 0.5).
# For a 4-clue query (Q = 4), per-chunk sigma = sqrt(4 * 32 / 4096) = 0.177.
SUPERNODE_CHUNK_SIZE = 32

# LanceDB top-k cap for normal-degree scans: 2x BUNDLE_CAPACITY (and > max MENTORED degree of 33)
# so .limit() never truncates true hits clearing MATCH_THRESHOLD.
SHORTLIST_LIMIT = 2 * BUNDLE_CAPACITY

# Number of top hits displayed in neighbour and clue-ranking tables.
TOP_K = 5


def fetch_int16_vectors(scholars, ids: list[int], column: str) -> dict[int, object]:
    """Fetch only the requested Scholar rows and decode their float16 lists back to int16."""
    unique_ids = sorted(set(ids))
    if not unique_ids:
        return {}
    id_list = ", ".join(str(i) for i in unique_ids)
    rows = (
        scholars.search()
        .where(f"id IN ({id_list})")
        .select(["id", column])
        .limit(len(unique_ids))
        .to_list()
    )
    return {row["id"]: as_int16(row[column]) for row in rows if row[column] is not None}


def _search_vectors(scholars, query_vec, column: str, metric: str, *, limit: int, where=None):
    """Run an exact LanceDB vector search directly on the Scholar table."""
    query = (
        scholars.search(query_vec, vector_column_name=column)
        .distance_type(metric)
        .select(["id", "name", "is_laureate", "birth_country", "prize_category", "_distance"])
    )
    if where is not None:
        query = query.where(where)
    return query.limit(limit).to_list()


def search_dot(scholars, query_int16, column: str, *, limit=SHORTLIST_LIMIT, where=None):
    """Run an exact unnormalized dot-product search directly inside LanceDB."""
    hits = _search_vectors(
        scholars, query_int16.half().tolist(), column, "dot", limit=limit, where=where
    )
    for hit in hits:
        hit["score"] = dot_score(hit["_distance"])
    return hits


def search_cosine(scholars, query_vec, column: str, *, limit=TOP_K, where=None):
    """Run an exact cosine similarity search directly inside LanceDB (matches DataProbe)."""
    hits = _search_vectors(scholars, query_vec, column, "cosine", limit=limit, where=where)
    for hit in hits:
        hit["cosine"] = 1.0 - hit["_distance"]
    return hits


def matching_identities(
    scholars,
    query_int16,
    *,
    threshold=MATCH_THRESHOLD,
    limit=SHORTLIST_LIMIT,
    where=None,
):
    """Unbind target: return Scholar rows whose s0_identity_hv dot score clears threshold."""
    hits = search_dot(scholars, query_int16, "s0_identity_hv", limit=limit, where=where)
    return [hit for hit in hits if hit["score"] > threshold]


def compare_three_lenses(scholars, scholar_id: int, *, limit=TOP_K) -> dict:
    """Compare nearest neighbours of one scholar across e1, e2, and e3."""
    cols = ["id", "name", "e1_text_emb", "e2_property_hv", "e3_structure_hv"]
    row = scholars.search().where(f"id = {scholar_id}").select(cols).limit(1).to_list()[0]
    exclude_self = f"id != {scholar_id}"

    # Cosine views mirror DataProbe's "Nearest by cosine" panel; e3 also reports exact dot/D.
    return {
        "anchor": row["name"],
        "e1_text_emb": search_cosine(
            scholars, row["e1_text_emb"], "e1_text_emb", limit=limit, where=exclude_self
        ),
        "e2_property_hv": search_cosine(
            scholars, row["e2_property_hv"], "e2_property_hv", limit=limit, where=exclude_self
        ),
        "e3_structure_dot": search_dot(
            scholars,
            as_int16(row["e3_structure_hv"]),
            "e3_structure_hv",
            limit=limit,
            where=exclude_self,
        ),
        "e3_structure_cos": search_cosine(
            scholars, row["e3_structure_hv"], "e3_structure_hv", limit=limit, where=exclude_self
        ),
    }


def run_q1_unbinding(scholars, rutherford_id: int) -> list[str]:
    """Q1: Recover Rutherford's laureate mentees via 1-hop unbinding on e3_structure_hv."""
    rutherford_e3 = fetch_int16_vectors(scholars, [rutherford_id], "e3_structure_hv")[rutherford_id]
    # Bipolar roles are self-inverse (MENTEE ⊗ MENTEE = 1), so binding again unbinds mentees.
    query = torchhd.bind(MENTEE, rutherford_e3)
    hits = matching_identities(scholars, query, where="is_laureate = true")
    return sorted(hit["name"] for hit in hits)


def expand_frontier_batched(
    scholars,
    frontier_ids: list[int],
    degrees: list[int],
    *,
    role=MENTEE,
    capacity: int = BUNDLE_CAPACITY,
    where=None,
) -> tuple[dict[int, str], int]:
    """Expand one hop via capacity-budgeted frontier batching on e3_structure_hv.

    Groups frontier nodes into bundles whose combined relationship count stays within `capacity`,
    keeping crosstalk below MATCH_THRESHOLD while reducing the number of LanceDB scans.
    """
    vectors = fetch_int16_vectors(scholars, frontier_ids, "e3_structure_hv")
    batches: list[list[object]] = []
    current_batch: list[object] = []
    current_terms = 0
    for uid in sorted(vectors):
        deg = degrees[uid]
        if current_batch and current_terms + deg > capacity:
            batches.append(current_batch)
            current_batch = []
            current_terms = 0
        current_batch.append(vectors[uid])
        current_terms += deg
    if current_batch:
        batches.append(current_batch)

    found: dict[int, str] = {}
    for batch in batches:
        query = torchhd.bind(role, bundle_all(batch))
        for hit in matching_identities(scholars, query, where=where):
            found[hit["id"]] = hit["name"]
    return found, len(batches)


def run_q2_conflicting_clues_to_three_hop(
    scholars, engine, ids: dict[str, int], degrees: list[int], *, limit=TOP_K
) -> dict:
    """Q2: Recover anchor from conflicting clues, diagnose bad clue, and expand 3 hops.

    Step 1: Bundle 3 true + 1 misattributed mentorship clue in e3_structure_hv space and decompose
            per-clue additive dot scores to pinpoint the bogus clue.
    Step 2: Verify the 3 real anchor relationships in lance-csr Cypher.
    Step 3: Traverse 3 hops from the recovered anchor to Physics Nobel laureates via both
            lance-csr (fast CSR path) and capacity-budgeted e3 unbinding (algebraic fidelity).
    """
    clue_spec = [
        ("mentor Thomson", "mentor", ids["thomson"]),
        ("mentor Rutherford", "mentor", ids["rutherford"]),
        ("mentee Heisenberg", "mentee", ids["heisenberg"]),
        ("mentee Chadwick", "mentee", ids["second_mentee"]),
    ]
    identities = fetch_int16_vectors(scholars, [cid for _, _, cid in clue_spec], "s0_identity_hv")
    clues = [
        (label, torchhd.bind(MENTOR if direction == "mentor" else MENTEE, identities[cid]))
        for label, direction, cid in clue_spec
    ]

    query = bundle_all(vec for _, vec in clues)
    top_hits = search_dot(scholars, query, "e3_structure_hv", limit=limit)
    top_ids = [h["id"] for h in top_hits]
    id_filter = "id IN (" + ", ".join(str(i) for i in top_ids) + ")"

    # Because dot product distributes over bundling, per-clue scores sum to the total score.
    clue_scores: dict[str, dict[int, float]] = {}
    for label, vec in clues:
        rows = search_dot(scholars, vec, "e3_structure_hv", limit=limit, where=id_filter)
        clue_scores[label] = {row["id"]: row["score"] for row in rows}

    candidates = [
        {
            "id": hit["id"],
            "name": hit["name"],
            "contributions": {label: clue_scores[label][hit["id"]] for label, _ in clues},
            "total": hit["score"],
        }
        for hit in top_hits
    ]

    anchor_id = candidates[0]["id"]
    anchor_name = candidates[0]["name"]
    anchor_verification = verify_anchor_clues(engine, anchor_id, clue_spec)

    # Fast CSR 3-hop path over the exact same Lance tables.
    csr_3hop = three_hop_physics_from(engine, anchor_id)

    # Algebraic fidelity check: 3-hop capacity-budgeted unbinding on Scholar.lance alone.
    hop1, scans1 = expand_frontier_batched(scholars, [anchor_id], degrees)
    hop2, scans2 = expand_frontier_batched(scholars, list(hop1), degrees)
    hop3, scans3 = expand_frontier_batched(
        scholars, list(hop2), degrees, where="prize_category LIKE '%Physics%'"
    )

    return {
        "candidates": candidates,
        "anchor_id": anchor_id,
        "anchor_name": anchor_name,
        "anchor_verification": anchor_verification,
        "csr_3hop": csr_3hop,
        "hdc_3hop": {
            "laureates": sorted(hop3.values()),
            "frontier_sizes": (1, len(hop1), len(hop2)),
            "scans_per_hop": (scans1, scans2, scans3),
            "total_scans": scans1 + scans2 + scans3,
            "unbatched_scans": 1 + len(hop1) + len(hop2),
        },
    }


def _affiliation_country_members(scholars) -> tuple[dict[str, list[int]], dict[int, str]]:
    """Map affiliation countries in data/scholars.json to Scholar.id lists and id -> name."""
    raw = json.loads((ROOT / "data/scholars.json").read_text())
    rows = (
        scholars.search()
        .where("is_laureate = true")
        .select(["id", "source_id", "name"])
        .limit(scholars.count_rows())
        .to_list()
    )
    source_to_id = {row["source_id"]: row["id"] for row in rows}
    id_to_name = {row["id"]: row["name"] for row in rows}

    members: dict[str, set[int]] = defaultdict(set)
    for record in raw:
        uid = source_to_id.get(record["id"])
        if uid is None:
            continue
        for prize in record.get("prizes", []):
            for aff in prize.get("affiliations", []):
                country = aff.get("countryNow") or aff.get("country")
                if country:
                    members[country].add(uid)
    return {country: sorted(uids) for country, uids in members.items()}, id_to_name


def _create_country_tables(
    tmp_db, country_members: dict[str, list[int]], identities: dict[int, object], chunk_size: int
):
    """Build unchunked (1 HV/country) and chunked (B terms/chunk) LanceDB tables in tmp_db."""
    unchunked_names, unchunked_degs, unchunked_vecs = [], [], []
    chunk_names, chunk_ids, chunk_sizes, chunk_vecs = [], [], [], []

    for country, uids in sorted(country_members.items()):
        pairs = [(AFFILIATED_SCHOLAR, identities[uid]) for uid in uids]
        unchunked_names.append(country)
        unchunked_degs.append(len(uids))
        # Unchunked baseline: cram every connected laureate into one single 4,096-d hypervector.
        unchunked_vecs.append(bundle_all(torchhd.bind(role, ident) for role, ident in pairs))

        # Fixed-capacity chunked layout: split high-degree nodes like long documents in RAG.
        for cid, chunk_vec in enumerate(encode_structure_chunks(pairs, chunk_size=chunk_size)):
            chunk_names.append(country)
            chunk_ids.append(cid)
            chunk_sizes.append(min(chunk_size, len(uids) - cid * chunk_size))
            chunk_vecs.append(chunk_vec)

    unchunked_tbl = tmp_db.create_table(
        "CountryUnchunked",
        pa.table(
            {
                "country": unchunked_names,
                "degree": unchunked_degs,
                "structure_hv": vectors_to_float16_column(unchunked_vecs),
            }
        ),
    )
    chunked_tbl = tmp_db.create_table(
        "CountryChunked",
        pa.table(
            {
                "country": chunk_names,
                "chunk_id": chunk_ids,
                "chunk_size": chunk_sizes,
                "structure_hv": vectors_to_float16_column(chunk_vecs),
            }
        ),
    )
    return unchunked_tbl, chunked_tbl


def _eval_supernode_unbinding(
    scholars,
    unchunked_tbl,
    chunked_tbl,
    target_country: str,
    true_ids: set[int],
    chunk_size: int,
    threshold: float,
) -> dict:
    """Q3a: Unbind all laureates of target_country (unchunked vs chunked) against Scholar."""
    escaped = target_country.replace("'", "''")
    unchunked_row = (
        unchunked_tbl.search()
        .where(f"country = '{escaped}'")
        .select(["structure_hv"])
        .limit(1)
        .to_list()[0]
    )
    q_unchunked = torchhd.bind(AFFILIATED_SCHOLAR, as_int16(unchunked_row["structure_hv"]))
    # Pass the full Scholar row count so unchunked false positives are not artificially truncated.
    hits_unchunked = matching_identities(
        scholars, q_unchunked, threshold=threshold, limit=scholars.count_rows()
    )
    pred_unchunked = {h["id"] for h in hits_unchunked}

    chunk_rows = (
        chunked_tbl.search()
        .where(f"country = '{escaped}'")
        .select(["chunk_id", "structure_hv"])
        .limit(chunked_tbl.count_rows())
        .to_list()
    )
    # Keep the LanceDB hit cap safely above chunk_size so large chunks (e.g. B=100) never truncate.
    chunk_limit = max(SHORTLIST_LIMIT, 2 * chunk_size)
    pred_chunked: set[int] = set()
    for row in chunk_rows:
        q_chunk = torchhd.bind(AFFILIATED_SCHOLAR, as_int16(row["structure_hv"]))
        for hit in matching_identities(scholars, q_chunk, threshold=threshold, limit=chunk_limit):
            pred_chunked.add(hit["id"])

    return {
        "num_chunks": len(chunk_rows),
        "unchunked": {
            "tp": len(pred_unchunked & true_ids),
            "fp": len(pred_unchunked - true_ids),
            "fn": len(true_ids - pred_unchunked),
        },
        "chunked": {
            "tp": len(pred_chunked & true_ids),
            "fp": len(pred_chunked - true_ids),
            "fn": len(true_ids - pred_chunked),
        },
    }


def _eval_supernode_clues(
    unchunked_tbl,
    chunked_tbl,
    country_members: dict[str, list[int]],
    identities: dict[int, object],
    id_to_name: dict[int, str],
    target_country: str,
    threshold: float,
) -> dict:
    """Q3b: Score 3 true + 1 non-target clues: unchunked bundled vs per-clue thresholded MaxSim.

    Each (role, neighbour) pair lives in at most one chunk of a node. Scoring one clue at a time
    and taking the max chunk score per node (thresholded at `threshold`) keeps per-chunk noise at
    sqrt(B / D) regardless of clue count Q, prevents false positives from summing across large
    hubs, and yields per-clue attribution for free.
    """
    target_ids = country_members[target_country]
    target_set = set(target_ids)
    # Pick 3 true clues spread across distinct chunks + 1 deterministic non-target laureate.
    step = len(target_ids) // 3
    true_clue_ids = [target_ids[0], target_ids[step], target_ids[2 * step]]
    bogus_clue_id = next(uid for uid in sorted(identities) if uid not in target_set)
    bogus_countries = sorted(c for c, uids in country_members.items() if bogus_clue_id in uids)

    clue_items = [
        (id_to_name[uid], torchhd.bind(AFFILIATED_SCHOLAR, identities[uid]))
        for uid in (*true_clue_ids, bogus_clue_id)
    ]
    bundled_query = bundle_all(vec for _, vec in clue_items)

    u_hits = (
        unchunked_tbl.search(bundled_query.half().tolist(), vector_column_name="structure_hv")
        .distance_type("dot")
        .select(["country", "degree", "_distance"])
        .limit(unchunked_tbl.count_rows())
        .to_list()
    )
    unchunked_ranking = [
        {"country": h["country"], "degree": h["degree"], "score": dot_score(h["_distance"])}
        for h in u_hits
    ]

    # Per-clue thresholded MaxSim over structural hypervector chunks:
    #   score(u) = sum_{q in clues} (max_{c in chunks(u)} dot(q, c)/D if > threshold else 0)
    per_country_clues: dict[str, dict[str, float]] = defaultdict(dict)
    for label, clue_vec in clue_items:
        c_hits = (
            chunked_tbl.search(clue_vec.half().tolist(), vector_column_name="structure_hv")
            .distance_type("dot")
            .select(["country", "chunk_id", "_distance"])
            .limit(chunked_tbl.count_rows())
            .to_list()
        )
        best_by_country: dict[str, float] = {}
        for h in c_hits:
            sc = dot_score(h["_distance"])
            country = h["country"]
            if country not in best_by_country or sc > best_by_country[country]:
                best_by_country[country] = sc
        for country, best_sc in best_by_country.items():
            if best_sc > threshold:
                per_country_clues[country][label] = best_sc

    chunked_ranking = [
        {
            "country": country,
            "degree": len(country_members[country]),
            "contributions": {label: contrib.get(label, 0.0) for label, _ in clue_items},
            "score": sum(contrib.values()),
        }
        for country, contrib in sorted(
            per_country_clues.items(), key=lambda item: -sum(item[1].values())
        )
    ]

    return {
        "true_clue_names": [id_to_name[uid] for uid in true_clue_ids],
        "bogus_clue_name": id_to_name[bogus_clue_id],
        "bogus_clue_countries": bogus_countries,
        "unchunked_top": unchunked_ranking[:TOP_K],
        "chunked_maxsim": chunked_ranking,
    }


def run_q3_supernode_chunking(
    scholars,
    *,
    target_country: str = "USA",
    chunk_size: int = SUPERNODE_CHUNK_SIZE,
    threshold: float = MATCH_THRESHOLD,
) -> dict:
    """Q3: Real Nobel supernode (USA, deg=384) — unchunked vs fixed-capacity structural chunks.

    Reads stored Scholar.s0_identity_hv rows without mutating nobel_network/, writing temporary
    unchunked and chunked Country tables into a scratch LanceDB directory so every search runs
    through LanceDB's exact dot-product scan.
    """
    country_members, id_to_name = _affiliation_country_members(scholars)
    all_laureate_ids = sorted({uid for uids in country_members.values() for uid in uids})
    identities = fetch_int16_vectors(scholars, all_laureate_ids, "s0_identity_hv")
    target_ids = country_members[target_country]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = lancedb.connect(tmpdir)
        unchunked_tbl, chunked_tbl = _create_country_tables(
            tmp_db, country_members, identities, chunk_size
        )
        unbinding = _eval_supernode_unbinding(
            scholars,
            unchunked_tbl,
            chunked_tbl,
            target_country,
            set(target_ids),
            chunk_size,
            threshold,
        )
        clues = _eval_supernode_clues(
            unchunked_tbl,
            chunked_tbl,
            country_members,
            identities,
            id_to_name,
            target_country,
            threshold,
        )
        total_chunks = chunked_tbl.count_rows()

    return {
        "country": target_country,
        "degree": len(target_ids),
        "chunk_size": chunk_size,
        "num_chunks": unbinding["num_chunks"],
        "total_countries": len(country_members),
        "total_chunks": total_chunks,
        "unbinding_unchunked": unbinding["unchunked"],
        "unbinding_chunked": unbinding["chunked"],
        "true_clue_names": clues["true_clue_names"],
        "bogus_clue_name": clues["bogus_clue_name"],
        "bogus_clue_countries": clues["bogus_clue_countries"],
        "clues_unchunked_top": clues["unchunked_top"],
        "clues_chunked_maxsim": clues["chunked_maxsim"],
    }


def _fmt_hits(hits: list[dict], key: str) -> str:
    return ", ".join(f"{h['name']} ({h[key]:.3f}{'' if h['is_laureate'] else '*'})" for h in hits)


def print_report(scholars, engine, ids: dict[str, int]) -> None:
    """Print Part 1 (Post 1 three-lens view) and Part 2 (Post 2 structural retrieval + chunking)."""
    print("=" * 84)
    print("PART 1: THREE VECTOR LENSES OVER ONE LANCE TABLE (* = non-laureate scholar)")
    print("=" * 84)
    for key in ("bohr", "aage_bohr", "born", "heisenberg"):
        comp = compare_three_lenses(scholars, ids[key])
        print(f"\nAnchor: {comp['anchor']}")
        print(f"  e1_text_emb     (cos, text) : {_fmt_hits(comp['e1_text_emb'], 'cosine')}")
        print(f"  e2_property_hv  (cos, prop) : {_fmt_hits(comp['e2_property_hv'], 'cosine')}")
        print(f"  e3_structure_hv (cos, 3D)   : {_fmt_hits(comp['e3_structure_cos'], 'cosine')}")
        print(f"  e3_structure_hv (dot/D)     : {_fmt_hits(comp['e3_structure_dot'], 'score')}")

    bohr_born = shared_neighbourhood(engine, ids["bohr"], ids["born"])
    bohr_sommerfeld = shared_neighbourhood(engine, ids["bohr"], ids["sommerfeld"])
    weisskopf_links = mentors_and_mentees(engine, ids["weisskopf"])
    print("\nDataProbe discovery trail verification (Cypher over MENTORED):")
    print(
        f"  Bohr <-> Born       : direct={bohr_born['direct_relationships']}, "
        f"shared_mentors={bohr_born['shared_mentors']}, "
        f"shared_mentees({len(bohr_born['shared_mentees'])})={bohr_born['shared_mentees']}"
    )
    print(
        f"  Bohr <-> Sommerfeld : direct={bohr_sommerfeld['direct_relationships']}, "
        f"shared_mentors={bohr_sommerfeld['shared_mentors']}, "
        f"shared_mentees({len(bohr_sommerfeld['shared_mentees'])})={bohr_sommerfeld['shared_mentees']}"
    )
    print(
        f"  Viktor Weisskopf*   : mentors({len(weisskopf_links['mentors'])})={weisskopf_links['mentors']}, "
        f"mentees({len(weisskopf_links['mentees'])})={weisskopf_links['mentees']}"
    )

    print("\n" + "=" * 84)
    print("PART 2: STRUCTURAL HYPERVECTORS + LANCE-CSR OVER ONE LANCE STORE")
    print("=" * 84)

    deg = csr_degree_stats(engine, scholars)
    print(
        f"\n--- CSR degree check ({deg['num_nodes']} nodes, {deg['num_relationships']} MENTORED relationships) ---"
    )
    print(
        f"  Max degree: {deg['max_degree']} ({deg['max_node_name']}: "
        f"{deg['max_in_degree']} in, {deg['max_out_degree']} out) | "
        f"median={deg['median_degree']}, p95={deg['p95_degree']}, p99={deg['p99_degree']}"
    )

    naive = run_naive_graphrag(engine, ids)
    q1_hdc = run_q1_unbinding(scholars, ids["rutherford"])
    q2 = run_q2_conflicting_clues_to_three_hop(scholars, engine, ids, deg["degrees"])

    print("\n--- Q1. Fidelity proof: 1-hop exact unbinding (Rutherford's laureate mentees) ---")
    print(f"  Naive GraphRAG ({len(naive['Q1'])}): {', '.join(naive['Q1'])}")
    print(f"  Structural HDC ({len(q1_hdc)}): {', '.join(q1_hdc)}")

    print(
        "\n--- Q2. Conflicting clues + additive attribution -> 3-hop Physics Nobel descendants ---"
    )
    print(
        f"  Naive GraphRAG (strict 4-relationship MATCH): "
        f"{naive['Q2_strict_anchor'] or 'No match (0 rows; 3-hop pipeline stalls at Step 0)'}"
    )
    soft_fmt = ", ".join(f"{r['name']} ({r['matches']}/4)" for r in naive["Q2_soft_count"])
    print(f"  Cypher soft-count baseline (OPTIONAL MATCH) : {soft_fmt}")
    labels = list(q2["candidates"][0]["contributions"])
    header = (
        f"  {'Rank':<5} {'Scholar':<22} "
        + " ".join(f"{label:>18}" for label in labels)
        + f" {'Total':>8}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for rank, row in enumerate(q2["candidates"], start=1):
        parts = " ".join(f"{row['contributions'][label]:>+18.2f}" for label in labels)
        print(f"  {rank:<5} {row['name']:<22} {parts} {row['total']:>8.2f}")

    ver = q2["anchor_verification"]
    print(
        f"  Cypher anchor verify ({q2['anchor_name']}): "
        f"verified={ver['verified']}, spurious={ver['spurious']}"
    )

    csr_3 = q2["csr_3hop"]
    hdc_3 = q2["hdc_3hop"]
    print(
        f"  3-hop Physics laureates via lance-csr ({len(csr_3['laureates'])}, "
        f"{len(csr_3['non_laureate_bridge_paths'])}/{len(csr_3['paths'])} paths cross non-laureates):"
    )
    print(f"    {', '.join(csr_3['laureates'])}")
    print(
        f"  3-hop algebraic fidelity check via batched e3 unbinding (cap={BUNDLE_CAPACITY}): "
        f"{len(hdc_3['laureates'])}/{len(csr_3['laureates'])} exact match "
        f"in {hdc_3['total_scans']} scans {hdc_3['scans_per_hop']} "
        f"(vs {hdc_3['unbatched_scans']} unbatched per-node scans)"
    )
    print("  Sample 3-hop paths crossing metadata-free non-laureates (*):")
    for p in csr_3["non_laureate_bridge_paths"][:4]:
        h1 = p["hop1"] + ("" if p["hop1_laureate"] else "*")
        h2 = p["hop2"] + ("" if p["hop2_laureate"] else "*")
        print(f"    {q2['anchor_name']} -> {h1} -> {h2} -> {p['laureate']}")

    q3 = run_q3_supernode_chunking(scholars)
    print(
        f"\n--- Q3. Supernode resilience: real Nobel {q3['country']} (deg={q3['degree']}) "
        f"unchunked vs fixed-capacity chunks (B={q3['chunk_size']}) ---"
    )
    u_ub, c_ub = q3["unbinding_unchunked"], q3["unbinding_chunked"]
    print(
        f"  Q3a Unbinding {q3['country']} ({q3['degree']} laureates):\n"
        f"    Unchunked (1 HV)              : TP={u_ub['tp']}/{q3['degree']}, "
        f"FP={u_ub['fp']}, FN={u_ub['fn']}\n"
        f"    Chunked ({q3['num_chunks']} chunks of B={q3['chunk_size']})   : "
        f"TP={c_ub['tp']}/{q3['degree']}, FP={c_ub['fp']}, FN={c_ub['fn']}"
    )
    u_fmt = ", ".join(f"{h['country']} ({h['score']:.2f})" for h in q3["clues_unchunked_top"])
    c_fmt = ", ".join(f"{h['country']} ({h['score']:.2f})" for h in q3["clues_chunked_maxsim"])
    bogus_origin = "/".join(q3["bogus_clue_countries"])
    print(
        f"  Q3b Conflicting clues across {q3['total_countries']} countries "
        f"({q3['total_chunks']} total chunks):\n"
        f"    Clues: {', '.join(q3['true_clue_names'])} ({q3['country']}) "
        f"+ {q3['bogus_clue_name']} ({bogus_origin})\n"
        f"    Unchunked bundled top-5           : {u_fmt}\n"
        f"    Per-clue thresholded MaxSim (>0.5): {c_fmt} (0.00 for all other countries)"
    )


def main():
    scholars = lancedb.connect(STORE).open_table("Scholar")
    engine = graph_engine(use_csr=True)
    ids = resolve_names(scholars, ANCHOR_NAMES)
    print_report(scholars, engine, ids)


if __name__ == "__main__":
    main()
