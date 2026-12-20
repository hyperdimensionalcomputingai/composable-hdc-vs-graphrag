"""Side-by-side comparison of 5 vector lenses and 5 retrieval patterns over one Lance store.

All vector and hypervector similarity searches execute directly in LanceDB without
materializing an N x D matrix in TorchHD. Only anchor rows are fetched into Python.
"""

import lancedb
import torchhd

from graph import (
    Q1_RUTHERFORD_LAUREATES,
    mentors_and_mentees,
    resolve_names,
    run_naive_graphrag,
    shared_neighbourhood,
    subgraph_mentorships,
)
from hdc import (
    MENTEE,
    MENTOR,
    ROLE_BIRTH_COUNTRY,
    ROLE_CATEGORY,
    ROLE_MOTIVATION,
    as_int16,
    bundle_all,
    dot_score,
    project_text_embedding,
    token_hv,
)
from util import STORE, embedder, graph_engine

# Anchor scholars resolved via t1_text_emb (simulating Naive GraphRAG entity resolution).
ANCHOR_NAMES = {
    "thomson": "J.J. Thomson",
    "rutherford": "Ernest Rutherford",
    "bohr": "Niels Bohr",
    "aage_bohr": "Aage N. Bohr",
    "born": "Max Born",
    "heisenberg": "Werner Heisenberg",
    "pauli": "Wolfgang Pauli",
    "second_mentee": "James Chadwick",
    "weisskopf": "Viktor Weisskopf",
}

# Candidate pool cap for LanceDB dot-product searches (above max scholar degree of 33).
SHORTLIST_LIMIT = 64
# Threshold halfway between a true matching term (~1.0) and orthogonal noise (~0.0).
MATCH_THRESHOLD = 0.5
# Number of top hits inspected in associative-first Q3 and neighbour comparisons.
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


def fetch_where_int16(scholars, where: str, column: str) -> dict[int, object]:
    """Fetch all non-null int16 hypervectors matching a scalar LanceDB predicate."""
    rows = (
        scholars.search().where(where).select(["id", column]).limit(scholars.count_rows()).to_list()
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


def matching_identities(scholars, query_int16, *, threshold=MATCH_THRESHOLD, where=None):
    """Unbind target: return Scholar rows whose s0_identity_hv dot score clears threshold."""
    hits = search_dot(scholars, query_int16, "s0_identity_hv", where=where)
    return [hit for hit in hits if hit["score"] > threshold]


def compare_five_lenses(scholars, scholar_id: int, *, limit=TOP_K) -> dict:
    """Compare nearest neighbours of one scholar across t1, t2, p1, p2, and s1."""
    cols = [
        "id",
        "name",
        "t1_text_emb",
        "t2_text_emb",
        "p1_cat_hv",
        "p2_hybrid_hv",
        "s1_structure_hv",
    ]
    row = scholars.search().where(f"id = {scholar_id}").select(cols).limit(1).to_list()[0]
    exclude_self = f"id != {scholar_id}"

    # Cosine views mirror DataProbe's "Nearest by cosine" panel; s1 also reports exact dot/D.
    return {
        "anchor": row["name"],
        "t1_text_emb": search_cosine(
            scholars, row["t1_text_emb"], "t1_text_emb", limit=limit, where=exclude_self
        ),
        "t2_text_emb": search_cosine(
            scholars, row["t2_text_emb"], "t2_text_emb", limit=limit, where=exclude_self
        ),
        "p1_cat_hv": search_cosine(
            scholars, row["p1_cat_hv"], "p1_cat_hv", limit=limit, where=exclude_self
        ),
        "p2_hybrid_hv": search_cosine(
            scholars, row["p2_hybrid_hv"], "p2_hybrid_hv", limit=limit, where=exclude_self
        ),
        "s1_structure_dot": search_dot(
            scholars,
            as_int16(row["s1_structure_hv"]),
            "s1_structure_hv",
            limit=limit,
            where=exclude_self,
        ),
        "s1_structure_cos": search_cosine(
            scholars, row["s1_structure_hv"], "s1_structure_hv", limit=limit, where=exclude_self
        ),
    }


def run_q1_unbinding(scholars, rutherford_id: int) -> list[str]:
    """Q1: Recover Rutherford's laureate mentees via 1-hop unbinding on s1_structure_hv."""
    rutherford_s1 = fetch_int16_vectors(scholars, [rutherford_id], "s1_structure_hv")[rutherford_id]
    # Bipolar roles are self-inverse (MENTEE ⊗ MENTEE = 1), so binding again unbinds mentees.
    query = torchhd.bind(MENTEE, rutherford_s1)
    hits = matching_identities(scholars, query, where="is_laureate = true")
    return sorted(hit["name"] for hit in hits)


def run_q2_multihop(scholars) -> list[str]:
    """Q2: 2-hop composition: Denmark-born -> mentee -> Physics laureate."""
    # Hop 1: bundle Denmark-born scholars' s1_structure_hv rows (7 scholars) and unbind mentees.
    denmark_s1 = fetch_where_int16(scholars, "birth_country = 'Denmark'", "s1_structure_hv")
    hop1_query = torchhd.bind(MENTEE, bundle_all(denmark_s1.values()))
    hop1_hits = matching_identities(scholars, hop1_query)

    # Hop 2: unbind each Hop-1 mentee individually to keep crosstalk well below bundling capacity.
    hop1_s1 = fetch_int16_vectors(scholars, [h["id"] for h in hop1_hits], "s1_structure_hv")
    laureates: set[str] = set()
    for structure in hop1_s1.values():
        hop2_query = torchhd.bind(MENTEE, structure)
        for hit in matching_identities(
            scholars, hop2_query, where="prize_category LIKE '%Physics%'"
        ):
            laureates.add(hit["name"])
    return sorted(laureates)


def run_q3_associative_first(scholars, engine, *, limit=TOP_K) -> dict:
    """Q3 (Associative-first -> Graph-later): Danish Physics atomic/nuclear scholars + edges.

    Compares Naive GraphRAG (t1_text_emb and t2_text_emb cosine search) against HypervectorRAG
    (composing a partial p2_hybrid_hv query with no SQL WHERE clause), then passes each top-k
    cohort into lance-csr to reveal directed MENTORED links among the retrieved scholars.
    """
    model = embedder()
    topic_text = "structure of atoms, atomic nuclei, and nuclear radiation"
    full_nl_query = f"Physics Nobel laureate born in Denmark researching {topic_text}"

    nl_emb = next(model.embed(["search_query: " + full_nl_query]))
    topic_emb = next(model.embed(["search_query: " + topic_text]))

    # Compose an algebraic partial query in p2_hybrid_hv space (no scalar SQL filter used).
    p2_query = bundle_all(
        [
            torchhd.bind(ROLE_CATEGORY, token_hv("category", "Physics")),
            torchhd.bind(ROLE_BIRTH_COUNTRY, token_hv("country", "Denmark")),
            torchhd.bind(ROLE_MOTIVATION, project_text_embedding(topic_emb)),
        ]
    )

    t1_hits = search_cosine(scholars, nl_emb, "t1_text_emb", limit=limit)
    t2_hits = search_cosine(scholars, nl_emb, "t2_text_emb", limit=limit)
    p2_hits = search_dot(scholars, p2_query, "p2_hybrid_hv", limit=limit)

    return {
        "t1_hits": t1_hits,
        "t1_edges": subgraph_mentorships(engine, [h["id"] for h in t1_hits]),
        "t2_hits": t2_hits,
        "t2_edges": subgraph_mentorships(engine, [h["id"] for h in t2_hits]),
        "p2_hits": p2_hits,
        "p2_edges": subgraph_mentorships(engine, [h["id"] for h in p2_hits]),
    }


def run_q4_graph_first_and_structural(scholars, engine, ids: dict[str, int]) -> dict:
    """Q4: Graph-first -> associative-later (p2) AND structural discovery -> graph verify (s1)."""
    # Q4a (Graph-first -> Associative-later): fetch Rutherford's 12 laureate mentees via Cypher,
    # then rank those exact 12 scholars in p2_hybrid_hv space by atomic/radiation motivation.
    mentee_ids = engine.execute(Q1_RUTHERFORD_LAUREATES, {"rutherford": ids["rutherford"]})[
        "id"
    ].to_pylist()
    if mentee_ids:
        id_filter = "id IN (" + ", ".join(str(i) for i in mentee_ids) + ")"
        model = embedder()
        topic_emb = next(
            model.embed(
                ["search_query: investigation of atomic structure and radiation from atoms"]
            )
        )
        mot_query = torchhd.bind(ROLE_MOTIVATION, project_text_embedding(topic_emb))
        p2_ranked = search_dot(scholars, mot_query, "p2_hybrid_hv", limit=TOP_K, where=id_filter)
    else:
        p2_ranked = []

    # Q4b (Structural similarity -> Graph verification): find Bohr's and Heisenberg's closest
    # structural peers via s1_structure_hv, then verify their shared neighbourhoods in Cypher.
    bohr_s1 = fetch_int16_vectors(scholars, [ids["bohr"]], "s1_structure_hv")[ids["bohr"]]
    bohr_peers = search_dot(
        scholars, bohr_s1, "s1_structure_hv", limit=TOP_K, where=f"id != {ids['bohr']}"
    )
    bohr_born_graph = shared_neighbourhood(engine, ids["bohr"], ids["born"])

    heis_s1 = fetch_int16_vectors(scholars, [ids["heisenberg"]], "s1_structure_hv")[
        ids["heisenberg"]
    ]
    heis_peers = search_dot(
        scholars, heis_s1, "s1_structure_hv", limit=TOP_K, where=f"id != {ids['heisenberg']}"
    )
    heis_pauli_graph = shared_neighbourhood(engine, ids["heisenberg"], ids["pauli"])

    return {
        "rutherford_mentees_p2_ranked": p2_ranked,
        "bohr_structural_peers": bohr_peers,
        "bohr_born_verified": bohr_born_graph,
        "heisenberg_structural_peers": heis_peers,
        "heisenberg_pauli_verified": heis_pauli_graph,
    }


def run_q5_conflicting_clues(scholars, ids: dict[str, int], *, limit=TOP_K) -> list[dict]:
    """Q5: Bundle 3 true + 1 misattributed mentorship clue and inspect additive contributions."""
    clue_ids = [ids["thomson"], ids["rutherford"], ids["heisenberg"], ids["second_mentee"]]
    identities = fetch_int16_vectors(scholars, clue_ids, "s0_identity_hv")

    clues = [
        ("mentor Thomson", torchhd.bind(MENTOR, identities[ids["thomson"]])),
        ("mentor Rutherford", torchhd.bind(MENTOR, identities[ids["rutherford"]])),
        ("mentee Heisenberg", torchhd.bind(MENTEE, identities[ids["heisenberg"]])),
        ("mentee Chadwick", torchhd.bind(MENTEE, identities[ids["second_mentee"]])),
    ]
    query = bundle_all(vec for _, vec in clues)
    top_hits = search_dot(scholars, query, "s1_structure_hv", limit=limit)
    top_ids = [h["id"] for h in top_hits]
    id_filter = "id IN (" + ", ".join(str(i) for i in top_ids) + ")"

    # Because dot product distributes over bundling, per-clue scores sum to the total score.
    clue_scores: dict[str, dict[int, float]] = {}
    for label, vec in clues:
        rows = search_dot(scholars, vec, "s1_structure_hv", limit=limit, where=id_filter)
        clue_scores[label] = {row["id"]: row["score"] for row in rows}

    return [
        {
            "name": hit["name"],
            "contributions": {label: clue_scores[label][hit["id"]] for label, _ in clues},
            "total": hit["score"],
        }
        for hit in top_hits
    ]


def _fmt_hits(hits: list[dict], key: str) -> str:
    return ", ".join(f"{h['name']} ({h[key]:.3f}{'' if h['is_laureate'] else '*'})" for h in hits)


def print_report(scholars, engine, ids: dict[str, int]) -> None:
    """Print Part 1 (five-lens visual comparison) and Part 2 (five-query GraphRAG comparison)."""
    print("=" * 84)
    print("PART 1: FIVE VECTOR LENSES OVER ONE LANCE TABLE (* = non-laureate scholar)")
    print("=" * 84)
    for key in ("bohr", "aage_bohr", "born", "heisenberg"):
        comp = compare_five_lenses(scholars, ids[key])
        print(f"\nAnchor: {comp['anchor']}")
        print(f"  t1_text_emb (cos, w/ name)  : {_fmt_hits(comp['t1_text_emb'], 'cosine')}")
        print(f"  t2_text_emb (cos, no name)  : {_fmt_hits(comp['t2_text_emb'], 'cosine')}")
        print(f"  p1_cat_hv   (cos, cat only) : {_fmt_hits(comp['p1_cat_hv'], 'cosine')}")
        print(f"  p2_hybrid_hv (cos, cat+mot) : {_fmt_hits(comp['p2_hybrid_hv'], 'cosine')}")
        print(f"  s1_structure_hv (cos, 3D)   : {_fmt_hits(comp['s1_structure_cos'], 'cosine')}")
        print(f"  s1_structure_hv (dot/D)     : {_fmt_hits(comp['s1_structure_dot'], 'score')}")

    weisskopf_links = mentors_and_mentees(engine, ids["weisskopf"])
    print("\nDataProbe discovery trail verification (Viktor Weisskopf, non-laureate):")
    print(f"  Mentors ({len(weisskopf_links['mentors'])}): {', '.join(weisskopf_links['mentors'])}")
    print(f"  Mentees ({len(weisskopf_links['mentees'])}): {', '.join(weisskopf_links['mentees'])}")

    print("\n" + "=" * 84)
    print("PART 2: FIVE RETRIEVAL PATTERNS — NAIVE GRAPHRAG vs PROPERTY-HV vs STRUCTURAL HDC")
    print("=" * 84)

    naive = run_naive_graphrag(engine, ids)
    q1_hdc = run_q1_unbinding(scholars, ids["rutherford"])
    q2_hdc = run_q2_multihop(scholars)
    q3 = run_q3_associative_first(scholars, engine)
    q4 = run_q4_graph_first_and_structural(scholars, engine, ids)
    q5_hdc = run_q5_conflicting_clues(scholars, ids)

    print("\n--- Q1. 1-hop + filter: Ernest Rutherford's Nobel laureate mentees ---")
    print(f"  Naive GraphRAG ({len(naive['Q1'])}): {', '.join(naive['Q1'])}")
    print(f"  Structural HDC ({len(q1_hdc)}): {', '.join(q1_hdc)}")

    print(
        "\n--- Q2. 2-hop composition: Physics laureates mentored by a mentee of someone born in Denmark ---"
    )
    print(f"  Naive GraphRAG ({len(naive['Q2'])}): {', '.join(naive['Q2'])}")
    print(f"  Structural HDC ({len(q2_hdc)}): {', '.join(q2_hdc)}")

    print("\n--- Q3. Associative-first -> Graph-later: Danish Physics atomic/nuclear scholars ---")
    for label, hit_key, edge_key, score_key in [
        ("Naive GraphRAG (t1_text_emb -> Cypher)", "t1_hits", "t1_edges", "cosine"),
        ("Naive GraphRAG (t2_text_emb -> Cypher)", "t2_hits", "t2_edges", "cosine"),
        ("HypervectorRAG (p2_hybrid_hv -> Cypher)", "p2_hits", "p2_edges", "score"),
    ]:
        hits = q3[hit_key]
        countries = ", ".join(
            f"{h['name']} [{h['birth_country'] or 'n/a'} | {h[score_key]:.2f}]" for h in hits
        )
        edges = ", ".join(f"{a} -> {b}" for a, b in q3[edge_key]) or "none"
        print(f"  {label}:")
        print(f"    Top-{TOP_K}: {countries}")
        print(f"    MENTORED edges among top-{TOP_K}: {edges}")

    print("\n--- Q4. Graph-first -> Associative-later (p2) & Structural Discovery (s1) ---")
    print(
        "  Q4a (Cypher Rutherford mentees -> p2_hybrid_hv motivation rank): "
        + _fmt_hits(q4["rutherford_mentees_p2_ranked"], "score")
    )
    print(
        "  Q4b Bohr structural peers (s1_structure_hv dot/D): "
        + _fmt_hits(q4["bohr_structural_peers"], "score")
    )
    bb = q4["bohr_born_verified"]
    print(
        f"      Cypher verify Bohr <-> Born: direct_links={bb['direct_links']}, "
        f"shared_mentors={bb['shared_mentors']}, shared_mentees({len(bb['shared_mentees'])})={bb['shared_mentees']}"
    )
    print(
        "  Q4b Heisenberg structural peers (s1_structure_hv dot/D): "
        + _fmt_hits(q4["heisenberg_structural_peers"], "score")
    )
    hp = q4["heisenberg_pauli_verified"]
    print(
        f"      Cypher verify Heisenberg <-> Pauli: direct_links={hp['direct_links']}, "
        f"shared_mentors={hp['shared_mentors']}, shared_mentees={hp['shared_mentees']}"
    )

    print(
        "\n--- Q5. Conflicting clues (mentors: Thomson, Rutherford; mentees: Heisenberg, Chadwick) ---"
    )
    print(f"  Naive GraphRAG (strict 4-edge MATCH): {naive['Q5'] or 'No match (0 rows)'}")
    labels = list(q5_hdc[0]["contributions"])
    header = (
        f"  {'Rank':<5} {'Scholar':<22} "
        + " ".join(f"{label:>18}" for label in labels)
        + f" {'Total':>8}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for rank, row in enumerate(q5_hdc, start=1):
        parts = " ".join(f"{row['contributions'][label]:>+18.2f}" for label in labels)
        print(f"  {rank:<5} {row['name']:<22} {parts} {row['total']:>8.2f}")


def main():
    scholars = lancedb.connect(STORE).open_table("Scholar")
    engine = graph_engine(use_csr=True)
    ids = resolve_names(scholars, ANCHOR_NAMES)
    print_report(scholars, engine, ids)


if __name__ == "__main__":
    main()
