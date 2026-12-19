"""Ask five questions about (mentor:Scholar)-[:MENTORED]->(mentee:Scholar)."""

import lancedb
import torch
import torchhd

from graph import resolve_names, traverse
from hdc import DIM, MENTEE, MENTOR, as_int16, dot_score
from util import STORE

NAMES = {
    "thomson": "J.J. Thomson",
    "rutherford": "Ernest Rutherford",
    "heisenberg": "Werner Heisenberg",
    "second_mentee": "James Chadwick",
    "bohr": "Niels Bohr",
}

SHORTLIST_LIMIT = 64


def fetch_vectors(scholars, ids, column):
    """Fetch only the needed Scholar rows from LanceDB instead of loading the whole table."""
    unique_ids = sorted(set(ids))
    id_list = ", ".join(str(i) for i in unique_ids)
    rows = (
        scholars.search()
        .where(f"id IN ({id_list})")
        .select(["id", column])
        .limit(len(unique_ids))
        .to_list()
    )
    return {row["id"]: as_int16(row[column]) for row in rows}


def search_dot(scholars, query, column, *, limit=SHORTLIST_LIMIT, where=None):
    """Run an unnormalized dot-product search directly on LanceDB."""
    search = (
        scholars.search(query.half().tolist(), vector_column_name=column)
        .distance_type("dot")
        .select(["id", "name", "_distance"])
    )
    if where is not None:
        search = search.where(where)
    hits = search.limit(limit).to_list()
    for hit in hits:
        hit["score"] = dot_score(hit["_distance"])
    return hits


def matching_hits(scholars, query, threshold, *, where=None):
    """Return Scholar rows whose dot score clears the given threshold."""
    hits = search_dot(scholars, query, "identity_hv", where=where)
    return [hit for hit in hits if hit["score"] > threshold]


def structural_similarity(scholars, scholar_id, *, limit=5):
    """Compare a Scholar's nearest structural neighbours against their nearest text neighbours."""
    row = (
        scholars.search()
        .where(f"id = {scholar_id}")
        .select(["id", "name", "embedding", "structure_hv"])
        .limit(1)
        .to_list()[0]
    )
    struct_hits = search_dot(
        scholars,
        as_int16(row["structure_hv"]),
        "structure_hv",
        limit=limit,
        where=f"id != {scholar_id}",
    )
    text_hits = (
        scholars.search(row["embedding"], vector_column_name="embedding")
        .distance_type("cosine")
        .where(f"id != {scholar_id}")
        .select(["id", "name", "_distance"])
        .limit(limit)
        .to_list()
    )
    return {
        "anchor": row["name"],
        "structural": [{"name": h["name"], "score": h["score"]} for h in struct_hits],
        "text": [{"name": h["name"], "cosine": 1.0 - h["_distance"]} for h in text_hits],
    }


def structural(scholars, ids):
    """Use only the Scholar table in LanceDB. No edges or Cypher results enter these queries."""
    thomson = ids["thomson"]
    rutherford = ids["rutherford"]
    heisenberg = ids["heisenberg"]
    chadwick = ids["second_mentee"]

    anchor_ids = [thomson, rutherford, heisenberg, chadwick]
    structures = fetch_vectors(scholars, anchor_ids, "structure_hv")
    identities = fetch_vectors(scholars, anchor_ids, "identity_hv")

    # Q1. Which of Rutherford's mentees are laureates?
    # Binding again with the same role cancels it because each coordinate is ±1.
    mentees = torchhd.bind(MENTEE, structures[rutherford])
    q1 = sorted(
        hit["name"]
        for hit in matching_hits(scholars, mentees, threshold=0.5, where="is_laureate = true")
    )

    # Q2. Who is both Thomson's mentee and Heisenberg's mentor?
    thomson_mentees = torchhd.bind(MENTEE, structures[thomson])
    heisenberg_mentors = torchhd.bind(MENTOR, structures[heisenberg])
    query = torchhd.bundle(thomson_mentees, heisenberg_mentors)
    # Two matching clues contribute about 2, one contributes about 1.
    q2_hits = matching_hits(scholars, query, threshold=1.5)
    q2 = sorted(hit["name"] for hit in q2_hits)

    # Q3. Did another mentee of Thomson mentor one of those intermediaries?
    q3 = []
    intermediary_structures = fetch_vectors(
        scholars, [hit["id"] for hit in q2_hits], "structure_hv"
    )
    for hit in sorted(q2_hits, key=lambda h: h["name"]):
        mentors = torchhd.bind(MENTOR, intermediary_structures[hit["id"]])
        query = torchhd.bundle(thomson_mentees, mentors)
        for mentor in matching_hits(scholars, query, threshold=1.5):
            q3.append({"mentor": mentor["name"], "intermediary": hit["name"]})

    # Q4. Identify a Scholar from four clues where one relationship is wrongly attributed.
    # Build a synthetic neighbourhood vector and search against stored structure_hv rows.
    clues = [
        ("mentor Thomson", torchhd.bind(MENTOR, identities[thomson])),
        ("mentor Rutherford", torchhd.bind(MENTOR, identities[rutherford])),
        ("mentee Heisenberg", torchhd.bind(MENTEE, identities[heisenberg])),
        ("mentee Chadwick", torchhd.bind(MENTEE, identities[chadwick])),
    ]
    q4 = rank_motif(scholars, clues)
    return {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4}


def rank_motif(scholars, clues, *, limit=5):
    """Bundle all clues into one query, then inspect each clue's additive contribution."""
    query = torch.zeros(DIM, dtype=torch.int16)
    for _, evidence in clues:
        query = torchhd.bundle(query, evidence)

    top_hits = search_dot(scholars, query, "structure_hv", limit=limit)
    top_ids = [hit["id"] for hit in top_hits]
    id_list = ", ".join(str(i) for i in top_ids)

    # Because the dot product distributes over the sum, each clue's score adds up to the total.
    clue_scores = {}
    for label, evidence in clues:
        rows = search_dot(
            scholars, evidence, "structure_hv", limit=limit, where=f"id IN ({id_list})"
        )
        clue_scores[label] = {row["id"]: row["score"] for row in rows}

    results = []
    for hit in top_hits:
        contributions = {label: clue_scores[label][hit["id"]] for label, _ in clues}
        results.append(
            {
                "name": hit["name"],
                "contributions": contributions,
                "total": hit["score"],
            }
        )
    return results


def print_walkthrough(graph_results, hdc_results, similarity):
    print("=== Q1. Which of Ernest Rutherford's mentees were laureates? ===")
    print(f"Naive GraphRAG ({len(graph_results['Q1'])}): {', '.join(graph_results['Q1'])}")
    print(f"Structural HDC ({len(hdc_results['Q1'])}): {', '.join(hdc_results['Q1'])}")

    print("\n=== Q2. Which mentees of J.J. Thomson were mentors of Werner Heisenberg? ===")
    print(f"Naive GraphRAG: {', '.join(graph_results['Q2'])}")
    print(f"Structural HDC: {', '.join(hdc_results['Q2'])}")

    print("\n=== Q3. Did another mentee of Thomson mentor either of those two Scholars? ===")
    print(f"Naive GraphRAG: {graph_results['Q3']}")
    print(f"Structural HDC: {hdc_results['Q3']}")

    print("\n=== Q4. Conflicting evidence (mentors: Thomson, Rutherford; mentees: Heisenberg, Chadwick) ===")
    print(f"Naive GraphRAG (strict 4-edge match): {graph_results['Q4'] or 'No match'}")
    print("Structural HDC (additive clue contributions against structure_hv):")
    labels = list(hdc_results["Q4"][0]["contributions"])
    header = f"{'Rank':<5} {'Scholar':<22} " + " ".join(f"{label:>18}" for label in labels) + f" {'Total':>8}"
    print(header)
    print("-" * len(header))
    for rank, row in enumerate(hdc_results["Q4"], start=1):
        parts = " ".join(f"{row['contributions'][label]:>+18.2f}" for label in labels)
        print(f"{rank:<5} {row['name']:<22} {parts} {row['total']:>8.2f}")

    print(f"\n=== Q5. Structural similarity vs. text similarity ({similarity['anchor']}) ===")
    print(f"{'Rank':<5} {'Structural (structure_hv dot/D)':<36} {'Text profile (embedding cosine)'}")
    for rank, (s, t) in enumerate(zip(similarity["structural"], similarity["text"]), start=1):
        left = f"{s['name']} ({s['score']:.2f})"
        right = f"{t['name']} ({t['cosine']:.3f})"
        print(f"{rank:<5} {left:<36} {right}")


def main():
    scholars = lancedb.connect(STORE).open_table("Scholar")
    ids = resolve_names(scholars, NAMES)
    graph_ids = {k: ids[k] for k in ("thomson", "rutherford", "heisenberg", "second_mentee")}
    graph_results = traverse(graph_ids)
    hdc_results = structural(scholars, ids)
    similarity = structural_similarity(scholars, ids["bohr"])
    print_walkthrough(graph_results, hdc_results, similarity)


if __name__ == "__main__":
    main()
