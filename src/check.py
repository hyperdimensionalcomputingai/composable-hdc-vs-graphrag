"""Verification suite for encoding invariants, lens behaviour, and Q1-Q5 parity."""

import lancedb
import torch
import torchhd

from demo import (
    ANCHOR_NAMES,
    compare_five_lenses,
    fetch_int16_vectors,
    run_q1_unbinding,
    run_q2_multihop,
    run_q3_associative_first,
    run_q4_graph_first_and_structural,
    run_q5_conflicting_clues,
    search_dot,
)
from graph import Q5_CONFLICTING_CLUES, resolve_names, run_naive_graphrag
from hdc import (
    DIM,
    MAX_EXACT_FLOAT16_INT,
    MENTEE,
    MENTOR,
    as_int16,
    encode_structure_row,
    identity_hv,
    validate_exact_float16,
    vectors_to_float16_column,
)
from util import STORE, graph_engine

# Floating-point tolerance when comparing summed per-clue dot scores to bundled total.
ADDITIVE_SCORE_TOLERANCE = 1e-3


def check_encoding_invariants(scholars) -> None:
    """Verify directional separation, isolated nodes, non-laureate orthogonality, and exact int16."""
    # 1. Mentors and mentees separate cleanly when unbinding a directed structural hypervector.
    sample_s1 = encode_structure_row(mentors=[10], mentees=[20, 30])
    recovered_mentees = torchhd.bind(MENTEE, sample_s1)
    recovered_mentors = torchhd.bind(MENTOR, sample_s1)

    def unit_dot(a, b) -> float:
        return float(torch.dot(a.to(torch.int32), b.to(torch.int32)).item()) / DIM

    assert unit_dot(recovered_mentees, identity_hv(20)) > 0.8
    assert unit_dot(recovered_mentees, identity_hv(30)) > 0.8
    assert abs(unit_dot(recovered_mentees, identity_hv(10))) < 0.2
    assert unit_dot(recovered_mentors, identity_hv(10)) > 0.8
    assert abs(unit_dot(recovered_mentors, identity_hv(20))) < 0.2

    # 2. Isolated node returns None (stored as Arrow NULL so DataProbe skips it cleanly).
    assert encode_structure_row(mentors=[], mentees=[]) is None

    # 3. Guardrails: empty column stream, empty ID fetch, and float16 overflow rejection.
    assert len(vectors_to_float16_column([])) == 0
    assert fetch_int16_vectors(scholars, [], "s0_identity_hv") == {}
    try:
        validate_exact_float16(torch.tensor([MAX_EXACT_FLOAT16_INT + 1], dtype=torch.int16))
    except ValueError:
        pass
    else:
        raise AssertionError("validate_exact_float16 failed to reject out-of-range int16 value.")

    # 4. Verify NULL layout (non-laureates in t2/p1/p2; isolated nodes in s1) and exact int16.
    rows = (
        scholars.search()
        .select(
            [
                "id",
                "is_laureate",
                "t2_text_emb",
                "p1_cat_hv",
                "p2_hybrid_hv",
                "s0_identity_hv",
                "s1_structure_hv",
            ]
        )
        .limit(4000)
        .to_list()
    )
    assert len(rows) == 3447
    laureate_count = 0
    null_s1_count = 0
    for row in rows:
        _ = as_int16(row["s0_identity_hv"])
        if row["s1_structure_hv"] is None:
            null_s1_count += 1
        else:
            _ = as_int16(row["s1_structure_hv"])
        if row["is_laureate"]:
            laureate_count += 1
            assert row["t2_text_emb"] is not None
            _ = as_int16(row["p1_cat_hv"])
            _ = as_int16(row["p2_hybrid_hv"])
        else:
            assert row["t2_text_emb"] is None
            assert row["p1_cat_hv"] is None
            assert row["p2_hybrid_hv"] is None
    assert laureate_count == 726
    assert null_s1_count == 73


def check_queries(scholars, engine, ids: dict[str, int]) -> None:
    """Verify Q1-Q5 parity, structural rankings, and additive clue sums."""
    naive = run_naive_graphrag(engine, ids)

    # Q1 & Q2: Exact parity between Cypher and structural unbinding.
    q1_hdc = run_q1_unbinding(scholars, ids["rutherford"])
    assert len(naive["Q1"]) == 12
    assert q1_hdc == naive["Q1"], f"Q1 mismatch: {q1_hdc} != {naive['Q1']}"

    q2_hdc = run_q2_multihop(scholars)
    assert len(naive["Q2"]) == 15
    assert q2_hdc == naive["Q2"], f"Q2 mismatch: {q2_hdc} != {naive['Q2']}"

    # Q3: Composed p2_hybrid_hv query surfaces Niels Bohr & Aage N. Bohr and reveals their edge.
    q3 = run_q3_associative_first(scholars, engine)
    p2_top2 = {h["name"] for h in q3["p2_hits"][:2]}
    assert p2_top2 == {"Niels Bohr", "Aage N. Bohr"}, f"Unexpected Q3 p2 top-2: {p2_top2}"
    assert ("Niels Bohr", "Aage N. Bohr") in q3["p2_edges"]

    # Q4: Graph-first -> associative-later (Q4a) and structural peers verified in Cypher (Q4b).
    q4 = run_q4_graph_first_and_structural(scholars, engine, ids)
    assert q4["rutherford_mentees_p2_ranked"][0]["name"] == "Niels Bohr"
    assert q4["bohr_structural_peers"][0]["name"] == "Max Born"
    assert q4["bohr_born_verified"]["direct_links"] == 0
    assert q4["bohr_born_verified"]["shared_mentors"] == ["J.J. Thomson"]
    assert len(q4["bohr_born_verified"]["shared_mentees"]) == 6
    assert q4["heisenberg_structural_peers"][0]["name"] == "Wolfgang Pauli"
    assert set(q4["heisenberg_pauli_verified"]["shared_mentees"]) == {
        "Felix Bloch",
        "Viktor Weisskopf",
    }

    # Five-lens check on Bohr: p1 and p2 rank Aage #1 without name; s1 ranks Max Born #1.
    bohr_lenses = compare_five_lenses(scholars, ids["bohr"])
    assert bohr_lenses["t1_text_emb"][0]["name"] == "Aage N. Bohr"
    assert bohr_lenses["p1_cat_hv"][0]["name"] == "Aage N. Bohr"
    assert bohr_lenses["p2_hybrid_hv"][0]["name"] == "Aage N. Bohr"
    assert bohr_lenses["s1_structure_dot"][0]["name"] == "Max Born"
    assert bohr_lenses["s1_structure_cos"][0]["name"] == "Max Born"

    # Q5: Strict Cypher collapses on Chadwick clue, recovers Bohr on Pauli clue; HDC recovers Bohr.
    assert naive["Q5"] == []
    corrected_ids = {**ids, "second_mentee": ids["pauli"]}
    corrected = engine.execute(Q5_CONFLICTING_CLUES, corrected_ids)["candidate"].to_pylist()
    assert corrected == ["Niels Bohr"]

    q5_hdc = run_q5_conflicting_clues(scholars, ids)
    assert q5_hdc[0]["name"] == "Niels Bohr"
    assert q5_hdc[0]["total"] > 2.5
    assert abs(q5_hdc[0]["contributions"]["mentee Chadwick"]) < 0.25
    for row in q5_hdc:
        part_sum = sum(row["contributions"].values())
        assert abs(part_sum - row["total"]) < ADDITIVE_SCORE_TOLERANCE, (
            f"Additive breakdown mismatch for {row['name']}: {part_sum} vs {row['total']}"
        )

    # Confirm LanceDB skips NULL p2_hybrid_hv rows for non-laureates cleanly.
    bohr_p2 = fetch_int16_vectors(scholars, [ids["bohr"]], "p2_hybrid_hv")[ids["bohr"]]
    non_laureate_hits = search_dot(
        scholars, bohr_p2, "p2_hybrid_hv", limit=5, where="is_laureate = false"
    )
    assert non_laureate_hits == []


def main():
    scholars = lancedb.connect(STORE).open_table("Scholar")
    engine = graph_engine(use_csr=True)
    ids = resolve_names(scholars, ANCHOR_NAMES)

    check_encoding_invariants(scholars)
    check_queries(scholars, engine, ids)
    print("All encoding invariants, lens comparisons, and Q1-Q5 parity checks passed.")


if __name__ == "__main__":
    main()
