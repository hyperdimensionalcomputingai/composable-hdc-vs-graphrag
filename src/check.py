"""Verification suite for encoding invariants, lens behaviour, Q1-Q3 parity, and supernode chunking."""

import lancedb
import torch
import torchhd

from demo import (
    ANCHOR_NAMES,
    MATCH_THRESHOLD,
    SUPERNODE_CHUNK_SIZE,
    compare_three_lenses,
    fetch_int16_vectors,
    run_q1_unbinding,
    run_q2_conflicting_clues_to_three_hop,
    run_q3_supernode_chunking,
    search_dot,
)
from graph import (
    Q2_STRICT_CONFLICTING_CLUES,
    csr_degree_stats,
    resolve_names,
    run_naive_graphrag,
    shared_neighbourhood,
)
from hdc import (
    AFFILIATED_SCHOLAR,
    DIM,
    MAX_EXACT_FLOAT16_INT,
    MENTEE,
    MENTOR,
    as_int16,
    bundle_all,
    encode_structure_chunks,
    encode_structure_row,
    identity_hv,
    validate_exact_float16,
    vectors_to_float16_column,
)
from util import STORE, graph_engine

# Floating-point tolerance when comparing summed per-clue dot scores to the bundled total.
ADDITIVE_SCORE_TOLERANCE = 1e-3

# Adversarial synthetic supernode stress-test parameters (matched to Nobel's 3,447-node universe).
SYNTHETIC_NODES = 3447
SYNTHETIC_TARGET_DEG = 1000
SYNTHETIC_DISTRACTOR_DEG = 1500
NUM_DISTRACTOR_HUBS = 20
# For Q=4 bundled clues at B=32, per-chunk noise std is sqrt(4*32/4096) ~= 0.177 (~3.4 sigma at 0.6).
BUNDLED_CLUE_THRESHOLD = 0.6


def check_encoding_invariants(scholars) -> None:
    """Verify directional separation, isolated nodes, non-laureate NULLs, and exact int16."""
    # 1. Mentors and mentees separate cleanly when unbinding a directed structural hypervector.
    sample_e3 = encode_structure_row(mentors=[10], mentees=[20, 30])
    recovered_mentees = torchhd.bind(MENTEE, sample_e3)
    recovered_mentors = torchhd.bind(MENTOR, sample_e3)

    def unit_dot(a, b) -> float:
        return float(torch.dot(a.to(torch.int32), b.to(torch.int32)).item()) / DIM

    # A 3-term bundle at D=4096 has sigma ~= 0.027, so true matches sit > 0.8 and noise < 0.2.
    assert unit_dot(recovered_mentees, identity_hv(20)) > 0.8
    assert unit_dot(recovered_mentees, identity_hv(30)) > 0.8
    assert abs(unit_dot(recovered_mentees, identity_hv(10))) < 0.2
    assert unit_dot(recovered_mentors, identity_hv(10)) > 0.8
    assert abs(unit_dot(recovered_mentors, identity_hv(20))) < 0.2

    # 2. Isolated node returns None (stored as Arrow NULL so DataProbe skips it cleanly).
    assert encode_structure_row(mentors=[], mentees=[]) is None

    # 3. Guardrails: invalid chunk_size, empty stream, empty ID fetch, and float16 overflow.
    for bad_size in (0, -4):
        try:
            encode_structure_chunks([], chunk_size=bad_size)
        except ValueError:
            pass
        else:
            raise AssertionError(f"encode_structure_chunks failed to reject chunk_size={bad_size}.")

    assert len(vectors_to_float16_column([])) == 0
    assert fetch_int16_vectors(scholars, [], "s0_identity_hv") == {}
    try:
        validate_exact_float16(torch.tensor([MAX_EXACT_FLOAT16_INT + 1], dtype=torch.int16))
    except ValueError:
        pass
    else:
        raise AssertionError("validate_exact_float16 failed to reject out-of-range int16 value.")

    # 4. Verify NULL layout (non-laureates in e1/e2; isolated nodes in e3) and exact int16.
    rows = (
        scholars.search()
        .select(
            [
                "id",
                "is_laureate",
                "e1_text_emb",
                "e2_property_hv",
                "s0_identity_hv",
                "e3_structure_hv",
            ]
        )
        .limit(4000)
        .to_list()
    )
    assert len(rows) == 3447
    laureate_count = 0
    null_e3_count = 0
    for row in rows:
        _ = as_int16(row["s0_identity_hv"])
        if row["e3_structure_hv"] is None:
            null_e3_count += 1
        else:
            _ = as_int16(row["e3_structure_hv"])
        if row["is_laureate"]:
            laureate_count += 1
            assert row["e1_text_emb"] is not None
            _ = as_int16(row["e2_property_hv"])
        else:
            assert row["e1_text_emb"] is None
            assert row["e2_property_hv"] is None
    assert laureate_count == 726
    assert null_e3_count == 73


def check_queries(scholars, engine, ids: dict[str, int]) -> None:
    """Verify Part 1 lens rankings, CSR degree stats, and Part 2 Q1-Q3 parity."""
    # Part 1: Three-lens check on Bohr and Cypher verification of Born & Sommerfeld.
    bohr_lenses = compare_three_lenses(scholars, ids["bohr"])
    assert bohr_lenses["e1_text_emb"][0]["name"] == "Max Planck"
    assert bohr_lenses["e2_property_hv"][0]["name"] == "Aage N. Bohr"
    assert bohr_lenses["e3_structure_dot"][0]["name"] == "Max Born"
    assert bohr_lenses["e3_structure_cos"][0]["name"] == "Max Born"

    bohr_born = shared_neighbourhood(engine, ids["bohr"], ids["born"])
    assert bohr_born["direct_relationships"] == 0
    assert bohr_born["shared_mentors"] == ["J.J. Thomson"]
    assert len(bohr_born["shared_mentees"]) == 6

    bohr_sommerfeld = shared_neighbourhood(engine, ids["bohr"], ids["sommerfeld"])
    assert bohr_sommerfeld["direct_relationships"] == 0
    assert {"Werner Heisenberg", "Wolfgang Pauli"}.issubset(set(bohr_sommerfeld["shared_mentees"]))

    # Confirm LanceDB skips NULL e2_property_hv rows for non-laureates cleanly.
    bohr_e2 = fetch_int16_vectors(scholars, [ids["bohr"]], "e2_property_hv")[ids["bohr"]]
    non_laureate_hits = search_dot(
        scholars, bohr_e2, "e2_property_hv", limit=5, where="is_laureate = false"
    )
    assert non_laureate_hits == []

    # CSR degree stats check on MENTORED.
    deg = csr_degree_stats(engine, scholars)
    assert deg["num_nodes"] == 3447
    assert deg["num_relationships"] == 5566
    assert deg["max_degree"] == 33
    assert deg["max_node_name"] == "Justus von Liebich"

    naive = run_naive_graphrag(engine, ids)

    # Q1: Exact 1-hop parity between Cypher and structural unbinding.
    q1_hdc = run_q1_unbinding(scholars, ids["rutherford"])
    assert len(naive["Q1"]) == 12
    assert q1_hdc == naive["Q1"], f"Q1 mismatch: {q1_hdc} != {naive['Q1']}"

    # Q2: Strict Cypher stalls on Chadwick clue; structural HDC recovers Bohr, flags Chadwick,
    # verifies 3/4 real relationships in Cypher, and matches 3-hop Physics laureates (21/21).
    assert naive["Q2_strict_anchor"] == []
    corrected_ids = {**ids, "second_mentee": ids["pauli"]}
    corrected = engine.execute(Q2_STRICT_CONFLICTING_CLUES, corrected_ids)["candidate"].to_pylist()
    assert corrected == ["Niels Bohr"]

    q2 = run_q2_conflicting_clues_to_three_hop(scholars, engine, ids, deg["degrees"])
    assert q2["anchor_name"] == "Niels Bohr"
    top = q2["candidates"][0]
    # 3 of 4 clues match Bohr (expected score ~3.0); spurious Chadwick clue sits near 0.0.
    assert top["total"] > 2.5
    assert abs(top["contributions"]["mentee Chadwick"]) < 0.25
    for row in q2["candidates"]:
        part_sum = sum(row["contributions"].values())
        assert abs(part_sum - row["total"]) < ADDITIVE_SCORE_TOLERANCE, (
            f"Additive breakdown mismatch for {row['name']}: {part_sum} vs {row['total']}"
        )

    assert len(q2["anchor_verification"]["verified"]) == 3
    assert q2["anchor_verification"]["spurious"] == ["mentee Chadwick"]

    assert len(q2["csr_3hop"]["laureates"]) == 21
    assert q2["hdc_3hop"]["laureates"] == q2["csr_3hop"]["laureates"]
    assert q2["hdc_3hop"]["total_scans"] < q2["hdc_3hop"]["unbatched_scans"]

    # Q3: Real Nobel USA supernode (deg=384) — unchunked loses fidelity, chunked B=32 is exact.
    q3 = run_q3_supernode_chunking(scholars)
    assert q3["degree"] == 384
    assert q3["num_chunks"] == 12
    assert q3["unbinding_unchunked"]["fp"] > 100
    assert q3["unbinding_unchunked"]["fn"] > 10
    assert q3["unbinding_chunked"] == {"tp": 384, "fp": 0, "fn": 0}
    assert q3["clues_chunked_thresholded"][0]["country"] == "USA"
    assert q3["clues_chunked_thresholded"][0]["score"] > 2.8
    # Only USA (3 clues) and the country owning the 1 non-USA clue should clear threshold 0.5.
    expected_nonzero = {"USA", *q3["bogus_clue_countries"]}
    actual_nonzero = {row["country"] for row in q3["clues_chunked_thresholded"]}
    assert actual_nonzero == expected_nonzero, (
        f"Noise leaked to zero-match countries: {actual_nonzero - expected_nonzero}"
    )


def check_adversarial_supernode_chunking() -> None:
    """Verify fixed-capacity chunking scales to deg=1,000 hubs vs 20 zero-match deg=1,500 hubs."""
    ident_mat = torch.stack([identity_hv(i) for i in range(SYNTHETIC_NODES)]).to(torch.float32)

    gen = torch.Generator().manual_seed(42)
    perm = torch.randperm(SYNTHETIC_NODES, generator=gen).tolist()
    target_ids = perm[:SYNTHETIC_TARGET_DEG]
    target_set = set(target_ids)

    # 1. Exact unbinding at deg=1,000 with fixed chunk size B=32 (sigma ~= 0.088 at Q=1).
    target_pairs = [(AFFILIATED_SCHOLAR, identity_hv(uid)) for uid in target_ids]
    target_chunks = encode_structure_chunks(target_pairs, chunk_size=SUPERNODE_CHUNK_SIZE)
    recovered: set[int] = set()
    for ch in target_chunks:
        query = torchhd.bind(AFFILIATED_SCHOLAR, ch).to(torch.float32)
        scores = (ident_mat @ query) / DIM
        recovered.update(torch.where(scores > MATCH_THRESHOLD)[0].tolist())
    assert recovered == target_set, f"deg=1000 chunked unbinding mismatch: {len(recovered)}/1000"

    # 2. Thresholded aggregation on 4 clues (3 true + 1 bogus) vs 20 zero-match deg=1,500 hubs.
    true_clues = [target_ids[0], target_ids[333], target_ids[666]]
    bogus_clue = perm[SYNTHETIC_TARGET_DEG]
    # Disjoint pool excludes both target_ids and bogus_clue so every distractor has strictly 0/4.
    disjoint_pool = perm[SYNTHETIC_TARGET_DEG + 1 :]
    per_clue_vecs = [
        torchhd.bind(AFFILIATED_SCHOLAR, identity_hv(uid)).to(torch.float32)
        for uid in (*true_clues, bogus_clue)
    ]
    clue_query = bundle_all(
        torchhd.bind(AFFILIATED_SCHOLAR, identity_hv(uid)) for uid in (*true_clues, bogus_clue)
    ).to(torch.float32)

    target_mat = torch.stack(target_chunks).to(torch.float32)
    t_scores = (target_mat @ clue_query) / DIM
    target_total = float(t_scores[t_scores > BUNDLED_CLUE_THRESHOLD].sum().item())
    # 3 matching clues across distinct chunks sum near 3.0 (allow +/- 0.4 crosstalk slack).
    assert 2.6 < target_total < 3.4, f"Unexpected chunked target score: {target_total}"

    max_bundled_distractor = 0.0
    per_clue_fp_chunks = 0
    for k in range(NUM_DISTRACTOR_HUBS):
        gk = torch.Generator().manual_seed(200 + k)
        idx = torch.randperm(len(disjoint_pool), generator=gk)[:SYNTHETIC_DISTRACTOR_DEG].tolist()
        hub_pairs = [(AFFILIATED_SCHOLAR, identity_hv(disjoint_pool[j])) for j in idx]
        hub_mat = torch.stack(
            encode_structure_chunks(hub_pairs, chunk_size=SUPERNODE_CHUNK_SIZE)
        ).to(torch.float32)
        hub_scores = (hub_mat @ clue_query) / DIM
        max_bundled_distractor = max(
            max_bundled_distractor,
            float(hub_scores[hub_scores > BUNDLED_CLUE_THRESHOLD].sum().item()),
        )
        # Per-clue scoring (Q=1) drops chunk noise to sqrt(B/D) ~= 0.088 (~5.7 sigma at tau=0.5).
        for cvec in per_clue_vecs:
            c_scores = (hub_mat @ cvec) / DIM
            per_clue_fp_chunks += int((c_scores > MATCH_THRESHOLD).sum().item())

    assert max_bundled_distractor < 1.0, (
        f"Bundled distractor score too high: {max_bundled_distractor:.2f} vs target {target_total:.2f}"
    )
    assert per_clue_fp_chunks == 0, (
        f"Expected 0 per-clue false-positive distractor chunks at tau=0.5, got {per_clue_fp_chunks}"
    )


def main():
    scholars = lancedb.connect(STORE).open_table("Scholar")
    engine = graph_engine(use_csr=True)
    ids = resolve_names(scholars, ANCHOR_NAMES)

    check_encoding_invariants(scholars)
    check_queries(scholars, engine, ids)
    check_adversarial_supernode_chunking()
    print(
        "All encoding invariants, three-lens checks, Q1-Q3 parity, "
        "and supernode chunking checks passed."
    )


if __name__ == "__main__":
    main()
