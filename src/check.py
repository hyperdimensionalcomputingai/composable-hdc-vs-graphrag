"""Smoke checks for encoding direction and all five questions (Q1-Q5). Run after build.py."""

import lance_csr
import lancedb
import pyarrow as pa
import torch

from demo import NAMES, structural, structural_similarity
from graph import Q4, resolve_names, traverse
from hdc import MENTEE, MENTOR, encode
from util import GRAPH_CONFIG, STORE, graph_engine


def check_roles():
    # Scholar 42 mentors 8 and 27. Scholar 99 is isolated. Keys differ from CSR positions.
    tables = {
        "Scholar": pa.table({"id": [42, 8, 27, 99]}),
        "MENTORED": pa.table({"mentor_id": [42, 42], "mentee_id": [8, 27]}),
    }
    graph = lance_csr.CypherEngine(GRAPH_CONFIG, tables).export_graph(["MENTORED"], directed=True)
    identities, structures = encode(graph)
    assert structures.dtype == torch.int16
    # Verify the stored terms directly, since matching encoder and decoder errors can cancel.
    assert torch.equal(structures[0], MENTEE * identities[1] + MENTEE * identities[2])
    assert torch.equal(structures[1], MENTOR * identities[0])
    assert torch.equal(structures[2], MENTOR * identities[0])
    assert not structures[3].any()


def check_structural_similarity():
    scholars = lancedb.connect(STORE).open_table("Scholar")
    ids = resolve_names(scholars, {"bohr": "Niels Bohr", "born": "Max Born"})
    sim = structural_similarity(scholars, ids["bohr"])
    assert sim["structural"][0]["name"] == "Max Born"
    assert sim["structural"][0]["score"] > 6.5

    # Confirm Bohr and Born have no direct mentorship edge in either direction.
    direct = graph_engine(use_csr=True).execute(
        """
        MATCH (a:Scholar)-[:MENTORED]->(b:Scholar)
        WHERE (a.id = $bohr AND b.id = $born) OR (a.id = $born AND b.id = $bohr)
        RETURN a.id AS src
        """,
        ids,
    )
    assert len(direct) == 0


def check_questions():
    scholars = lancedb.connect(STORE).open_table("Scholar")
    ids = resolve_names(scholars, {**NAMES, "pauli": "Wolfgang Pauli"})
    pauli = ids.pop("pauli")
    graph_ids = {k: ids[k] for k in ("thomson", "rutherford", "heisenberg", "second_mentee")}
    graph = traverse(graph_ids)
    hdc = structural(scholars, ids)

    assert len(graph["Q1"]) == 12
    assert graph["Q2"] == ["Max Born", "Niels Bohr"]
    assert graph["Q3"] == [{"mentor": "Ernest Rutherford", "intermediary": "Niels Bohr"}]
    for question in ["Q1", "Q2", "Q3"]:
        assert graph[question] == hdc[question], question

    assert graph["Q4"] == []
    top = hdc["Q4"][0]
    assert top["name"] == "Niels Bohr"
    # Additive check: sum of per-clue contributions equals total score.
    assert abs(sum(top["contributions"].values()) - top["total"]) < 1e-6

    # The same Cypher pattern must succeed when the second mentee is Wolfgang Pauli.
    graph_ids["second_mentee"] = pauli
    assert graph_engine(use_csr=True).execute(Q4, graph_ids)["candidate"].to_pylist() == [
        "Niels Bohr"
    ]


if __name__ == "__main__":
    check_roles()
    check_structural_similarity()
    check_questions()
    print("Encoding direction, Q1-Q5 and corrected Q4 motif passed.")
