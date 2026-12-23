"""Cypher queries, CSR degree inspection, and scalar name resolution over the shared Lance store."""

# Q1: 1-hop outgoing traversal with a scalar filter on reached nodes.
Q1_RUTHERFORD_LAUREATES = """
MATCH (r:Scholar)-[:MENTORED]->(x:Scholar)
WHERE r.id = $rutherford AND x.is_laureate = true
RETURN x.id AS id, x.name AS mentee ORDER BY mentee
"""

# Q2 (Step 0 baseline A): Strict 4-relationship conjunctive MATCH (collapses to 0 rows on 1 bad clue).
Q2_STRICT_CONFLICTING_CLUES = """
MATCH (t:Scholar)-[:MENTORED]->(x:Scholar)<-[:MENTORED]-(r:Scholar),
      (h:Scholar)<-[:MENTORED]-(x)-[:MENTORED]->(c:Scholar)
WHERE t.id = $thomson AND r.id = $rutherford
  AND h.id = $heisenberg AND c.id = $second_mentee
RETURN x.name AS candidate
"""

# Q2 (Step 0 baseline B): Hand-written Cypher soft-counting query over the same 4 clues.
# Proves Cypher *can* handle a conflicting clue when you write explicit OPTIONAL MATCH counting.
Q2_SOFT_COUNT_CLUES = """
MATCH (x:Scholar)
OPTIONAL MATCH (t:Scholar)-[:MENTORED]->(x) WHERE t.id = $thomson
OPTIONAL MATCH (r:Scholar)-[:MENTORED]->(x) WHERE r.id = $rutherford
OPTIONAL MATCH (x)-[:MENTORED]->(h:Scholar) WHERE h.id = $heisenberg
OPTIONAL MATCH (x)-[:MENTORED]->(c:Scholar) WHERE c.id = $second_mentee
WITH x.name AS candidate,
     (CASE WHEN t IS NOT NULL THEN 1 ELSE 0 END) +
     (CASE WHEN r IS NOT NULL THEN 1 ELSE 0 END) +
     (CASE WHEN h IS NOT NULL THEN 1 ELSE 0 END) +
     (CASE WHEN c IS NOT NULL THEN 1 ELSE 0 END) AS matches
WHERE matches > 0
RETURN candidate, matches
ORDER BY matches DESC, candidate ASC
LIMIT 5
"""

# Q2 (Step 3 fast path): 3-hop Physics laureate descendants from a resolved anchor scholar.
Q2_THREE_HOP_PHYSICS_PATHS = """
MATCH (a:Scholar)-[:MENTORED]->(m1:Scholar)-[:MENTORED]->(m2:Scholar)-[:MENTORED]->(p:Scholar)
WHERE a.id = $anchor AND p.prize_category CONTAINS 'Physics'
RETURN p.name AS laureate,
       m1.name AS hop1, m1.is_laureate AS hop1_laureate,
       m2.name AS hop2, m2.is_laureate AS hop2_laureate
ORDER BY laureate, hop1, hop2
"""

# Part 1 / DataProbe discovery trail verification: exact shared mentors, mentees, and direct links.
SHARED_MENTORS = """
MATCH (m:Scholar)-[:MENTORED]->(a:Scholar), (m)-[:MENTORED]->(b:Scholar)
WHERE a.id = $a AND b.id = $b
RETURN m.name AS name ORDER BY name
"""

SHARED_MENTEES = """
MATCH (a:Scholar)-[:MENTORED]->(m:Scholar), (b:Scholar)-[:MENTORED]->(m)
WHERE a.id = $a AND b.id = $b
RETURN m.name AS name ORDER BY name
"""

DIRECT_RELATIONSHIP = """
MATCH (a:Scholar)-[:MENTORED]-(b:Scholar)
WHERE a.id = $a AND b.id = $b
RETURN count(*) AS count
"""

MENTORS_OF = """
MATCH (m:Scholar)-[:MENTORED]->(s:Scholar)
WHERE s.id = $id
RETURN m.id AS id, m.name AS name ORDER BY name
"""

MENTEES_OF = """
MATCH (s:Scholar)-[:MENTORED]->(m:Scholar)
WHERE s.id = $id
RETURN m.id AS id, m.name AS name ORDER BY name
"""


def resolve_names(scholars, names: dict[str, str]) -> dict[str, int]:
    """Resolve scholar names via exact LanceDB metadata filtering on Scholar.name."""
    resolved: dict[str, int] = {}
    for key, name in names.items():
        escaped = name.replace("'", "''")
        hits = (
            scholars.search().where(f"name = '{escaped}'").select(["id", "name"]).limit(2).to_list()
        )
        if len(hits) != 1:
            raise ValueError(f"Expected exactly 1 row for {name!r}, found {len(hits)}")
        resolved[key] = hits[0]["id"]
    return resolved


def csr_degree_stats(engine, scholars) -> dict:
    """Inspect incoming, outgoing, and total degrees in one pass over the CSR offset arrays.

    Note: build.py assigns dense 0..N-1 Scholar.id values matching CSR node positions, so
    `degrees[scholar_id]` directly gives that scholar's total MENTORED degree.
    """
    graph = engine.export_graph(["MENTORED"], directed=True)
    in_off = graph.in_indptr.to_pylist()
    out_off = graph.out_indptr.to_pylist()
    in_deg = [in_off[i + 1] - in_off[i] for i in range(graph.num_nodes)]
    out_deg = [out_off[i + 1] - out_off[i] for i in range(graph.num_nodes)]
    total_deg = [in_deg[i] + out_deg[i] for i in range(graph.num_nodes)]

    max_deg = max(total_deg)
    max_id = total_deg.index(max_deg)
    max_name = (
        scholars.search().where(f"id = {max_id}").select(["name"]).limit(1).to_list()[0]["name"]
    )
    sorted_deg = sorted(total_deg)
    n = len(sorted_deg)
    return {
        "num_nodes": graph.num_nodes,
        "num_relationships": len(graph.out_indices),
        "degrees": total_deg,
        "max_degree": max_deg,
        "max_node_id": max_id,
        "max_node_name": max_name,
        "max_in_degree": in_deg[max_id],
        "max_out_degree": out_deg[max_id],
        "median_degree": sorted_deg[n // 2],
        "p95_degree": sorted_deg[int(n * 0.95)],
        "p99_degree": sorted_deg[int(n * 0.99)],
    }


def shared_neighbourhood(engine, id_a: int, id_b: int) -> dict:
    """Return shared mentors, shared mentees, and direct relationship count for two scholars."""
    params = {"a": id_a, "b": id_b}
    return {
        "shared_mentors": engine.execute(SHARED_MENTORS, params)["name"].to_pylist(),
        "shared_mentees": engine.execute(SHARED_MENTEES, params)["name"].to_pylist(),
        "direct_relationships": engine.execute(DIRECT_RELATIONSHIP, params)["count"].to_pylist()[0],
    }


def mentors_and_mentees(engine, scholar_id: int) -> dict[str, list[str]]:
    """Return sorted mentor and mentee names for one scholar."""
    params = {"id": scholar_id}
    return {
        "mentors": engine.execute(MENTORS_OF, params)["name"].to_pylist(),
        "mentees": engine.execute(MENTEES_OF, params)["name"].to_pylist(),
    }


def verify_anchor_clues(engine, anchor_id: int, clues: list[tuple[str, str, int]]) -> dict:
    """Verify which (label, direction, neighbour_id) clues hold on anchor_id in MENTORED."""
    mentor_ids = set(engine.execute(MENTORS_OF, {"id": anchor_id})["id"].to_pylist())
    mentee_ids = set(engine.execute(MENTEES_OF, {"id": anchor_id})["id"].to_pylist())
    verified, spurious = [], []
    for label, direction, neighbour_id in clues:
        pool = mentor_ids if direction == "mentor" else mentee_ids
        if neighbour_id in pool:
            verified.append(label)
        else:
            spurious.append(label)
    return {"verified": verified, "spurious": spurious}


def three_hop_physics_from(engine, anchor_id: int) -> dict:
    """Run exact 3-hop outgoing MENTORED traversal from anchor_id to Physics Nobel laureates."""
    rows = engine.execute(Q2_THREE_HOP_PHYSICS_PATHS, {"anchor": anchor_id})
    paths = [
        {
            "hop1": rows["hop1"][i].as_py(),
            "hop1_laureate": rows["hop1_laureate"][i].as_py(),
            "hop2": rows["hop2"][i].as_py(),
            "hop2_laureate": rows["hop2_laureate"][i].as_py(),
            "laureate": rows["laureate"][i].as_py(),
        }
        for i in range(len(rows["laureate"]))
    ]
    laureates = sorted({p["laureate"] for p in paths})
    non_laureate_bridge_paths = [
        p for p in paths if not p["hop1_laureate"] or not p["hop2_laureate"]
    ]
    return {
        "laureates": laureates,
        "paths": paths,
        "non_laureate_bridge_paths": non_laureate_bridge_paths,
    }


def run_naive_graphrag(engine, ids: dict[str, int]) -> dict:
    """Run baseline Cypher queries: Q1, Q2 strict MATCH, and Q2 hand-written soft-count."""
    soft_rows = engine.execute(Q2_SOFT_COUNT_CLUES, ids)
    soft_counts = [
        {"name": name, "matches": matches}
        for name, matches in zip(
            soft_rows["candidate"].to_pylist(), soft_rows["matches"].to_pylist(), strict=True
        )
    ]
    return {
        "Q1": engine.execute(Q1_RUTHERFORD_LAUREATES, ids)["mentee"].to_pylist(),
        "Q2_strict_anchor": engine.execute(Q2_STRICT_CONFLICTING_CLUES, ids)[
            "candidate"
        ].to_pylist(),
        "Q2_soft_count": soft_counts,
    }
