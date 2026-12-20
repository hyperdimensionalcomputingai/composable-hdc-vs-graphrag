"""Cypher queries and Naive GraphRAG entity resolution over the shared Lance store."""

from util import embedder

# Q1 (also reused by Q4a): 1-hop outgoing traversal with a scalar filter on reached nodes.
Q1_RUTHERFORD_LAUREATES = """
MATCH (r:Scholar)-[:MENTORED]->(x:Scholar)
WHERE r.id = $rutherford AND x.is_laureate = true
RETURN x.id AS id, x.name AS mentee ORDER BY mentee
"""

# Q2: 2-hop chain anchored only by scalar properties at both ends.
Q2_DENMARK_TWO_HOP_PHYSICS = """
MATCH (d:Scholar)-[:MENTORED]->(m:Scholar)-[:MENTORED]->(p:Scholar)
WHERE d.birth_country = 'Denmark' AND p.prize_category CONTAINS 'Physics'
RETURN DISTINCT p.name AS laureate ORDER BY laureate
"""

# Q3: Inspect exact MENTORED edges connecting a shortlisted set of scholars.
Q3_SUBGRAPH_MENTORSHIPS = """
MATCH (a:Scholar)-[:MENTORED]->(b:Scholar)
WHERE a.id IN $ids AND b.id IN $ids
RETURN a.name AS mentor, b.name AS mentee ORDER BY mentor, mentee
"""

# Q4 / DataProbe verification: Exact shared mentors and mentees for any scholar pair.
Q4_SHARED_MENTORS = """
MATCH (m:Scholar)-[:MENTORED]->(a:Scholar), (m)-[:MENTORED]->(b:Scholar)
WHERE a.id = $a AND b.id = $b
RETURN m.name AS name ORDER BY name
"""

Q4_SHARED_MENTEES = """
MATCH (a:Scholar)-[:MENTORED]->(m:Scholar), (b:Scholar)-[:MENTORED]->(m)
WHERE a.id = $a AND b.id = $b
RETURN m.name AS name ORDER BY name
"""

Q4_DIRECT_EDGE = """
MATCH (a:Scholar)-[:MENTORED]-(b:Scholar)
WHERE a.id = $a AND b.id = $b
RETURN count(*) AS links
"""

# Q5: Strict 4-edge pattern (collapses to 0 rows if even one clue is misattributed).
Q5_CONFLICTING_CLUES = """
MATCH (t:Scholar)-[:MENTORED]->(x:Scholar)<-[:MENTORED]-(r:Scholar),
      (h:Scholar)<-[:MENTORED]-(x)-[:MENTORED]->(c:Scholar)
WHERE t.id = $thomson AND r.id = $rutherford
  AND h.id = $heisenberg AND c.id = $second_mentee
RETURN x.name AS candidate
"""

MENTORS_OF = """
MATCH (m:Scholar)-[:MENTORED]->(s:Scholar)
WHERE s.id = $id
RETURN m.name AS name ORDER BY name
"""

MENTEES_OF = """
MATCH (s:Scholar)-[:MENTORED]->(m:Scholar)
WHERE s.id = $id
RETURN m.name AS name ORDER BY name
"""


def resolve_names(scholars, names: dict[str, str]) -> dict[str, int]:
    """Resolve scholar names via cosine search on t1_text_emb (Naive GraphRAG step 1)."""
    model = embedder()
    resolved: dict[str, int] = {}
    for key, name in names.items():
        query = next(model.embed(["search_query: " + name]))
        hit = (
            scholars.search(query, vector_column_name="t1_text_emb")
            .distance_type("cosine")
            .select(["id", "name", "_distance"])
            .limit(1)
            .to_list()[0]
        )
        if hit["name"] != name:
            raise ValueError(f"Expected {name!r}, resolved {hit['name']!r}")
        resolved[key] = hit["id"]
    return resolved


def shared_neighbourhood(engine, id_a: int, id_b: int) -> dict:
    """Return shared mentors, shared mentees, and direct link count for two scholars."""
    params = {"a": id_a, "b": id_b}
    return {
        "shared_mentors": engine.execute(Q4_SHARED_MENTORS, params)["name"].to_pylist(),
        "shared_mentees": engine.execute(Q4_SHARED_MENTEES, params)["name"].to_pylist(),
        "direct_links": engine.execute(Q4_DIRECT_EDGE, params)["links"].to_pylist()[0],
    }


def subgraph_mentorships(engine, scholar_ids: list[int]) -> list[tuple[str, str]]:
    """Return all directed MENTORED edges whose endpoints both belong to scholar_ids."""
    rows = engine.execute(Q3_SUBGRAPH_MENTORSHIPS, {"ids": scholar_ids})
    return list(zip(rows["mentor"].to_pylist(), rows["mentee"].to_pylist(), strict=True))


def mentors_and_mentees(engine, scholar_id: int) -> dict[str, list[str]]:
    """Return sorted mentor and mentee names for one scholar."""
    params = {"id": scholar_id}
    return {
        "mentors": engine.execute(MENTORS_OF, params)["name"].to_pylist(),
        "mentees": engine.execute(MENTEES_OF, params)["name"].to_pylist(),
    }


def run_naive_graphrag(engine, ids: dict[str, int]) -> dict:
    """Run the baseline Cypher traversals for Q1, Q2, and Q5 using the shared CSR engine."""
    return {
        "Q1": engine.execute(Q1_RUTHERFORD_LAUREATES, ids)["mentee"].to_pylist(),
        "Q2": engine.execute(Q2_DENMARK_TWO_HOP_PHYSICS)["laureate"].to_pylist(),
        "Q5": engine.execute(Q5_CONFLICTING_CLUES, ids)["candidate"].to_pylist(),
    }
