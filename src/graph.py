"""Naive GraphRAG retrieves named Scholars from profiles, then matches exact paths."""

from util import embedder, graph_engine

Q1 = """
MATCH (r:Scholar)-[:MENTORED]->(x:Scholar)
WHERE r.id = $rutherford AND x.is_laureate = true
RETURN x.name AS mentee ORDER BY mentee
"""

Q2 = """
MATCH (t:Scholar)-[:MENTORED]->(x:Scholar)-[:MENTORED]->(h:Scholar)
WHERE t.id = $thomson AND h.id = $heisenberg
RETURN x.name AS intermediary ORDER BY intermediary
"""

Q3 = """
MATCH (t:Scholar)-[:MENTORED]->(y:Scholar)-[:MENTORED]->(x:Scholar)-[:MENTORED]->(h:Scholar),
      (t)-[:MENTORED]->(x)
WHERE t.id = $thomson AND h.id = $heisenberg
RETURN y.name AS mentor, x.name AS intermediary
"""

Q4 = """
MATCH (t:Scholar)-[:MENTORED]->(x:Scholar)<-[:MENTORED]-(r:Scholar),
      (h:Scholar)<-[:MENTORED]-(x)-[:MENTORED]->(c:Scholar)
WHERE t.id = $thomson AND r.id = $rutherford AND h.id = $heisenberg AND c.id = $second_mentee
RETURN x.name AS candidate
"""


def resolve_names(scholars, names):
    """Check the closest profile so an ambiguous name cannot silently change a question."""
    model = embedder()
    ids = {}
    for key, name in names.items():
        query = next(model.embed(["search_query: " + name]))
        hit = (
            scholars.search(query, vector_column_name="embedding")
            .distance_type("cosine")
            .select(["id", "name", "_distance"])
            .limit(1)
            .to_list()[0]
        )
        if hit["name"] != name:
            raise ValueError(f"{name} resolved to {hit['name']}")
        ids[key] = hit["id"]
    return ids


def traverse(ids):
    graph = graph_engine(use_csr=True)
    return {
        "Q1": graph.execute(Q1, ids)["mentee"].to_pylist(),
        "Q2": graph.execute(Q2, ids)["intermediary"].to_pylist(),
        "Q3": graph.execute(Q3, ids).to_pylist(),
        "Q4": graph.execute(Q4, ids)["candidate"].to_pylist(),
    }
