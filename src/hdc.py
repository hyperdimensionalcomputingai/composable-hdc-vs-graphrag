"""A Scholar stores two kinds of neighbours, mentors and mentees."""

import torch
import torchhd

DIM = 4096
SEED = 1337

# Two different role vectors distinguish the two directions of MENTORED.
role_generator = torch.Generator(device="cpu").manual_seed(SEED)
MENTOR, MENTEE = torchhd.random(2, DIM, dtype=torch.int16, generator=role_generator)


def encode(graph):
    """Encode each Scholar's mentors and mentees from a directed MENTORED export."""
    # Each CSR position indexes the same Scholar in both tensors.
    generator = torch.Generator(device="cpu").manual_seed(SEED + 1)
    identities = torchhd.random(graph.num_nodes, DIM, dtype=torch.int16, generator=generator)
    structures = torch.zeros_like(identities)

    # Consecutive offsets delimit one Scholar's slice of the neighbour list.
    in_offsets = graph.in_indptr.to_pylist()
    out_offsets = graph.out_indptr.to_pylist()
    incoming = graph.in_indices.to_pylist()
    outgoing = graph.out_indices.to_pylist()
    for u in range(graph.num_nodes):
        mentors = incoming[in_offsets[u] : in_offsets[u + 1]]
        mentees = outgoing[out_offsets[u] : out_offsets[u + 1]]
        for mentor in mentors:
            term = torchhd.bind(MENTOR, identities[mentor])
            structures[u] = torchhd.bundle(structures[u], term)
        for mentee in mentees:
            term = torchhd.bind(MENTEE, identities[mentee])
            structures[u] = torchhd.bundle(structures[u], term)
    return identities, structures


def as_int16(values):
    """Convert an integer-valued float16 list from LanceDB back into an int16 MAP vector."""
    stored = torch.tensor(values, dtype=torch.float16)
    integer = stored.short()
    if not torch.equal(integer.half(), stored):
        raise ValueError("Expected exact integer coordinates in float16 storage.")
    return torchhd.ensure_vsa_tensor(integer)


def dot_score(distance):
    """Convert LanceDB's dot distance (1 - dot) into approximate matching-term units."""
    return (1.0 - distance) / DIM
