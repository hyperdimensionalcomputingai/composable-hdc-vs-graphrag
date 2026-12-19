# Composable Structural Hypervectors vs. Naive GraphRAG

When you're building retrieval over connected data, plain text embeddings only get you so far. A vector search over document summaries can tell you which people or concepts sound similar, yet it can't tell you who mentored whom, or which two people sit two hops apart in a lineage.

That gap is why teams reach for **GraphRAG**. In the standard pattern we see in the wild (which we'll call **Naive GraphRAG**), a pipeline uses text embeddings to find starting nodes, then hands those node IDs to a graph engine to run an explicit traversal in Cypher. That works well whenever you know the exact path you want to follow.

Still, real retrieval problems are often messier than an exact path. What if you want to find two entities that play a similar structural role in a network, even though there's no direct link between them? Or what if one of the relationships in your query is wrong, and you don't know which one?

This repository is a minimal, self-contained companion for exploring a complementary approach: **structural hypervectors** from hyperdimensional computing (HDC). Every query runs over a [curated mentorship network of Nobel laureates](data/) (3,447 scholars and 5,566 directed mentorships), centred on this cluster of early quantum and nuclear physicists:

<p align="center">
  <img src="assets/mentorship-subgraph.jpg" alt="Mentorship subgraph showing J.J. Thomson, Ernest Rutherford, Hans Geiger, Niels Bohr, Max Born, James Chadwick, Werner Heisenberg, and Wolfgang Pauli connected by 11 solid MENTORED arrows and one dashed spurious MENTORED? arrow from Niels Bohr to James Chadwick" width="560" />
</p>

Two details stand out right away:

- **Niels Bohr** and **Max Born** have no direct edge between them, yet they occupy the same structural neighbourhood (sharing J.J. Thomson as a mentor, and Werner Heisenberg, Wolfgang Pauli, and four other mentees).
- The dashed **spurious edge** from **Niels Bohr** to **James Chadwick** (who was actually mentored by Rutherford and Geiger) illustrates a subtle trap: a single misattributed relationship can break a strict GraphRAG traversal, whereas structural hypervectors stay robust to noise in the paths, as we'll demonstrate in the queries below.

## The high-level vision: two lenses over one copy of your data

Graphs and hypervectors are at their best when they work together as complementary views (what we tend to think of as "lenses" at HDC Labs) over the same underlying tables:

- **Graph traversal (`lance-csr` + Cypher)** is discrete and exact. When you know the pattern you're checking, it gives you ground-truth paths and lets you verify why an answer holds.
- **Structural hypervectors (TorchHD + LanceDB)** turn each node's local neighbourhood into a single geometric point you can do algebra on. From one stored vector per node, you can unbind exact neighbours, search for structurally similar nodes without writing a graph pattern, and accumulate partial or conflicting clues into a single query.

Both lenses read from a single LanceDB store containing one node table (`Scholar`, 3,447 rows) and one directed relationship table (`MENTORED`, 5,566 rows):

```cypher
(mentor:Scholar)-[:MENTORED]->(mentee:Scholar)
```

There's no separate graph database to keep in sync with a vector store. You can use hypervectors to discover candidates and accumulate uncertain evidence, then jump straight back to the graph to verify which edges actually exist.

## How hypervectors encode graph structure (and paths)

Most developers encounter vectors as representations of *individual items*, like a paragraph of text or an image. Structural HDC goes one step further: it encodes a node's **relationships** into a single fixed-width hypervector stored right on that node.

Imagine a scholar **A** who mentored **B** and **C**, and was in turn mentored by **X**. In a graph database, you'd keep two adjacency lists for **A**, one for incoming mentors and one for outgoing mentees. In structural HDC, we treat each direction as a *role* and the neighbours in that direction as its *fillers*:

| Role | Fillers for Scholar A |
|---|---|
| `MENTOR` (incoming) | X |
| `MENTEE` (outgoing) | B, C |

Each scholar gets a random bipolar identity vector $h_u \in \{-1, +1\}^{4096}$ (`identity_hv`), and each direction gets its own random role vector ($k_{\mathrm{mentor}}$ and $k_{\mathrm{mentee}}$). Because random high-dimensional vectors are nearly orthogonal to one another, their dot products stay close to zero unless two vectors match.

To build **A**'s neighbourhood vector (`structure_hv`), we **bind** ($\otimes$, element-wise multiplication) each neighbour's identity with its role, and **bundle** ($\oplus$, unnormalized integer addition) every term into one vector:

```math
S_A =
\bigl(k_{\mathrm{mentor}} \otimes h_X\bigr)
\oplus
\bigl(k_{\mathrm{mentee}} \otimes h_B\bigr)
\oplus
\bigl(k_{\mathrm{mentee}} \otimes h_C\bigr)
```

That single vector now carries **A**'s directed neighbourhood, and three operations fall straight out of the algebra:

1. **Recovering neighbours and following paths (unbinding):** Every coordinate of $k_{\mathrm{mentee}}$ is $+1$ or $-1$, so multiplying by $k_{\mathrm{mentee}}$ a second time cancels the role ($k_{\mathrm{mentee}} \otimes k_{\mathrm{mentee}} = \mathbf{1}$). Computing $S_A \otimes k_{\mathrm{mentee}}$ leaves $h_B \oplus h_C$ plus near-orthogonal noise from **X**. Scoring that query against `identity_hv` with an unnormalized dot product gives roughly $+1$ per matching term (after dividing by $D = 4096$) for **B** and **C**, and roughly $0$ for everyone else, including **A**'s mentor **X**. Because you get back actual scholar IDs, you can immediately fetch **B**'s or **C**'s `structure_hv` and follow the next hop, or bundle two unbindings together to meet in the middle of a multi-hop path.
2. **Finding structurally similar nodes (geometry):** If two scholars share mentors or mentees, their `structure_hv` vectors share the exact same bound terms. Taking the dot product of $S_u$ against every other scholar's $S_v$ counts their overlapping mentorships directly, even when there's no edge between $u$ and $v$.
3. **Accumulating partial or conflicting clues (composability):** Instead of unbinding from an existing scholar, you can construct a *hypothetical* neighbourhood vector from a set of clues, $q = q_1 \oplus q_2 \oplus q_3 \oplus q_4$, and score it against `structure_hv`. Because the dot product distributes over the sum, each true clue adds about $+1$ and a mistaken clue contributes about $0$.

## Five queries: Naive GraphRAG vs. Structural HDC

Running [src/demo.py](src/demo.py) walks through five progressive queries comparing Naive GraphRAG against Structural HDC, executing all vector searches directly on the LanceDB `Scholar` table without loading the full matrix into memory:

| Query | What we're asking | Naive GraphRAG (Cypher) | Structural HDC (LanceDB `dot`) |
|---|---|---|---|
| **Q1. 1-hop + filter** | Which of Ernest Rutherford's mentees were laureates? | 12 Scholars | The same 12 Scholars |
| **Q2. 2-hop meet-in-the-middle** | Which mentees of J.J. Thomson mentored Werner Heisenberg? | Max Born, Niels Bohr | Max Born, Niels Bohr |
| **Q3. 3-hop triangle** | Did another mentee of Thomson mentor either of those two Scholars? | Rutherford → Bohr | Rutherford → Bohr |
| **Q4. Conflicting evidence** | Mentors: Thomson, Rutherford. Mentees: Heisenberg, Chadwick. Who is it? | **No match** (empty intersection) | **Niels Bohr #1** (`2.80`: `+1.05`, `+0.88`, `+0.99`, `-0.13`) |
| **Q5. Structural similarity** | Who has the most similar mentorship neighbourhood to Niels Bohr? | Requires writing an explicit shared-neighbour pattern | **Max Born** (`7.21`), **Arnold Sommerfeld** (`3.94`) |

In Q4, strict Cypher treats all four clues as mandatory constraints (a set intersection), so one misattributed edge empties the result. Bundling those four clues in `structure_hv` space keeps the three valid signals intact (`+1.05 + 0.88 + 0.99`) while the wrong clue contributes noise (`-0.13`), ranking Niels Bohr clearly ahead of every two-clue runner-up (Appleton, Geiger, Born, Rutherford). Once Bohr surfaces, we can check his neighbourhood in the graph to see which three edges hold and catch the misattributed one.

## Run it locally

Requires Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run python src/build.py
uv run python src/demo.py
uv run python src/check.py
```

The first build downloads the quantized Nomic text embedding model (`nomic-ai/nomic-embed-text-v1.5-Q`) into `.fastembed_cache/` and writes `lance_store/`.

<details>
<summary>Code tour: what each file does (~330 lines of Python total)</summary>

- [src/build.py](src/build.py): Loads `data/scholars.json` and `data/mentorship_edges.json`, writes the `Scholar` and `MENTORED` Lance tables, exports the directed CSR graph via `lance-csr`, encodes `identity_hv` and `structure_hv`, and writes both hypervector columns back onto `Scholar`.
- [src/hdc.py](src/hdc.py): Unnormalized `int16` MAP encoding (`encode`), exact `float16` → `int16` round-trip decoding (`as_int16`), and LanceDB dot-distance scaling (`dot_score`).
- [src/graph.py](src/graph.py): Naive GraphRAG baseline (resolves scholar names via cosine search over Nomic profile embeddings, then executes Q1–Q4 in Cypher via `lance-csr`).
- [src/demo.py](src/demo.py): Runs Q1–Q5 side by side, fetching only anchor rows and executing all dot-product searches directly in LanceDB.
- [src/check.py](src/check.py): Smoke checks for encoding direction, isolated nodes, Q1–Q5 parity, additive Q4 clue sums, and the corrected Q4 Cypher motif (replacing Chadwick with Wolfgang Pauli).
- [src/util.py](src/util.py): Shared paths, FastEmbed configuration, and `lance-csr` `GraphConfig`.

</details>

<details>
<summary>Encoding and storage notes (unnormalized int16 MAP in TorchHD, float16 in LanceDB)</summary>

- Every MAP operation (`torchhd.bind` and `torchhd.bundle`) runs in unnormalized signed 16-bit integer arithmetic (`torch.int16`) at $D = 4096$ with fixed seeds (`1337` for roles, `1338` for identities). Nothing is normalized, so a single matching term contributes about $D$ to the dot product regardless of how many neighbours a scholar has.
- Hypervectors are stored in LanceDB as exact `float16` fixed-size lists, because Lance currently doesn't support dot or cosine distance metrics on integer arrays (only Hamming distance). All integer sums in this graph round-trip losslessly through `float16`, and `as_int16()` asserts exact integer fidelity on read.
- LanceDB's `.distance_type("dot")` returns $1 - x \cdot y$, so `(1.0 - _distance) / 4096` converts each hit directly into approximate matching-clue units.

</details>

## Explore hyperspace and the graph in DataProbe

Because both lenses live in the same `lance_store/` directory, you can inspect them interactively in [DataProbe](https://github.com/hyperdimensionalcomputingai/DataProbe):

1. Open `lance_store/` in DataProbe, mapping `Scholar.id` as the node key and `MENTORED.mentor_id` → `MENTORED.mentee_id` as the directed relationship.
2. In the 3D vector view, toggle between `embedding` (text profile similarity) and `structure_hv` (structural neighbourhood similarity).
3. Select **Niels Bohr** in `structure_hv` to see **Max Born** surface as his closest structural neighbour, then switch to the graph view and run the Cypher queries from [src/graph.py](src/graph.py) to visually trace the shared mentorship paths and verify which Q4 edges actually exist.

## Licence and data attribution

- Code is licensed under the [Apache License 2.0](LICENSE) (Copyright 2026 Hyperdimensional Computing LLC).
- Dataset attribution and terms are in [NOTICE.md](NOTICE.md) and [LICENSE-DATA](LICENSE-DATA).
