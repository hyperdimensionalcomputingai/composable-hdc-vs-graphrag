# Multi-Lens Hypervector + GraphRAG

Working with connected data usually forces a split between two systems: a vector database for text search and a graph database for relationship traversal. This repository shows how storing **text embeddings**, **property hypervectors**, and **structural hypervectors** directly on one [Lance](https://lance.org/) node table lets you explore and query a single copy of your data through multiple complementary lenses.

Everything runs locally with open-source tools:

- [TorchHD](https://torchhd.readthedocs.io/) for hypervector binding ($\otimes$) and bundling ($\oplus$)
- [LanceDB](https://lancedb.com/) for exact dot-product and cosine similarity search over Lance tables
- [lance-csr](https://lance-csr.hdclabs.ai/) for fast in-process openCypher graph traversal over the same tables
- [DataProbe](https://dataprobe.hdclabs.ai/) for interactive 3D hyperspace and graph exploration

## Quick start

Requires Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run python src/build.py   # Build nobel_network/ (Scholar + MENTORED tables)
uv run python src/demo.py    # Run the Part 1 and Part 2 walkthroughs
uv run python src/check.py   # Run the automated verification suite
```

The first build downloads the quantized local Nomic embedding model (`nomic-ai/nomic-embed-text-v1.5-Q`) into `.fastembed_cache/` and writes the single-copy Lance store to `nobel_network/`.

## The dataset: Nobel laureate mentorship network

To make the ideas concrete, we use a [curated mentorship network of Nobel laureates](data/) containing **3,447 scholars** connected by **5,566 directed `MENTORED` relationships**:

- **726 Nobel laureates** with rich biographical metadata (prize category, birthplace, institutional affiliation, and prize motivation).
- **2,721 non-laureates** whose source records carry only a name (79% of the network).

That metadata gap is what makes this dataset such a useful testbed: any retrieval method that relies solely on text embeddings goes blind on nearly four-fifths of the graph.

<p align="center">
  <img src="assets/mentorship-subgraph.jpg" alt="Ground-truth mentorship subgraph showing J.J. Thomson, Ernest Rutherford, Hans Geiger, Niels Bohr, Max Born, James Chadwick, Werner Heisenberg, and Wolfgang Pauli connected by 11 directed MENTORED arrows" width="560" />
</p>

## Part 1: Three lenses over one `Scholar` table

"Similar" is not a single fixed concept. Depending on what you encode, the exact same scholar (**Niels Bohr**) lands next to completely different people. Here we store three searchable lenses directly on `Scholar.lance`, alongside a companion `identity_hv` column used to construct and unbind `structure_hv`:

| Column | Type | What it encodes | Nearest to Niels Bohr |
| --- | --- | --- | --- |
| `text_emb` | `float16[768]` | Nomic text embedding of biographical fields (`NULL` for the 2,721 name-only non-laureates) | **Max Planck** #1 (`0.906`), **Lawrence Bragg** #2 (`0.904`), topical similarity |
| `property_hv` | `float16[4096]` | Explicit MAP bundle of 5 discrete attributes $\oplus$ projected prize motivation (`NULL` for non-laureates) | **Aage N. Bohr** #1 (`0.764`), matching Danish Physics profile |
| `structure_hv` | `float16[4096]` | Directed mentorship neighbourhood: incoming mentors $\oplus$ outgoing mentees (`NULL` only for 73 isolated scholars) | **Max Born** #1 (`7.15` dot/D, `0.303` cos) and non-laureate **Arnold Sommerfeld** (`4.58` dot/D), despite zero direct relationship to Bohr |
| `identity_hv` *(key)* | `float16[4096]` | Random bipolar handle $I_u \in \lbrace -1, +1 \rbrace^{4096}$ per scholar | Uniform near-orthogonal noise sphere; algebraic handle paired with `structure_hv` |

### How the hypervectors are built

Both `property_hv` and `structure_hv` use the same two MAP (**Multiply-Add-Permute**) operations over 4,096-dimensional bipolar hypervectors: element-wise multiplication for **binding** ($\otimes$) and element-wise addition for **bundling** ($\oplus$).

For a laureate's `property_hv`, we bind five structured attributes to fixed role hypervectors and bundle them with a Rademacher-projected embedding of the prize motivation ($R \in \lbrace -1, +1 \rbrace^{768 \times 4096}$):

```math
\begin{aligned}
P_{\mathrm{Bohr}} ={}&
  \bigl(r_{\mathrm{category}} \otimes v_{\mathrm{Physics}}\bigr)
  \oplus \bigl(r_{\mathrm{birth\text{-}country}} \otimes v_{\mathrm{Denmark}}\bigr) \\
  &\oplus \bigl(r_{\mathrm{birth\text{-}city}} \otimes v_{\mathrm{Copenhagen}}\bigr)
  \oplus \bigl(r_{\mathrm{affiliation}} \otimes v_{\mathrm{Copenhagen\ University}}\bigr) \\
  &\oplus \bigl(r_{\mathrm{affiliation\text{-}country}} \otimes v_{\mathrm{Denmark}}\bigr)
  \oplus \bigl(r_{\mathrm{motivation}} \otimes \mathrm{sign}(e_{\mathrm{motivation}} R)\bigr)
\end{aligned}
```

For a scholar's `structure_hv`, we bind each connected neighbour's orthogonal `identity_hv` to a directional role ($r_{\mathrm{mentor}}$ for incoming mentors, $r_{\mathrm{mentee}}$ for outgoing mentees) and bundle all pairs into one sum:

```math
\begin{aligned}
S_{\mathrm{Bohr}} ={}&
  \bigl(r_{\mathrm{mentor}} \otimes I_{\mathrm{Thomson}}\bigr)
  \oplus \bigl(r_{\mathrm{mentor}} \otimes I_{\mathrm{Rutherford}}\bigr) \\
  &\oplus \bigl(r_{\mathrm{mentee}} \otimes I_{\mathrm{Heisenberg}}\bigr)
  \oplus \bigl(r_{\mathrm{mentee}} \otimes I_{\mathrm{Pauli}}\bigr)
  \oplus \dots
\end{aligned}
```

Non-laureates carry no biographical fields, so `text_emb` and `property_hv` store Arrow `NULL` for those 2,721 rows (and `structure_hv` stores `NULL` for 73 isolated scholars). Both LanceDB and DataProbe skip `NULL` rows natively, while connected non-laureates like **Arnold Sommerfeld** and **Viktor Weisskopf** come alive in `structure_hv` purely through their mentorship relationships.

### Explore visually in DataProbe

Open `nobel_network/` directly in [DataProbe](https://dataprobe.hdclabs.ai/) ([source](https://github.com/hyperdimensionalcomputingai/DataProbe)):

1. Map `Scholar.id` as the node key and `MENTORED.mentor_id` $\to$ `MENTORED.mentee_id` as the directed relationship.
2. In the **Embeddings** 3D view, switch through `text_emb` (topic clusters), `property_hv` (factorized attribute lattice), `identity_hv` (uniform noise sphere), and `structure_hv` (radiating mentorship filaments with non-laureates woven right beside laureates).
3. Select **Niels Bohr**, watch his nearest neighbours flip from **Max Planck** (`text_emb`) to **Aage N. Bohr** (`property_hv`) to **Max Born** and **Arnold Sommerfeld** (`structure_hv`), then click into the graph view to verify their shared mentees.

## Part 2: Querying graphs in hyperspace (`structure_hv` + `lance-csr`)

Visualizing a network in 3D builds intuition, yet the real test is how structural hypervectors behave when you query them in code alongside an explicit graph engine. Running [src/demo.py](src/demo.py) pairs `structure_hv` (LanceDB) with `lance-csr` (openCypher over `MENTORED`) on the exact same Lance store to answer three practical GraphRAG questions.

### Q1. Can we reverse the encoding to recover exact neighbours?

Because bipolar binding is self-inverse, binding Ernest Rutherford's `structure_hv` with $r_{\mathrm{mentee}}$ again cancels the role out and exposes his outgoing mentees directly on `Scholar.lance` (without touching `MENTORED`), recovering the exact same **12 Nobel laureate mentees** as Cypher ($N = 3{,}447$, $D = 4096$):

<p align="center">
  <img src="assets/q1-unbinding.svg" alt="Q1 diagram: unbinding Ernest Rutherford's structural hypervector with r_mentee produces a clean score separation between 0.25 and 0.89 around the 0.50 threshold, recovering all 12 laureate mentees while keeping mentor J.J. Thomson (0.15) and 714 non-mentees in crosstalk noise." width="820" />
</p>

### Q2. What happens when a query has a wrong clue before a 3-hop traversal?

Given three real mentorship clues for Niels Bohr plus one misattributed clue (James Chadwick), strict 4-relationship Cypher `MATCH` returns **0 rows** and stalls at Step 0. While a hand-written `OPTIONAL MATCH` soft-counting query recovers Bohr (`3/4`) and four runners-up (`2/4`), `structure_hv` delivers that soft ranking by default, flags **`mentee Chadwick (+0.03)`** automatically via additive per-clue attribution, and hands Niels Bohr to `lance-csr` to verify 3/4 clues and expand 3 hops to all **21 Physics Nobel laureates** (also verified 21/21 via batched `structure_hv` unbinding in 11 scans):

<p align="center">
  <img src="assets/q2-conflicting-clues-rescue.svg" alt="Q2 diagram: strict Cypher returns 0 rows on 4 clues with one bad Chadwick clue, while two-lens retrieval uses structure_hv to rank Niels Bohr first (2.93) and flag Chadwick (+0.03), then hands off to lance-csr to expand 3 hops through metadata-free non-laureates to 21 Physics Nobel laureates." width="860" />
</p>

### Q3. How do structural hypervectors handle supernodes?

Our `MENTORED` graph peaks at degree 33 (`Justus von Liebich`, median 3, p99 13), so to test a real hub we use institutional affiliation country **`USA` (384 laureates)**. Just as RAG splits long PDFs into fixed-size chunks, splitting high-degree nodes into fixed-capacity $B = 32$ structural hypervector chunks (`USA` becomes 12 chunks; normal nodes stay 1 row) and scoring one clue at a time with **per-clue thresholded MaxSim** eliminates crosstalk collapse ($N = 3{,}447$, $D = 4096$, $D / B = 128$):

<p align="center">
  <img src="assets/q3-supernode-chunking.svg" alt="Q3 diagram: cramming 384 USA-affiliated laureates into one hypervector yields 162 false positives on unbinding and drifts a 3-of-4 clue score to 2.45; splitting into 12 fixed-capacity B=32 chunks and applying per-clue thresholded MaxSim recovers 384/384 with 0 false positives and scores USA at 3.12 (0.93 + 1.15 + 1.03 + 0.00)." width="860" />
</p>

```math
\text{score}(u) = \sum_{q \in \text{clues}} m(q, u), \qquad
m(q, u) =
\begin{cases}
  \max_{c \in \text{chunks}(u)} \dfrac{q \cdot c}{D} & \text{if that max} > \tau \\[6pt]
  0 & \text{otherwise}
\end{cases}
```

## Deeper notes

<details>
<summary>Scaling structural hypervectors to millions of nodes</summary>

- **Capacity ratio ($D / B$) and qualifying "exact":** Recovering `384/384` with `0` false positives holds at $N = 3{,}447$, $D = 4096$, and $B = 32$ ($D / B = 128$). At $N = 10\text{M}$ nodes, raise $D / B$ toward ~192 or verify shortlisted candidates in `lance-csr`. In [src/check.py](src/check.py), a 10,000-chunk zero-match hub (equivalent to degree 320,000) scores `0.00` under per-clue thresholded MaxSim ($\tau = 0.5$), strictly below a true 3-of-4 match.
- **Role division at scale:** Keep `lance-csr` for deterministic multi-hop traversals and exact-ID clue counting; keep unchunked `structure_hv` for node-to-node structural similarity ($S_u \cdot S_v$). At 10M+ nodes, you do not scan or ANN-index `identity_hv` (orthogonal noise resists ANN pruning); instead, regenerate clue identities on demand from a stable `source_id` hash seed.
- **ANN indexing and storage:** Our `float16` columns support LanceDB `IVF_PQ` with `dot` distance (avoid `cosine` on unnormalized `structure_hv`, since dividing by degree norm penalizes higher-degree matches). Note that `IVF_PQ` prunes chunked supernodes effectively when neighbours are grouped by community before chunking, whereas arbitrary random chunks degrade IVF recall. Upcoming Lance format 2.3 with `pcodec` numerical compression shrinks integer-valued hypervectors 4x to 15x losslessly once stabilized in LanceDB.

</details>

<details>
<summary>Code tour: what each file does</summary>

- [src/util.py](src/util.py): Shared paths, FastEmbed configuration, and `lance-csr` `GraphConfig`.
- [src/hdc.py](src/hdc.py): Deterministic MAP role, token, and identity generators, Rademacher projection, `property_hv`, `structure_hv`, and fixed-capacity chunk encoders, plus streaming `float16` serialization.
- [src/build.py](src/build.py): Builds `Scholar` and `MENTORED` Lance tables and writes `text_emb`, `property_hv`, `identity_hv`, and `structure_hv` as `float16` columns.
- [src/graph.py](src/graph.py): Scalar name resolution, CSR degree inspection, strict and soft-count Cypher baselines, anchor clue verification, and 3-hop traversal.
- [src/demo.py](src/demo.py): Prints Part 1 (three-lens comparison) and Part 2 (Q1 1-hop unbinding, Q2 conflicting clues $\to$ 3-hop descendants, and Q3 real `USA` supernode chunking).
- [src/check.py](src/check.py): Verifies encoding invariants, Part 1 lens rankings, Q1 to Q3 parity, `chunk_size = 100` non-truncation, and a 10,000-chunk zero-match hub stress test.

</details>

## Licence and data attribution

- Code is licensed under the [Apache License 2.0](LICENSE) (Copyright 2026 Hyperdimensional Computing LLC).
- Dataset attribution and terms are in [NOTICE.md](NOTICE.md) and [data/LICENSE-DATA](data/LICENSE-DATA).
