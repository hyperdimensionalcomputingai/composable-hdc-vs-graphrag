# Multi-Lens Hypervector + GraphRAG

Many GraphRAG pipelines split connected data across two systems: a vector database for text-embedding search and a graph database for relationship traversal. This repository shows how storing **text embeddings**, **property hypervectors**, and **structural hypervectors** directly on the same [Lance](https://lance.org/) node table lets you explore and query one single copy of your data through multiple complementary lenses.

The stack is 100% local and open source:

- [TorchHD](https://torchhd.readthedocs.io/) (exact `int16` MAP hypervector algebra)
- [Lance](https://lance.org) (Lance is a columnar file and table format that supports native multimodal storage with great support for nested arrays)
- [LanceDB](https://lancedb.com/) (exact dot-product and cosine similarity search directly over Lance tables)
- [lance-csr](https://lance-csr.hdclabs.ai/) (fast CSR-based graph traversal over the same Lance tables using Cypher)
- [DataProbe](https://dataprobe.hdclabs.ai/) (interactive 3D hyperspace + graph visual exploration)

## Quick start

Requires Python 3.12 or above, and [uv](https://docs.astral.sh/uv/). Install the environment and run the following scripts to follow along:

```sh
uv sync --locked
uv run python src/build.py
uv run python src/demo.py
uv run python src/check.py
```

The first script `build.py` downloads a quantized local Nomic text embedding model (`nomic-ai/nomic-embed-text-v1.5-Q`) into `.fastembed_cache/`,
and writes the Lance store to `nobel_network/`.

## The dataset: Nobel laureate mentorship network

We demonstrate multi-lens hypervector + GraphRAG using a [curated mentorship network of Nobel laureates](data/) containing **3,447 scholars** (**726 Nobel laureates** with biographical metadata and prize motivations, and **2,721 name-only non-laureates** with no biographical metadata) connected by **5,566 directed `MENTORED` relationships**, centred on this physics laureate subgraph made up of some well-known physicists from the "golden age of quantum mechanics":

<p align="center">
  <img src="assets/mentorship-subgraph.jpg" alt="Ground-truth mentorship subgraph showing J.J. Thomson, Ernest Rutherford, Hans Geiger, Niels Bohr, Max Born, James Chadwick, Werner Heisenberg, and Wolfgang Pauli connected by 11 directed MENTORED arrows" width="560" />
</p>

We chose this subgraph because it has some interesting structural properties, as we'll see in the analysis!

## Part 1: Three lenses over the connected dataset

All vector embedding and hypervector columns live side by side on the same `Scholar.lance` node table, right next to the `MENTORED.lance` relationship table:

| Column | Type | What it encodes | Nearest to Niels Bohr |
|---|---|---|---|
| `text_emb` | `float16[768]` | Nomic text embedding of biographical fields (`NULL` for the 2,721 name-only non-laureates) | **Max Planck** #1 (`0.906`), **Lawrence Bragg** #2 (`0.904`), topical similarity |
| `property_hv` | `float16[4096]` | Explicit MAP bundle of 5 discrete attributes $\oplus$ projected prize motivation (`NULL` for non-laureates) | **Aage N. Bohr** #1 (`0.764`), matching Danish Physics profile |
| `structure_hv` | `float16[4096]` | Directed mentorship neighbourhood (incoming mentors $\oplus$ outgoing mentees; `NULL` only for 73 isolated scholars) | **Max Born** #1 (`7.15` dot/D, `0.303` cos) and non-laureate **Arnold Sommerfeld** (`4.58` dot/D) with zero direct relationship to Bohr |
| `identity_hv` *(key)* | `float16[4096]` | Random bipolar handle $I_u \in \lbrace -1, +1 \rbrace^{4096}$ per scholar | Uniform near-orthogonal noise sphere; algebraic handle paired with `structure_hv` for encoding and unbinding |

### Explore visually in DataProbe

Open `nobel_network/` directly in [DataProbe](https://dataprobe.hdclabs.ai/) ([source](https://github.com/hyperdimensionalcomputingai/DataProbe)):

1. Map `Scholar.id` as the node key and `MENTORED.mentor_id` $\to$ `MENTORED.mentee_id` as the directed relationship.
2. In the **Embeddings** 3D view, switch through `text_emb` (topic clusters), `property_hv` (factorized attribute lattice), `identity_hv` (uniform noise sphere), and `structure_hv` (radiating mentorship filaments with non-laureates woven right beside laureates).
3. Select **Niels Bohr**, watch his nearest neighbours flip from **Max Planck** (`text_emb`) to **Aage N. Bohr** (`property_hv`) to **Max Born** and **Arnold Sommerfeld** (`structure_hv`), then click into the graph view to verify their shared mentees.

## Part 2: Structural hypervectors + `lance-csr` in action

Running [src/demo.py](src/demo.py) prints the Part 1 lens comparison followed by a quick CSR degree check (`max = 33` on Justus von Liebich, `median = 3`, `p99 = 13`) and three focused retrieval walkthroughs executing every similarity search directly inside LanceDB:

| Walkthrough | Question | Cypher baseline (`lance-csr`) | Structural HDC (`structure_hv` + `identity_hv`) + `lance-csr` |
|---|---|---|---|
| **Q1. 1-hop unbinding** | Which of Ernest Rutherford's mentees won a Nobel Prize? | 12 laureates via 1-hop Cypher | Reverses the binding ($S_{\mathrm{Rutherford}} \otimes r_{\mathrm{mentee}}$) against `identity_hv` to recover the exact same 12 laureates (`N = 3,447`, `D = 4096`) |
| **Q2. Conflicting clues $\to$ 3-hop descendants** | Find the 3-hop Physics descendants of a scholar given 3 true clues (Thomson, Rutherford, Heisenberg) + 1 bad clue (Chadwick) | **Strict `MATCH`:** `0 rows` (pipeline stalls at Step 0). **Hand-written `OPTIONAL MATCH` count:** Bohr `3/4`, four runners-up `2/4` | Single dot-product query on `structure_hv` ranks **Niels Bohr #1 (`2.93`)**, additive attribution flags **`mentee Chadwick (+0.03)`**, Cypher verifies 3/4 real relationships, and `lance-csr` expands 3 hops to all **21 Physics laureates** (19/25 paths cross metadata-free non-laureates; batched `structure_hv` unbinding also matches 21/21 in 11 scans) |
| **Q3. Supernodes via RAG-style chunking** | What happens when a node has hundreds of relationships (real Nobel `USA`, degree 384)? | Unchunked `USA` (1 vector at `D = 4096`): `363/384` TP, **162 FP**, 21 missed; clue score drifts to `2.45` | Split into 12 fixed-capacity chunks (`B = 32`, `D/B = 128` at `N = 3,447`): **`384/384` TP, 0 FP, 0 missed**; per-clue thresholded MaxSim returns **`USA (3.12)`**, `Germany (0.98)`, and `0.00` for all 25 other countries |

---

## Deeper technical notes

Expand any section below if you want the algebraic formulas, scaling analysis, or implementation tour.

<details>
<summary>How the hypervector encodings work (MAP algebra)</summary>

Both property hypervectors and structural hypervectors use the exact same `int16` MAP algebra: element-wise multiplication for binding ($\otimes$) and unnormalized integer addition for bundling ($\oplus$).

For a laureate's property hypervector (`property_hv`), we bind discrete structured fields to role hypervectors and bundle them with the scholar's 768-dimensional Nomic `motivation` embedding projected into $\lbrace -1, +1 \rbrace^{4096}$ through a fixed, seeded Rademacher matrix $R \in \lbrace -1, +1 \rbrace^{768 \times 4096}$:

```math
\begin{aligned}
P_{\mathrm{Bohr}} ={}&
  \bigl(r_{\mathrm{category}} \otimes v_{\mathrm{Physics}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{birth\text{-}country}} \otimes v_{\mathrm{Denmark}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{birth\text{-}city}} \otimes v_{\mathrm{Copenhagen}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{affiliation}} \otimes v_{\mathrm{Copenhagen\ University}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{affiliation\text{-}country}} \otimes v_{\mathrm{Denmark}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{motivation}} \otimes \mathrm{sign}(e_{\mathrm{motivation}} R)\bigr)
\end{aligned}
```

For a scholar's structural hypervector (`structure_hv`), we pair each connected scholar's orthogonal identity hypervector (`identity_hv`) with two directional roles ($r_{\mathrm{mentor}}$ for incoming relationships, $r_{\mathrm{mentee}}$ for outgoing relationships):

```math
\begin{aligned}
S_{\mathrm{Bohr}} ={}&
  \bigl(r_{\mathrm{mentor}} \otimes I_{\mathrm{Thomson}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{mentor}} \otimes I_{\mathrm{Rutherford}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{mentee}} \otimes I_{\mathrm{Heisenberg}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{mentee}} \otimes I_{\mathrm{Pauli}}\bigr) \\[4pt]
  &\oplus \dots
\end{aligned}
```

Non-laureates (2,721 of 3,447 rows) carry no biographical fields in the source dataset, so `text_emb` and `property_hv` store Arrow `NULL` for those rows (and `structure_hv` stores `NULL` for the 73 isolated scholars). Both LanceDB vector search and DataProbe skip `NULL` rows automatically, preventing stacked placeholder points from distorting SVD projections.

</details>

<details>
<summary>Deep dive: Supernode chunking, per-clue MaxSim, and scaling notes</summary>

Just as you chunk a long PDF in RAG instead of cramming 500 pages into one embedding, fixed-capacity structural chunking splits a high-degree supernode of degree $k$ into $\lceil k / B \rceil$ chunks of at most $B$ relationships each (99% of normal-degree nodes remain a single row, keeping total chunks across a graph with $M$ relationships bounded by $N + M / B$).

- **Why per-clue thresholded MaxSim beats bundled `SUM` on giant hubs:** Each `(role, neighbour)` relationship sits in at most one chunk of a node. Scoring one clue $q$ at a time and taking the best-matching chunk per entity $u$ keeps per-chunk noise fixed at $\sqrt{B / D}$ regardless of the number of clues $Q$, prevents random false alarms from piling up across huge hubs, and gives per-clue attribution automatically:

```math
\text{score}(u) = \sum_{q \in \text{clues}} m(q, u), \qquad
m(q, u) =
\begin{cases}
  \max_{c \in \text{chunks}(u)} \dfrac{q \cdot c}{D} & \text{if that max} > \tau \\[6pt]
  0 & \text{otherwise}
\end{cases}
```

  In [src/check.py](src/check.py), a zero-match hub with 10,000 chunks (equivalent to degree 320,000) scores `0.00` under per-clue thresholded MaxSim ($\tau = 0.5$), strictly below a true 3-of-4 target (`~3.0`).

- **Capacity knob (`D/B`) and qualifying "exact":** Recovering `384/384` with `0` false positives holds at $N = 3{,}447$, $D = 4096$, $B = 32$ (`D/B = 128`, $\sigma \approx 0.088$, $5.7\sigma$ margin at $\tau = 0.5$). At $N = 10\text{M}$ nodes, raising `D/B` toward ~192 (or pairing with `lance-csr` verification) keeps false positives near zero.
- **Role division at 10M+ nodes:** Use `lance-csr` for deterministic multi-hop traversals and exact-ID clue counting when you already have a CSR loaded; use `structure_hv` (kept unchunked for node-to-node structural similarity $S_u \cdot S_v$) for pattern-free structural discovery and soft matching. Note that `IVF_PQ` ANN pruning works well when chunked neighbours are grouped by community, whereas arbitrary random chunks degrade IVF recall.
- **Production storage notes:** For mutable graphs, seed `identity_hv` from a stable `source_id` rather than build-time CSR positions and track chunk membership for exact `int16` deletes. On Lance format 2.2 (used here), each 4,096-d `float16` row is ~8 KB uncompressed; upcoming Lance format 2.3 with `pcodec` compresses integer-valued hypervectors 4x to 15x losslessly.

</details>

<details>
<summary>Code tour & int16/float16 storage notes</summary>

**Files:**
- [src/util.py](src/util.py): Shared paths, FastEmbed configuration, and `lance-csr` `GraphConfig`.
- [src/hdc.py](src/hdc.py): Deterministic `int16` MAP role/token/identity generators, fixed seeded Rademacher projection, property (`property_hv`), structural (`structure_hv`), and fixed-capacity chunk encoders, plus streaming lossless `float16` PyArrow serialization.
- [src/build.py](src/build.py): Builds `Scholar` and `MENTORED` Lance tables and streams `text_emb`, `property_hv`, `identity_hv`, and `structure_hv`.
- [src/graph.py](src/graph.py): Scalar name resolution, CSR degree inspection, strict and soft-count Cypher baselines, anchor clue verification, and 3-hop traversal.
- [src/demo.py](src/demo.py): Prints Part 1 (three-lens comparison) and Part 2 (CSR degree check, Q1 1-hop unbinding, Q2 conflicting clues $\to$ 3-hop descendants, and Q3 real `USA` supernode chunking).
- [src/check.py](src/check.py): Automated suite covering encoding invariants, exact `int16` $\leftrightarrow$ `float16` round-trip, Part 1 lens rankings, Q1 to Q3 parity, `chunk_size = 100` non-truncation, and a 10,000-chunk zero-match hub stress test.

**Arithmetic & storage:**
- All TorchHD `bind` and `bundle` ops run in unnormalized `torch.int16` at $D = 4096$ and stream in 256-row chunks into PyArrow `FixedSizeList<float16>[4096]` without materializing an $N \times D$ matrix.
- IEEE 754 `float16` represents every integer in `[-2048, +2048]` bit-for-bit losslessly, letting us keep exact integer arithmetic in TorchHD while using LanceDB's `.distance_type("dot")` and `.distance_type("cosine")` (which require floating-point arrays rather than `int16`).
- LanceDB's `.distance_type("dot")` returns $1 - x \cdot y$, so `(1.0 - _distance) / 4096` converts each hit directly into approximate matching-term units.

</details>

## Licence and data attribution

- Code is licensed under the [Apache License 2.0](LICENSE) (Copyright 2026 Hyperdimensional Computing LLC).
- Dataset attribution and terms are in [NOTICE.md](NOTICE.md) and [data/LICENSE-DATA](data/LICENSE-DATA).
