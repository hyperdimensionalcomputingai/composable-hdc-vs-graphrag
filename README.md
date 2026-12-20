# Multi-Lens Hypervector + GraphRAG

Many GraphRAG pipelines rely on two tools (sometimes even different databases) for similarity search via text embeddings to find starting nodes, and graph traversal to follow edges. In this repo, we look at how adding specific hyperdimensional computing (HDC) representations directly onto the same underlying node tables (stored in Lance format) can enhance retrieval and perform tasks that GraphRAG isn't great at. Comparing all these representations on one dataset shows where each approach shines and how they reinforce one another.

This repository demonstrates all of these as **lenses over one single copy of your data** stored in [Lance](https://lance.org/) format. The stack includes:
- [TorchHD](https://torchhd.readthedocs.io/) (`int16` MAP algebra),
- [LanceDB](https://lancedb.com/) (exact dot-product and cosine search with no index required),
- [lance-csr](https://lance-csr.hdclabs.ai/) (in-process openCypher traversal)
- [DataProbe](https://dataprobe.hdclabs.ai/) (interactive 3D hyperspace + graph exploration).

We demonstrate the idea over a [curated mentorship network of Nobel laureates](data/) containing **3,447 scholars** (**726 Nobel laureates** with rich structured metadata + prize motivations, and **2,721 non-laureates** whose source records contain only their name) and **5,566 directed `MENTORED` relationships**, centred on this early quantum and nuclear physics cluster:

<p align="center">
  <img src="assets/mentorship-subgraph.jpg" alt="Ground-truth mentorship subgraph showing J.J. Thomson, Ernest Rutherford, Hans Geiger, Niels Bohr, Max Born, James Chadwick, Werner Heisenberg, and Wolfgang Pauli connected by 11 directed MENTORED arrows" width="560" />
</p>

## Six vector columns over one `Scholar` table

We compare four families of vector representations over the same records, each serving a distinct role:

- **Text embeddings (`t1_`, `t2_`):** Dense 768-dimensional Nomic vectors over concatenated node text. Used for broad topical similarity and Naive GraphRAG entity resolution, though individual fields blend into one opaque vector.
- **Property hypervectors (`p1_`, `p2_`):** 4,096-dimensional `int16` MAP hypervectors built by binding explicit attribute roles to their values and bundling them together (and, in `p2_`, adding a Rademacher-projected embedding of the prize motivation). Used for composable attribute and semantic search without writing SQL filters.
- **Identity hypervectors (`s0_`):** Independent random bipolar signatures, one per scholar, that are mutually near-orthogonal. Paired with structural hypervectors, they act as algebraic lookup keys so unbinding a neighbourhood recovers exact scholar rows at query time.
- **Structural hypervectors (`s1_`):** Bundled directed neighbourhoods built by binding each neighbour's identity hypervector to a `MENTOR` or `MENTEE` role. Used to discover structurally similar scholars with no direct edge between them, unbind exact neighbours, and survive partial or conflicting relational clues.

All six columns live on the exact same `Scholar.lance` table alongside scalar attributes and the `MENTORED.lance` edge table. Their prefixes (`t1_`, `t2_`, `p1_`, `p2_`, `s0_`, `s1_`) keep them cleanly grouped in DataProbe's Embeddings dropdown:

| Column | Type | What it encodes | Key insight on Niels Bohr |
|---|---|---|---|
| `t1_text_emb` | `float32[768]` | Nomic embedding of concatenated profile text **with** scholar name (non-laureates embed bare name) | **Aage N. Bohr** #1 (`0.904`) — boosted by shared surname (similarly, Max Born gets Max Planck & Max von Laue #1–#2) |
| `t2_text_emb` | `float32[768]` | Nomic embedding of concatenated profile text **without** scholar name (`NULL` for metadata-free non-laureates) | **Max Planck** #1 (`0.906`), **Lawrence Bragg** #2 (`0.904`) — pure topic and era similarity |
| `p1_cat_hv` | `float16[4096]` | `int16` MAP bundle of discrete key-value roles (`category`, `birth_country`, `birth_city`, `affiliation`, `affiliation_country`); no name | **Aage N. Bohr** #1 (`0.799`) from shared Danish Physics attributes; other Danish laureates tie around `0.60` |
| `p2_hybrid_hv` | `float16[4096]` | `p1_cat_hv` $\oplus$ $(r_{\mathrm{motivation}} \otimes \mathrm{Rademacher}(\mathrm{motivation}))$ | **Aage N. Bohr** #1 (`0.764`), while Rademacher-projected motivation text breaks ties and surfaces domain peers like Ben R. Mottelson |
| `s0_identity_hv` | `float16[4096]` | Random bipolar `int16` signature $h_u \in \lbrace -1, +1 \rbrace^{4096}$ per scholar | Uniform near-orthogonal noise cloud — the lookup key paired with `s1_structure_hv` |
| `s1_structure_hv` | `float16[4096]` | Bundled directed mentorship neighbourhood: incoming `MENTOR` and outgoing `MENTEE` terms | **Max Born** #1 (`7.15` dot/D, `0.303` cos) — 1 shared mentor, 6 shared mentees, zero direct edge; brings non-laureates like **Arnold Sommerfeld** into focus |

### How the hypervector encodings work

Both property hypervectors and structural hypervectors use the exact same `int16` MAP algebra: element-wise multiplication for binding ($\otimes$) and unnormalized integer addition for bundling ($\oplus$).

For a laureate's hybrid property hypervector (`p2_hybrid_hv`), we bind discrete structured fields to their role hypervectors and bundle them with the scholar's 768-dimensional Nomic `motivation` embedding projected into $\lbrace -1, +1 \rbrace^{4096}$ through a fixed, seeded Rademacher matrix $R \in \lbrace -1, +1 \rbrace^{768 \times 4096}$:

```math
\begin{aligned}
P_{\mathrm{Bohr}} ={}&
  \bigl(r_{\mathrm{category}} \otimes h_{\mathrm{Physics}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{birth\text{-}country}} \otimes h_{\mathrm{Denmark}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{birth\text{-}city}} \otimes h_{\mathrm{Copenhagen}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{affiliation}} \otimes h_{\mathrm{Copenhagen\ University}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{motivation}} \otimes \mathrm{sign}(e_{\mathrm{motivation}} R)\bigr)
\end{aligned}
```

For a scholar's structural hypervector (`s1_structure_hv`), we pair each scholar's orthogonal identity hypervector (`s0_identity_hv`) with two directional roles ($r_{\mathrm{mentor}}$ for incoming edges, $r_{\mathrm{mentee}}$ for outgoing edges):

```math
\begin{aligned}
S_{\mathrm{Bohr}} ={}&
  \bigl(r_{\mathrm{mentor}} \otimes h_{\mathrm{Thomson}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{mentor}} \otimes h_{\mathrm{Rutherford}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{mentee}} \otimes h_{\mathrm{Heisenberg}}\bigr) \\[4pt]
  &\oplus \bigl(r_{\mathrm{mentee}} \otimes h_{\mathrm{Pauli}}\bigr) \\[4pt]
  &\oplus \dots
\end{aligned}
```

Non-laureates (2,721 of 3,447 rows) carry no birthplace, affiliation, or prize motivation in the source dataset, so `t2_text_emb`, `p1_cat_hv`, and `p2_hybrid_hv` store Arrow `NULL` for those rows (and `s1_structure_hv` stores `NULL` for the 73 isolated scholars with zero edges). Both LanceDB vector search and DataProbe's 3D Embeddings viewer natively skip `NULL` rows, keeping the 726 laureates spread cleanly across the 3D canvas instead of squishing them against a single stacked placeholder point. In `s1_structure_hv`, connected non-laureates such as **Arnold Sommerfeld** and **Viktor Weisskopf** still have rich representations purely from their `MENTORED` edges.

## Five retrieval patterns: Naive GraphRAG vs. Property-HV vs. Structural HDC

Running [src/demo.py](src/demo.py) prints the full five-lens neighbour comparison (Part 1) followed by five retrieval patterns (Part 2), executing every vector search directly inside LanceDB without loading an $N \times D$ matrix into TorchHD:

| Query | Pattern | Naive GraphRAG (`t1`/`t2` + Cypher) | Property-HV (`p2_hybrid_hv`) | Structural HDC (`s1` + `s0`) |
|---|---|---|---|---|
| **Q1. 1-hop + filter** | Entity $\to$ 1-hop traversal (Rutherford's laureate mentees) | 12 laureates via Cypher | — | Exact same 12 laureates via $S_{\mathrm{Rutherford}} \otimes r_{\mathrm{mentee}}$ on `s0_identity_hv` |
| **Q2. 2-hop composition** | Multi-hop + scalar filters (Denmark-born $\to$ mentee $\to$ Physics laureate) | 15 Physics laureates via 2-hop Cypher | — | Exact same 15 Physics laureates via 2-hop unbinding |
| **Q3. Danish atomic physicists + links** | Associative-first $\to$ Graph-later | `t1`: Niels Bohr (`0.77`), Wolfgang Ketterle (`0.75`, Germany), Aage Bohr (`0.74`); tight `0.03` spread | **Niels Bohr (`2.52`), Aage Bohr (`2.47`)** cleanly `+0.9` ahead of #3 (`1.57`, Poland), then Cypher reveals `Niels Bohr -> Aage N. Bohr` | — |
| **Q4a. Rutherford mentees by topic** | Graph-first $\to$ Associative-later | Cypher finds 12 mentees | Ranks those 12 via `r_motivation` query: **Niels Bohr #1 (`0.611`)**, Cockcroft (`0.521`), Walton (`0.513`) | — |
| **Q4b. Structural twins** | Implicit topology $\to$ Graph verification | Needs an explicit shared-neighbour Cypher pattern | Misses Max Born and non-laureates | **Max Born #1 (`7.15`)**, **Arnold Sommerfeld #2 (`4.58`, non-laureate)** for Bohr; **Wolfgang Pauli #1 (`5.32`)** for Heisenberg; verified in Cypher |
| **Q5. Conflicting clues** | 3 true + 1 spurious mentorship clue (Chadwick) | **0 rows** (strict 4-edge `MATCH` collapses) | — | **Niels Bohr #1 (`2.93`: `+0.93`, `+1.10`, `+0.87`, `+0.03`)**, `+0.97` ahead of #2; Cypher catches the wrong clue |

## Run it locally

Requires Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run python src/build.py
uv run python src/demo.py
uv run python src/check.py
```

The first build downloads the quantized Nomic model (`nomic-ai/nomic-embed-text-v1.5-Q`) into `.fastembed_cache/` and writes `nobel_network/`.

<details>
<summary>Code tour: what each file does</summary>

- [src/util.py](src/util.py): Shared paths, FastEmbed configuration, and `lance-csr` `GraphConfig`.
- [src/hdc.py](src/hdc.py): Deterministic `int16` MAP role/token/identity generators, fixed seeded Rademacher projection, categorical (`p1`), hybrid (`p2`), and structural (`s1`) encoders, and streaming `float16` PyArrow serialization with lossless round-trip checks.
- [src/build.py](src/build.py): Reads `data/scholars.json` and `data/mentorship_edges.json`, writes `Scholar` and `MENTORED` Lance tables, streams `p1_cat_hv` and `p2_hybrid_hv`, exports directed CSR arrays via `lance-csr`, and streams `s0_identity_hv` and `s1_structure_hv` back onto `Scholar`.
- [src/graph.py](src/graph.py): Naive GraphRAG entity resolution (`t1_text_emb`) and Cypher queries for Q1–Q5 and DataProbe trail verification.
- [src/demo.py](src/demo.py): Prints the Part 1 five-lens neighbour comparison and the Part 2 Q1–Q5 comparison, fetching only anchor rows and running all searches directly in LanceDB.
- [src/check.py](src/check.py): Verifies directional unbinding, isolated nodes, non-laureate orthogonality, exact `int16` $\leftrightarrow$ `float16` round-trip across all 3,447 rows, five-lens rankings, Q1–Q5 parity, and Q5 additive score decomposition.

</details>

<details>
<summary>Encoding and storage notes (int16 MAP in TorchHD, lossless float16 in LanceDB)</summary>

- All TorchHD `bind` and `bundle` operations run in unnormalized signed 16-bit integer arithmetic (`torch.int16`) at $D = 4096$. Nothing is normalized, so each matching term contributes about $+D$ (`+1.0` after dividing by `4096`) regardless of node degree.
- Hypervectors are streamed into PyArrow `FixedSizeList<float16>[4096]` columns in 256-row chunks—no $N \times D$ TorchHD matrix is materialized during build or query.
- Why `float16` storage? Lance (`lancedb==0.42.1`) rejects `int16` arrays for `.distance_type("dot")` and `.distance_type("cosine")` (accepting `float16`/`float32`/`float64` or `uint8`). IEEE 754 `float16` represents every integer in `[-2048, +2048]` bit-for-bit losslessly, and `validate_exact_float16()` / `as_int16()` enforce exact integer fidelity on write and read.
- LanceDB's `.distance_type("dot")` returns $1 - x \cdot y$ on a brute-force exact scan (no vector index needed at 3,447 rows), so `(1.0 - _distance) / 4096` converts each hit directly into approximate matching-term units.

</details>

## Explore all six vector columns in DataProbe

[DataProbe](https://dataprobe.hdclabs.ai/) ([source on GitHub](https://github.com/hyperdimensionalcomputingai/DataProbe)) is HDC Labs' open-source desktop app for visually exploring local Lance datasets as tables, property graphs, and vector spaces without copying your data. Its built-in **Embeddings** viewer automatically detects every fixed-size vector and hypervector column in `Scholar.lance`, projects the points into an interactive 3D space (via randomized SVD), and computes exact nearest neighbours by cosine similarity in the original full dimensionality so you can jump straight between 3D hyperspace and the underlying graph.

Open `nobel_network/` directly in DataProbe:

1. Map `Scholar.id` as the node key and `MENTORED.mentor_id` $\to$ `MENTORED.mentee_id` as the directed relationship.
2. In the **Embeddings** 3D view, switch through `s0_identity_hv` (uniform noise), `t1_text_emb` and `t2_text_emb` (topic clusters), `p1_cat_hv` and `p2_hybrid_hv` (structured attribute clusters), and `s1_structure_hv` (radiating mentorship filaments).
3. Select **Niels Bohr** and flip from `p2_hybrid_hv` (**Aage N. Bohr**) to `s1_structure_hv` (**Max Born**), then jump to the graph view to inspect Bohr and Born's six shared mentees, select **Werner Heisenberg** in `s1_structure_hv` to discover **Wolfgang Pauli**, and verify their shared mentees **Felix Bloch** and **Viktor Weisskopf**.

## Licence and data attribution

- Code is licensed under the [Apache License 2.0](LICENSE) (Copyright 2026 Hyperdimensional Computing LLC).
- Dataset attribution and terms are in [NOTICE.md](NOTICE.md) and [data/LICENSE-DATA](data/LICENSE-DATA).
