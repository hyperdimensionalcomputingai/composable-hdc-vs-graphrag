# Multi-Lens Hypervector + GraphRAG

Many GraphRAG pipelines rely on two tools (sometimes even different databases) for similarity search via text embeddings to find starting nodes, and graph traversal to follow relationships. In this repo, we look at how adding hyperdimensional computing (HDC) representations directly onto the same underlying node tables (stored in Lance format) complements explicit Cypher traversal and handles retrieval tasks where Naive GraphRAG breaks.

This repository demonstrates all of these as **lenses over one single copy of your data** stored in [Lance](https://lance.org/) format. The stack includes:

- [TorchHD](https://torchhd.readthedocs.io/) (`int16` MAP algebra)
- [LanceDB](https://lancedb.com/) (exact dot-product and cosine search with no index required)
- [lance-csr](https://lance-csr.hdclabs.ai/) (in-process openCypher traversal and CSR degree inspection)
- [DataProbe](https://dataprobe.hdclabs.ai/) (interactive 3D hyperspace + graph exploration)

We demonstrate the idea over a [curated mentorship network of Nobel laureates](data/) containing **3,447 scholars** (**726 Nobel laureates** with rich structured metadata + prize motivations, and **2,721 non-laureates** whose source records contain only their name) and **5,566 directed `MENTORED` relationships**, centred on this early quantum and nuclear physics cluster:

<p align="center">
  <img src="assets/mentorship-subgraph.jpg" alt="Ground-truth mentorship subgraph showing J.J. Thomson, Ernest Rutherford, Hans Geiger, Niels Bohr, Max Born, James Chadwick, Werner Heisenberg, and Wolfgang Pauli connected by 11 directed MENTORED arrows" width="560" />
</p>

## Part 1: Three lenses (+ identity key) over one `Scholar` table

We compare three searchable lenses over the same records, backed by a paired identity hypervector column for algebraic unbinding:

- **Text embedding (`e1_text_emb`):** Dense 768-dimensional Nomic vector over concatenated biographical text (without the scholar's name, since exact names are resolved via scalar metadata filtering). Captures broad topical similarity, though individual fields blend into one opaque vector.
- **Property hypervector (`e2_property_hv`):** 4,096-dimensional `int16` MAP hypervector built by binding explicit attribute roles to their values and bundling them with a Rademacher-projected embedding of the prize motivation.
- **Identity hypervector (`s0_identity_hv`):** Independent random bipolar signature, one per scholar, that is mutually near-orthogonal across all 3,447 rows. Paired with structural hypervectors, it acts as an algebraic lookup key so unbinding a neighbourhood recovers exact scholar rows at query time.
- **Structural hypervector (`e3_structure_hv`):** Bundled directed neighbourhood built by binding each connected neighbour's identity hypervector to a `MENTOR` or `MENTEE` role. Surfaces structurally similar scholars with no direct relationship between them, unbinds exact neighbours, and survives partial or conflicting relational clues.

All four columns live on the exact same `Scholar.lance` node table alongside scalar attributes and the `MENTORED.lance` relationship table:

| Column | Type | What it encodes | Key insight on Niels Bohr |
|---|---|---|---|
| `e1_text_emb` | `float32[768]` | Nomic embedding of concatenated biographical fields without scholar name (`NULL` for metadata-free non-laureates) | **Max Planck** #1 (`0.906`), **Lawrence Bragg** #2 (`0.904`), pure topic and era similarity |
| `e2_property_hv` | `float16[4096]` | `int16` MAP bundle of 5 discrete attribute roles (`category`, `birth_country`, `birth_city`, `affiliation`, `affiliation_country`) $\oplus$ $(r_{\mathrm{motivation}} \otimes \mathrm{Rademacher}(\mathrm{motivation}))$ | **Aage N. Bohr** #1 (`0.764`) from matching Danish Physics attributes, with projected motivation text breaking ties |
| `s0_identity_hv` | `float16[4096]` | Random bipolar `int16` signature $I_u \in \lbrace -1, +1 \rbrace^{4096}$ per scholar | Uniform near-orthogonal noise cloud; the lookup key paired with `e3_structure_hv` |
| `e3_structure_hv` | `float16[4096]` | Bundled directed mentorship neighbourhood: incoming `MENTOR` and outgoing `MENTEE` terms | **Max Born** #1 (`7.15` dot/D, `0.303` cos) from 1 shared mentor and 6 shared mentees with zero direct relationship; brings non-laureates like **Arnold Sommerfeld** into focus |

### How the hypervector encodings work

Both property hypervectors and structural hypervectors use the exact same `int16` MAP algebra: element-wise multiplication for binding ($\otimes$) and unnormalized integer addition for bundling ($\oplus$).

For a laureate's property hypervector (`e2_property_hv`), we bind discrete structured fields to their role hypervectors and bundle them with the scholar's 768-dimensional Nomic `motivation` embedding projected into $\lbrace -1, +1 \rbrace^{4096}$ through a fixed, seeded Rademacher matrix $R \in \lbrace -1, +1 \rbrace^{768 \times 4096}$:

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

For a scholar's structural hypervector (`e3_structure_hv`), we pair each scholar's orthogonal identity hypervector (`s0_identity_hv`) with two directional roles ($r_{\mathrm{mentor}}$ for incoming relationships, $r_{\mathrm{mentee}}$ for outgoing relationships):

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

Non-laureates (2,721 of 3,447 rows) carry no birthplace, affiliation, or prize motivation in the source dataset, so `e1_text_emb` and `e2_property_hv` store Arrow `NULL` for those rows (and `e3_structure_hv` stores `NULL` for the 73 isolated scholars with zero relationships). Both LanceDB vector search and DataProbe's 3D Embeddings viewer natively skip `NULL` rows, keeping the 726 laureates spread cleanly across the 3D canvas instead of squishing them against a single stacked placeholder point. In `e3_structure_hv`, connected non-laureates such as **Arnold Sommerfeld** and **Viktor Weisskopf** still have rich representations purely from their `MENTORED` relationships.

## Part 2: Structural hypervectors + `lance-csr` over one Lance store

Running [src/demo.py](src/demo.py) prints the Part 1 three-lens neighbour comparison and discovery-trail verification, followed by a CSR degree check and three focused retrieval demonstrations executing every vector search directly inside LanceDB:

| Demo | Pattern | Naive GraphRAG (`lance-csr` Cypher only) | Structural HDC (`e3` + `s0`) + `lance-csr` |
|---|---|---|---|
| **CSR degree check** | Inspect `in_indptr` / `out_indptr` before encoding | `max = 33` (Justus von Liebich: 3 in, 30 out), `median = 3`, `p99 = 13` | Confirms `MENTORED` fits comfortably inside one 4,096-d hypervector per scholar |
| **Q1. 1-hop unbinding** | Fidelity proof (Rutherford's laureate mentees) | 12 laureates via 1-hop Cypher | Exact same 12 laureates via $S_{\mathrm{Rutherford}} \otimes r_{\mathrm{mentee}}$ on `s0_identity_hv` |
| **Q2. Conflicting clues $\to$ 3-hop** | 3 true + 1 spurious anchor clue (Chadwick) $\to$ 3-hop Physics descendants | **0 rows** at Step 0 (strict 4-relationship `MATCH` stalls before traversal begins) | `e3` recovers **Niels Bohr #1 (`2.93`)**, additive attribution flags **`mentee Chadwick (+0.03)`**, Cypher verifies 3/4 clues, and 3-hop expansion finds all **21 Physics laureates** (via `lance-csr`, and verified **21/21** via capacity-budgeted `e3` unbinding in 11 scans vs. 85 per-node) |
| **Q3. Supernode chunking** | Real Nobel supernode `USA` (`deg = 384`) unchunked vs. fixed-capacity chunks ($B = 32$) | Unchunked `USA`: `363/384` TP, **162 FP**, 21 missed; unchunked clues drift to `2.45` | Chunked `USA` (12 chunks of $B = 32$): **`384/384` exact, 0 FP, 0 missed**; thresholded chunk `SUM` ($> 0.5$) recovers **`3.02`** (exact 3/4) with zero noise leakage |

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
- [src/hdc.py](src/hdc.py): Deterministic `int16` MAP role/token/identity generators, fixed seeded Rademacher projection, property (`e2`), structural (`e3`), and fixed-capacity structural chunk encoders, plus streaming `float16` PyArrow serialization with lossless round-trip checks.
- [src/build.py](src/build.py): Reads `data/scholars.json` and `data/mentorship_edges.json`, writes `Scholar` and `MENTORED` Lance tables, streams `e1_text_emb` and `e2_property_hv`, exports directed CSR arrays via `lance-csr`, and streams `s0_identity_hv` and `e3_structure_hv` back onto `Scholar`.
- [src/graph.py](src/graph.py): Exact scalar name resolution (`Scholar.name`), CSR degree inspection (`in_indptr` / `out_indptr`), anchor clue verification, and Cypher queries for Part 1 discovery verification and Part 2 Q1 and Q2.
- [src/demo.py](src/demo.py): Prints the Part 1 three-lens comparison and Part 2 CSR degree check, Q1 (1-hop unbinding), Q2 (conflicting clues + additive attribution $\to$ 3-hop Physics laureates), and Q3 (real Nobel `USA` supernode unchunked vs. fixed-capacity structural chunks in LanceDB).
- [src/check.py](src/check.py): Verifies encoding invariants, exact `int16` $\leftrightarrow$ `float16` round-trip across all 3,447 rows, Part 1 lens rankings, Q1 to Q3 parity, and an adversarial `deg = 1,000` supernode vs. 20 zero-match `deg = 1,500` distractor hub check.

</details>

<details>
<summary>Encoding and storage notes (int16 MAP in TorchHD, lossless float16 in LanceDB)</summary>

- All TorchHD `bind` and `bundle` operations run in unnormalized signed 16-bit integer arithmetic (`torch.int16`) at $D = 4096$. Nothing is normalized, so each matching term contributes about $+D$ (`+1.0` after dividing by `4096`) regardless of node degree.
- Hypervectors are streamed into PyArrow `FixedSizeList<float16>[4096]` columns in 256-row chunks, so no $N \times D$ TorchHD matrix is materialized during build or query.
- Why `float16` storage? Lance (`lancedb==0.42.1`) rejects `int16` arrays for `.distance_type("dot")` and `.distance_type("cosine")` (accepting `float16`/`float32`/`float64` or `uint8`). IEEE 754 `float16` represents every integer in `[-2048, +2048]` bit-for-bit losslessly, and `validate_exact_float16()` / `as_int16()` enforce exact integer fidelity on write and read.
- LanceDB's `.distance_type("dot")` returns $1 - x \cdot y$ on a brute-force exact scan (no vector index needed at 3,447 rows), so `(1.0 - _distance) / 4096` converts each hit directly into approximate matching-term units.

</details>

## Explore all four vector columns in DataProbe

[DataProbe](https://dataprobe.hdclabs.ai/) ([source on GitHub](https://github.com/hyperdimensionalcomputingai/DataProbe)) is HDC Labs' open-source desktop app for visually exploring local Lance datasets as tables, property graphs, and vector spaces without copying your data. Its built-in **Embeddings** viewer automatically detects every fixed-size vector and hypervector column in `Scholar.lance`, projects the points into an interactive 3D space (via randomized SVD), and computes exact nearest neighbours by cosine similarity in the original full dimensionality so you can jump straight between 3D hyperspace and the underlying graph.

Open `nobel_network/` directly in DataProbe:

1. Map `Scholar.id` as the node key and `MENTORED.mentor_id` $\to$ `MENTORED.mentee_id` as the directed relationship.
2. In the **Embeddings** 3D view, switch through `e1_text_emb` (topic clusters), `e2_property_hv` (factorized attribute lattice), `s0_identity_hv` (uniform near-orthogonal noise), and `e3_structure_hv` (radiating mentorship filaments).
3. Select **Niels Bohr** and flip from `e1_text_emb` (**Max Planck**) to `e2_property_hv` (**Aage N. Bohr**) to `e3_structure_hv` (**Max Born** and non-laureate **Arnold Sommerfeld**), then jump to the graph view to inspect Bohr and Born's shared mentees.

## Licence and data attribution

- Code is licensed under the [Apache License 2.0](LICENSE) (Copyright 2026 Hyperdimensional Computing LLC).
- Dataset attribution and terms are in [NOTICE.md](NOTICE.md) and [data/LICENSE-DATA](data/LICENSE-DATA).
