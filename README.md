# Multi-Lens Hypervector + GraphRAG

Working with connected data usually forces a split between two systems: a vector database for text search and a graph database for relationship traversal. This repository shows how storing **text embeddings**, **property hypervectors**, and **structural hypervectors** directly on one [Lance](https://lance.org/) node table lets you explore and query a single copy of your data through multiple complementary lenses.

Everything runs locally with open-source tools:

- [TorchHD](https://torchhd.readthedocs.io/) for hypervector binding ($\otimes$) and bundling ($\oplus$)
- [Lance](https://lance.org) as the columnar storage format: one place to store embeddings, graphs, strucured and multimodal data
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

The first script `build.py` downloads a quantized local Nomic text embedding model (`nomic-ai/nomic-embed-text-v1.5-Q`) into `.fastembed_cache/` and writes the single-copy Lance store to a local directory named `nobel_network/`.

## The dataset: Nobel laureate mentorship network

To make these ideas concrete, we use a [curated mentorship network of Nobel laureates](data/) containing **3,447 scholars** connected by **5,566 directed `MENTORED` relationships**:

- **726 Nobel laureates** with rich biographical metadata (prize category, birthplace, institutional affiliation, and prize motivation).
- **2,721 non-laureates** whose source records carry only a name (79% of the network).

This metadata gap is what makes this dataset such a useful testbed: any retrieval method that relies solely on text embeddings goes blind on majority of the graph (becaues non-laureates are metadata-sparse).

<p align="center">
  <img src="assets/mentorship-subgraph.jpg" alt="Ground-truth mentorship subgraph showing J.J. Thomson, Ernest Rutherford, Hans Geiger, Niels Bohr, Max Born, James Chadwick, Werner Heisenberg, and Wolfgang Pauli connected by 11 directed MENTORED arrows" width="560" />
</p>

## Part 1: Three lenses over one connected dataset

Stating that two entities are "similar" is subject to the lens through which you view it. Depending on what you choose to encode, the exact same scholar (**Niels Bohr**) may be found to be similar to completely different other scholars in the network. We explore several searchable lenses directly on the `Scholar` Lance table. We define three types of hypervectors stored alongside text embeddings of the scholars' biographical fields as follows:

| Column | Type | What it encodes | Nearest to Niels Bohr |
| --- | --- | --- | --- |
| `text_emb` | `float16[768]` | Nomic text embedding of biographical fields (`NULL` for the 2,721 name-only non-laureates) | **Max Planck** #1 (`0.906`), **Lawrence Bragg** #2 (`0.904`), topical similarity |
| `property_hv` | `float16[4096]` | Explicit MAP bundle of 5 discrete attributes $\oplus$ projected prize motivation (`NULL` for non-laureates) | **Aage N. Bohr** #1 (`0.764`), matching Danish Physics profile |
| `structure_hv` | `float16[4096]` | Directed mentorship neighbourhood: incoming mentors $\oplus$ outgoing mentees (`NULL` only for 73 isolated scholars) | **Max Born** #1 (`7.15` dot/D, `0.303` cos) and non-laureate **Arnold Sommerfeld** (`4.58` dot/D), despite zero direct relationship to Bohr |
| `identity_hv` *(key)* | `float16[4096]` | Random bipolar handle $I_u \in \lbrace -1, +1 \rbrace^{4096}$ per scholar | Uniform near-orthogonal noise sphere; algebraic handle paired with `structure_hv` |

### Explore visually in DataProbe

Open `nobel_network/` directly in [DataProbe](https://dataprobe.hdclabs.ai/) ([source](https://github.com/hyperdimensionalcomputingai/DataProbe)):

1. Map `Scholar.id` as the node key and `MENTORED.mentor_id` $\to$ `MENTORED.mentee_id` as the directed relationship.
2. In the **Embeddings** 3D view, switch through `text_emb` (topic clusters), `property_hv` (factorized attribute lattice), `identity_hv` (uniform noise sphere), and `structure_hv` (radiating mentorship filaments with non-laureates woven right beside laureates).
3. Select **Niels Bohr**, watch his nearest neighbours flip from **Max Planck** (`text_emb`) to **Aage N. Bohr** (`property_hv`) to **Max Born** and **Arnold Sommerfeld** (`structure_hv`), then click into the graph view to verify their shared mentees.

<p align="center">
  <img src="assets/dataprobe-explore.gif" alt="Interactive 3D exploration of Scholar.structure_hv in DataProbe, coloured by Nobel laureate status, showing mentorship filaments with laureates and non-laureates woven together" width="760" />
</p>

### How the hypervectors are built

Both the property and structural hypervectors use the same MAP (**Multiply-Add-Permute**) algebra operations that we're familiar with, over 4,096-dimensional bipolar hypervectors. We perform element-wise multiplication for **binding** ($\otimes$) and element-wise addition for **bundling** ($\oplus$).

A property hypervector is created to capture the relevant properties at the entity-level. To create a laureate's `property_hv`, we bind five structured attributes (category, birth country, birth city, affiliation, and affiliation country) to fixed role hypervectors.

Only for freeform text fields, like the prize motivation explaining why the laureate won a Nobel Prize, do we first embed the text with Nomic ($e_{\mathrm{motivation}}$) and multiply it by a fixed random projection matrix ($R \in \lbrace -1, +1 \rbrace^{768 \times 4096}$) that projects the semantics of the text embedding up into 4,096-dimensional hyperspace before binding it to $r_{\mathrm{motivation}}$ and bundling all six pairs together:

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

#### From `identity_hv` to `structure_hv`

Unlike `property_hv`, which relies on biographical metadata that only the 726 laureates have, a structural hypervector captures **graph topology**: the structure of each node's neighbourhood and their position in the network. If you've worked with graph machine learning, this is the HDC analogue to node embeddings.

In a graph retrieval system, you look up a node's *adjacency list* to get the IDs of its neighbours. Because `MENTORED` relationships are directed, each scholar has two lists: one for the people who mentored them and one for the people they mentored. **Can we encode both lists in a single hypervector while preserving direction at query time?**

We treat each relationship direction as a field in a record: the direction is the **role**, and the connected scholars in that list are its **fillers**. For **Niels Bohr**, the two roles look like this:

| Role | Fillers |
| --- | --- |
| `mentor` (incoming) | J.J. Thomson, Ernest Rutherford, ... |
| `mentee` (outgoing) | Werner Heisenberg, Wolfgang Pauli, ... |

We use [lance-csr](https://github.com/hyperdimensionalcomputingai/lance-csr) to persist a CSR index. This gives us a convenient method called `export_graph()` that uses the two ID columns of the `MENTORED` table to assemble these incoming and outgoing neighbour lists into a convenient form that we can exploit while encoding the hypervectors.

Bundling multiple neighbours into a single hypervector creates a decoding problem: once you add them together, how do you get individual scholars back out? In HDC, recovering clean items from a noisy bundled sum is called **cleanup**, and it works only if every scholar has a near-orthogonal reference hypervector to match against.

We assign every scholar in the `Scholar` node table a deterministically seeded (via `blake2b`), randomly generated 4,096-dimensional bipolar **identity hypervector** (`identity_hv`), $I_u \in \lbrace -1, +1 \rbrace^{4096}$. Because random hypervectors in 4,096 dimensions have a dot product near zero, storing `identity_hv` lets us later recover each true neighbour cleanly from the bundled sum.

To build a scholar's **structural hypervector** (`structure_hv`), [encode_structure_row](src/hdc.py) binds ($\otimes$) each connected neighbour's `identity_hv` to a random bipolar hypervector representing its direction ($r_{\mathrm{mentor}}$ for incoming mentors, $r_{\mathrm{mentee}}$ for outgoing mentees) and bundles ($\oplus$) all bound pairs together, keeping the integer sum in each position:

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

Each bound pair still consists entirely of `-1` and `+1` entries, and bundling them folds the scholar's entire directed mentorship neighbourhood into one 4,096-dimensional hypervector.

Non-laureates carry no biographical fields, so `text_emb` and `property_hv` store Arrow `NULL` for those 2,721 rows (and `structure_hv` stores `NULL` for 73 isolated scholars). Both LanceDB and DataProbe skip `NULL` rows natively, while connected non-laureates like **Arnold Sommerfeld** and **Viktor Weisskopf** come alive in `structure_hv` purely through their mentorship relationships.

---

## Part 2: Querying graphs in hyperspace (`structure_hv` + `lance-csr`)

Part 1 above covered how to explore the Nobel laureate mentorship network in 3D to build intuition. However, the real test is how structural hypervectors behave when you query them in code alongside an explicit graph engine like `lance-csr`. Part focuses on this by running [src/demo.py](src/demo.py) over LanceDB to answer three practical GraphRAG questions.

### Q1. Can we reverse the encoding to recover exact neighbours?

Because bipolar binding is self-inverse, binding Ernest Rutherford's `structure_hv` with $r_{\mathrm{mentee}}$ again cancels the role out and exposes his outgoing mentees directly on `Scholar.lance` (without touching `MENTORED`), recovering the exact same **12 Nobel laureate mentees** as Cypher ($N = 3{,}447$, $D = 4096$).

### Q2. What happens when a query has a wrong clue before a 3-hop traversal?

Given three real mentorship clues for Niels Bohr plus one misattributed clue (James Chadwick), strict 4-relationship Cypher `MATCH` returns **0 rows** and stalls at Step 0. While a hand-written `OPTIONAL MATCH` soft-counting query recovers Bohr (`3/4`) and four runners-up (`2/4`), `structure_hv` delivers that soft ranking by default, flags **`mentee Chadwick (+0.03)`** automatically via additive per-clue attribution, and hands Niels Bohr to `lance-csr` to verify 3/4 clues and expand 3 hops to all **21 Physics Nobel laureates** (19 of 25 paths crossing metadata-free non-laureates; batched `structure_hv` unbinding also matches 21/21 in 11 scans).

### Q3. How do structural hypervectors handle supernodes?

Some nodes in real graphs have hundreds or thousands of relationships. Can we encode such large neighbourhoods without losing the ability to recover their neighbours or match individual clues?

Our `MENTORED` graph has a maximum degree of 33 (Justus von Liebich, median 3, p99 13). To test a real supernode, we derive a country-to-laureate affiliation graph from the Nobel data, represented in temporary tables. The **USA** is connected to 384 distinct laureates in this graph.

#### Q3a. Given a supernode, can we recover all of its neighbours?

Each relationship contributes a role-bound scholar identity hypervector to the structural representation of the country. Binding the affiliation role again cancels the role and exposes the bundled scholar identities. We can then search the `identity_hv` column to recover individual scholars.

When comparing a bipolar identity hypervector against this unbound bundle, the dot product divided by its dimensionality ($D$) gives an approximate measure of membership. A true member has a self-match contribution of 1, while comparisons with unrelated hypervectors contribute noise centred around 0. **Binding is reversible, but recovering the individual members of a bundle is a different challenge.** Bundling hundreds of relationships together increases the amount of noise until some identities become difficult to distinguish.

Rather than increase the dimensionality of every hypervector, we split large neighbourhoods into smaller bundles, each containing at most 32 relationships. Think of how retrieval-augmented generation (RAG) splits long documents into independently searchable passages. For example, the [original RAG paper by Lewis et al. (2020), Section 3](https://arxiv.org/abs/2005.11401) split Wikipedia articles into disjoint 100-word passages. Here, we chunk relationships rather than text, and each chunk retains the identity of its parent node.

| USA affiliation recovery | One bundle | 12 chunks |
| --- | ---: | ---: |
| True neighbours recovered | 363/384 | 384/384 |
| False positives | 162 | 0 |
| Missed neighbours | 21 | 0 |

We unbind each chunk independently, recover scholar IDs above a score of 0.5 and take their union. The unchunked baseline uses the same threshold. For approximately independent random bipolar terms, the standard deviation of the noise when testing an unrelated identity is approximately $\sqrt{B / D}$, where $B$ is the number of relationships in the bundle. At $D = 4096$, the noise scale falls from roughly 0.31 for 384 relationships to 0.088 for 32. This explains why the threshold works so much better with smaller chunks in this experiment.

#### Q3b. Given a few neighbours, can we identify a supernode even if one clue is wrong?

Now reverse the question. Instead of knowing the country and recovering its scholars, suppose we have four scholar IDs and want to identify the country that best matches them. Three are affiliated with the USA, while the fourth is affiliated with Germany. We do not tell the retrieval system which clue is wrong for the intended country.

In the unchunked approach, we bundle the four role-bound clues into one query hypervector and compare it against the country hypervectors. But noise from the large neighbourhood and the bundled query accumulates, making the score less reliable.

We can instead borrow an idea from [ColBERT (Khattab and Zaharia, 2020), Section 3](https://arxiv.org/abs/2004.12832). ColBERT keeps separate contextualized embeddings for query and document tokens. At scoring time, each query token finds its strongest match among the document tokens, and those maximum similarities are summed to produce a relevance score. This is known as **late interaction** with MaxSim. We adapt the same principle to role-bound relationship clues and structural hypervector chunks, with an additional threshold to reject weak matches.

For each candidate country:

1. **Compare:** Score one role-bound clue against every chunk of that country's neighbourhood using the dot product divided by $D$ (not cosine similarity).
2. **Max:** Retain only the strongest chunk score for that clue. A scholar may be in any chunk, but we do not want to count that clue repeatedly.
3. **Threshold:** Discard scores at or below 0.5 as insufficient evidence.
4. **Sum:** Add the surviving scores for all four clues to rank the country.

For example, these illustrative scores show how the process works. Only three of the USA's twelve chunks are shown; suppose none of the other chunks gives a higher score for any clue.

| Clue | Chunk 1 | Chunk 5 | Chunk 9 | Best retained |
| --- | ---: | ---: | ---: | ---: |
| A | 1.04 | 0.11 | 0.02 | 1.04 |
| B | 0.06 | 0.96 | -0.06 | 0.96 |
| C | -0.04 | 0.05 | 1.02 | 1.02 |
| D | 0.13 | -0.03 | 0.12 | 0 |

The resulting score is 3.02, reflecting support for three of the four clues. More importantly, we can see which clues contributed to the ranking, even though they were stored in different chunks. The scores are in approximate matching-relationship units, not probabilities or exact counts.

In the actual experiment, the USA scores **3.12**, Germany **0.98**, and all 25 other countries **0.00**. In contrast, the unchunked bundled query scores the USA 2.45.

The key idea is that we do not need all the evidence to reside in one hypervector. We can identify the strongest evidence for each clue independently and combine it into a single candidate score. This enables partial-match retrieval over large neighbourhoods while preserving per-clue attribution. Exact graph queries remain available to verify the underlying relationships.

<details>
<summary>Formal scoring equation and experimental scope</summary>

For a candidate node $u$, let $q$ denote a single role-bound clue, $c$ one of the node's structural hypervector chunks, and $\tau$ the match threshold (0.5 in this experiment). The per-clue score $m(q, u)$ is the maximum dimension-scaled dot product over the node's chunks if it exceeds the threshold, and zero otherwise:

```math
\text{score}(u) = \sum_{q \in \text{clues}} m(q, u), \qquad
m(q, u) =
\begin{cases}
  \max_{c \in \text{chunks}(u)} \dfrac{q \cdot c}{D} & \text{if that max} > \tau \\[6pt]
  0 & \text{otherwise}
\end{cases}
```

Q3a isolates the effect of chunking on unbinding. Q3b changes both the representation (from one bundle to chunks) and query scoring (from one bundled query to separate, thresholded MaxSim scores), so its result demonstrates the combined method rather than isolating the contribution of chunking to ranking.

Both experiments in [src/demo.py](src/demo.py) use temporary country tables derived from the affiliation records without modifying `nobel_network/`. They use exact LanceDB dot-product searches, not an approximate nearest-neighbour (ANN) index.

</details>

## Deeper notes

<details>
<summary>Scaling structural hypervectors to millions of nodes</summary>

- **Capacity ratio ($D / B$) and qualifying "exact":** We recovered 384/384 neighbours with zero false positives at $N = 3{,}447$, $D = 4096$, and $B = 32$ ($D / B = 128$). Chunking reduces crosstalk but does not eliminate it. The 0.5 threshold is an empirical operating point, not a guarantee: as the number of candidates or chunks increases, so does the opportunity for a spurious maximum to exceed the threshold. For larger datasets, evaluate dimension, chunk capacity and threshold at the desired recall and false-positive rate, and verify shortlisted candidates in `lance-csr` when exact membership is required. In [src/check.py](src/check.py), an in-memory 10,000-chunk zero-match stress test (320,000 relationship term slots filled by sampling with replacement from a disjoint identity pool, not 320,000 distinct neighbours) scores `0.00` under per-clue thresholded MaxSim ($\tau = 0.5$), below the true 3-of-4 match. This is a stress test of the scoring rule, not a LanceDB scalability benchmark.
- **Role division at scale:** Keep `lance-csr` for deterministic multi-hop traversals and exact-ID clue counting; keep unchunked `structure_hv` for node-to-node structural similarity ($S_u \cdot S_v$). At 10M+ nodes, you do not scan or ANN-index `identity_hv` (orthogonal noise resists ANN pruning); instead, regenerate clue identities on demand from a stable `source_id` hash seed.
- **ANN indexing and storage:** For larger graphs, LanceDB's `IVF_PQ` with `dot` distance is a candidate to evaluate on our `float16` columns. Cosine normalization changes the matching-term score by dividing by the bundle norm, which depends on degree. Whether grouping neighbours by community before chunking improves ANN recall and pruning compared with arbitrary chunking is a separate experiment. Q3 does not measure ANN performance. Upcoming Lance format 2.3 with `pcodec` numerical compression may offer additional storage savings for these integer-valued hypervectors once stabilized in LanceDB.

</details>

<details>
<summary>Code tour: what each file does</summary>

- [src/util.py](src/util.py): Shared paths, FastEmbed configuration, and `lance-csr` `GraphConfig`.
- [src/hdc.py](src/hdc.py): Deterministic MAP role, token, and identity generators, random projection for freeform text, `property_hv`, `structure_hv`, and fixed-capacity chunk encoders, plus streaming `float16` serialization.
- [src/build.py](src/build.py): Builds `Scholar` and `MENTORED` Lance tables and writes `text_emb`, `property_hv`, `identity_hv`, and `structure_hv` as `float16` columns.
- [src/graph.py](src/graph.py): Scalar name resolution, CSR degree inspection, strict and soft-count Cypher baselines, anchor clue verification, and 3-hop traversal.
- [src/demo.py](src/demo.py): Prints Part 1 (three-lens comparison) and Part 2 (Q1 1-hop unbinding, Q2 conflicting clues $\to$ 3-hop descendants, and Q3 real `USA` supernode chunking).
- [src/check.py](src/check.py): Verifies encoding invariants, Part 1 lens rankings, Q1 to Q3 parity, `chunk_size = 100` non-truncation, and a 10,000-chunk zero-match hub stress test.

</details>

## Licence and data attribution

- Code is licensed under the [Apache License 2.0](LICENSE) (Copyright 2026 Hyperdimensional Computing LLC).
- Dataset attribution and terms are in [NOTICE.md](NOTICE.md) and [data/LICENSE-DATA](data/LICENSE-DATA).
