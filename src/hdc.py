"""Integer MAP hypervector encodings for scholar properties and mentorship structure.

Design choices for this experiment:
- Dimensionality DIM = 4096 (unnormalized int16 MAP arithmetic in TorchHD).
- Exact integer coordinates stay well within IEEE 754 float16's exact integer range
  ([-2048, +2048]), allowing lossless float16 storage for LanceDB dot-product search.
- Deterministic blake2b-seeded generators allow regenerating role, token, and scholar
  identity hypervectors on demand without materializing an N x D matrix in TorchHD.
- Long-form motivation text embeddings (768-d Nomic) are projected into bipolar int16
  hypervectors via one fixed, seeded Rademacher matrix (+1 / -1 entries).
"""

import hashlib
from functools import lru_cache

import pyarrow as pa
import torch
import torchhd

DIM = 4096
EMB_DIM = 768
# IEEE 754 float16 represents every integer in [-2048, +2048] bit-for-bit losslessly.
MAX_EXACT_FLOAT16_INT = 2048
# Number of vectors converted to PyArrow float16 per chunk so we never build an N x D tensor.
ARROW_BATCH_SIZE = 256

# Explicit seeds for reproducibility across runs and scripts.
SEED_RADEMACHER = 2026
DOMAIN_ROLE = "hdc:role:v1"
DOMAIN_TOKEN = "hdc:token:v1"
DOMAIN_IDENTITY = "hdc:identity:v1"


def _seed_from_key(domain: str, key: str) -> int:
    """Derive a deterministic 63-bit integer seed from a domain and string key.

    Uses blake2b instead of Python's built-in hash() because hash() is salted per process.
    The 63-bit mask keeps the value within PyTorch's signed int64 Generator.manual_seed range.
    """
    digest = hashlib.blake2b(f"{domain}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def _random_bipolar_int16(seed: int) -> torch.Tensor:
    """Sample one 4096-d bipolar {-1, +1} int16 MAP hypervector from a fixed seed."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torchhd.random(1, DIM, dtype=torch.int16, generator=gen)[0]


@lru_cache(maxsize=64)
def role_hv(name: str) -> torch.Tensor:
    """Return the deterministic int16 MAP role hypervector for a named role."""
    return _random_bipolar_int16(_seed_from_key(DOMAIN_ROLE, name))


@lru_cache(maxsize=2048)
def token_hv(namespace: str, value: str) -> torch.Tensor:
    """Return the deterministic int16 MAP hypervector for a categorical token."""
    return _random_bipolar_int16(_seed_from_key(DOMAIN_TOKEN, f"{namespace}:{value}"))


@lru_cache(maxsize=512)
def identity_hv(csr_pos: int) -> torch.Tensor:
    """Return the deterministic int16 MAP identity hypervector for a dense CSR node position.

    Indexed by the dense 0..N-1 CSR position from lance-csr export_graph() at build time;
    at query time, always read stored identity_hv rows from LanceDB rather than assuming
    Scholar.id equals csr_pos. The bounded cache avoids materializing an N x D matrix.
    """
    return _random_bipolar_int16(_seed_from_key(DOMAIN_IDENTITY, str(csr_pos)))


# Shared role hypervectors used by property and structural encoders.
MENTOR = role_hv("mentor")
MENTEE = role_hv("mentee")
AFFILIATED_SCHOLAR = role_hv("affiliated_scholar")
ROLE_CATEGORY = role_hv("category")
ROLE_BIRTH_COUNTRY = role_hv("birth_country")
ROLE_BIRTH_CITY = role_hv("birth_city")
ROLE_AFFILIATION = role_hv("affiliation")
ROLE_AFFILIATION_COUNTRY = role_hv("affiliation_country")
ROLE_MOTIVATION = role_hv("motivation")


@lru_cache(maxsize=1)
def rademacher_matrix() -> torch.Tensor:
    """Return the fixed 768 x 4096 Rademacher projection matrix with entries in {-1, +1}."""
    gen = torch.Generator(device="cpu").manual_seed(SEED_RADEMACHER)
    bits = torch.randint(0, 2, (EMB_DIM, DIM), generator=gen, dtype=torch.int8)
    return bits.to(torch.float32) * 2.0 - 1.0


def project_text_embedding(embedding) -> torch.Tensor:
    """Project a 768-d text embedding through the fixed Rademacher matrix to bipolar int16."""
    vec = torch.as_tensor(embedding, dtype=torch.float32)
    projected = vec @ rademacher_matrix()
    bipolar = torch.where(
        projected >= 0.0,
        torch.tensor(1, dtype=torch.int16),
        torch.tensor(-1, dtype=torch.int16),
    )
    return torchhd.ensure_vsa_tensor(bipolar, vsa="MAP")


def bundle_all(vectors) -> torch.Tensor:
    """Bundle an iterable of int16 MAP hypervectors into one unnormalized int16 sum."""
    acc = torch.zeros(DIM, dtype=torch.int16)
    for vec in vectors:
        acc = torchhd.bundle(acc, vec)
    return acc


def encode_property_row(record: dict, motivation_emb) -> torch.Tensor | None:
    """Encode a Scholar's discrete attributes and Rademacher-projected motivation (property_hv).

    Returns None (stored as Arrow NULL) for non-laureates, who lack prize, birthplace, and
    affiliation metadata in the source data. Giving all 2,721 non-laureates an identical
    placeholder vector would stack 79% of rows on one coordinate, hijacking PC1 in DataProbe's
    3D SVD projection and compressing the 726 laureates into a narrow band. Both LanceDB
    vector search and DataProbe's Embeddings viewer skip NULL rows cleanly.
    """
    if record["type"] != "laureate":
        return None

    terms: list[torch.Tensor] = []
    bp = record.get("birthPlace") or {}
    birth_country = bp.get("countryNow") or bp.get("country")
    birth_city = bp.get("cityNow") or bp.get("city")
    if birth_country:
        terms.append(torchhd.bind(ROLE_BIRTH_COUNTRY, token_hv("country", birth_country)))
    if birth_city:
        terms.append(torchhd.bind(ROLE_BIRTH_CITY, token_hv("city", birth_city)))

    seen_categories: set[str] = set()
    seen_affiliations: set[str] = set()
    seen_aff_countries: set[str] = set()
    for prize in record.get("prizes", []):
        category = prize.get("category")
        if category and category not in seen_categories:
            seen_categories.add(category)
            terms.append(torchhd.bind(ROLE_CATEGORY, token_hv("category", category)))
        for aff in prize.get("affiliations", []):
            inst = aff.get("nameNow") or aff.get("name")
            aff_country = aff.get("countryNow") or aff.get("country")
            if inst and inst not in seen_affiliations:
                seen_affiliations.add(inst)
                terms.append(torchhd.bind(ROLE_AFFILIATION, token_hv("affiliation", inst)))
            if aff_country and aff_country not in seen_aff_countries:
                seen_aff_countries.add(aff_country)
                terms.append(
                    torchhd.bind(ROLE_AFFILIATION_COUNTRY, token_hv("country", aff_country))
                )
    if motivation_emb is not None:
        terms.append(torchhd.bind(ROLE_MOTIVATION, project_text_embedding(motivation_emb)))
    return bundle_all(terms)


def encode_structure_row(mentors: list[int], mentees: list[int]) -> torch.Tensor | None:
    """Encode one Scholar's directed MENTORED neighbourhood into an int16 MAP hypervector.

    Returns None (stored as Arrow NULL) for isolated scholars with zero MENTORED relationships so
    they do not sit as zero-norm placeholder points at the origin in DataProbe's 3D view.
    """
    if not mentors and not mentees:
        return None
    acc = torch.zeros(DIM, dtype=torch.int16)
    for mentor_id in mentors:
        acc = torchhd.bundle(acc, torchhd.bind(MENTOR, identity_hv(mentor_id)))
    for mentee_id in mentees:
        acc = torchhd.bundle(acc, torchhd.bind(MENTEE, identity_hv(mentee_id)))
    return acc


def encode_structure_chunks(
    role_identities: list[tuple[torch.Tensor, torch.Tensor]], *, chunk_size: int = 32
) -> list[torch.Tensor]:
    """Partition (role_hv, identity_hv) pairs into fixed-capacity int16 MAP chunks.

    Low-degree nodes fit into a single chunk; supernodes split across ceil(degree / chunk_size)
    fixed-capacity chunks so unbinding and thresholded clue aggregation stay free of crosstalk.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    chunks: list[torch.Tensor] = []
    for start in range(0, len(role_identities), chunk_size):
        acc = torch.zeros(DIM, dtype=torch.int16)
        for role, ident in role_identities[start : start + chunk_size]:
            acc = torchhd.bundle(acc, torchhd.bind(role, ident))
        chunks.append(acc)
    return chunks


def validate_exact_float16(vec: torch.Tensor) -> None:
    """Assert that every int16 coordinate round-trips bit-for-bit through float16."""
    max_abs = int(vec.abs().max().item()) if vec.numel() else 0
    if max_abs > MAX_EXACT_FLOAT16_INT:
        raise ValueError(
            f"Hypervector coordinate magnitude {max_abs} exceeds exact float16 integer bound "
            f"({MAX_EXACT_FLOAT16_INT})."
        )


class Float16ColumnBuilder:
    """Stream nullable int16 hypervectors into a PyArrow FixedSizeList<float16>[DIM] column.

    Converts in ARROW_BATCH_SIZE chunks so we never materialize an N x D PyTorch tensor,
    while preserving Arrow NULLs for rows without metadata or relationships and checking that every
    non-null coordinate fits losslessly inside float16.
    """

    def __init__(self) -> None:
        self._chunks: list[pa.FixedSizeListArray] = []
        self._batch: list[torch.Tensor] = []
        self._null_mask: list[bool] = []
        self._zero_filler = torch.zeros(DIM, dtype=torch.float16)

    def append(self, vec: torch.Tensor | None) -> None:
        if vec is None:
            self._batch.append(self._zero_filler)
            self._null_mask.append(True)
        else:
            validate_exact_float16(vec)
            self._batch.append(vec.half())
            self._null_mask.append(False)
        if len(self._batch) >= ARROW_BATCH_SIZE:
            self._flush()

    def _flush(self) -> None:
        if self._batch:
            values = pa.array(torch.cat(self._batch).numpy(), type=pa.float16())
            mask = pa.array(self._null_mask, type=pa.bool_())
            self._chunks.append(pa.FixedSizeListArray.from_arrays(values, DIM, mask=mask))
            self._batch.clear()
            self._null_mask.clear()

    def finish(self) -> pa.FixedSizeListArray:
        self._flush()
        if not self._chunks:
            return pa.FixedSizeListArray.from_arrays(pa.array([], type=pa.float16()), DIM)
        return pa.concat_arrays(self._chunks)


def vectors_to_float16_column(vectors_iter) -> pa.FixedSizeListArray:
    """Stream an iterable of int16 hypervectors into a FixedSizeList<float16>[DIM] column."""
    builder = Float16ColumnBuilder()
    for vec in vectors_iter:
        builder.append(vec)
    return builder.finish()


def as_int16(values) -> torch.Tensor:
    """Convert an integer-valued float16 list from LanceDB back into an int16 MAP hypervector."""
    stored = torch.tensor(values, dtype=torch.float16)
    integer = stored.short()
    if not torch.equal(integer.half(), stored):
        raise ValueError("Expected exact integer coordinates in float16 storage.")
    return torchhd.ensure_vsa_tensor(integer, vsa="MAP")


def dot_score(distance: float) -> float:
    """Convert LanceDB's dot distance (1 - x·y) into approximate matching-term units."""
    return (1.0 - distance) / DIM
