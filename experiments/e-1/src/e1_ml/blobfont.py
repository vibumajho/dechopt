"""Reader for ``target/e-1/raw.bin`` and the font feature vector.

``raw.bin`` uses the crate's shared blob framing: magic b"E1GF" | format id
u8 | version u8=1 | payload length u32 LE | payload | FNV-1a32(payload) u32
LE (see ``experiments/e-1/src/formats/mod.rs``). The raw format (id 0)
payload is a u32 LE glyph count followed by ``count`` glyphs of 8 row bytes
each; glyph rows are MSB-left (bit 7 = leftmost pixel).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

BLOB_MAGIC = b"E1GF"
BLOB_VERSION = 1
RAW_FORMAT_ID = 0
BLOB_HEADER = 10
BLOB_CHECKSUM = 4
GLYPH_BYTES = 8

FNV_OFFSET = 0x811C_9DC5
FNV_PRIME = 0x0100_0193

#: The proxy demand cap used by the Rust trainer (``PROXY_DEMAND_CAP``).
DEMAND_CAP = 15


def fnv1a32(data: bytes | np.ndarray) -> int:
    """FNV-1a 32-bit over the byte stream (matches ``checksum.rs``)."""
    h = FNV_OFFSET
    if isinstance(data, np.ndarray):
        data = data.tobytes()
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h


class BlobError(ValueError):
    """Raised for structurally invalid or corrupt blob files."""


@dataclass(frozen=True)
class RawFont:
    """Glyphs of the font in rank order. ``glyph_rows`` is an
    ``(count, 8)`` uint8 array of MSB-left row bytes."""

    glyph_rows: np.ndarray
    fnv: int

    @property
    def count(self) -> int:
        return int(self.glyph_rows.shape[0])

    def matrices(self) -> np.ndarray:
        """``(count, 8, 8)`` bool array; ``[:, y, x]`` = pixel (x, y),
        column 0 = leftmost."""
        bits = ((self.glyph_rows[:, :, None] >> np.arange(7, -1, -1)) & 1).astype(bool)
        return bits.reshape(self.count, GLYPH_BYTES, GLYPH_BYTES)


def load_raw_blob(path: str | Path) -> RawFont:
    """Parse and fully validate a raw blob file (framing, id, version,
    exact length, FNV-1a checksum, payload structure)."""
    data = Path(path).read_bytes()
    if len(data) < BLOB_HEADER + BLOB_CHECKSUM:
        raise BlobError(f"{path}: truncated blob ({len(data)} bytes)")
    if data[:4] != BLOB_MAGIC:
        raise BlobError(f"{path}: bad magic {data[:4]!r}")
    if data[4] != RAW_FORMAT_ID:
        raise BlobError(f"{path}: blob id {data[4]} is not raw ({RAW_FORMAT_ID})")
    if data[5] != BLOB_VERSION:
        raise BlobError(f"{path}: unsupported blob version {data[5]}")
    payload_len = int(np.frombuffer(data, dtype="<u4", count=1, offset=6)[0])
    if len(data) != BLOB_HEADER + payload_len + BLOB_CHECKSUM:
        raise BlobError(
            f"{path}: length mismatch (header says payload {payload_len}, "
            f"file implies {len(data) - BLOB_HEADER - BLOB_CHECKSUM})"
        )
    payload = data[BLOB_HEADER:BLOB_HEADER + payload_len]
    stored = int(np.frombuffer(data, dtype="<u4", count=1, offset=len(data) - 4)[0])
    actual = fnv1a32(payload)
    if stored != actual:
        raise BlobError(f"{path}: FNV mismatch (stored {stored:#x}, computed {actual:#x})")
    if payload_len < 4:
        raise BlobError(f"{path}: payload too short for a glyph count")
    count = int(np.frombuffer(payload, dtype="<u4", count=1)[0])
    if 4 + count * GLYPH_BYTES != payload_len:
        raise BlobError(
            f"{path}: payload holds {payload_len} bytes, count {count} implies "
            f"{4 + count * GLYPH_BYTES}"
        )
    glyphs = np.frombuffer(payload, dtype=np.uint8, count=count * GLYPH_BYTES,
                           offset=4).reshape(count, GLYPH_BYTES).copy()
    return RawFont(glyph_rows=glyphs, fnv=actual)


def byte_demand_table(glyph_rows: np.ndarray, cap: int = DEMAND_CAP) -> np.ndarray:
    """Demand-capped glyph row-byte histogram (int64[256]). Byte 0 stays at
    zero demand: blank rows host nothing, matching ``Proxy::new``."""
    counts = np.bincount(glyph_rows.ravel(), minlength=256)[:256].astype(np.int64)
    counts[0] = 0
    return np.minimum(counts, cap)


def font_features(glyph_rows: np.ndarray) -> np.ndarray:
    """A fixed deterministic feature vector describing the font.

    Layout (272 dims):
      * 256  demand-capped row-byte histogram, /cap
      *   8  mean ink popcount per glyph row position, /8
      *   1  glyph count, compressed  count/(count+1000)
      *   1  mean ink fraction per glyph
      *   1  ink std across glyphs (mean-normalized)
      *   1  unique row-byte fraction (unique bytes / nonzero demand mass)
      *   1  blank glyph fraction
      *   1  edge ink fraction (column 0/7 + row 0/7 of the 8x8 glyph)
      *   1  vertical repeated-row fraction (a glyph row equal to the row above)
      *   1  mean nonzero rows per glyph / 8
    """
    demand = byte_demand_table(glyph_rows).astype(np.float64) / DEMAND_CAP
    mats = ((glyph_rows[:, :, None] >> np.arange(7, -1, -1)) & 1).astype(np.float64)
    mats = mats.reshape(glyph_rows.shape[0], GLYPH_BYTES, GLYPH_BYTES)
    count = mats.shape[0]

    per_row_ink = mats.sum(axis=(0, 2)) / (count * GLYPH_BYTES)          # (8,)
    ink = mats.sum(axis=(1, 2))
    mean_ink = ink.mean() / (GLYPH_BYTES * GLYPH_BYTES)
    std_ink = (ink.std() / (GLYPH_BYTES * GLYPH_BYTES)) if count > 1 else 0.0

    unique_bytes = np.count_nonzero(demand > 0)
    demand_mass = float(demand.sum())
    unique_frac = (unique_bytes / demand_mass) if demand_mass > 0 else 0.0

    blank = float((ink == 0).mean())
    edge_mask = np.zeros((8, 8), bool)
    edge_mask[0, :] = True
    edge_mask[7, :] = True
    edge_mask[:, 0] = True
    edge_mask[:, 7] = True
    edge_frac = mats[:, edge_mask].sum() / max(ink.sum(), 1.0)

    equal_pairs = 0
    total_pairs = 0
    for g in glyph_rows:
        for y in range(1, 8):
            total_pairs += 1
            if g[y] != 0 and g[y] == g[y - 1]:
                equal_pairs += 1
    repeat_frac = equal_pairs / max(total_pairs, 1)

    nonzero_rows = (glyph_rows != 0).sum(axis=1) / GLYPH_BYTES

    return np.concatenate([
        demand,
        per_row_ink,
        np.array([
            count / (count + 1000.0),
            mean_ink,
            std_ink,
            unique_frac,
            blank,
            edge_frac,
            repeat_frac,
            float(nonzero_rows.mean()),
        ], dtype=np.float64),
    ]).astype(np.float32)
