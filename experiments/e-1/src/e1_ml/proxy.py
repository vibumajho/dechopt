"""The corrected cost-aware proxy score, vectorized over batches.

Score (higher is better), mirroring the Rust v2 ``Proxy``:

    byte_supply - 2*ink - 8*depth

* ``byte_supply``: for every glyph row byte ``b`` with demand ``d_b`` (the
  demand-capped count of ``b`` rows across the font, cap 15), the grid
  contributes ``d_b`` when it hosts at least one window matching ``b``:
  the Rust accounting fills the byte's whole remaining demand at its first
  matching window, so each hosted byte value is worth exactly ``d_b``.
  Every grid row hosts ``w - 7`` inclusive 8-pixel windows
  (``x = 0..=w-8`` — the rightmost window ends at column ``w-1``); each
  window's pixels form one glyph-style byte (MSB = leftmost pixel). The
  matched-pair vertical supply term was dropped from the formula (every
  fitted weight for it was <= 0), so only ``byte_supply`` is counted.
* ``ink``: popcount of the whole grid.
* ``depth``: deepest inked row index + 1 (0 for a blank grid) — the shipped
  atlas bitmap spans rows ``0..=depth``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .blobfont import DEMAND_CAP, byte_demand_table

#: REV[b] = b with its 8 bits reversed: maps the low byte of an LSB-first
#: row to the glyph-style byte (bit 7 = leftmost pixel of the window).
_REV = np.array(
    [int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint8
)


@dataclass(frozen=True)
class ProxyParts:
    supply: np.ndarray  # int64 (n,) demand-capped byte-supply rooms
    ink: np.ndarray     # int64 (n,) grid popcounts
    depth: np.ndarray   # int64 (n,) deepest inked row + 1


def proxy_scores(
    rows: np.ndarray,
    width: int,
    demand: np.ndarray,
    *,
    parts: bool = False,
) -> np.ndarray | ProxyParts:
    """Vectorized proxy scores for a batch of grids.

    ``rows``: uint64 array shaped ``(n, height)`` (or a single ``(height,)``
    grid), LSB-first rows; ``demand``: int64[256] byte demand table.
    """
    single = rows.ndim == 1
    grid = np.atleast_2d(rows.astype(np.uint64))
    n, height = grid.shape
    demand = np.asarray(demand, dtype=np.int64)
    if demand.shape != (256,):
        raise ValueError("demand must be int64[256]")

    ink = np.bitwise_count(grid).sum(axis=1, dtype=np.int64)

    nonzero = grid != 0
    any_ink = nonzero.any(axis=1)
    # deepest inked row index + 1; 0 when blank
    depth = np.where(any_ink, height - np.argmax(nonzero[:, ::-1], axis=1), 0)

    if width < 8:
        supply = np.zeros(n, dtype=np.int64)
    else:
        supply = np.zeros(n, dtype=np.int64)
        shifts = np.arange(width - 7, dtype=np.uint64)
        windows = np.empty((n, height, shifts.size), dtype=np.uint8)
        for i, s in enumerate(shifts):
            windows[:, :, i] = ((grid >> s) & np.uint64(0xFF)).astype(np.uint8)
        windows = _REV[windows]  # glyph-style window bytes
        # Rust accounting: the first matching window fills the byte's whole
        # remaining demand (``room = demand - supply``), so each demanded
        # byte value contributes exactly its demand when hosted at all.
        for b in range(1, 256):
            d = demand[b]
            if d <= 0:
                continue
            present = (windows == b).any(axis=(1, 2))
            supply += d * present

    score = supply - 2 * ink - 8 * depth
    if parts:
        # Parts stay batch-shaped (n,) even for a single grid.
        return ProxyParts(supply=supply, ink=ink, depth=depth)
    if single:
        score = score[0]
    return score


def demand_from_glyphs(glyph_rows: np.ndarray, cap: int = DEMAND_CAP) -> np.ndarray:
    """Convenience: demand table straight from raw glyph row bytes."""
    return byte_demand_table(glyph_rows, cap=cap)


def proxy_from_glyphs(
    rows: np.ndarray, width: int, glyph_rows: np.ndarray
) -> np.ndarray:
    """Proxy scores straight from raw glyph row bytes."""
    return proxy_scores(rows, width, demand_from_glyphs(glyph_rows))
