"""Proxy score tests: naive reference agreement, rightmost windows, blank
grid, demand capping."""

import numpy as np

from e1_ml.blobfont import byte_demand_table
from e1_ml.proxy import proxy_scores


def naive_proxy(rows, width, demand):
    """Straight port of the Rust ``Proxy::score`` for cross-checking."""
    height = rows.shape[0]
    ink = sum(int(r).bit_count() for r in rows)
    depth = 0
    for y in range(height - 1, -1, -1):
        if rows[y]:
            depth = y + 1
            break
    if width < 8:
        return 0 - 2 * ink - 8 * depth
    supply = [0] * 256
    total = 0
    for y in range(height):
        for x in range(width - 7):  # inclusive rightmost window: 0..=w-8
            low = (int(rows[y]) >> x) & 0xFF
            b = int(f"{low:08b}"[::-1], 2)  # glyph-style byte, MSB = left
            if b == 0:
                continue
            d = int(demand[b])
            if d > 0 and supply[b] < d:
                room = d - supply[b]
                supply[b] += room
                total += room
    return total - 2 * ink - 8 * depth


def random_rows(n, height, seed=5):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1 << 32, size=(n, height)).astype(np.uint64)


def test_blank_grid_scores_zero():
    rows = np.zeros((1, 16), np.uint64)
    demand = np.zeros(256, np.int64)
    assert int(proxy_scores(rows, 16, demand)[0]) == 0


def test_matches_naive_reference_on_random_grids():
    rng = np.random.default_rng(11)
    glyph_bytes = rng.integers(0, 256, size=(20, 8)).astype(np.uint8)
    demand = byte_demand_table(glyph_bytes)
    for width, height in ((16, 8), (64, 64), (9, 3)):
        rows = random_rows(24, height, seed=width)
        got = proxy_scores(rows, width, demand)
        want = [naive_proxy(r, width, demand) for r in rows]
        assert got.tolist() == want, f"width={width}"


def test_rightmost_window_is_counted():
    # One glyph byte with demand 1 placed so that only the *rightmost*
    # window (x = width-8) matches it.
    b = 0x18
    demand = np.zeros(256, np.int64)
    demand[b] = 1
    width = 16
    row = np.uint64(b) << np.uint64(width - 8)  # leftmost-aligned LSB packing:
    # bit (width-8) holds the window's leftmost pixel; window byte == b
    # only for x = width-8.
    rows = np.array([[row]], dtype=np.uint64)
    parts_supply = proxy_scores(rows, width, demand, parts=True).supply
    assert parts_supply[0] == 1
    # Ink 2 bits (0x18 = 00011000), depth 1: score = 1 - 4 - 8
    assert int(proxy_scores(rows, width, demand)[0]) == 1 - 2 * 2 - 8 * 1


def test_rightmost_window_not_scanned_beyond_grid():
    # The left 7 pixels of glyph byte 0x18 (00011000) sit in the last 7
    # columns; a matching 8-pixel window would have to start at
    # x = width-7, which lies beyond the inclusive scan range x <= width-8.
    demand = np.zeros(256, np.int64)
    demand[0x18] = 1
    width = 16
    row = (np.uint64(1) << np.uint64(width - 4)) | (
        np.uint64(1) << np.uint64(width - 3)
    )
    rows = np.array([[row]], dtype=np.uint64)
    # Sanity: the phantom window (x = width-7) *would* match...
    phantom = ((int(row) >> (width - 7)) & 0xFF)
    assert int(f"{phantom:08b}"[::-1], 2) == 0x18
    # ...but the scan must never reach it.
    assert proxy_scores(rows, width, demand, parts=True).supply[0] == 0


def test_demand_cap_limits_supply():
    b = 0xFF
    demand = np.zeros(256, np.int64)
    demand[b] = 2
    rows = np.array([[0xFF, 0xFF, 0xFF]], dtype=np.uint64)  # 3 matching windows
    assert proxy_scores(rows, 8, demand, parts=True).supply[0] == 2


def test_zero_demand_byte_is_never_supplied():
    demand = np.zeros(256, np.int64)
    demand[0x18] = 0  # explicit zero: b==0 skipped, demand<=0 skipped
    rows = np.array([[0x18]], dtype=np.uint64)
    assert proxy_scores(rows, 8, demand, parts=True).supply[0] == 0


def test_depth_counts_deepest_inked_row_plus_one():
    demand = np.zeros(256, np.int64)
    rows = np.zeros(8, np.uint64)
    rows[5] = 1
    assert int(proxy_scores(rows, 8, demand, parts=True).depth[0]) == 6
    rows = np.zeros(8, np.uint64)
    assert int(proxy_scores(rows, 8, demand, parts=True).depth[0]) == 0


def test_narrow_grids_have_zero_supply():
    demand = np.zeros(256, np.int64)
    demand[0x18] = 5
    rows = np.array([[0xFF, 0x18]], dtype=np.uint64)
    parts = proxy_scores(rows, 7, demand, parts=True)
    assert int(parts.supply[0]) == 0  # width < 8: no windows
    assert int(parts.ink[0]) == 10  # 0xFF = 8 bits + 0x18 = 2 bits
