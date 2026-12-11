"""Deterministic donor grids, mutations, trajectories and elite archives.

The RNG and mutation menu mirror the Rust trainer (``train.rs``):
xorshift64* with an 8-draw warm-up, ``below(n) = next_u64() % n``, and the
splitmix-style ``derive_seed`` sub-seed derivation, so trajectories are
reproducible from seeds alone and the Python xorshift matches the Rust
known vectors. Grids are ``(height,)`` uint64 rows in the ``TrainedAtlas``
LSB-first packing (row bit ``x`` = ``1 << x``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .proxy import proxy_scores

RNG_GOLDEN = 0x9E37_79B9_7F4A_7C15
RNG_MULT = 0x2545_F491_4F6C_DD1D

MUT_REGION_MAX = 16
MUT_FLIP_MAX = 4
MUT_OFFSET_MAX = 8
CROSSOVER_BAND_MAX = 8

#: Diversity niches: 2 depth bands x 4 ink-density quartiles (as in Rust).
NICHES = 8


class Rng:
    """xorshift64* exactly as ``train.rs`` (warm-up included)."""

    def __init__(self, seed: int) -> None:
        self.state = seed if seed != 0 else RNG_GOLDEN
        for _ in range(8):
            self.next_u64()

    def next_u64(self) -> int:
        x = self.state & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 12
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 27
        self.state = x
        return (x * RNG_MULT) & 0xFFFFFFFFFFFFFFFF

    def below(self, n: int) -> int:
        if n == 0:
            return 0
        return self.next_u64() % n


def derive_seed(seed: int, generation: int, island: int, slot: int) -> int:
    """Splitmix64-style sub-seed derivation, mirroring ``train.rs``."""
    M = 0xFFFFFFFFFFFFFFFF
    z = (
        seed
        ^ ((generation * 0x9E37_79B9_7F4A_7C15) & M)
        ^ ((island * 0xC2B2_AE3D_27D4_EB4F) & M)
        ^ ((slot * 0x1656_67E2_9780_7BE5) & M)
    ) & M
    z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & M
    z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & M
    return z ^ (z >> 31)


# ---------------------------------------------------------------------------
# Bit helpers (LSB-first rows, bit x = 1 << x)
# ---------------------------------------------------------------------------

def pack_rows(bits: np.ndarray) -> np.ndarray:
    """``(n, h, w)`` bool -> ``(n, h)`` uint64 LSB-first rows."""
    n, h, w = bits.shape
    weights = (np.uint64(1) << np.arange(w, dtype=np.uint64)).astype(np.uint64)
    return (bits.astype(np.uint64) * weights).sum(axis=2, dtype=np.uint64)


def unpack_rows(rows: np.ndarray, width: int) -> np.ndarray:
    """``(n, h)`` uint64 LSB-first rows -> ``(n, h, w)`` bool."""
    rows = np.atleast_2d(rows.astype(np.uint64))
    shifts = np.arange(width, dtype=np.uint64)
    return ((rows[:, :, None] >> shifts[None, None, :]) & 1).astype(bool)


def rows_to_bytes(rows: np.ndarray) -> np.ndarray:
    """Hashable canonical key per grid: ``(n, height*8)`` uint8."""
    return np.ascontiguousarray(np.atleast_2d(rows), dtype="<u8").view(np.uint8).reshape(
        np.atleast_2d(rows).shape[0], -1
    )


# ---------------------------------------------------------------------------
# Donor grids (mirror of ``donor_order`` / ``initial_grids`` in train.rs)
# ---------------------------------------------------------------------------

def _half_keys(g: np.ndarray) -> list[int]:
    """The four standard halves of one glyph as u32 keys (train.rs)."""
    top = int(g[0]) << 24 | int(g[1]) << 16 | int(g[2]) << 8 | int(g[3])
    bottom = int(g[4]) << 24 | int(g[5]) << 16 | int(g[6]) << 8 | int(g[7])
    left = 0
    right = 0
    for k, row in enumerate(g):
        left |= (int(row) >> 4) << (28 - 4 * k)
        right |= (int(row) & 0x0F) << (28 - 4 * k)
    return [top, bottom, left, right]


def donor_order(glyph_rows: np.ndarray) -> list[int]:
    """Rank glyph indices: repeated-half score descending, glyph bytes
    ascending, index ascending (deterministic and total)."""
    counts: dict[int, int] = {}
    for g in glyph_rows:
        for key in _half_keys(g):
            if key != 0:
                counts[key] = counts.get(key, 0) + 1
    scored = []
    for i, g in enumerate(glyph_rows):
        score = sum(
            counts[k] for k in _half_keys(g) if k != 0
        )
        scored.append((score, tuple(int(b) for b in g), i))
    scored.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [i for _, _, i in scored]


def island_donor_order(order: list[int], island: int) -> list[int]:
    """The four per-island transforms of the donor ranking (train.rs)."""
    n = len(order)
    match island % 4:
        case 0:
            return list(order)
        case 1:
            return list(reversed(order))
        case 2:
            half = (n + 1) // 2
            return order[half:] + order[:half]
        case _:
            odd = order[1::2]
            even = order[0::2]
            return odd + even


def stamp_glyph(bits: np.ndarray, cx: int, cy: int, glyph: np.ndarray) -> None:
    """Stamp one 8x8 glyph (MSB-left rows) at cell (cx, cy); pixels outside
    the grid are dropped (train.rs ``set_cell_glyph``)."""
    h, w = bits.shape
    for j in range(8):
        row = int(glyph[j])
        if row == 0:
            continue
        y = cy * 8 + j
        if y >= h:
            break
        for i in range(8):
            x = cx * 8 + i
            if x < w and (row >> (7 - i)) & 1:
                bits[y, x] = True


def donor_grids(
    glyph_rows: np.ndarray,
    order: list[int],
    donor_count: int,
    width: int,
    height: int,
) -> list[np.ndarray]:
    """The five deterministic donor tilings + the blank grid of one island
    layout (train.rs ``initial_grids``). Returns ``(grids, h, w)`` uint64
    row arrays in construction order (blank last)."""
    cells_x = width // 8
    cells_y = height // 8
    donors = [glyph_rows[i] for i in order[:donor_count]]
    grids: list[np.ndarray] = []

    def build(fill) -> np.ndarray:
        bits = np.zeros((height, width), bool)
        for cy in range(cells_y):
            for cx in range(cells_x):
                g = fill(cy, cx)
                if g is not None:
                    stamp_glyph(bits, cx, cy, g)
        return pack_rows(bits[None, :, :])[0]

    if donors:
        grids.append(build(lambda cy, cx: donors[(cy * cells_x + cx) % len(donors)]))
        grids.append(build(lambda cy, cx: donors[(cx * cells_y + cy) % len(donors)]))
        grids.append(build(lambda cy, cx: donors[(cx + 2 * cy) % len(donors)]))
        seen: set[bytes] = set()
        unique: list[np.ndarray] = []
        for i in order:
            key = glyph_rows[i].tobytes()
            if key not in seen:
                seen.add(key)
                unique.append(glyph_rows[i])
        grids.append(build(
            lambda cy, cx: unique[(cy * cells_x + cx) % len(unique)]
        ))
        grids.append(build(lambda cy, cx: donors[cx % len(donors)] if cy == 0 else None))
    grids.append(np.zeros(height, dtype=np.uint64))
    return grids


def random_grid(rng: Rng, width: int, height: int, density: float) -> np.ndarray:
    """A seeded uniform random grid with approximately ``density`` ink."""
    bits = np.zeros((height, width), bool)
    n = int(round(density * width * height))
    n = min(max(n, 0), width * height)
    for _ in range(n):
        bits[rng.below(height), rng.below(width)] = True
    return pack_rows(bits[None, :, :])[0]


# ---------------------------------------------------------------------------
# Mutations (mirror of ``mutate`` and helpers in train.rs)
# ---------------------------------------------------------------------------

def apply_flip(bits: np.ndarray, x0: int, y0: int, fw: int, fh: int) -> None:
    h, w = bits.shape
    bits[y0:min(y0 + fh, h), x0:min(x0 + fw, w)] ^= True


def apply_region(
    bits: np.ndarray, sx: int, sy: int, rw: int, rh: int,
    dx: int, dy: int, clear_source: bool,
) -> None:
    """Copy (or shift with ``clear_source``) a rectangle; snapshot
    semantics, signed clipping (train.rs ``apply_region``/``apply_region_at``)."""
    h, w = bits.shape
    x1, y1 = min(sx + rw, w), min(sy + rh, h)
    snapshot = bits[sy:y1, sx:x1].copy()
    if clear_source:
        bits[sy:y1, sx:x1] = False
    tx, ty = sx + dx, sy + dy
    dx0, dy0 = max(tx, 0), max(ty, 0)
    dx1 = min(tx + (x1 - sx), w)
    dy1 = min(ty + (y1 - sy), h)
    if dx0 >= dx1 or dy0 >= dy1:
        return
    bits[dy0:dy1, dx0:dx1] = snapshot[
        dy0 - ty:dy1 - ty, dx0 - tx:dx1 - tx
    ]


def mutate(
    rng: Rng, base_rows: np.ndarray, partner_rows: np.ndarray, width: int = 64
) -> np.ndarray:
    """One seeded mutation of ``base`` (partner only for row crossover)."""
    bits = unpack_bits(base_rows, width)
    height = bits.shape[0]
    kind = rng.below(5)
    if kind == 0:
        fw = 1 + rng.below(MUT_FLIP_MAX)
        fh = 1 + rng.below(MUT_FLIP_MAX)
        apply_flip(bits, rng.below(width), rng.below(height), fw, fh)
    elif kind in (1, 2):
        rw = 1 + rng.below(MUT_REGION_MAX)
        rh = 1 + rng.below(MUT_REGION_MAX)
        sx, sy = rng.below(width), rng.below(height)
        dx = rng.below(2 * MUT_OFFSET_MAX + 1) - MUT_OFFSET_MAX
        dy = rng.below(2 * MUT_OFFSET_MAX + 1) - MUT_OFFSET_MAX
        if dx == 0 and dy == 0:
            dy = 1  # deterministic fallback so shifts always move somewhere
        apply_region(bits, sx, sy, rw, rh, dx, dy, clear_source=(kind == 2))
    elif kind == 3:
        r1, r2 = rng.below(height), rng.below(height)
        if r1 != r2:
            bits[[r1, r2]] = bits[[r2, r1]]
    else:
        band = 1 + rng.below(min(CROSSOVER_BAND_MAX, height))
        r0 = rng.below(height)
        pbits = unpack_bits(partner_rows, width)
        for k in range(band):
            if r0 + k < height:
                bits[r0 + k] = pbits[r0 + k]
    return pack_bits(bits)


def unpack_bits(rows: np.ndarray, width: int = 64) -> np.ndarray:
    """Single grid ``(h,)`` uint64 -> ``(h, width)`` bool."""
    rows = np.asarray(rows, dtype=np.uint64)
    shifts = np.arange(width, dtype=np.uint64)
    return ((rows[:, None] >> shifts[None, :]) & np.uint64(1)).astype(bool)


def pack_bits(bits: np.ndarray) -> np.ndarray:
    """``(h, w)`` bool -> ``(h,)`` uint64 (assumes w <= 64)."""
    weights = np.uint64(1) << np.arange(bits.shape[1], dtype=np.uint64)
    return (bits.astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)


# ---------------------------------------------------------------------------
# Niches and elite archive (mirror of train.rs diversity machinery)
# ---------------------------------------------------------------------------

def niche_of(rows: np.ndarray, width: int) -> int:
    """(depth band, ink-density quartile) niche of one grid."""
    grid = np.asarray(rows, dtype=np.uint64).reshape(1, -1)
    ink = int(np.bitwise_count(grid).sum())
    nonzero = grid[0] != 0
    depth = (len(grid[0]) - int(np.argmax(nonzero[::-1]))) if nonzero.any() else 0
    cells = max(width, 1) * max(len(grid[0]), 1)
    depth_band = min((depth * 2) // max(len(grid[0]), 1), 1)
    density = min((ink * 4) // cells, 3)
    return depth_band * 4 + density


@dataclass
class EliteArchive:
    """Niche-stratified archive of pairwise-distinct grids, ``per_niche``
    entries per niche sorted by (score descending, rows lexicographic
    ascending). Retains structurally diverse topologies, not only the
    single best state."""

    width: int
    per_niche: int = 2
    _slots: list[list[tuple[int, bytes, np.ndarray]]] = field(
        default_factory=lambda: [[] for _ in range(NICHES)]
    )
    _seen: set[bytes] = field(default_factory=set)
    admitted: int = 0

    def admit(self, rows: np.ndarray, score: int) -> bool:
        key = np.ascontiguousarray(rows, dtype="<u8").tobytes()
        if key in self._seen:
            return False
        bucket = self._slots[niche_of(rows, self.width)]
        rows_key = bytes(key)
        if len(bucket) == self.per_niche:
            worst_score, worst_key, _ = bucket[-1]
            better = score > worst_score or (score == worst_score and rows_key < worst_key)
            if not better:
                return False
            removed = bucket.pop()
            self._seen.discard(removed[1])
        pos = 0
        while pos < len(bucket):
            s, k, _ = bucket[pos]
            if s > score or (s == score and k < rows_key):
                pos += 1
            else:
                break
        bucket.insert(pos, (score, rows_key, np.array(rows, dtype=np.uint64)))
        self._seen.add(rows_key)
        self.admitted += 1
        return True

    def grids(self) -> list[np.ndarray]:
        return [g for bucket in self._slots for _, _, g in bucket]

    def __len__(self) -> int:
        return len(self._seen)


# ---------------------------------------------------------------------------
# Trajectory dataset
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrajectoryDataset:
    width: int
    height: int
    demand: np.ndarray                    # int64[256]
    initials: list[np.ndarray]            # uint64 (h,) grids
    states: np.ndarray                    # (n, h) uint64, all visited states
    pair_src: np.ndarray                  # (m, h) uint64, state_t
    pair_dst: np.ndarray                  # (m, h) uint64, state_t+1
    pair_traj: np.ndarray                 # (m,) int32 trajectory index of the pair
    pair_step: np.ndarray                 # (m,) int32 step index (dst is at this step)
    pair_train: np.ndarray                # (m,) bool; False = from a held-out trajectory
    traj_of_state: np.ndarray             # (n,) int32 trajectory index
    step_of_state: np.ndarray             # (n,) int32 step index
    scores: np.ndarray                    # (n,) proxy scores
    train_mask: np.ndarray                # (n,) bool; False = held out
    elite: EliteArchive
    heldout_elite: EliteArchive

    @property
    def heldout_mask(self) -> np.ndarray:
        return ~self.train_mask


def build_dataset(
    glyph_rows: np.ndarray,
    *,
    width: int = 64,
    height: int = 64,
    donor_counts: tuple[int, ...] = (2, 4, 8, 16, 32, 64),
    random_initials: int = 48,
    shift_initials: int = 16,
    steps: int = 180,
    seed: int = 20261212,
    holdout_every: int = 5,
    elite_per_niche: int = 2,
) -> TrajectoryDataset:
    """Generate initial states, mutation trajectories, transition pairs and
    niche-stratified elite archives — all deterministic in the inputs.

    ``holdout_every`` trajectories (every k-th) are reserved as held out:
    their states never enter model training.
    """
    from .blobfont import byte_demand_table

    demand = byte_demand_table(glyph_rows)
    order = donor_order(glyph_rows)

    initials: list[np.ndarray] = []
    for island in range(4):
        isl_order = island_donor_order(order, island)
        for dc in donor_counts:
            initials.extend(
                g for g in donor_grids(glyph_rows, isl_order, dc, width, height)
            )
    n_donor = len(initials)

    rng = Rng(derive_seed(seed, 0, 0, 0xF00D))
    densities = np.linspace(0.01, 0.55, random_initials)
    for d in densities:
        initials.append(random_grid(rng, width, height, float(d)))

    # Signed region shifts and flips of donor grids: extra structural
    # diversity around the donor topologies.
    srng = Rng(derive_seed(seed, 0, 1, 0xBEEF))
    donor_pool = [g for g in initials[:n_donor] if g.any()]
    for i in range(shift_initials):
        base = donor_pool[i % len(donor_pool)]
        bits = unpack_bits(base, width)
        dx = srng.below(2 * MUT_OFFSET_MAX + 1) - MUT_OFFSET_MAX
        dy = srng.below(2 * MUT_OFFSET_MAX + 1) - MUT_OFFSET_MAX
        if dx == 0 and dy == 0:
            dy = 1
        apply_region(bits, 0, 0, width, height, dx, dy, clear_source=True)
        initials.append(pack_bits(bits))
    for i in range(shift_initials):
        base = donor_pool[(i * 7 + 3) % len(donor_pool)]
        bits = unpack_bits(base, width)
        fw, fh = 4 + srng.below(16), 4 + srng.below(16)
        apply_flip(bits, srng.below(width), srng.below(height), fw, fh)
        initials.append(pack_bits(bits))

    # Deduplicate initials, keep construction order.
    seen: set[bytes] = set()
    unique_initials: list[np.ndarray] = []
    for g in initials:
        key = np.ascontiguousarray(g, dtype="<u8").tobytes()
        if key not in seen:
            seen.add(key)
            unique_initials.append(g)

    all_states: list[np.ndarray] = []
    traj: list[int] = []
    step: list[int] = []
    pair_src: list[np.ndarray] = []
    pair_dst: list[np.ndarray] = []
    pair_traj: list[int] = []
    pair_step: list[int] = []
    traj_is_train: list[bool] = []  # per trajectory
    traj_train: list[bool] = []     # per state

    elite = EliteArchive(width=width, per_niche=elite_per_niche)
    heldout_elite = EliteArchive(width=width, per_niche=elite_per_niche)

    for t_idx, init in enumerate(unique_initials):
        is_train = (t_idx % holdout_every) != (holdout_every - 1)
        traj_is_train.append(is_train)
        mrng = Rng(derive_seed(seed, 1, t_idx, 0x5EED))
        cross_base = unique_initials[(t_idx + 1) % len(unique_initials)]
        cur = init
        all_states.append(cur)
        traj.append(t_idx)
        step.append(0)
        traj_train.append(is_train)
        s = int(proxy_scores(cur, width, demand))
        (elite if is_train else heldout_elite).admit(cur, s)
        for k in range(steps):
            nxt = mutate(mrng, cur, cross_base, width)
            pair_src.append(np.array(cur, dtype=np.uint64))
            pair_dst.append(np.array(nxt, dtype=np.uint64))
            pair_traj.append(t_idx)
            pair_step.append(k + 1)
            cur = nxt
            all_states.append(cur)
            traj.append(t_idx)
            step.append(k + 1)
            traj_train.append(is_train)
            s = int(proxy_scores(cur, width, demand))
            (elite if is_train else heldout_elite).admit(cur, s)

    states = np.stack(all_states).astype(np.uint64)
    scores = proxy_scores(states, width, demand)
    return TrajectoryDataset(
        width=width,
        height=height,
        demand=demand,
        initials=unique_initials,
        states=states,
        pair_src=np.stack(pair_src).astype(np.uint64),
        pair_dst=np.stack(pair_dst).astype(np.uint64),
        pair_traj=np.array(pair_traj, dtype=np.int32),
        pair_step=np.array(pair_step, dtype=np.int32),
        pair_train=np.array(
            [traj_is_train[t] for t in pair_traj], dtype=bool
        ),
        traj_of_state=np.array(traj, dtype=np.int32),
        step_of_state=np.array(step, dtype=np.int32),
        scores=scores.astype(np.int64),
        train_mask=np.array(traj_train, dtype=bool),
        elite=elite,
        heldout_elite=heldout_elite,
    )
