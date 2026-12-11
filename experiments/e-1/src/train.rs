//! Seeded deterministic two-phase (multi-fidelity, CPU-parallel) trainer for
//! the shared atlas used by the parts codec.
//!
//! The trainer searches for a [`crate::parts::TrainedAtlas`] pixel grid that
//! lets [`crate::parts::PartsFont::encode_with_atlas`] produce a smaller font
//! than the plain [`crate::parts::PartsFont::encode`] floor. It is a compact
//! integer-only search over candidate grids — not a research loop and not a
//! neural anything.
//!
//! # Algorithm
//!
//! 1. **Donor ranking** — every glyph is scored by how often its four
//!    "standard halves" (top/bottom 4-row halves, left/right 4-column halves)
//!    repeat across the font. Glyphs are ranked by that score with explicit
//!    tie-breaking (score descending, glyph bytes ascending, index ascending).
//!    The top-ranked donors are tiled into the initial candidate atlases,
//!    including a *shallow top-band* tiling confined to the top cell row
//!    (the topology the cost-aware proxy below identifies as most promising).
//! 2. **Phase A — broad proxy exploration** (`iterations`, reinterpreted as
//!    *proxy generations*): every generation, every population state proposes
//!    [`PROPOSALS_PER_STATE`] seeded mutations — [`PROPOSALS_PER_STATE`] ×
//!    population proposals per generation, each driven by its own seed
//!    derived from (`seed`, generation, slot), so the whole generation
//!    parallelizes without a serial RNG bottleneck. Generations run in
//!    batches of [`BATCH_GENERATIONS`] from shared batch-start states: all
//!    proposals of a batch are scored in parallel by a worker pool, then
//!    reduced deterministically — the best proposal of each generation
//!    (score descending, rows lexicographic ascending) joins the bounded
//!    **finalist archive** of pairwise-distinct grids, and at batch end each
//!    state adopts the best batch proposal that cited it as its base (elite
//!    propagation). No exact evaluation happens in this phase.
//! 3. **Proxy score (v2, cost-aware)** — `byte_supply − 2·ink − 8·depth`,
//!    where `byte_supply` counts demand-capped glyph row bytes hosted by the
//!    grid, `ink` is the atlas popcount and `depth` is the deepest inked
//!    row. The cost terms were added after measurement showed the previous
//!    supply-only score was *inversely* correlated with exact candidate size
//!    on real-font samples (Pearson ρ(score, −exact) ≈ −0.92, −0.91, −0.84
//!    on three disjoint candidate sets): its finalists were ~1.8 KB worse
//!    than the best available candidate. The v2 score was fitted on one
//!    candidate set and validates positively on two disjoint sets
//!    (ρ ≈ +0.83, +0.78, +0.93); the pair-supply reward of the old score was
//!    dropped because every fitted weight for it was ≤ 0. See the
//!    `#[ignore]`d `probe_*` tests for the measurement harness. Scoring goes
//!    through the [`ProposalScorer`] trait so a GPU batch-scoring path can
//!    replace the CPU implementation without touching the driver.
//! 4. **Phase B — exact finalist evaluation, parallel**: the deduplicated
//!    non-blank initial grids plus the retained finalists that are not
//!    identical to an already-known grid — at most
//!    `MAX_INITIAL_CANDIDATES − 1 + FINALIST_COUNT` candidates — are
//!    evaluated exactly on independent worker threads, each over read-only
//!    shared glyphs, with results collected by candidate index. Scheduling
//!    therefore cannot affect scores, tie breaks, output bytes, or counters.
//!    The all-blank initial (and any blank candidate) is never
//!    exact-evaluated: its clamped result is exactly the floor and its rows
//!    are the lexicographic minimum, so it cannot displace the incumbent
//!    best by construction.
//! 5. **Objective** — exact `encoded_size()` of the supplied-atlas
//!    candidate encoding ([`crate::parts::PartsFont::encode_atlas_candidate`])
//!    compared against the deterministic `encode` floor, which is computed
//!    once per run and hoisted out of the search (it is invariant across
//!    candidates). The returned result is never larger than that floor, and
//!    only *strict* wins are eligible: a candidate that merely ties the
//!    floor is discarded, so a no-strict-win run returns exactly the
//!    `PartsFont::encode` floor font with the all-blank fallback atlas.
//!
//! # Determinism
//!
//! Everything is driven by explicit seeds: the xorshift64\* PRNG (seeded
//! from [`TrainConfig::seed`] for mutation moves, or splitmix-mixed
//! per-proposal seeds in phase A) plus fixed tie-breaking. No wall clock,
//! no floats, no map-iteration order in the search path; every parallel
//! result is written to a fixed slot and reduced in index order, so the
//! worker count cannot change any outcome field. The same seed, glyphs and
//! configs always produce the same outcome bytes.
//!
//! # Budget
//!
//! Config fields are clamped to bounded ranges (see the constants below), so
//! pathological configs terminate: worst-case work is
//! `iterations × ISLANDS × population × PROPOSALS_PER_STATE` proxy scores
//! (each O(atlas pixels)) plus at most
//! `ISLANDS × (MAX_INITIAL_CANDIDATES − 1) + FINALIST_COUNT` exact encoder
//! evaluations. Parallel scoring distributes the proxy work and the exact
//! evaluations over [`TrainConfig::workers`] threads; results are
//! worker-count invariant.
//!
//! Encoder errors (or atlas construction errors) for a candidate count as a
//! rejected evaluation — they never become fake improvements.

use std::collections::HashMap;

use crate::parts::{PartsConfig, PartsFont, TrainedAtlas};

// ---------------------------------------------------------------------------
// Public configuration
// ---------------------------------------------------------------------------

/// Knobs for [`train`]. Every field is clamped into a bounded range, so a
/// pathological config degrades to the clamped equivalent instead of hanging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainConfig {
    /// Seed for the internal PRNG derivation. Same seed ⇒ same outcome.
    pub seed: u64,
    /// Number of cheap *proxy exploration generations* (phase A). Each
    /// generation, every individual of every island proposes
    /// [`PROPOSALS_PER_STATE`] seeded mutations; only the resulting finalist
    /// archive is exact-evaluated, so this budget never scales the encoder
    /// cost.
    pub iterations: u32,
    /// Individuals *per island*. The run always uses [`ISLANDS`] islands
    /// with distinct seeds and donor layouts, so one generation holds
    /// `ISLANDS × population × PROPOSALS_PER_STATE` scored proposals.
    pub population: u16,
    /// How many top-ranked donor glyphs seed the initial atlases.
    pub donor_count: u16,
    /// Atlas width in pixels (clamped to `8..=64`; one `u64` per row).
    pub atlas_width: u8,
    /// Atlas height in pixels (clamped to `8..=64`).
    pub atlas_height: u8,
    /// Worker threads for parallel proposal scoring and exact candidate
    /// evaluation. `0` selects the default
    /// `max(1, available_parallelism − 2)`. Pure performance knob: results
    /// are collected by candidate index, so every worker count produces
    /// byte-identical outcomes.
    pub workers: u16,
}

impl Default for TrainConfig {
    /// Default budget: 128 generations × [`ISLANDS`] islands × 16
    /// individuals × 8 proposals ≈ 65k proxy-scored candidates in phase A,
    /// then at most `ISLANDS × (MAX_INITIAL_CANDIDATES − 1) +
    /// FINALIST_COUNT` = 36 exact candidate evaluations in parallel in
    /// phase B.
    fn default() -> Self {
        TrainConfig {
            seed: 42,
            iterations: 128,
            population: 16,
            donor_count: 8,
            atlas_width: 64,
            atlas_height: 64,
            workers: 0,
        }
    }
}

/// Result of a [`train`] run.
pub struct TrainOutcome {
    /// Best font found. Never larger than the `PartsFont::encode` floor; it
    /// *is* the floor font when no candidate improved on it.
    pub font: PartsFont,
    /// The atlas the font was trained against (all-blank for the fallback).
    pub atlas: TrainedAtlas,
    /// Number of exact atlas-candidate evaluations performed
    /// (`encode_atlas_candidate` against the once-per-run floor): the
    /// deduplicated non-blank island initials plus the niche-stratified
    /// finalist archive. Bounded by
    /// `ISLANDS × (MAX_INITIAL_CANDIDATES − 1) + FINALIST_COUNT`.
    pub evaluations: u32,
    /// Number of finalist-archive admissions during phase A proxy
    /// exploration: each time a proposal enters the niche-stratified
    /// finalist archive (as a new entry or by replacing a worse one in its
    /// niche). Elite adoptions and migrations are not counted.
    pub accepted: u32,
}

/// Train a shared atlas for `glyphs` under `parts_config`.
///
/// Deterministic in `(glyphs, train_config, parts_config)`. Returns an error
/// only when the [`TrainedAtlas`] API itself rejects construction (including
/// the bit-order probe), never for search reasons.
/// Train a shared atlas for `glyphs` under `parts_config`.
///
/// Deterministic in `(glyphs, train_config, parts_config)` — including the
/// [`TrainConfig::workers`] count, which only changes scheduling. Returns an
/// error only when the [`TrainedAtlas`] API itself rejects construction
/// (including the bit-order probe), never for search reasons.
pub fn train(
    glyphs: &[[u8; 8]],
    train_config: TrainConfig,
    parts_config: PartsConfig,
) -> Result<TrainOutcome, String> {
    let cfg = clamp_config(train_config);
    let bits = RowBits::probe()?;
    let workers = effective_workers(train_config.workers);

    // Deterministic floor: the no-atlas encoder result is both the initial
    // best and the hard upper bound on everything we may return.
    let floor_font = PartsFont::encode(glyphs, parts_config);
    let floor_size = floor_font.encoded_size();

    if cfg.iterations == 0 {
        let atlas = Grid::blank(cfg.width, cfg.height, bits).to_atlas()?;
        return Ok(TrainOutcome {
            font: floor_font,
            atlas,
            evaluations: 0,
            accepted: 0,
        });
    }

    // ---- phase A: parallel island exploration over a cheap proxy ---------
    let order = donor_order(glyphs);
    let orders: Vec<Vec<usize>> = (0..ISLANDS)
        .map(|i| island_donor_order(&order, i))
        .collect();
    let initials: Vec<Vec<Grid>> = orders
        .iter()
        .map(|order| initial_grids(glyphs, order, cfg, bits))
        .collect();
    let (niches, accepted) =
        explore_islands::<Proxy>(glyphs, &initials, cfg, train_config.seed, workers);

    // ---- phase B: exact evaluation of a diverse finalist set -------------
    // Deduplicated non-blank island initials plus the niche-stratified
    // finalist archive; each candidate carries its proxy score for the
    // deterministic (exact size, proxy score, rows) selection order.
    let candidates = collect_exact_candidates(glyphs, &initials, &niches);
    let (evaluations, best) =
        exact_evaluate_parallel(glyphs, &candidates, parts_config, floor_size, workers);

    let (size, grid, font) = match best {
        Some((size, _proxy, grid, font)) => (size, grid, font),
        // No strict win: return the real deterministic floor — its exact
        // font bytes and the blank fallback atlas — never a tie repackaged
        // as a trained font.
        None => (
            floor_size,
            Grid::blank(cfg.width, cfg.height, bits),
            floor_font,
        ),
    };
    debug_assert!(size <= floor_size);
    let atlas = grid.to_atlas()?;
    Ok(TrainOutcome {
        font,
        atlas,
        evaluations,
        accepted,
    })
}

/// Evaluate one candidate grid exactly (candidate-only encode). Returns the
/// font and its *raw* encoded size — no floor clamping. `None` = invalid
/// candidate (atlas or encoder rejected it); callers must treat that as a
/// rejection, not a score.
///
/// The floor decision lives in [`exact_evaluate_parallel`]: a candidate is
/// winnable only when its raw size is at most the floor, so the returned
/// font's `encoded_size()` is never misreported by a clamp.
fn evaluate(
    glyphs: &[[u8; 8]],
    grid: &Grid,
    parts_config: PartsConfig,
) -> Option<(PartsFont, usize)> {
    let atlas = grid.to_atlas().ok()?;
    let font = PartsFont::encode_atlas_candidate(glyphs, &atlas, parts_config).ok()?;
    let size = font.encoded_size();
    Some((font, size))
}

// ---------------------------------------------------------------------------
// Bounded configuration
// ---------------------------------------------------------------------------

const MIN_ATLAS_DIM: u8 = 8;
const MAX_ATLAS_DIM: u8 = 64;
const MAX_ITERATIONS: u32 = 4_096;
const MIN_POPULATION: u16 = 1;
const MAX_POPULATION: u16 = 256;
const MIN_DONORS: u16 = 1;
const MAX_DONORS: u16 = 64;
/// Independent island populations. Islands carry distinct derived seeds and
/// distinct donor layouts (see [`island_donor_order`]) and only exchange
/// genomes through deterministic elite migration at generation boundaries.
const ISLANDS: usize = 4;
/// Upper bound on the number of exact-evaluated initial candidates *per
/// island* (including the never-evaluated blank fallback).
const MAX_INITIAL_CANDIDATES: usize = 6;
/// Independent seeded mutation tries per individual per generation. Each try
/// derives its own seed from `(run_seed, generation, island, individual,
/// kind)`, so proposals are batch-generatable in any order.
const PROPOSALS_PER_STATE: usize = 8;
/// Generations per parallel dispatch. Within a batch every proposal derives
/// from the batch-start states; selection, elitism and migration are applied
/// at the deterministic generation boundaries inside the batch's serial
/// reduce, so batches never change outcomes — only dispatch granularity.
const BATCH_GENERATIONS: u32 = 32;
/// Elite migration happens every this many generations (at a generation
/// boundary): the champion island's champion individual moves into the
/// deterministic worst slot of every other island that it strictly improves.
const MIGRATION_EVERY: u32 = 8;
/// Diversity niches: 2 depth bands (ink confined to the upper atlas half vs
/// reaching into the lower half — the shipped atlas bitmap spans rows
/// `0..=depth`) × 4 ink-density quartiles. The finalist archive keeps
/// [`FINALISTS_PER_NICHE`] entries per niche so exact evaluation always sees
/// structurally diverse topologies, not one hill-climbed basin.
const NICHES: usize = 8;
const FINALISTS_PER_NICHE: usize = 2;
/// Bounded finalist archive capacity (`NICHES × FINALISTS_PER_NICHE`).
const FINALIST_COUNT: usize = NICHES * FINALISTS_PER_NICHE;
/// Hard cap on phase B exact evaluations (deduplicated non-blank island
/// initials plus the full finalist archive).
const MAX_EXACT_CANDIDATES: usize = ISLANDS * (MAX_INITIAL_CANDIDATES - 1) + FINALIST_COUNT;
/// Proposals claimed per worker per atomic step (locality vs load balance).
const PROPOSAL_CHUNK: usize = 8;
const MAX_WORKERS: usize = 256;
const MUT_REGION_MAX: u8 = 16;
const MUT_FLIP_MAX: u8 = 4;
const MUT_OFFSET_MAX: u8 = 8;
const CROSSOVER_BAND_MAX: u8 = 8;

#[derive(Clone, Copy)]
struct ClampedConfig {
    width: u8,
    height: u8,
    iterations: u32,
    population: u16,
    donors: u16,
}

fn clamp_config(config: TrainConfig) -> ClampedConfig {
    ClampedConfig {
        width: config.atlas_width.clamp(MIN_ATLAS_DIM, MAX_ATLAS_DIM),
        height: config.atlas_height.clamp(MIN_ATLAS_DIM, MAX_ATLAS_DIM),
        iterations: config.iterations.min(MAX_ITERATIONS),
        population: config.population.clamp(MIN_POPULATION, MAX_POPULATION),
        donors: config.donor_count.clamp(MIN_DONORS, MAX_DONORS),
    }
}

/// Default worker count: `max(1, available_parallelism − 2)`, leaving headroom
/// for the main thread and system work. An explicit nonzero
/// [`TrainConfig::workers`] overrides it (clamped to `1..=[MAX_WORKERS]`).
fn effective_workers(configured: u16) -> usize {
    if configured == 0 {
        let available = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        available.saturating_sub(2).max(1)
    } else {
        (configured as usize).clamp(1, MAX_WORKERS)
    }
}

// ---------------------------------------------------------------------------
// Stable sub-seed derivation
// ---------------------------------------------------------------------------

/// The stable integer hash used to derive every sub-seed (splitmix64
/// finalizer over inputs folded with distinct odd constants).
///
/// Contract: every mutation proposal of the run derives its PRNG seed from
/// `(run_seed, generation, island, individual × PROPOSALS_PER_STATE + kind)`
/// — never from a shared stream's consumption order — so the worker schedule
/// cannot influence which mutation any candidate is, and the same logical
/// candidate produces identical bytes for any [`TrainConfig::workers`] value.
fn derive_seed(seed: u64, generation: u64, island: u64, slot: u64) -> u64 {
    let mut z = seed
        ^ generation.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ island.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ slot.wrapping_mul(0x1656_67E2_9780_7BE5);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------------------
// Islands: distinct seeds and donor layouts
// ---------------------------------------------------------------------------

/// Per-island transform of the global donor ranking: each island tiles its
/// initial atlases from a different deterministic layout (identity, reverse,
/// half-rotation, odd-then-even stride), so islands start from genuinely
/// distinct topologies instead of replicated hill-climbs.
fn island_donor_order(order: &[usize], island: usize) -> Vec<usize> {
    let n = order.len();
    match island % ISLANDS {
        0 => order.to_vec(),
        1 => order.iter().rev().copied().collect(),
        2 => order[(n + 1) / 2..]
            .iter()
            .chain(order[..(n + 1) / 2].iter())
            .copied()
            .collect(),
        _ => order
            .iter()
            .skip(1)
            .step_by(2)
            .chain(order.iter().step_by(2))
            .copied()
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// Finalist archive: niche-stratified, bounded, deterministically ordered
// ---------------------------------------------------------------------------

/// One retained phase A proposal, waiting for phase B exact evaluation.
struct Finalist {
    /// Proxy score at admission time (higher is better).
    score: i64,
    grid: Grid,
}

/// Diversity niche of a candidate: (depth band, ink-density quartile).
///
/// Depth band 0 means all ink sits in the upper half of the atlas (the
/// shipped atlas bitmap spans rows `0..=depth`, so shallow candidates are
/// structurally cheaper); the density quartile separates sparse, medium and
/// saturated canvases. Stratifying the archive over these niches keeps exact
/// evaluation spread across structurally different topologies.
fn niche_of(grid: &Grid) -> usize {
    let ink: u64 = grid.rows.iter().map(|r| r.count_ones() as u64).sum();
    let depth = grid
        .rows
        .iter()
        .rposition(|&row| row != 0)
        .map_or(0u64, |y| (y + 1) as u64);
    let cells = (grid.width as u64).max(1) * (grid.height as u64).max(1);
    let depth_band = ((depth * 2) / (grid.height as u64).max(1)).min(1) as usize;
    let density = ((ink * 4) / cells).min(3) as usize;
    depth_band * 4 + density
}

/// True when every pixel of the grid is off.
fn is_blank(grid: &Grid) -> bool {
    grid.rows.iter().all(|&row| row == 0)
}

/// Total archive size across all niches (test helper for capacity pins).
#[cfg(test)]
fn niches_accepted(niches: &[Vec<Finalist>]) -> u32 {
    niches.iter().map(|n| n.len() as u32).sum()
}

/// Deterministically admit a proposal into the niche-stratified finalist
/// archive. Each niche keeps at most [`FINALISTS_PER_NICHE`] entries sorted
/// by (score descending, rows lexicographic ascending); grids must be
/// pairwise distinct across the whole archive. A proposal competes only
/// within its own niche, so a strong candidate can never crowd out a
/// structurally different topology. Returns whether the proposal entered the
/// archive (counted as one `accepted` admission).
fn admit_finalist(niches: &mut [Vec<Finalist>], grid: Grid, score: i64) -> bool {
    if niches
        .iter()
        .any(|niche| niche.iter().any(|f| f.grid.rows == grid.rows))
    {
        return false;
    }
    let bucket = &mut niches[niche_of(&grid)];
    if bucket.len() == FINALISTS_PER_NICHE {
        let worst = bucket.last().expect("full niche is non-empty");
        let better = score > worst.score || (score == worst.score && grid.rows < worst.grid.rows);
        if !better {
            return false;
        }
        bucket.pop();
    }
    let pos = bucket
        .partition_point(|f| f.score > score || (f.score == score && f.grid.rows < grid.rows));
    bucket.insert(pos, Finalist { score, grid });
    true
}

/// Deterministic phase B candidate list: the deduplicated non-blank island
/// initials (island order, construction order), then the finalist archive
/// (niche order, best first), skipping anything already covered. The blank
/// grid is pre-marked as covered — its clamped result is exactly the floor
/// and its rows are the lexicographic minimum, so it can never displace the
/// incumbent best. Each candidate carries its proxy score for the
/// (exact size, proxy score, rows) selection order.
fn collect_exact_candidates(
    glyphs: &[[u8; 8]],
    initials: &[Vec<Grid>],
    niches: &[Vec<Finalist>],
) -> Vec<(i64, Grid)> {
    fn try_push(
        candidates: &mut Vec<(i64, Grid)>,
        seen: &mut Vec<Vec<u64>>,
        score: i64,
        grid: Grid,
    ) {
        if seen.iter().any(|rows| rows == &grid.rows) {
            return;
        }
        seen.push(grid.rows.clone());
        candidates.push((score, grid));
    }
    let mut scorer = Proxy::new(glyphs);
    let mut candidates: Vec<(i64, Grid)> = Vec::new();
    let mut seen: Vec<Vec<u64>> = vec![vec![0u64; initials[0][0].height as usize]];
    for init in initials {
        for grid in init {
            if is_blank(grid) {
                continue;
            }
            let score = scorer.score(grid);
            try_push(&mut candidates, &mut seen, score, grid.clone());
        }
    }
    for niche in niches {
        for finalist in niche {
            try_push(
                &mut candidates,
                &mut seen,
                finalist.score,
                finalist.grid.clone(),
            );
        }
    }
    debug_assert!(candidates.len() <= MAX_EXACT_CANDIDATES);
    candidates
}

// ---------------------------------------------------------------------------
// Evaluator interface (CPU implementation; GPU batch scorer plugs in here)
// ---------------------------------------------------------------------------

/// Deterministic integer proposal scorer (higher is better). The shipped CPU
/// implementation is [`Proxy`]; an optional GPU batch scorer can implement
/// this contract and replace it in [`explore_islands`] without touching the
/// search driver. `build` runs once per worker; `score` must stay a pure
/// function of the grid and return identical integers for identical grids.
/// Batch scorers should override [`ProposalScorer::score_batch`].
///
/// Crate-visible so a `train_gpu` module can implement it; the candidate
/// grid type itself stays module-private (implementors receive and return
/// grids through this module's driver functions).
pub(crate) trait ProposalScorer: Send + Sized {
    fn build(glyphs: &[[u8; 8]]) -> Self;
    fn score(&mut self, grid: &Grid) -> i64;

    /// Score a whole batch of independently generatable proposals. The
    /// default loops [`ProposalScorer::score`]; results land by index so
    /// scheduling can never leak into outcomes.
    fn score_batch(&mut self, grids: &[Grid], out: &mut [i64]) {
        for (grid, slot) in grids.iter().zip(out.iter_mut()) {
            *slot = self.score(grid);
        }
    }
}

impl ProposalScorer for Proxy {
    fn build(glyphs: &[[u8; 8]]) -> Self {
        Proxy::new(glyphs)
    }

    fn score(&mut self, grid: &Grid) -> i64 {
        Proxy::score(self, grid)
    }
}

// ---------------------------------------------------------------------------
// Phase A: parallel island generational search
// ---------------------------------------------------------------------------

/// One island population: fixed-size individual grids plus their tracked
/// proxy fitness (used for deterministic worst-slot and champion selection).
struct Island {
    states: Vec<Grid>,
    fitness: Vec<i64>,
}

/// Build one seeded mutation proposal and score it. `p` is the flat
/// batch-proposal index; it decodes into (batch generation, island,
/// individual, mutation kind) and the seed derives from the *absolute*
/// generation, so proposals are independent, batch-generatable, and
/// schedule-independent.
fn run_proposal<S: ProposalScorer>(
    islands: &[Island],
    seed: u64,
    batch_start: u32,
    p: usize,
    per_gen: usize,
    scorer: &mut S,
) -> (i64, Grid) {
    let per_island = islands[0].states.len() * PROPOSALS_PER_STATE;
    let g = p / per_gen;
    let slot = p % per_gen;
    let island = slot / per_island;
    let rem = slot % per_island;
    let individual = rem / PROPOSALS_PER_STATE;
    let generation = batch_start + g as u32;
    let mut rng = Rng::from_seed(derive_seed(
        seed,
        generation as u64,
        island as u64,
        rem as u64,
    ));
    let partner = rng.below(islands[island].states.len() as u64) as usize;
    let child = mutate(
        &mut rng,
        &islands[island].states[individual],
        &islands[island].states[partner],
    );
    (scorer.score(&child), child)
}

/// Per-generation boundary decisions extracted from one generation's scored
/// proposal slice (index-ordered, schedule-free).
///
/// * each island's best novel proposal per niche attempts a niche-stratified
///   archive admission (across the island's full generation slice);
/// * on [`MIGRATION_EVERY`] boundaries the champion island's champion
///   individual moves into the deterministic worst slot of every other
///   island it strictly improves.
fn apply_generation_boundary(
    slots: &[Option<(i64, Grid)>],
    base: usize,
    islands: &mut [Island],
    niches: &mut [Vec<Finalist>],
    initial_rows: &[Vec<u64>],
    accepted: &mut u32,
    generation: u32,
) {
    let per_island = islands[0].states.len() * PROPOSALS_PER_STATE;
    let per_gen = ISLANDS * per_island;
    // Best novel proposal per (island, niche): admissions compete within a
    // niche, so structurally diverse topologies reach the archive even when
    // a single niche dominates the global score ranking. The loop covers the
    // FULL generation slice — every island's proposals, not just island 0's.
    let mut best_by_niche: [[Option<(i64, usize)>; NICHES]; ISLANDS] = Default::default();
    let mut island_best: [Option<(i64, usize)>; ISLANDS] = [None; ISLANDS];
    for p in 0..per_gen {
        let Some((score, grid)) = &slots[base + p] else {
            continue; // unreachable: every slot is filled before the reduce
        };
        // Novelty filter: proposals that merely reproduce an initial layout
        // (including blank copies of the proxy-optimal blank grid) never
        // represent an island — admitting them would starve the bounded
        // finalist slots with zero novelty.
        if initial_rows.iter().any(|rows| rows == &grid.rows) {
            continue;
        }
        let island = p / per_island;
        // Island-wide best (migration donor ranking).
        let island_take = match island_best[island] {
            None => true,
            Some((best_score, best_p)) => {
                *score > best_score
                    || (*score == best_score
                        && grid.rows < slots[base + best_p].as_ref().unwrap().1.rows)
            }
        };
        if island_take {
            island_best[island] = Some((*score, p));
        }
        // Niche-scoped best (archive admission).
        let niche = niche_of(grid);
        let niche_take = match best_by_niche[island][niche] {
            None => true,
            Some((best_score, best_p)) => {
                *score > best_score
                    || (*score == best_score
                        && grid.rows < slots[base + best_p].as_ref().unwrap().1.rows)
            }
        };
        if niche_take {
            best_by_niche[island][niche] = Some((*score, p));
        }
    }

    // Archive admissions (per island and niche best; counted, deterministic).
    for niche_bests in best_by_niche.iter() {
        for (_, p) in niche_bests.iter().flatten() {
            if let Some((score, grid)) = slots[base + *p].as_ref() {
                if admit_finalist(niches, grid.clone(), *score) {
                    *accepted += 1;
                }
            }
        }
    }

    // Elite migration at the deterministic boundary: the champion island's
    // champion individual replaces the worst slot of every other island it
    // strictly improves (fitness first, rows as the tie-break, index last).
    if (generation + 1) % MIGRATION_EVERY == 0 {
        let mut ranked: Vec<(usize, usize)> = island_best // (island, proposal slot)
            .iter()
            .enumerate()
            .filter_map(|(island, best)| best.map(|(_, p)| (island, p)))
            .collect();
        ranked.sort_by(|&(i1, p1), &(i2, p2)| {
            let (s1, g1) = slots[base + p1].as_ref().expect("filled slot");
            let (s2, g2) = slots[base + p2].as_ref().expect("filled slot");
            s2.cmp(s1).then(g1.rows.cmp(&g2.rows)).then(i1.cmp(&i2))
        });
        if let Some(&(donor, _)) = ranked.first() {
            let champion = champion_slot(&islands[donor]);
            let c_fit = islands[donor].fitness[champion];
            let c_rows = islands[donor].states[champion].rows.clone();
            for (island, best) in island_best.iter().enumerate() {
                if best.is_none() || island == donor {
                    continue;
                }
                let target = worst_slot(&islands[island]);
                let worse = islands[island].fitness[target] < c_fit
                    || (islands[island].fitness[target] == c_fit
                        && islands[island].states[target].rows > c_rows);
                if worse && islands[island].states[target].rows != c_rows {
                    islands[island].states[target] = islands[donor].states[champion].clone();
                    islands[island].fitness[target] = c_fit;
                }
            }
        }
    }
}

/// Worst individual slot: minimum fitness, index as the tie-break.
fn worst_slot(island: &Island) -> usize {
    let mut worst = 0usize;
    for s in 1..island.states.len() {
        if island.fitness[s] < island.fitness[worst] {
            worst = s;
        }
    }
    worst
}

/// Champion individual: maximum fitness, then lex-smaller rows, then lowest
/// index. All deterministic.
fn champion_slot(island: &Island) -> usize {
    let mut best = 0usize;
    for s in 1..island.states.len() {
        if island.fitness[s] > island.fitness[best]
            || (island.fitness[s] == island.fitness[best]
                && island.states[s].rows < island.states[best].rows)
        {
            best = s;
        }
    }
    best
}

/// Run the island generational search (phase A). Returns the
/// niche-stratified finalist archive and the number of archive admissions.
///
/// Generations run in batches of [`BATCH_GENERATIONS`]: all proposals of a
/// batch derive from the batch-start states and are scored in parallel by
/// scoped worker threads pulling proposal indices from an atomic counter.
/// Results are stored by proposal index and reduced serially in index order,
/// so neither the worker count nor the completion order can influence
/// admissions, migrations, adoptions, or any later output byte. Selection,
/// elitism (per-individual adoption) and migration are applied at the
/// deterministic generation boundaries inside the batch reduce.
fn explore_islands<S: ProposalScorer>(
    glyphs: &[[u8; 8]],
    initials: &[Vec<Grid>],
    cfg: ClampedConfig,
    seed: u64,
    workers: usize,
) -> (Vec<Vec<Finalist>>, u32) {
    let population = cfg.population as usize;
    let mut islands: Vec<Island> = initials
        .iter()
        .map(|init| Island {
            states: (0..population)
                .map(|i| init[i % init.len()].clone())
                .collect(),
            fitness: vec![0; population],
        })
        .collect();
    {
        let mut scorer = S::build(glyphs);
        for island in &mut islands {
            for s in 0..population {
                island.fitness[s] = scorer.score(&island.states[s]);
            }
        }
    }

    let mut niches: Vec<Vec<Finalist>> = (0..NICHES).map(|_| Vec::new()).collect();
    let initial_rows: Vec<Vec<u64>> = initials
        .iter()
        .flat_map(|init| init.iter().map(|grid| grid.rows.clone()))
        .collect();
    let mut accepted: u32 = 0;
    let per_gen = ISLANDS * population * PROPOSALS_PER_STATE;
    let mut generation: u32 = 0;
    while generation < cfg.iterations {
        let gens = BATCH_GENERATIONS.min(cfg.iterations - generation);
        let total = gens as usize * per_gen;
        let mut slots: Vec<Option<(i64, Grid)>> = (0..total).map(|_| None).collect();
        if workers <= 1 {
            let mut scorer = S::build(glyphs);
            for p in 0..total {
                let (score, grid) =
                    run_proposal::<S>(&islands, seed, generation, p, per_gen, &mut scorer);
                slots[p] = Some((score, grid));
            }
        } else {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let shared = std::sync::Mutex::new(&mut slots);
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| {
                        let mut scorer = S::build(glyphs);
                        loop {
                            let start = next
                                .fetch_add(PROPOSAL_CHUNK, std::sync::atomic::Ordering::Relaxed);
                            if start >= total {
                                break;
                            }
                            let end = (start + PROPOSAL_CHUNK).min(total);
                            // Score the whole chunk into a local buffer, then
                            // publish with a single lock acquisition.
                            let mut chunk: Vec<Option<(i64, Grid)>> =
                                (0..end - start).map(|_| None).collect();
                            for (k, p) in (start..end).enumerate() {
                                let (score, grid) = run_proposal::<S>(
                                    &islands,
                                    seed,
                                    generation,
                                    p,
                                    per_gen,
                                    &mut scorer,
                                );
                                chunk[k] = Some((score, grid));
                            }
                            let mut guard = shared.lock().expect("worker lock");
                            for (k, slot) in chunk.into_iter().enumerate() {
                                guard[start + k] = slot;
                            }
                        }
                    });
                }
            });
        }

        // ---- deterministic generation boundaries (index-ordered) ----------
        let mut best_proposals: Vec<Vec<Option<(i64, Grid)>>> =
            vec![vec![None; population]; ISLANDS];
        for g in 0..gens {
            let base = g as usize * per_gen;
            apply_generation_boundary(
                &slots,
                base,
                &mut islands,
                &mut niches,
                &initial_rows,
                &mut accepted,
                generation + g,
            );
            // Track per-(island, individual) best proposal of the batch for
            // elitism; compared against current fitness at batch end.
            for p in 0..per_gen {
                let per_island = population * PROPOSALS_PER_STATE;
                let island = p / per_island;
                let individual = (p % per_island) / PROPOSALS_PER_STATE;
                let Some((score, grid)) = &slots[base + p] else {
                    continue;
                };
                let cur = &mut best_proposals[island][individual];
                let take = match cur {
                    None => true,
                    Some((best_score, best_grid)) => {
                        *score > *best_score
                            || (*score == *best_score && grid.rows < best_grid.rows)
                    }
                };
                if take {
                    *cur = Some((*score, grid.clone()));
                }
            }
        }
        // Batch-boundary elitism: an individual adopts its batch's best
        // proposal only when it beats the incumbent (fitness first, rows
        // as the tie-break) — monotone per individual.
        for (island, props) in best_proposals.iter().enumerate() {
            for (individual, prop) in props.iter().enumerate() {
                let Some((score, grid)) = prop else {
                    continue;
                };
                let fit = islands[island].fitness[individual];
                let adopt = *score > fit
                    || (*score == fit && grid.rows < islands[island].states[individual].rows);
                if adopt {
                    islands[island].states[individual] = grid.clone();
                    islands[island].fitness[individual] = *score;
                }
            }
        }
        generation += gens;
    }
    (niches, accepted)
}

// ---------------------------------------------------------------------------
// Phase B: parallel exact finalist evaluation
// ---------------------------------------------------------------------------

/// Exact-evaluate all candidates on `workers` threads, collecting results by
/// candidate index. Returns (evaluations attempted, best candidate under the
/// deterministic (exact size, proxy score, rows) order).
///
/// Each worker runs the pure candidate-only encoder over read-only shared
/// glyphs; no encoder state is shared mutably. Winner selection (see
/// [`select_best`]) admits only *strict* wins: a candidate matching or
/// exceeding the floor size is evaluated but skipped, so the caller's floor
/// fallback (real [`PartsFont::encode`] font, blank atlas) is what a
/// no-strict-win run returns — never a tie repackaged as a trained font.
fn exact_evaluate_parallel(
    glyphs: &[[u8; 8]],
    candidates: &[(i64, Grid)],
    parts_config: PartsConfig,
    floor_size: usize,
    workers: usize,
) -> (u32, Option<(usize, i64, Grid, PartsFont)>) {
    let evaluations = candidates.len() as u32;
    let mut results: Vec<Option<(PartsFont, usize)>> =
        (0..candidates.len()).map(|_| None).collect();
    if workers <= 1 || candidates.len() <= 1 {
        for (i, (_, grid)) in candidates.iter().enumerate() {
            results[i] = evaluate(glyphs, grid, parts_config);
        }
    } else {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let shared = std::sync::Mutex::new(&mut results);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= candidates.len() {
                            break;
                        }
                        let outcome = evaluate(glyphs, &candidates[i].1, parts_config);
                        let mut guard = shared.lock().expect("worker lock");
                        guard[i] = outcome;
                    }
                });
            }
        });
    }

    // Serial index-ordered selection: (exact size ascending, proxy score
    // descending, rows lexicographic ascending). Completion order is
    // irrelevant because every slot is fixed by index.
    let best = select_best(&results, candidates, floor_size);
    (evaluations, best)
}

/// Deterministic winner selection over exact candidate results (index
/// order). Only *strict* wins are eligible: a candidate whose raw encoded
/// size matches or exceeds the floor can never displace the deterministic
/// floor font — the blank grid is the lexicographic minimum, so returning
/// the real [`PartsFont::encode`] floor with a blank atlas on any tie is the
/// only outcome consistent with the documented fallback. Rejected candidates
/// (encoder errors) are never improvements.
fn select_best(
    results: &[Option<(PartsFont, usize)>],
    candidates: &[(i64, Grid)],
    floor_size: usize,
) -> Option<(usize, i64, Grid, PartsFont)> {
    let mut best: Option<(usize, i64, Grid, PartsFont)> = None;
    for (i, (proxy, grid)) in candidates.iter().enumerate() {
        let Some((font, raw_size)) = &results[i] else {
            continue; // rejected candidate: never becomes an improvement
        };
        if *raw_size >= floor_size {
            continue; // tie or loss against the floor: keep the real floor
        }
        let take = match &best {
            None => true,
            Some((best_size, best_proxy, best_grid, _)) => {
                raw_size < best_size
                    || (raw_size == best_size
                        && (*proxy > *best_proxy
                            || (*proxy == *best_proxy && grid.rows < best_grid.rows)))
            }
        };
        if take {
            best = Some((*raw_size, *proxy, grid.clone(), font.clone()));
        }
    }
    best
}

// ---------------------------------------------------------------------------
// PRNG: xorshift64*
// ---------------------------------------------------------------------------

/// Non-zero fallback state for a zero seed (the golden-ratio constant).
const RNG_GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
const RNG_MULT: u64 = 0x2545_F491_4F6C_DD1D;

/// xorshift64\*: tiny, explicit, and fully deterministic.
struct Rng {
    state: u64,
}

impl Rng {
    fn from_seed(seed: u64) -> Self {
        let mut rng = Rng {
            state: if seed == 0 { RNG_GOLDEN } else { seed },
        };
        // Warm up so small/structured seeds do not start correlated.
        for _ in 0..8 {
            rng.next_u64();
        }
        rng
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(RNG_MULT)
    }

    /// Uniform-ish value in `0..n`; `0` for `n == 0`. Modulo bias is
    /// irrelevant for search moves but the result is still deterministic.
    fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next_u64() % n }
    }
}

// ---------------------------------------------------------------------------
// Atlas row bit order probing
// ---------------------------------------------------------------------------

/// How pixel `x` of an atlas row maps into its `u64`. `TrainedAtlas` owns the
/// packing; the trainer probes it once at startup so candidate grids are
/// always built in the packing the encoder expects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowBits {
    /// Pixel `x` lives in bit `63 - x` (glyph-style MSB packing).
    PackedMsb64,
    /// Pixel `x` lives in bit `width - 1 - x` (width-aligned MSB packing).
    PackedMsbWidth,
    /// Pixel `x` lives in bit `x` (LSB-first packing).
    PackedLsb,
}

impl RowBits {
    fn probe() -> Result<Self, String> {
        const PROBE_W: u8 = 8;
        let candidates = [
            (RowBits::PackedMsb64, 1u64 << 63),
            (RowBits::PackedLsb, 1u64),
            (RowBits::PackedMsbWidth, 1u64 << (PROBE_W - 1)),
        ];
        for &(mode, row) in &candidates {
            let rows = vec![row, 0, 0, 0, 0, 0, 0, 0];
            if let Ok(atlas) = TrainedAtlas::from_rows(PROBE_W, rows)
                && atlas.pixel(0, 0)
                && !atlas.pixel(1, 0)
                && !atlas.pixel(PROBE_W - 1, 0)
            {
                return Ok(mode);
            }
        }
        Err("train: could not determine TrainedAtlas row bit order".to_string())
    }

    fn bit_index(self, x: u8, width: u8) -> u32 {
        match self {
            RowBits::PackedMsb64 => 63 - x as u32,
            RowBits::PackedMsbWidth => (width - 1 - x) as u32,
            RowBits::PackedLsb => x as u32,
        }
    }

    /// The 8 pixels starting at `x` of `row`, as a glyph-style byte
    /// (bit 7 = leftmost pixel), independent of the atlas packing.
    fn extract_window(self, row: u64, x: usize, width: u8) -> u8 {
        match self {
            RowBits::PackedMsb64 => ((row >> (56 - x)) & 0xFF) as u8,
            RowBits::PackedMsbWidth => ((row >> (width as usize - 8 - x)) & 0xFF) as u8,
            RowBits::PackedLsb => (((row >> x) & 0xFF) as u8).reverse_bits(),
        }
    }
}

// ---------------------------------------------------------------------------
// Candidate grid
// ---------------------------------------------------------------------------

/// A candidate atlas pixel grid. Rows are stored in the probed
/// [`TrainedAtlas`] packing, so [`Grid::to_atlas`] is a straight upload.
/// Crate-visible so a `train_gpu` scorer can implement
/// [`ProposalScorer`] against it.
#[derive(Clone)]
pub(crate) struct Grid {
    width: u8,
    height: u8,
    bits: RowBits,
    rows: Vec<u64>,
}

impl Grid {
    fn blank(width: u8, height: u8, bits: RowBits) -> Self {
        Grid {
            width,
            height,
            bits,
            rows: vec![0u64; height as usize],
        }
    }

    /// Crate-visible grid reads for external scorer implementations.
    pub(crate) fn rows(&self) -> &[u64] {
        &self.rows
    }

    /// Crate-visible grid width in pixels.
    pub(crate) fn width(&self) -> u8 {
        self.width
    }

    /// Crate-visible grid height in pixels.
    pub(crate) fn height(&self) -> u8 {
        self.height
    }

    fn get(&self, x: u8, y: u8) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        (self.rows[y as usize] >> self.bits.bit_index(x, self.width)) & 1 == 1
    }

    fn set(&mut self, x: u8, y: u8, value: bool) {
        if x >= self.width || y >= self.height {
            return;
        }
        let bit = self.bits.bit_index(x, self.width);
        if value {
            self.rows[y as usize] |= 1 << bit;
        } else {
            self.rows[y as usize] &= !(1 << bit);
        }
    }

    /// Stamp one 8x8 glyph (standard row bytes, bit 7 = leftmost) at cell
    /// `(cx, cy)`. Pixels outside the grid are dropped.
    fn set_cell_glyph(&mut self, cx: usize, cy: usize, glyph_rows: &[u8; 8]) {
        for (j, &row) in glyph_rows.iter().enumerate() {
            for i in 0..8u8 {
                let on = (row >> (7 - i)) & 1 == 1;
                let px = (cx * 8 + i as usize) as u8;
                let py = (cy * 8 + j) as u8;
                self.set(px, py, on);
            }
        }
    }

    fn to_atlas(&self) -> Result<TrainedAtlas, String> {
        TrainedAtlas::from_rows(self.width, self.rows.clone())
    }
}

// ---------------------------------------------------------------------------
// Donor ranking: repeated standard halves
// ---------------------------------------------------------------------------

/// The four "standard halves" of a glyph as u32 keys: top 4 rows, bottom
/// 4 rows, left 4 columns, right 4 columns. An all-zero half maps to key 0
/// and is ignored by ranking.
fn half_keys(g: &[u8; 8]) -> [u32; 4] {
    let top = ((g[0] as u32) << 24) | ((g[1] as u32) << 16) | ((g[2] as u32) << 8) | (g[3] as u32);
    let bottom =
        ((g[4] as u32) << 24) | ((g[5] as u32) << 16) | ((g[6] as u32) << 8) | (g[7] as u32);
    let mut left = 0u32;
    let mut right = 0u32;
    for (k, &row) in g.iter().enumerate() {
        let shift = (28 - 4 * k) as u32;
        left |= ((row >> 4) as u32) << shift;
        right |= ((row & 0x0F) as u32) << shift;
    }
    [top, bottom, left, right]
}

/// Rank glyph indices: repeated-half score descending, then glyph bytes
/// ascending, then index ascending. Deterministic and total.
fn donor_order(glyphs: &[[u8; 8]]) -> Vec<usize> {
    let mut counts: HashMap<u32, u32> = HashMap::new();
    for g in glyphs {
        for key in half_keys(g) {
            if key != 0 {
                *counts.entry(key).or_insert(0) += 1;
            }
        }
    }
    let mut scored: Vec<(u32, [u8; 8], usize)> = glyphs
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let score: u32 = half_keys(g)
                .iter()
                .filter(|&&k| k != 0)
                .map(|k| counts.get(k).copied().unwrap_or(0))
                .sum();
            (score, *g, i)
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    scored.into_iter().map(|(_, _, i)| i).collect()
}

// ---------------------------------------------------------------------------
// Initial candidates: donor-grid atlases and deterministic variants
// ---------------------------------------------------------------------------

fn initial_grids(
    glyphs: &[[u8; 8]],
    order: &[usize],
    cfg: ClampedConfig,
    bits: RowBits,
) -> Vec<Grid> {
    let cells_x = (cfg.width / 8) as usize;
    let cells_y = (cfg.height / 8) as usize;
    let donors: Vec<[u8; 8]> = order
        .iter()
        .take(cfg.donors as usize)
        .map(|&i| glyphs[i])
        .collect();

    let mut grids: Vec<Grid> = Vec::new();
    if !donors.is_empty() {
        // Row-major cyclic tiling.
        let mut grid = Grid::blank(cfg.width, cfg.height, bits);
        for cy in 0..cells_y {
            for cx in 0..cells_x {
                grid.set_cell_glyph(cx, cy, &donors[(cy * cells_x + cx) % donors.len()]);
            }
        }
        grids.push(grid);
        // Column-major cyclic tiling.
        let mut grid = Grid::blank(cfg.width, cfg.height, bits);
        for cy in 0..cells_y {
            for cx in 0..cells_x {
                grid.set_cell_glyph(cx, cy, &donors[(cx * cells_y + cy) % donors.len()]);
            }
        }
        grids.push(grid);
        // Diagonal-cyclic tiling (varied adjacencies across cell borders).
        let mut grid = Grid::blank(cfg.width, cfg.height, bits);
        for cy in 0..cells_y {
            for cx in 0..cells_x {
                grid.set_cell_glyph(cx, cy, &donors[(cx + 2 * cy) % donors.len()]);
            }
        }
        grids.push(grid);
        // Unique-glyph identity tiling in donor rank order: deduplicated so
        // duplicated glyphs do not waste cells.
        let mut seen = std::collections::HashSet::new();
        let mut unique: Vec<[u8; 8]> = Vec::new();
        for &i in order {
            let g = glyphs[i];
            if seen.insert(g) {
                unique.push(g);
            }
        }
        let mut grid = Grid::blank(cfg.width, cfg.height, bits);
        for cy in 0..cells_y {
            for cx in 0..cells_x {
                grid.set_cell_glyph(cx, cy, &unique[(cy * cells_x + cx) % unique.len()]);
            }
        }
        grids.push(grid);
        // Shallow top-band tiling: donor glyphs confined to the top cell
        // row, so the shipped atlas bitmap (rows 0..=deepest referenced) is
        // a fraction of a full tiling's. This is the topology the
        // cost-aware proxy identifies as most promising (see the module
        // docs); with a single cell row it coincides with the row-major
        // tiling and exact-eval dedup skips the duplicate.
        let mut grid = Grid::blank(cfg.width, cfg.height, bits);
        for cx in 0..cells_x {
            grid.set_cell_glyph(cx, 0, &donors[cx % donors.len()]);
        }
        grids.push(grid);
    }
    // The all-blank grid is always present (and is the fallback result).
    grids.push(Grid::blank(cfg.width, cfg.height, bits));
    grids.truncate(MAX_INITIAL_CANDIDATES);
    grids
}

// ---------------------------------------------------------------------------
// Integer proxy screening
// ---------------------------------------------------------------------------

/// Cheap integer-only score for candidate grids, used to rank phase A
/// proposals and decide which enter the finalist archive. Cost-aware v2:
/// `byte_supply − 2·ink − 8·depth`, where `byte_supply` counts demand-capped
/// glyph row bytes hosted by the grid, `ink` is the atlas popcount, and
/// `depth` is the deepest inked row (the shipped atlas bitmap spans rows
/// `0..=depth`).
///
/// The previous supply-only score (`2·byte_supply + pair_supply`) measured
/// *inversely* correlated with exact candidate size on real-font samples —
/// its finalists were ~1.8 KB worse than the best available candidate. The
/// cost terms were fitted on one candidate set and validate positively on
/// two disjoint sets (see the `#[ignore]`d `probe_*` tests); the
/// pair-supply reward was dropped because every fitted weight for it was
/// ≤ 0. The pair machinery is retained (deterministically) for the
/// measurement probes only.
struct Proxy {
    byte_demand: [u16; 256],
    pair_demand: Vec<u16>,
    byte_supply: [u16; 256],
    pair_supply: Vec<u16>,
    pair_touched: Vec<u16>,
}

const PROXY_DEMAND_CAP: u16 = 15;

impl Proxy {
    fn new(glyphs: &[[u8; 8]]) -> Self {
        let mut proxy = Proxy {
            byte_demand: [0; 256],
            pair_demand: vec![0; 1 << 16],
            byte_supply: [0; 256],
            pair_supply: vec![0; 1 << 16],
            pair_touched: Vec::new(),
        };
        for g in glyphs {
            for y in 0..8 {
                let b = g[y];
                if b != 0 {
                    let d = &mut proxy.byte_demand[b as usize];
                    *d = (*d).saturating_add(1).min(PROXY_DEMAND_CAP);
                }
                if y + 1 < 8 {
                    let (a, b) = (g[y], g[y + 1]);
                    if a != 0 && b != 0 {
                        let key = ((a as usize) << 8) | (b as usize);
                        let d = &mut proxy.pair_demand[key];
                        *d = (*d).saturating_add(1).min(PROXY_DEMAND_CAP);
                    }
                }
            }
        }
        proxy
    }

    /// Higher is better. O(atlas pixels), integer-only, deterministic.
    /// Cost-aware v2 (see the struct docs): supply rewards minus atlas
    /// bitmap cost (2 per ink bit, 8 per shipped row of depth).
    fn score(&mut self, grid: &Grid) -> i64 {
        let (bytes, _pairs, ink) = self.score_parts(grid);
        let depth = grid
            .rows
            .iter()
            .rposition(|&row| row != 0)
            .map_or(0, |y| (y + 1) as i64);
        bytes - 2 * ink as i64 - 8 * depth
    }

    /// Raw feature sums behind [`Self::score`]: (demand-capped byte-supply
    /// rooms, demand-capped vertical pair-supply rooms, ink popcount).
    fn score_parts(&mut self, grid: &Grid) -> (i64, i64, u64) {
        // Reset the reusable pair-supply table via the touched list.
        for &key in &self.pair_touched {
            self.pair_supply[key as usize] = 0;
        }
        self.pair_touched.clear();
        self.byte_supply = [0; 256];

        let w = grid.width as usize;
        let h = grid.height as usize;
        let ink: u64 = grid.rows.iter().map(|r| r.count_ones() as u64).sum();
        if w < 8 {
            return (0, 0, ink);
        }
        let mut bytes = 0i64;
        let mut pairs = 0i64;
        for (y, &row) in grid.rows.iter().enumerate() {
            // Inclusive rightmost window: a `w`-pixel row hosts `w - 7`
            // distinct 8-pixel windows (`x = 0..=w-8`); width-8 grids host
            // exactly one.
            for x in 0..=(w - 8) {
                let b0 = grid.bits.extract_window(row, x, grid.width);
                if b0 == 0 {
                    continue;
                }
                let demand = self.byte_demand[b0 as usize];
                if demand > 0 {
                    let supply = &mut self.byte_supply[b0 as usize];
                    let room = demand.saturating_sub(*supply);
                    if room > 0 {
                        *supply += room;
                        bytes += room as i64;
                    }
                }
                if y + 1 < h {
                    let below = grid.rows[y + 1];
                    let b1 = grid.bits.extract_window(below, x, grid.width);
                    if b1 == 0 {
                        continue;
                    }
                    let key = ((b0 as usize) << 8) | (b1 as usize);
                    let demand = self.pair_demand[key];
                    if demand > 0 {
                        let room = demand.saturating_sub(self.pair_supply[key]);
                        if room > 0 {
                            self.pair_supply[key] += room;
                            self.pair_touched.push(key as u16);
                            pairs += room as i64;
                        }
                    }
                }
            }
        }
        (bytes, pairs, ink)
    }
}

// ---------------------------------------------------------------------------
// Mutations
// ---------------------------------------------------------------------------

/// Apply one seeded mutation to a clone of `base`. `partner` is only used by
/// the row-band crossover. All coordinate math is bounded by the grid.
fn mutate(rng: &mut Rng, base: &Grid, partner: &Grid) -> Grid {
    let mut child = base.clone();
    match rng.below(5) {
        0 => {
            let fw = (1 + rng.below(MUT_FLIP_MAX as u64)) as usize;
            let fh = (1 + rng.below(MUT_FLIP_MAX as u64)) as usize;
            let x0 = rng.below(child.width as u64) as usize;
            let y0 = rng.below(child.height as u64) as usize;
            apply_flip(&mut child, x0, y0, fw, fh);
        }
        1 => apply_region(rng, &mut child, false),
        2 => apply_region(rng, &mut child, true),
        3 => {
            let r1 = rng.below(child.height as u64) as usize;
            let r2 = rng.below(child.height as u64) as usize;
            apply_row_swap(&mut child, r1, r2);
        }
        _ => {
            let band = (1 + rng.below(CROSSOVER_BAND_MAX.min(child.height) as u64)) as usize;
            let r0 = rng.below(child.height as u64) as usize;
            apply_row_crossover(&mut child, partner, r0, band);
        }
    }
    child
}

/// Invert an `fw x fh` pixel group clipped to the grid.
fn apply_flip(grid: &mut Grid, x0: usize, y0: usize, fw: usize, fh: usize) {
    let x1 = (x0 + fw).min(grid.width as usize);
    let y1 = (y0 + fh).min(grid.height as usize);
    for y in y0..y1 {
        for x in x0..x1 {
            let v = grid.get(x as u8, y as u8);
            grid.set(x as u8, y as u8, !v);
        }
    }
}

/// Copy (or, with `clear_source`, shift) a rectangular region to a new
/// location. The source is snapshotted first, so overlapping regions behave
/// like an explicit copy, not a rolling smear.
fn apply_region(rng: &mut Rng, grid: &mut Grid, clear_source: bool) {
    let w = grid.width as usize;
    let h = grid.height as usize;
    let rw = (1 + rng.below(MUT_REGION_MAX as u64)) as usize;
    let rh = (1 + rng.below(MUT_REGION_MAX as u64)) as usize;
    let sx = rng.below(w as u64) as usize;
    let sy = rng.below(h as u64) as usize;
    let x1 = (sx + rw).min(w);
    let y1 = (sy + rh).min(h);

    let mut snapshot = Vec::with_capacity((x1 - sx) * (y1 - sy));
    for y in sy..y1 {
        for x in sx..x1 {
            snapshot.push(grid.get(x as u8, y as u8));
        }
    }

    let off_max = MUT_OFFSET_MAX as i64;
    let dx = rng.below((2 * MUT_OFFSET_MAX + 1) as u64) as i64 - off_max;
    let mut dy = rng.below((2 * MUT_OFFSET_MAX + 1) as u64) as i64 - off_max;
    if dx == 0 && dy == 0 {
        dy = 1; // deterministic fallback so shifts always move somewhere
    }
    apply_region_at(
        grid,
        sx,
        sy,
        x1,
        y1,
        sx as i64 + dx,
        sy as i64 + dy,
        &snapshot,
        clear_source,
    );
}

/// Write a snapshotted region to `(tx, ty)` (possibly clipped or entirely
/// off-grid). With `clear_source` the source is cleared *before* the
/// destination is written from the snapshot, so an overlapping shift still
/// leaves the original content at the destination.
#[allow(clippy::too_many_arguments)] // private helper; the shape is the data
fn apply_region_at(
    grid: &mut Grid,
    sx: usize,
    sy: usize,
    x1: usize,
    y1: usize,
    tx: i64,
    ty: i64,
    snapshot: &[bool],
    clear_source: bool,
) {
    // Clear the source BEFORE writing the destination: the snapshot is
    // already taken, so overlap must end up holding the original content.
    if clear_source {
        apply_clear(grid, sx, sy, x1, y1);
    }
    // Signed clipping: the destination rect is
    // [tx, tx + (x1 - sx)) × [ty, ty + (y1 - sy)); only its on-grid part is
    // written, with snapshot indices derived from the unclipped offset.
    // A fully off-grid destination degenerates to an empty write (plus the
    // clear above), which is still a valid candidate mutation.
    let w = grid.width as i64;
    let h = grid.height as i64;
    let dx0 = tx.max(0);
    let dy0 = ty.max(0);
    let dx1 = (tx + (x1 - sx) as i64).min(w);
    let dy1 = (ty + (y1 - sy) as i64).min(h);
    if dx0 >= dx1 || dy0 >= dy1 {
        return;
    }
    for y in dy0..dy1 {
        for x in dx0..dx1 {
            let i = ((y - ty) as usize) * (x1 - sx) + ((x - tx) as usize);
            grid.set(x as u8, y as u8, snapshot[i]);
        }
    }
}

fn apply_clear(grid: &mut Grid, x0: usize, y0: usize, x1: usize, y1: usize) {
    for y in y0..y1 {
        for x in x0..x1 {
            grid.set(x as u8, y as u8, false);
        }
    }
}

fn apply_row_swap(grid: &mut Grid, r1: usize, r2: usize) {
    if r1 != r2 && r1 < grid.rows.len() && r2 < grid.rows.len() {
        grid.rows.swap(r1, r2);
    }
}

/// Copy a band of rows from `partner` into `grid` (uniform row crossover).
fn apply_row_crossover(grid: &mut Grid, partner: &Grid, r0: usize, band: usize) {
    for k in 0..band {
        let r = r0 + k;
        if r < grid.rows.len() && r < partner.rows.len() {
            grid.rows[r] = partner.rows[r];
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn cfg(seed: u64, iterations: u32, population: u16, donor_count: u16) -> TrainConfig {
        TrainConfig {
            seed,
            iterations,
            population,
            donor_count,
            atlas_width: 32,
            atlas_height: 32,
            workers: 0,
        }
    }

    /// A small deterministic glyph set with a shared top half (so half-based
    /// donor ranking has signal) and varied bottoms.
    fn structured_glyphs() -> Vec<[u8; 8]> {
        let shared_top = [0b11110000u8, 0b10010000, 0b10010000, 0b11110000];
        let mut out = Vec::new();
        for k in 0u8..12 {
            let mut g = [0u8; 8];
            g[..4].copy_from_slice(&shared_top);
            g[4] = 0b00010000u8 << (k % 4);
            g[5] = 0b00100100u8.rotate_left((k % 7) as u32);
            g[6] = 0b01000010u8.rotate_left((k % 5) as u32);
            g[7] = if k % 3 == 0 { 0b00011000 } else { 0 };
            out.push(g);
        }
        out
    }

    fn floor_size(glyphs: &[[u8; 8]]) -> usize {
        PartsFont::encode(glyphs, PartsConfig::default()).encoded_size()
    }

    fn atlas_rows(atlas: &TrainedAtlas) -> Vec<u64> {
        // `.to_vec()` works whether `rows()` returns a slice, a Vec, or an
        // array, keeping this test robust to the exact contract shape.
        atlas.rows().to_vec()
    }

    fn fingerprint(outcome: &TrainOutcome) -> (usize, Vec<u64>, u32, u32, String) {
        (
            outcome.font.encoded_size(),
            atlas_rows(&outcome.atlas),
            outcome.evaluations,
            outcome.accepted,
            format!("{:?}", outcome.font),
        )
    }

    // -- PRNG known vectors --------------------------------------------------

    #[test]
    fn xorshift64star_known_vectors() {
        // Generated with an independent reference implementation.
        let mut r = Rng::from_seed(42);
        assert_eq!(r.next_u64(), 5588962077993299536);
        assert_eq!(r.next_u64(), 12416808691382839878);
        assert_eq!(r.next_u64(), 7833408225198635117);
        assert_eq!(r.next_u64(), 6274640398920762027);

        let mut r = Rng::from_seed(1);
        assert_eq!(r.next_u64(), 0x56b2b122e9483038);
        assert_eq!(r.next_u64(), 0xbffab238424d3a95);
        assert_eq!(r.next_u64(), 0x7fb338715ebc2cde);

        // A zero seed aliases the golden-ratio constant.
        let mut r = Rng::from_seed(0);
        assert_eq!(r.next_u64(), 0x87d6e3d2afc200ac);
        let mut r = Rng::from_seed(RNG_GOLDEN);
        assert_eq!(r.next_u64(), 0x87d6e3d2afc200ac);

        // Bounded draws are deterministic too.
        let mut r = Rng::from_seed(42);
        let draws: Vec<u64> = (0..8).map(|_| r.below(5)).collect();
        assert_eq!(draws, vec![1, 3, 2, 2, 0, 3, 3, 1]);
        let mut r = Rng::from_seed(42);
        let draws: Vec<u64> = (0..8).map(|_| r.below(64)).collect();
        assert_eq!(draws, vec![16, 6, 45, 43, 22, 33, 54, 4]);
    }

    #[test]
    fn below_stays_in_range() {
        let mut r = Rng::from_seed(7);
        for n in 1u64..=33 {
            for _ in 0..500 {
                assert!(r.below(n) < n);
            }
        }
        assert_eq!(r.below(0), 0);
    }

    // -- donor ranking and ties ----------------------------------------------

    #[test]
    fn donor_ranking_prefers_repeated_halves_and_breaks_ties() {
        // g_pop's top half is shared by four glyphs; g_rare shares nothing.
        let g_pop = [0b11110000u8, 0b11110000, 0b11110000, 0b11110000, 1, 0, 0, 0];
        let g_rare = [
            0b00000001u8,
            0b00000010,
            0b00000100,
            0b00001000,
            0,
            0,
            0,
            0b11111111,
        ];
        let g_twin = g_pop; // exact duplicate: tie broken by glyph bytes then index
        let glyphs = vec![g_rare, g_pop, g_twin];
        let order = donor_order(&glyphs);
        // Both pop twins share the same repeated top half; rare shares nothing.
        assert_eq!(order.len(), 3);
        assert_eq!(order[2], 0, "unique-half glyph ranks last");
        let mut first_two = [order[0], order[1]];
        first_two.sort_unstable();
        assert_eq!(first_two, [1, 2], "duplicates tie-break by ascending index");
    }

    // -- grid bounds and mutation correctness ---------------------------------

    #[test]
    fn grid_get_set_respects_bounds() {
        let mut grid = Grid::blank(16, 16, RowBits::PackedMsb64);
        grid.set(0, 0, true);
        grid.set(15, 15, true);
        assert!(grid.get(0, 0));
        assert!(grid.get(15, 15));
        assert!(!grid.get(1, 0));
        // Out-of-range reads are false, writes are no-ops.
        assert!(!grid.get(16, 0));
        assert!(!grid.get(0, 16));
        grid.set(16, 0, true);
        grid.set(0, 16, true);
        // Pixel (15, 15) lives in row 15, bit 63 - 15 = 48.
        assert_eq!(
            grid.rows,
            vec![
                1u64 << 63,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                1 << 48
            ]
        );
    }

    #[test]
    fn grid_set_cell_glyph_matches_row_bytes() {
        let mut grid = Grid::blank(16, 8, RowBits::PackedMsb64);
        let glyph = [0b10101010u8, 0, 0b01010101, 0, 0, 0, 0, 0b11111111];
        grid.set_cell_glyph(0, 0, &glyph);
        grid.set_cell_glyph(1, 0, &glyph);
        // Grid is 16 px wide: two stamped cells, upper bits beyond width 0.
        // (PackedMsb64 is pinned above; pixel-level round-trips through the
        // atlas API are covered by `bit_order_probe_succeeds`.)
        assert_eq!(grid.rows[0], 0xAAAA_000000000000);
        assert_eq!(grid.rows[2], 0x5555_000000000000);
        assert_eq!(grid.rows[7], 0xFFFF_000000000000);
    }

    #[test]
    fn flip_group_inverts_exactly_a_small_group() {
        let mut grid = Grid::blank(32, 32, RowBits::PackedMsb64);
        for y in 0..32u8 {
            for x in 0..32u8 {
                let ink = ((x as usize) * 7 + (y as usize) * 13) % 3;
                grid.set(x, y, ink == 0);
            }
        }
        let mut rng = Rng::from_seed(99);
        for _ in 0..50 {
            let fw = (1 + rng.below(MUT_FLIP_MAX as u64)) as usize;
            let fh = (1 + rng.below(MUT_FLIP_MAX as u64)) as usize;
            let x0 = rng.below(32) as usize;
            let y0 = rng.below(32) as usize;
            let parent = grid.clone(); // fresh parent for every single flip
            apply_flip(&mut grid, x0, y0, fw, fh);
            let x1 = (x0 + fw).min(32);
            let y1 = (y0 + fh).min(32);
            let mut changed = 0usize;
            for y in 0..32usize {
                for x in 0..32usize {
                    let before = parent.get(x as u8, y as u8);
                    let after = grid.get(x as u8, y as u8);
                    if before != after {
                        changed += 1;
                        assert!(
                            x >= x0 && x < x1 && y >= y0 && y < y1,
                            "flip touched pixel outside its group"
                        );
                    }
                    assert_eq!(after, before != (x >= x0 && x < x1 && y >= y0 && y < y1));
                }
            }
            assert!(changed >= 1 && changed <= MUT_FLIP_MAX as usize * MUT_FLIP_MAX as usize);
        }
    }

    #[test]
    fn region_copy_and_shift_have_snapshot_semantics() {
        let mut grid = Grid::blank(32, 32, RowBits::PackedMsb64);
        for y in 0..32u8 {
            for x in 0..32u8 {
                grid.set(x, y, (x ^ y) % 2 == 0);
            }
        }
        let (sx, sy, rw, rh) = (4usize, 4usize, 4usize, 4usize);
        let (x1, y1) = (sx + rw, sy + rh);
        let mut snapshot = Vec::with_capacity(rw * rh);
        for y in sy..y1 {
            for x in sx..x1 {
                snapshot.push(grid.get(x as u8, y as u8));
            }
        }
        // Non-overlapping copy.
        let (tx, ty) = (10usize, 12usize);
        let mut child = grid.clone();
        apply_region_at(
            &mut child, sx, sy, x1, y1, tx as i64, ty as i64, &snapshot, false,
        );
        for y in 0..rh {
            for x in 0..rw {
                let v = grid.get((sx + x) as u8, (sy + y) as u8);
                assert_eq!(child.get((tx + x) as u8, (ty + y) as u8), v);
                assert_eq!(
                    child.get((sx + x) as u8, (sy + y) as u8),
                    v,
                    "copy keeps source"
                );
            }
        }
        // Overlapping copy: dest must equal the ORIGINAL source snapshot.
        let mut child = grid.clone();
        apply_region_at(&mut child, sx, sy, x1, y1, 5, 6, &snapshot, false);
        for y in 0..rh {
            for x in 0..rw {
                let v = grid.get((sx + x) as u8, (sy + y) as u8);
                assert_eq!(child.get((5 + x) as u8, (6 + y) as u8), v);
            }
        }
        // Shift clears the source (except where the destination overwrites
        // it) while the destination keeps the original snapshot content.
        let mut child = grid.clone();
        apply_region_at(&mut child, sx, sy, x1, y1, 5, 6, &snapshot, true);
        for y in 0..rh {
            for x in 0..rw {
                assert_eq!(
                    child.get((5 + x) as u8, (6 + y) as u8),
                    grid.get((sx + x) as u8, (sy + y) as u8),
                    "destination must hold the original snapshot"
                );
                // Source pixel (sx+x, sy+y) is overwritten by the destination
                // exactly when it lies inside the dest rect [5..9) x [6..10).
                if x >= 1 && y >= 2 {
                    assert_eq!(
                        child.get((sx + x) as u8, (sy + y) as u8),
                        grid.get((sx + x - 1) as u8, (sy + y - 2) as u8),
                        "overwritten source pixel must hold the shifted-in content"
                    );
                } else {
                    assert!(!child.get((sx + x) as u8, (sy + y) as u8));
                }
            }
        }
        // Clipped destination near the right edge: only the visible prefix
        // of each snapshot row is written, rows still land in order.
        let mut child = Grid::blank(8, 8, RowBits::PackedMsb64);
        let snap: Vec<bool> = (0..9).map(|i| i % 2 == 0).collect(); // 3x3 block
        apply_region_at(&mut child, 0, 0, 3, 3, 6, 4, &snap, false);
        for y in 4..7usize {
            for x in 6..8usize {
                let expected = snap[(y - 4) * 3 + (x - 6)];
                assert_eq!(child.get(x as u8, y as u8), expected);
            }
        }
        // Row 4 pixels x=6,7 hold snapshot items 0,1 (true,false).
        assert!(child.get(6, 4));
        assert!(!child.get(7, 4));
        // Partially off-grid destination with clear_source (left overlap:
        // tx = -3 writes the destination's visible column 0 from snapshot
        // items 3, 7, 11, 15) — the source is cleared first, then the visible
        // part of the destination holds the original snapshot content.
        let mut child = grid.clone();
        apply_region_at(&mut child, sx, sy, x1, y1, -3, 6, &snapshot, true);
        for y in sy..y1 {
            for x in sx..x1 {
                assert!(!child.get(x as u8, y as u8));
            }
        }
        for (j, y) in (6..10usize).enumerate() {
            // Snapshot row j is [4j], items 4j+0..4j+3; only item 4j+3 (the
            // fourth column) maps to on-grid column 0.
            assert_eq!(
                child.get(0, y as u8),
                snapshot[j * 4 + 3],
                "left-overlap destination column 0 holds snapshot column 3"
            );
        }
        for y in 0..32usize {
            for x in 1..32usize {
                let in_src = x >= sx && x < x1 && y >= sy && y < y1;
                let in_dest = x == 0 && (6..10).contains(&y);
                if !in_src && !in_dest {
                    assert_eq!(child.get(x as u8, y as u8), grid.get(x as u8, y as u8));
                }
            }
        }
        // The seeded wrapper never panics and only produces valid grids.
        let mut rng = Rng::from_seed(5);
        for _ in 0..200 {
            let child = mutate(&mut rng, &grid, &grid);
            assert_eq!(child.width, grid.width);
            assert_eq!(child.height, grid.height);
            assert_eq!(child.rows.len(), grid.rows.len());
        }
    }

    /// Signed destination clipping: partially overlapping destinations write
    /// exactly the visible part of the snapshot (left, top, and corner
    /// overlaps), and clear_source keeps snapshot semantics.
    #[test]
    fn region_destinations_clip_signed_at_grid_edges() {
        let snap: Vec<bool> = (0..9).map(|i| i % 2 == 0).collect(); // 3x3: [T,F,T,F,T,F,T,F,T]

        // Left overlap: destination columns -1..2 → visible columns 0..2
        // (snapshot columns 1..3); row-major 3x3 snapshot per output row:
        // row 2 holds items 1,2 (F,T), row 3 items 4,5 (F,F), row 4 items
        // 7,8 (F,T).
        let mut child = Grid::blank(8, 8, RowBits::PackedMsb64);
        apply_region_at(&mut child, 0, 0, 3, 3, -1, 2, &snap, false);
        assert!(!child.get(0, 2)); // item 1
        assert!(child.get(1, 2)); // item 2
        assert!(child.get(0, 3)); // item 4
        assert!(!child.get(1, 3)); // item 5
        assert!(!child.get(0, 4)); // item 7
        assert!(child.get(1, 4)); // item 8
        // Everything else untouched.
        for y in 0..8u8 {
            for x in 0..8u8 {
                if x < 2 && (2..5).contains(&y) {
                    continue;
                }
                assert!(!child.get(x, y), "pixel ({x},{y}) must stay blank");
            }
        }

        // Top overlap: destination rows -1..2 → visible rows 0..2; row 0
        // holds snapshot row 1 (items 3,4,5 = F,T,F), row 1 holds snapshot
        // row 2 (items 6,7,8 = T,F,T).
        let mut child = Grid::blank(8, 8, RowBits::PackedMsb64);
        apply_region_at(&mut child, 0, 0, 3, 3, 1, -1, &snap, false);
        assert!(!child.get(1, 0)); // item 3
        assert!(child.get(2, 0)); // item 4
        assert!(!child.get(3, 0)); // item 5
        assert!(child.get(1, 1)); // item 6
        assert!(!child.get(2, 1)); // item 7
        assert!(child.get(3, 1)); // item 8
        for y in 0..8u8 {
            for x in 0..8u8 {
                if (1..4).contains(&x) && y < 2 {
                    continue;
                }
                assert!(!child.get(x, y), "pixel ({x},{y}) must stay blank");
            }
        }

        // Corner overlap (left+top): visible 2×2 block at (0,0) holds
        // snapshot items 4,5,7,8 (T,F,F,T).
        let mut child = Grid::blank(8, 8, RowBits::PackedMsb64);
        apply_region_at(&mut child, 0, 0, 3, 3, -1, -1, &snap, false);
        assert!(child.get(0, 0)); // item 4
        assert!(!child.get(1, 0)); // item 5
        assert!(!child.get(0, 1)); // item 7
        assert!(child.get(1, 1)); // item 8
        for y in 0..8u8 {
            for x in 0..8u8 {
                if x < 2 && y < 2 {
                    continue;
                }
                assert!(!child.get(x, y), "pixel ({x},{y}) must stay blank");
            }
        }

        // clear_source with a corner-overlapping destination: the source is
        // cleared first, then the visible 2×2 destination block is written
        // from the snapshot — visible (x,y) holds src_snap[(y+1)*3+(x+1)],
        // so source pixel (1,2)=true lands at grid (0,1) and every other
        // source pixel ends up cleared.
        let mut source = Grid::blank(8, 8, RowBits::PackedMsb64);
        source.set(0, 0, true);
        source.set(2, 0, true);
        source.set(1, 2, true);
        let src_snap: Vec<bool> = (0..9)
            .map(|i| {
                let (x, y) = (i % 3, i / 3);
                source.get(x as u8, y as u8)
            })
            .collect();
        let mut child = source.clone();
        apply_region_at(&mut child, 0, 0, 3, 3, -1, -1, &src_snap, true);
        assert!(!child.get(0, 0)); // src_snap[4] = source(1,1) = false
        assert!(!child.get(1, 0)); // src_snap[5] = source(2,1) = false
        assert!(child.get(0, 1), "snapshot preserves source(1,2) at (0,1)");
        assert!(!child.get(1, 1)); // src_snap[8] = source(2,2) = false
        for y in 0..8u8 {
            for x in 0..8u8 {
                if x == 0 && y == 1 {
                    continue;
                }
                assert!(!child.get(x, y), "pixel ({x},{y}) must end up blank");
            }
        }
    }

    #[test]
    fn row_swap_and_crossover_move_whole_rows() {
        let mut grid = Grid::blank(16, 8, RowBits::PackedMsb64);
        for (y, row) in grid.rows.iter_mut().enumerate() {
            *row = 0xAA00 + y as u64;
        }
        let mut partner = Grid::blank(16, 8, RowBits::PackedMsb64);
        for (y, row) in partner.rows.iter_mut().enumerate() {
            *row = 0xBB00 + y as u64;
        }
        let mut child = grid.clone();
        apply_row_swap(&mut child, 1, 5);
        assert_eq!(child.rows[1], grid.rows[5]);
        assert_eq!(child.rows[5], grid.rows[1]);
        let mut sorted: Vec<u64> = child.rows.clone();
        sorted.sort_unstable();
        let mut expect: Vec<u64> = grid.rows.clone();
        expect.sort_unstable();
        assert_eq!(sorted, expect, "row swap preserves the row multiset");
        // Same-row swap is a no-op.
        let mut child = grid.clone();
        apply_row_swap(&mut child, 3, 3);
        assert_eq!(child.rows, grid.rows);

        let mut child = grid.clone();
        apply_row_crossover(&mut child, &partner, 2, 3);
        for y in 0..8usize {
            let expected = if (2..5).contains(&y) {
                partner.rows[y]
            } else {
                grid.rows[y]
            };
            assert_eq!(child.rows[y], expected);
        }
    }

    // -- end-to-end trainer behaviour -----------------------------------------

    #[test]
    fn same_seed_reproduces_identical_output() {
        let glyphs = structured_glyphs();
        let config = cfg(1234, 24, 8, 4);
        let a = train(&glyphs, config, PartsConfig::default()).unwrap();
        let b = train(&glyphs, config, PartsConfig::default()).unwrap();
        assert_eq!(fingerprint(&a), fingerprint(&b));
    }

    #[test]
    fn different_seed_still_exact() {
        let glyphs = structured_glyphs();
        let floor = floor_size(&glyphs);
        for seed in [1u64, 2] {
            let outcome = train(&glyphs, cfg(seed, 16, 4, 4), PartsConfig::default()).unwrap();
            let size = outcome.font.encoded_size();
            assert!(size <= floor, "seed {seed}: {size} > floor {floor}");
            if size < floor {
                // The returned font must be exactly what its atlas encodes to.
                let reencoded =
                    PartsFont::encode_with_atlas(&glyphs, &outcome.atlas, PartsConfig::default())
                        .unwrap();
                assert_eq!(reencoded.encoded_size(), size);
            }
        }
    }

    #[test]
    fn zero_iterations_returns_floor() {
        let glyphs = structured_glyphs();
        let floor = floor_size(&glyphs);
        let outcome = train(&glyphs, cfg(9, 0, 4, 4), PartsConfig::default()).unwrap();
        assert_eq!(outcome.evaluations, 0);
        assert_eq!(outcome.accepted, 0);
        assert_eq!(outcome.font.encoded_size(), floor);
        let width = outcome.atlas.width();
        let height = outcome.atlas.height();
        for y in 0..height {
            for x in 0..width {
                assert!(!outcome.atlas.pixel(x, y), "fallback atlas must be blank");
            }
        }
    }

    #[test]
    fn config_clamping_matches_explicit_bounds() {
        let glyphs: Vec<[u8; 8]> = Vec::new(); // cheapest exact evaluations
        // Iterations clamp (small population keeps this quick).
        let clamped = cfg(3, u32::MAX, 2, 2);
        let explicit = cfg(3, MAX_ITERATIONS, 2, 2);
        assert_eq!(
            fingerprint(&train(&glyphs, clamped, PartsConfig::default()).unwrap()),
            fingerprint(&train(&glyphs, explicit, PartsConfig::default()).unwrap())
        );
        // Population clamp.
        let clamped = cfg(4, 16, u16::MAX, 2);
        let explicit = cfg(4, 16, MAX_POPULATION, 2);
        assert_eq!(
            fingerprint(&train(&glyphs, clamped, PartsConfig::default()).unwrap()),
            fingerprint(&train(&glyphs, explicit, PartsConfig::default()).unwrap())
        );
        // Dimension clamps (zero iterations keeps this cheap).
        let weird = TrainConfig {
            seed: 5,
            iterations: 0,
            population: 0,
            donor_count: 0,
            atlas_width: 0,
            atlas_height: u8::MAX,
            workers: 0,
        };
        let explicit = TrainConfig {
            atlas_width: MIN_ATLAS_DIM,  // 0 clamps up to the minimum
            atlas_height: MAX_ATLAS_DIM, // u8::MAX clamps down to the maximum
            ..weird
        };
        let a = train(&glyphs, weird, PartsConfig::default()).unwrap();
        let b = train(&glyphs, explicit, PartsConfig::default()).unwrap();
        assert_eq!(fingerprint(&a), fingerprint(&b));
        assert_eq!(a.atlas.width(), MIN_ATLAS_DIM);
        assert_eq!(a.atlas.height(), MAX_ATLAS_DIM);
        // Donor clamp (needs real glyphs to rank).
        let glyphs = structured_glyphs();
        let clamped = cfg(6, 8, 4, u16::MAX);
        let explicit = cfg(6, 8, 4, MAX_DONORS);
        assert_eq!(
            fingerprint(&train(&glyphs, clamped, PartsConfig::default()).unwrap()),
            fingerprint(&train(&glyphs, explicit, PartsConfig::default()).unwrap())
        );
    }

    #[test]
    fn empty_blank_and_structured_glyphs_train() {
        // Empty font.
        let empty: Vec<[u8; 8]> = Vec::new();
        let outcome = train(&empty, cfg(1, 8, 4, 4), PartsConfig::default()).unwrap();
        assert!(outcome.font.encoded_size() <= floor_size(&empty));
        // All-blank glyphs.
        let blank = vec![[0u8; 8]; 3];
        let outcome = train(&blank, cfg(2, 8, 4, 4), PartsConfig::default()).unwrap();
        assert!(outcome.font.encoded_size() <= floor_size(&blank));
        // Two structured glyphs sharing rows.
        let pair = vec![
            [
                0b11110000u8,
                0b10010000,
                0b10010000,
                0b11110000,
                0,
                0,
                0,
                0b00011000
            ];
            2
        ];
        let outcome = train(&pair, cfg(3, 8, 4, 2), PartsConfig::default()).unwrap();
        assert!(outcome.font.encoded_size() <= floor_size(&pair));
    }

    #[test]
    fn result_never_worse_than_floor() {
        let glyphs = structured_glyphs();
        let floor = floor_size(&glyphs);
        let configs = [
            cfg(11, 1, 1, 1),
            cfg(12, 8, 1, 64),
            cfg(13, 8, 256, 1),
            TrainConfig {
                atlas_width: 8,
                atlas_height: 8,
                ..cfg(14, 16, 4, 4)
            },
            TrainConfig {
                atlas_width: 64,
                atlas_height: 64,
                ..cfg(15, 40, 16, 8)
            },
        ];
        for config in configs {
            let outcome = train(&glyphs, config, PartsConfig::default()).unwrap();
            assert!(
                outcome.font.encoded_size() <= floor,
                "config {config:?}: {} > floor {floor}",
                outcome.font.encoded_size()
            );
            if outcome.font.encoded_size() < floor {
                let reencoded =
                    PartsFont::encode_with_atlas(&glyphs, &outcome.atlas, PartsConfig::default())
                        .unwrap();
                assert_eq!(reencoded.encoded_size(), outcome.font.encoded_size());
            }
        }
    }

    /// The trainer must drive its per-evaluation work through the
    /// candidate-only API: the test-only counter proves a full train run
    /// never builds the floor inside `encode_with_atlas` (the trainer's own
    /// once-per-run floor comes from `PartsFont::encode` instead).
    #[test]
    fn train_never_enters_the_in_encoder_floor_path() {
        crate::parts::reset_floor_path_calls_for_test();
        let glyphs = structured_glyphs();
        let outcome = train(&glyphs, cfg(21, 12, 4, 4), PartsConfig::default()).unwrap();
        assert_eq!(
            crate::parts::floor_path_calls_for_test(),
            0,
            "train must not call the floor-guarded encode_with_atlas path"
        );
        assert!(
            outcome.evaluations >= 1,
            "run must have evaluated candidates"
        );
        assert!(outcome.font.encoded_size() <= floor_size(&glyphs));

        // The counter itself works: the guarded wrapper bumps it exactly
        // once per call on this thread.
        crate::parts::reset_floor_path_calls_for_test();
        let atlas = outcome.atlas.clone();
        let _ = PartsFont::encode_with_atlas(&glyphs, &atlas, PartsConfig::default()).unwrap();
        assert_eq!(crate::parts::floor_path_calls_for_test(), 1);
        let _ = PartsFont::encode_atlas_candidate(&glyphs, &atlas, PartsConfig::default()).unwrap();
        assert_eq!(
            crate::parts::floor_path_calls_for_test(),
            1,
            "candidate-only must not bump the floor counter"
        );
    }

    /// Per-candidate equivalence with the pre-hoist objective: the
    /// candidate-only evaluation plus the hoisted floor reproduce exactly
    /// what `encode_with_atlas` used to return per candidate — same size
    /// (clamped to the floor) and, wherever the result could flow into the
    /// returned best font, the same font bytes.
    #[test]
    fn candidate_evaluation_matches_the_with_atlas_objective() {
        let glyphs = structured_glyphs();
        let parts_config = PartsConfig::default();
        let floor_font = PartsFont::encode(&glyphs, parts_config);
        let floor_size = floor_font.encoded_size();

        // Candidate grids: the trainer's initials plus seeded mutations.
        let bits = RowBits::probe().unwrap();
        let order = donor_order(&glyphs);
        let mut grids = initial_grids(&glyphs, &order, clamp_config(cfg(1, 4, 2, 4)), bits);
        let mut rng = Rng::from_seed(77);
        for _ in 0..6 {
            let a = rng.below(grids.len() as u64) as usize;
            let b = rng.below(grids.len() as u64) as usize;
            grids.push(mutate(&mut rng, &grids[a], &grids[b]));
        }

        let mut saw_floor_win = false;
        let mut saw_candidate_win = false;
        for grid in &grids {
            let atlas = grid.to_atlas().unwrap();
            let candidate =
                PartsFont::encode_atlas_candidate(&glyphs, &atlas, parts_config).unwrap();
            let candidate_size = candidate.encoded_size();
            let old = PartsFont::encode_with_atlas(&glyphs, &atlas, parts_config).unwrap();
            let (font, size) = evaluate(&glyphs, grid, parts_config).unwrap();
            // evaluate() reports the raw candidate size, un-clamped; the
            // floor decision belongs to the selection phase, which reproduces
            // the old objective exactly: old = min(candidate, floor).
            assert_eq!(size, candidate_size);
            assert_eq!(old.encoded_size(), candidate_size.min(floor_size));
            if floor_size < candidate_size {
                // Old objective returned the floor font here; the trainer's
                // selection phase skips this candidate (raw size above the
                // floor), so the candidate-only font differing from `old` is
                // behavior-neutral.
                saw_floor_win = true;
                assert_eq!(old.to_bytes(), floor_font.to_bytes());
                assert!(size > floor_size);
            } else {
                // At or below the floor (ties included) the old objective
                // returned the trained font itself — exactly what the
                // trainer can win with.
                saw_candidate_win = true;
                assert_eq!(old.to_bytes(), candidate.to_bytes());
                assert_eq!(font.to_bytes(), candidate.to_bytes());
            }
        }
        assert!(saw_floor_win || saw_candidate_win);
    }

    /// Pins the trainer behavior on the structured glyph set: evaluation and
    /// acceptance counters and output bytes must stay exactly what the
    /// current island algorithm produces. (All three scenarios legitimately
    /// fall back to the floor here — the counters still pin every archive
    /// admission and exact-evaluation decision along the way.)
    ///
    /// Re-pinned when the trainer was redesigned into the parallel island
    /// search (archive admissions instead of per-iteration exact moves) and
    /// again after the audit fixes that (a) let every island's generation
    /// slice contribute admissions and fire migrations, (b) included the
    /// rightmost proxy window: `evaluations` counts exact candidate
    /// evaluations (deduplicated non-blank island initials plus novel
    /// finalists) and `accepted` counts finalist-archive admissions.
    #[test]
    fn trainer_fingerprints_pinned_to_multifidelity_behavior() {
        let glyphs = structured_glyphs();
        for (seed, iters, pop, donors, evals, accepted, size, fnv) in [
            (
                1234u64,
                24u32,
                8u16,
                4u16,
                26u32,
                28u32,
                984usize,
                0xcd41_6030_ab69_2d34u64,
            ),
            (7, 16, 4, 8, 24, 11, 984, 0xcd41_6030_ab69_2d34),
            (99, 40, 16, 6, 26, 37, 984, 0xcd41_6030_ab69_2d34),
        ] {
            let outcome = train(
                &glyphs,
                cfg(seed, iters, pop, donors),
                PartsConfig::default(),
            )
            .unwrap();
            let bytes = outcome.font.to_bytes();
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in &bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            println!(
                "({}, {}, {}, {}) => evals {}, accepted {}, size {}, fnv {:#x}",
                seed,
                iters,
                pop,
                donors,
                outcome.evaluations,
                outcome.accepted,
                bytes.len(),
                h
            );
            assert_eq!(outcome.evaluations, evals, "seed {seed} evaluations");
            assert_eq!(outcome.accepted, accepted, "seed {seed} accepted");
            assert_eq!(bytes.len(), size, "seed {seed} size");
            assert_eq!(h, fnv, "seed {seed} font bytes");
        }
    }

    /// The exact-evaluation budget is hard-capped: deduplicated non-blank
    /// island initials plus the bounded finalist archive, regardless of how
    /// many proxy generations, individuals, or workers ran.
    #[test]
    fn exact_evaluations_are_capped() {
        let glyphs = structured_glyphs();
        // Many proxy generations over a large population: exact evaluations
        // must stay pinned at the cap, never scale with the proxy budget.
        let outcome = train(&glyphs, cfg(31, 256, 64, 8), PartsConfig::default()).unwrap();
        let cap = MAX_EXACT_CANDIDATES as u32;
        assert!(
            outcome.evaluations <= cap,
            "evaluations {} exceeded cap {cap}",
            outcome.evaluations
        );
        // Every distinct island initial is always exact-evaluated.
        assert!(
            outcome.evaluations >= (ISLANDS * (MAX_INITIAL_CANDIDATES - 1)) as u32,
            "evaluations {} below the island-initial floor",
            outcome.evaluations
        );
        assert!(
            outcome.accepted <= 256 * ISLANDS as u32,
            "accepted above the per-generation admission budget"
        );
        assert!(outcome.font.encoded_size() <= floor_size(&glyphs));

        // The pinned default-proxy-budget counter on this fixture (documents
        // the relationship between proxy budget and exact-eval budget).
        let outcome = train(&glyphs, cfg(42, 128, 16, 8), PartsConfig::default()).unwrap();
        assert!(outcome.evaluations <= cap);
        assert!(outcome.accepted <= 128 * ISLANDS as u32);
        assert!(outcome.font.encoded_size() <= floor_size(&glyphs));

        // One individual per island, one generation: at most the deduplicated
        // island initials plus one proposal per island.
        let outcome = train(&glyphs, cfg(5, 1, 1, 4), PartsConfig::default()).unwrap();
        assert!(outcome.evaluations <= MAX_EXACT_CANDIDATES as u32);
        assert!(outcome.font.encoded_size() <= floor_size(&glyphs));
    }

    /// Unit-pins the niche-stratified finalist archive contract: bounded
    /// per-niche capacity, pairwise distinct grids across the whole archive,
    /// deterministic (score desc, rows asc) ordering, niche-separated
    /// competition, and the niche classification itself.
    #[test]
    fn finalist_archive_is_bounded_distinct_and_tie_broken() {
        let bits = RowBits::PackedMsb64;
        let grid_with = |seed_byte: u8| {
            let mut grid = Grid::blank(8, 8, bits);
            grid.rows[0] = (seed_byte as u64) << 56;
            grid
        };
        let mut niches: Vec<Vec<Finalist>> = (0..NICHES).map(|_| Vec::new()).collect();

        // Blank scores niche 0; the 1-bit grids score the same shallow/low
        // density niche, so they compete against each other.
        assert_eq!(niche_of(&grid_with(0)), 0);
        assert_eq!(niche_of(&grid_with(1)), niche_of(&grid_with(2)));
        // A deep, dense grid lands in a different niche than a shallow,
        // sparse one.
        let mut deep_dense = Grid::blank(8, 16, bits);
        for row in deep_dense.rows.iter_mut() {
            *row = u64::MAX;
        }
        let mut shallow_sparse = Grid::blank(8, 16, bits);
        shallow_sparse.rows[0] = 1 << 63;
        assert_ne!(niche_of(&deep_dense), niche_of(&shallow_sparse));

        // Empty niche admits anything; two fit, the third evicts the worst.
        assert!(admit_finalist(&mut niches, grid_with(0), -10));
        assert!(admit_finalist(&mut niches, grid_with(1), 5));
        assert_eq!(niches_accepted(&niches), 2);
        assert!(admit_finalist(&mut niches, grid_with(2), 5));
        assert_eq!(niches_accepted(&niches), 2, "niche cap holds");
        // Sorted by (score desc, rows asc) within the niche; ties by rows.
        let niche0: Vec<(i64, u8)> = niches[0]
            .iter()
            .map(|f| (f.score, (f.grid.rows[0] >> 56) as u8))
            .collect();
        assert_eq!(niche0, vec![(5, 1), (5, 2)]);

        // Duplicates (same rows, any niche) are never admitted.
        assert!(!admit_finalist(&mut niches, grid_with(1), 100));

        // The niche is full (FINALISTS_PER_NICHE = 2): a worse proposal in
        // the same niche is rejected ...
        assert!(!admit_finalist(&mut niches, grid_with(4), 0));
        // ... an equal-score proposal with lex-larger rows is rejected ...
        assert!(!admit_finalist(&mut niches, grid_with(9), 5));
        // ... and an equal-score proposal with lex-smaller rows replaces the
        // niche's worst entry.
        assert!(admit_finalist(&mut niches, grid_with(0), 5));
        assert_eq!(niches_accepted(&niches), 2);
        let scores: Vec<i64> = niches[0].iter().map(|f| f.score).collect();
        assert_eq!(scores, vec![5, 5]);
        let rows_in_niche: Vec<u8> = niches[0]
            .iter()
            .map(|f| (f.grid.rows[0] >> 56) as u8)
            .collect();
        assert_eq!(
            rows_in_niche,
            vec![0, 1],
            "lex-smaller tie-break winner first"
        );

        // A structurally different candidate (different niche) enters its
        // own niche without disturbing the first.
        assert!(admit_finalist(&mut niches, deep_dense, 1));
        assert_eq!(niches_accepted(&niches), 3);
    }

    /// Population diversity and scheduling independence: the same logical
    /// run with different worker counts (and therefore different proposal
    /// evaluation order) must produce byte-identical outcomes, and islands
    /// must actually carry distinct donor layouts.
    #[test]
    fn worker_counts_and_islands_are_byte_identical() {
        let glyphs = structured_glyphs();
        // Non-divisor worker counts; large enough to exercise migration and
        // batch boundaries (128 generations contain 16 migration boundaries).
        let make = |workers: u16, seed: u64| TrainConfig {
            seed,
            iterations: 24,
            population: 8,
            donor_count: 4,
            atlas_width: 32,
            atlas_height: 32,
            workers,
        };
        let baseline = train(&glyphs, make(1, 42), PartsConfig::default()).unwrap();
        let fingerprint = |o: &TrainOutcome| {
            (
                o.font.to_bytes(),
                atlas_rows(&o.atlas),
                o.evaluations,
                o.accepted,
            )
        };
        let base = fingerprint(&baseline);
        for workers in [0u16, 2, 3, 7, u16::MAX] {
            let outcome = train(&glyphs, make(workers, 42), PartsConfig::default()).unwrap();
            assert_eq!(
                fingerprint(&outcome),
                base,
                "worker count {workers} must not change the outcome"
            );
        }

        // Island donor layouts are pairwise distinct on a realistic donor
        // list, so islands do not start as replicated hill-climbs.
        let order = donor_order(&glyphs);
        let layouts: Vec<Vec<usize>> = (0..ISLANDS)
            .map(|i| island_donor_order(&order, i))
            .collect();
        for (i, layout) in layouts.iter().enumerate() {
            assert_eq!(layout.len(), order.len(), "layout {i} preserves length");
            let mut sorted = layout.clone();
            sorted.sort_unstable();
            let mut expect = order.clone();
            expect.sort_unstable();
            assert_eq!(sorted, expect, "layout {i} is a permutation");
        }
        for i in 0..layouts.len() {
            for j in (i + 1)..layouts.len() {
                assert_ne!(layouts[i], layouts[j], "layouts {i} and {j} coincide");
            }
        }

        // Derived seeds are stable, pairwise distinct for distinct logical
        // candidates, and asymmetric across fields.
        assert_eq!(derive_seed(7, 1, 2, 3), derive_seed(7, 1, 2, 3));
        let mut seen = std::collections::HashSet::new();
        for seed in [0u64, 1, 42] {
            for generation in [0u64, 1, 17, 4096] {
                for island in 0..(ISLANDS as u64) {
                    for slot in 0..64u64 {
                        assert!(seen.insert(derive_seed(seed, generation, island, slot)));
                    }
                }
            }
        }
        assert_ne!(derive_seed(1, 2, 3, 4), derive_seed(1, 3, 2, 4));
        assert_ne!(derive_seed(1, 2, 3, 4), derive_seed(2, 2, 3, 4));
    }

    /// Migration and elitism fire at deterministic generation boundaries and
    /// the exploration is schedule-independent: exploring with one worker
    /// and with many yields identical archives and admission counts.
    #[test]
    fn island_boundaries_are_deterministic_under_any_schedule() {
        let glyphs = structured_glyphs();
        let bits = RowBits::probe().unwrap();
        let order = donor_order(&glyphs);
        let cfgc = clamp_config(cfg(42, 2 * MIGRATION_EVERY, 6, 4));
        let initials: Vec<Vec<Grid>> = (0..ISLANDS)
            .map(|i| initial_grids(&glyphs, &island_donor_order(&order, i), cfgc, bits))
            .collect();
        let (niches_1, accepted_1) = explore_islands::<Proxy>(&glyphs, &initials, cfgc, 42, 1);
        let (niches_w, accepted_w) = explore_islands::<Proxy>(&glyphs, &initials, cfgc, 42, 5);
        assert_eq!(accepted_1, accepted_w, "admission counts must match");
        assert_eq!(niches_1.len(), NICHES);
        for (a, b) in niches_1.iter().zip(&niches_w) {
            assert_eq!(a.len(), b.len());
            for (fa, fb) in a.iter().zip(b) {
                assert_eq!(fa.score, fb.score);
                assert_eq!(fa.grid.rows, fb.grid.rows);
            }
        }
        // Two migration boundaries occurred inside the run; exploration-level
        // state (archive contents + admission counter) is identical across
        // worker counts, which is the boundary-determinism contract.
        // (Novel admissions may legitimately be zero on a fixture where no
        // proposal beats the initial layouts.)
    }

    /// Focused regression for the island-slice bug: the generation-boundary
    /// reduce must consider every island's proposals (not only island 0's),
    /// so islands 1..=3 contribute archive candidates, and a migration
    /// boundary must actually perform the deterministic eligible migration.
    #[test]
    fn all_islands_contribute_finalists_and_migration_fires() {
        let bits = RowBits::PackedMsb64;
        let marker = |row: usize, col: usize| {
            let mut grid = Grid::blank(32, 32, bits);
            grid.set(col as u8, row as u8, true);
            grid
        };
        let blank32 = Grid::blank(32, 32, bits);

        // One individual per island. Fitness is crafted so island 3's
        // champion strictly improves every other island's worst slot, and
        // island 3's champion genome is a non-blank marker grid so an
        // eligible migration is observable (blank-to-blank moves are
        // guarded as no-ops).
        let fitness = [-5i64, -6, -7, 50];
        let donor_genome = marker(8, 3);
        let mut islands: Vec<Island> = (0..ISLANDS)
            .map(|i| Island {
                states: vec![if i == 3 {
                    marker(8, 3)
                } else {
                    Grid::blank(32, 32, bits)
                }],
                fitness: vec![fitness[i]],
            })
            .collect();
        let initial_rows = vec![vec![0u64; 32]];

        // One generation (base 0): island i's first proposal is a novel
        // marker grid, the rest are blank copies of the initial (must be
        // filtered by the novelty rule, never admitted).
        let per_island = 1 * PROPOSALS_PER_STATE;
        let per_gen = ISLANDS * per_island;
        let mut slots: Vec<Option<(i64, Grid)>> = (0..per_gen).map(|_| None).collect();
        // Niche placement: islands 0+3 → niche 0 (shallow sparse), islands
        // 1+2 → niche 4 (deep sparse); both niches fill without eviction.
        slots[0 * per_island] = Some((10, marker(0, 0)));
        slots[1 * per_island] = Some((20, marker(20, 1)));
        slots[2 * per_island] = Some((-5, marker(31, 2)));
        slots[3 * per_island] = Some((30, marker(8, 3)));
        for i in 0..ISLANDS {
            for k in 1..per_island {
                slots[i * per_island + k] = Some((0, blank32.clone()));
            }
        }

        let mut niches: Vec<Vec<Finalist>> = (0..NICHES).map(|_| Vec::new()).collect();
        let mut accepted = 0u32;
        apply_generation_boundary(
            &slots,
            0,
            &mut islands,
            &mut niches,
            &initial_rows,
            &mut accepted,
            MIGRATION_EVERY - 1, // boundary fires on this generation
        );

        // Every island contributed its best novel proposal to the archive.
        assert_eq!(accepted, 4, "one admission per island");
        for i in 0..ISLANDS {
            let rows = slots[i * per_island].as_ref().unwrap().1.rows.clone();
            assert!(
                niches
                    .iter()
                    .any(|niche| niche.iter().any(|f| f.grid.rows == rows)),
                "island {i}'s marker grid must be archived"
            );
        }
        // Blank duplicates were filtered, never admitted.
        assert!(
            !niches
                .iter()
                .any(|niche| niche.iter().any(|f| f.grid.rows == blank32.rows))
        );

        // Migration: island 3 (best island-wide proposal, score 30) is the
        // donor; its champion individual (fitness 50, the marker genome)
        // strictly improves the worse islands, so their single slots now
        // hold the champion genome and fitness.
        let champion_rows = donor_genome.rows.clone();
        for i in 0..3 {
            assert_eq!(
                islands[i].states[0].rows, champion_rows,
                "island {i} must receive the donor champion genome"
            );
            assert_eq!(
                islands[i].fitness[0], 50,
                "island {i} adopts champion fitness"
            );
        }
        assert_eq!(islands[3].fitness[0], 50, "donor is unchanged");
        assert_eq!(
            islands[3].states[0].rows, champion_rows,
            "donor genome unchanged"
        );
        let _ = fitness;
    }

    /// Regression for the proxy window-bounds bug: the scan must include the
    /// rightmost byte window (`x = w - 8`), so width-8 grids are no longer
    /// degenerate and demand hosted only at the right edge is counted.
    #[test]
    fn proxy_scans_inclusive_rightmost_window() {
        let glyphs = structured_glyphs(); // demand includes 0xF0 / 0x90 tops
        let mut proxy = Proxy::new(&glyphs);
        let bits = RowBits::PackedMsb64;

        // Width-8 grid hosting one demanded glyph: the single window is both
        // leftmost and rightmost; the score must not be the degenerate 0.
        let mut width8 = Grid::blank(8, 32, bits);
        width8.set_cell_glyph(0, 0, &glyphs[0]);
        let blank8 = Grid::blank(8, 32, bits);
        assert_eq!(proxy.score(&blank8), 0);
        assert_ne!(
            proxy.score(&width8),
            proxy.score(&blank8),
            "width-8 grids must not score as degenerate empty"
        );

        // Demand hosted only in the rightmost window of a 16-wide grid: the
        // old `0..(w - 8)` bound never scanned x = w - 8, so a stamp whose
        // only demanded windows sit at the right edge scored exactly 0.
        // Translation is not byte-symmetric (windows shift bytes), so the
        // two stamps are scored independently — both must be non-degenerate.
        let mut left = Grid::blank(16, 32, bits);
        left.set_cell_glyph(0, 0, &glyphs[0]);
        let mut right = Grid::blank(16, 32, bits);
        right.set_cell_glyph(1, 0, &glyphs[0]);
        assert_ne!(proxy.score(&left), 0);
        assert_ne!(proxy.score(&right), 0, "rightmost-window demand must count");
    }

    /// Equal-floor candidates never displace the deterministic floor: the
    /// winner selection admits only strict wins, so a no-strict-win run
    /// returns exactly the `PartsFont::encode` floor bytes with the blank
    /// fallback atlas (byte/atlas comparison, not just size).
    #[test]
    fn equal_floor_candidates_never_displace_the_floor() {
        let glyphs = structured_glyphs();
        let config = PartsConfig::default();
        let floor_font = PartsFont::encode(&glyphs, config);
        let floor_size = floor_font.encoded_size();
        let bits = RowBits::probe().unwrap();

        // Case 1: every candidate ties the floor exactly, some with huge
        // proxy scores — selection must return None so the caller falls back
        // to the real floor.
        let grid_a = {
            let mut g = Grid::blank(16, 16, bits);
            g.set(0, 0, true);
            g
        };
        let grid_b = {
            let mut g = Grid::blank(16, 16, bits);
            g.set(15, 15, true);
            g
        };
        let candidates = [(999i64, grid_a.clone()), (500, grid_b.clone())];
        let results: Vec<Option<(PartsFont, usize)>> = vec![
            Some((floor_font.clone(), floor_size)),
            Some((floor_font.clone(), floor_size)),
        ];
        assert!(
            select_best(&results, &candidates, floor_size).is_none(),
            "an exact floor tie must not produce a winner"
        );

        // Case 2: strict winners are ranked by (size, proxy, rows).
        let win_font = PartsFont::encode(&glyphs, config); // real font instance
        let candidates = [
            (10i64, grid_a.clone()),
            (999, grid_b.clone()), // same size, higher proxy → wins
        ];
        let results = vec![
            Some((win_font.clone(), floor_size - 10)),
            Some((win_font.clone(), floor_size - 10)),
        ];
        let best = select_best(&results, &candidates, floor_size).expect("strict win exists");
        assert_eq!(best.0, floor_size - 10);
        assert_eq!(best.1, 999, "higher proxy breaks the size tie");
        let candidates = [
            (999i64, grid_a.clone()),
            (999, grid_b.clone()), // grid_b's rows are lex-smaller → wins
        ];
        let best = select_best(&results, &candidates, floor_size).expect("strict win exists");
        assert_eq!(
            best.2.rows, grid_b.rows,
            "lex-smaller rows breaks the full tie"
        );
        assert_eq!(best.3.to_bytes(), win_font.to_bytes());

        // Case 3: rejected candidates (encoder errors) are never improvements.
        let results = vec![None, Some((win_font.clone(), floor_size - 5))];
        let candidates = [(1i64, grid_a.clone()), (2, grid_b.clone())];
        let best = select_best(&results, &candidates, floor_size).expect("strict win exists");
        assert_eq!(best.0, floor_size - 5);

        // End-to-end: on a font where every atlas candidate is strictly
        // larger than the floor (single blank glyph), the outcome is the
        // floor font's exact bytes with an all-blank atlas.
        let blank_glyphs = vec![[0u8; 8]];
        let outcome = train(&blank_glyphs, cfg(7, 8, 4, 4), config).unwrap();
        let expected_floor = PartsFont::encode(&blank_glyphs, config);
        assert_eq!(outcome.font.to_bytes(), expected_floor.to_bytes());
        assert!(
            outcome.atlas.rows().iter().all(|&row| row == 0),
            "fallback atlas must be blank"
        );
        assert!(outcome.font.encoded_size() <= expected_floor.encoded_size());
    }

    /// Cost-aware proxy validation fixture (v2): blank scores zero; hosting
    /// demanded bytes beats the same ink without demand; deeper identical
    /// content scores strictly lower; and on this fixture the proxy ordering
    /// agrees with the exact candidate sizes (pinned — if this fails after a
    /// proxy change, re-run the `#[ignore]`d real-font probes and revalidate
    /// on disjoint candidate sets before re-pinning).
    #[test]
    fn proxy_cost_aware_and_exact_agreeing_on_fixture() {
        let glyphs = structured_glyphs();
        let bits = RowBits::probe().unwrap();
        let mut proxy = Proxy::new(&glyphs);
        let blank = Grid::blank(32, 32, bits);
        assert_eq!(proxy.score(&blank), 0, "blank grid scores zero");

        // Determinism: scoring twice changes nothing.
        let mut stamped = blank.clone();
        stamped.set_cell_glyph(0, 0, &glyphs[0]);
        assert_eq!(proxy.score(&stamped), proxy.score(&stamped));

        // Identical content one cell row deeper: same supply and ink, but
        // eight more shipped atlas rows ⇒ strictly lower score.
        let mut deep = blank.clone();
        deep.set_cell_glyph(0, 1, &glyphs[0]);
        assert!(proxy.score(&stamped) > proxy.score(&deep));

        // The same footprint without any demanded bytes (0xFF appears in no
        // structured glyph): pure cost, no supply ⇒ strictly lower than the
        // demanded-byte stamp and negative overall.
        let mut undemanded = blank.clone();
        undemanded.set_cell_glyph(0, 0, &[0xFF; 8]);
        assert!(proxy.score(&stamped) > proxy.score(&undemanded));
        assert!(proxy.score(&undemanded) < 0);

        // Fixture-level finalist agreement (pinned). The archive's job is to
        // contain the best candidate in its top slots, so the best-scoring
        // grid in a candidate pool must be an exactly-minimal one. (Full
        // proxy-vs-exact rank validation on disjoint real-font candidate
        // sets lives in the `#[ignore]`d `probe_shipped_formula` test;
        // per-candidate inversions are known to exist — ρ ≈ 0.8, not 1.0.)
        let order = donor_order(&glyphs);
        let mut grids = initial_grids(&glyphs, &order, clamp_config(cfg(1, 4, 2, 4)), bits);
        let mut rng = Rng::from_seed(77);
        for _ in 0..6 {
            let a = rng.below(grids.len() as u64) as usize;
            let b = rng.below(grids.len() as u64) as usize;
            grids.push(mutate(&mut rng, &grids[a], &grids[b]));
        }
        let mut best_by_proxy: Option<(i64, usize, usize)> = None; // (score, gi, exact)
        for (gi, grid) in grids.iter().enumerate() {
            let score = proxy.score(grid);
            let atlas = grid.to_atlas().unwrap();
            let font =
                PartsFont::encode_atlas_candidate(&glyphs, &atlas, PartsConfig::default()).unwrap();
            let exact = font.encoded_size();
            let take = match best_by_proxy {
                None => true,
                Some((bs, _, _)) => {
                    score > bs || (score == bs && grid.rows < grids[best_by_proxy.unwrap().1].rows)
                }
            };
            if take {
                best_by_proxy = Some((score, gi, exact));
            }
        }
        let min_exact = {
            let mut m = usize::MAX;
            for grid in &grids {
                let atlas = grid.to_atlas().unwrap();
                let font =
                    PartsFont::encode_atlas_candidate(&glyphs, &atlas, PartsConfig::default())
                        .unwrap();
                m = m.min(font.encoded_size());
            }
            m
        };
        let (_, _, top_exact) = best_by_proxy.expect("pool is non-empty");
        assert_eq!(
            top_exact, min_exact,
            "the proxy's top candidate must be exactly minimal on this fixture"
        );
    }

    // -- real-font measurement probes (#[ignore]: not part of the suite) ----
    //
    // These load the actual misaki font and time real encoder work. They are
    // excluded from the default test run because they take tens of seconds;
    // run them explicitly with:
    //   cargo test -p e-1 --release -- --ignored --nocapture train::

    #[cfg(test)]
    fn real_font_glyphs() -> Vec<[u8; 8]> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../source-fonts/misaki_png_2021-05-05a/misaki_mincho.png");
        let loaded = crate::atlas::Atlas::load_png(&path).unwrap();
        let (font, _) = crate::font::FontData::build(&loaded).unwrap();
        font.glyphs().iter().map(|g| g.to_bytes()).collect()
    }

    #[cfg(test)]
    fn trained_parts_config() -> crate::parts::PartsConfig {
        let mut configs = crate::parts::candidate_configs();
        configs.swap_remove(crate::formats::trained::TRAINED_CONFIG_SLOT)
    }

    #[test]
    #[ignore]
    fn probe_exact_eval_and_floor_on_full_font() {
        let glyphs = real_font_glyphs();
        let config = trained_parts_config();
        let t0 = Instant::now();
        let floor_font = PartsFont::encode(&glyphs, config);
        println!(
            "floor: {} B in {:?} ({} glyphs)",
            floor_font.encoded_size(),
            t0.elapsed(),
            glyphs.len()
        );
        let bits = RowBits::probe().unwrap();
        let order = donor_order(&glyphs);
        let initials = initial_grids(&glyphs, &order, clamp_config(TrainConfig::default()), bits);
        for (i, grid) in initials.iter().enumerate() {
            let atlas = grid.to_atlas().unwrap();
            let t = Instant::now();
            let font = PartsFont::encode_atlas_candidate(&glyphs, &atlas, config).unwrap();
            println!(
                "initial[{i}]: exact {} B in {:?}",
                font.encoded_size(),
                t.elapsed()
            );
        }
    }

    #[test]
    #[ignore]
    fn probe_proxy_vs_exact_on_real_sample() {
        let all = real_font_glyphs();
        // Deterministic diverse sample: every 27th glyph (~258 glyphs).
        let glyphs: Vec<[u8; 8]> = all.iter().step_by(27).copied().collect();
        let config = trained_parts_config();
        let floor = PartsFont::encode(&glyphs, config);
        println!(
            "sample: {} glyphs, floor {} B",
            glyphs.len(),
            floor.encoded_size()
        );

        let bits = RowBits::probe().unwrap();
        let order = donor_order(&glyphs);
        let initials = initial_grids(&glyphs, &order, clamp_config(TrainConfig::default()), bits);
        let mut grids = initials.clone();
        let mut rng = Rng::from_seed(2026);
        for _ in 0..14 {
            let a = rng.below(grids.len() as u64) as usize;
            let b = rng.below(grids.len() as u64) as usize;
            grids.push(mutate(&mut rng, &grids[a], &grids[b]));
        }
        let mut proxy = Proxy::new(&glyphs);
        println!("grid | proxy | exact B");
        let mut pairs: Vec<(i64, usize)> = Vec::new();
        for (i, grid) in grids.iter().enumerate() {
            let ps = proxy.score(grid);
            let atlas = grid.to_atlas().unwrap();
            let t = Instant::now();
            let font = PartsFont::encode_atlas_candidate(&glyphs, &atlas, config).unwrap();
            let exact = font.encoded_size();
            println!("{i} | {ps} | {exact} ({:?})", t.elapsed());
            pairs.push((ps, exact));
        }
        println!("spearman(proxy, -exact) = {:.3}", spearman(pairs));
    }

    /// Spearman rank correlation between proxy score (higher better) and
    /// exact size (lower better), i.e. correlation of proxy with negated
    /// exact size. Average ranks break ties.
    #[cfg(test)]
    fn spearman(pairs: Vec<(i64, usize)>) -> f64 {
        fn ranks<T: Copy>(v: Vec<T>) -> Vec<f64>
        where
            T: Ord,
        {
            let n = v.len();
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&a, &b| v[a].cmp(&v[b]));
            let mut out = vec![0.0; n];
            let mut i = 0usize;
            while i < n {
                let mut j = i;
                while j + 1 < n && v[idx[j + 1]] == v[idx[i]] {
                    j += 1;
                }
                let avg = (i + j) as f64 / 2.0 + 1.0;
                for k in i..=j {
                    out[idx[k]] = avg;
                }
                i = j + 1;
            }
            out
        }
        let x = ranks(pairs.iter().map(|&(p, _)| p).collect());
        let y = ranks(pairs.iter().map(|&(_, e)| e).collect());
        let n = x.len() as f64;
        let mx = x.iter().sum::<f64>() / n;
        let my = y.iter().sum::<f64>() / n;
        let cov: f64 = x.iter().zip(&y).map(|(a, b)| (a - mx) * (b - my)).sum();
        let vx: f64 = x.iter().map(|a| (a - mx) * (a - mx)).sum();
        let vy: f64 = y.iter().map(|b| (b - my) * (b - my)).sum();
        if vx > 0.0 && vy > 0.0 {
            cov / (vx.sqrt() * vy.sqrt())
        } else {
            0.0
        }
    }

    /// Pearson correlation of two equal-length samples.
    #[cfg(test)]
    fn pearson(x: &[f64], y: &[f64]) -> f64 {
        let n = x.len() as f64;
        let mx = x.iter().sum::<f64>() / n;
        let my = y.iter().sum::<f64>() / n;
        let cov: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
        let vx: f64 = x.iter().map(|a| (a - mx) * (a - mx)).sum();
        let vy: f64 = y.iter().map(|b| (b - my) * (b - my)).sum();
        if vx > 0.0 && vy > 0.0 {
            cov / (vx.sqrt() * vy.sqrt())
        } else {
            0.0
        }
    }

    /// Focused comparison of candidate shipped proxy formulas on fit set A
    /// and validation sets B and C (C never used for choosing).
    #[test]
    #[ignore]
    fn probe_shipped_formula_on_real_sample() {
        let all = real_font_glyphs();
        let config = trained_parts_config();
        let bits = RowBits::probe().unwrap();

        let mut sets: Vec<(String, Vec<[u8; 8]>, Vec<Grid>)> = Vec::new();
        for (stride, seed, mutants, tag) in [
            (27usize, 2026u64, 14usize, "A"),
            (31, 777, 20, "B"),
            (23, 31337, 16, "C"),
        ] {
            let glyphs: Vec<[u8; 8]> = all.iter().step_by(stride).copied().collect();
            let order = donor_order(&glyphs);
            let initials =
                initial_grids(&glyphs, &order, clamp_config(TrainConfig::default()), bits);
            let mut grids = initials.clone();
            let mut rng = Rng::from_seed(seed);
            for _ in 0..mutants {
                let a = rng.below(grids.len() as u64) as usize;
                let b = rng.below(grids.len() as u64) as usize;
                grids.push(mutate(&mut rng, &grids[a], &grids[b]));
            }
            sets.push((tag.to_string(), glyphs, grids));
        }

        let mut exact: Vec<Vec<usize>> = Vec::new();
        for (tag, glyphs, grids) in &sets {
            let mut row = Vec::new();
            for grid in grids {
                let atlas = grid.to_atlas().unwrap();
                let font = PartsFont::encode_atlas_candidate(&glyphs, &atlas, config).unwrap();
                row.push(font.encoded_size());
            }
            println!(
                "set {tag}: {} glyphs, floor {} B",
                glyphs.len(),
                PartsFont::encode(glyphs, config).encoded_size()
            );
            exact.push(row);
        }

        // (b_w, p_w, ink_w, depth_w) — fine family fitted on A, validated on
        // B/C. Judged by min rho over B/C and whether a supply-bearing
        // candidate (when one exists in the pool) survives in the top 4.
        let formulas: [(i64, i64, i64, i64, &str); 12] = [
            (2, 1, 0, 0, "current"),
            (0, 0, 1, 8, "cost-only"),
            (2, 1, 2, 8, "ink2d8"),
            (2, 1, 2, 4, "ink2d4"),
            (2, 1, 2, 16, "ink2d16"),
            (2, 1, 3, 8, "ink3d8"),
            (2, 1, 4, 8, "ink4d8"),
            (1, 0, 2, 8, "b1ink2d8"),
            (2, 0, 2, 8, "p0ink2d8"),
            (1, 1, 2, 8, "b1p1ink2d8"),
            (4, 2, 4, 16, "scaled2x"),
            (2, 1, 1, 16, "ink1d16"),
        ];
        let feats = |si: usize| -> Vec<(i64, i64, i64, i64)> {
            let (_, glyphs, grids) = &sets[si];
            let mut proxy = Proxy::new(glyphs);
            grids
                .iter()
                .map(|grid| {
                    let (b, p, ink) = proxy.score_parts(grid);
                    let depth = grid
                        .rows
                        .iter()
                        .rposition(|&r| r != 0)
                        .map(|y| (y + 1) as i64)
                        .unwrap_or(0);
                    (b, p, ink as i64, depth)
                })
                .collect()
        };
        let all_feats: Vec<Vec<(i64, i64, i64, i64)>> = (0..sets.len()).map(feats).collect();

        for &(b_w, p_w, ink_w, depth_w, name) in &formulas {
            let score =
                |f: &(i64, i64, i64, i64)| f.0 * b_w + f.1 * p_w - f.2 * ink_w - f.3 * depth_w;
            let mut line = format!("({b_w},{p_w},{ink_w},{depth_w}) [{name}]:");
            for si in 0..sets.len() {
                let scores: Vec<f64> = all_feats[si].iter().map(|f| score(f) as f64).collect();
                let neg: Vec<f64> = exact[si].iter().map(|&e| -(e as f64)).collect();
                let rho = pearson(&scores, &neg);
                let mut idx: Vec<usize> = (0..scores.len()).collect();
                idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
                let top4: Vec<usize> = idx.iter().take(4).map(|&gi| exact[si][gi]).collect();
                let best = *exact[si].iter().min().unwrap();
                line.push_str(&format!(
                    "  {} rho={:+.3} top4Δ={:?} best={}",
                    sets[si].0,
                    rho,
                    top4.iter()
                        .map(|&e| e as isize - best as isize)
                        .collect::<Vec<_>>(),
                    best
                ));
            }
            println!("{line}");
        }
    }

    /// Real-font island-search probe (#[ignore]): runs the full misaki font
    /// through the parallel island trainer and reports generations, islands,
    /// population, proxy proposals, exact evaluations, workers, wall time,
    /// best exact size vs floor, parallel throughput, parallel efficiency
    /// (from a 1-worker control run of the same logical candidate set), and
    /// byte-identity across worker counts. Also verifies exact full glyph
    /// decode of the returned font.
    #[test]
    #[ignore]
    fn probe_island_search_full_font() {
        let glyphs = real_font_glyphs();
        let config = trained_parts_config();
        let floor_font = PartsFont::encode(&glyphs, config);
        let floor_size = floor_font.encoded_size();
        println!("floor: {floor_size} B ({} glyphs)", glyphs.len());

        let logical = |workers: u16, iterations: u32| TrainConfig {
            seed: 42,
            iterations,
            population: 16,
            donor_count: 8,
            atlas_width: 64,
            atlas_height: 64,
            workers,
        };

        // ---- control: 1 worker (serial reference for efficiency) ----------
        let t0 = Instant::now();
        let serial = train(&glyphs, logical(1, 128), config).unwrap();
        let wall_1 = t0.elapsed();
        println!(
            "serial : wall {:?}, evals {}, accepted {}, best {} B, workers 1",
            wall_1,
            serial.evaluations,
            serial.accepted,
            serial.font.encoded_size()
        );

        // ---- parallel: same logical candidate set, auto workers -----------
        let workers = effective_workers(0);
        let t = Instant::now();
        let par = train(&glyphs, logical(0, 128), config).unwrap();
        let wall_w = t.elapsed();
        let proxy_proposals = 128u64 * ISLANDS as u64 * 16 * PROPOSALS_PER_STATE as u64;
        let exact_cpus = par.evaluations as f64;
        println!(
            "parallel: wall {:?}, evals {}, accepted {}, best {} B, workers {workers}, \
             proxy proposals {proxy_proposals}",
            wall_w,
            par.evaluations,
            par.accepted,
            par.font.encoded_size()
        );
        let same = serial.font.to_bytes() == par.font.to_bytes()
            && atlas_rows(&serial.atlas) == atlas_rows(&par.atlas)
            && serial.evaluations == par.evaluations
            && serial.accepted == par.accepted;
        println!("byte-identical across worker counts: {same}");
        assert!(same, "1 vs many workers must be byte-identical");
        println!(
            "efficiency (wall_1 / (wall_W × workers)): {:.1}%  (phase B ideal: {:.1} workers busy)",
            wall_1.as_secs_f64() / (wall_w.as_secs_f64() * workers as f64) * 100.0,
            exact_cpus * 0.05 / wall_w.as_secs_f64().max(1e-9)
        );

        // ---- heavy generation probe ----------------------------------------
        let t = Instant::now();
        let heavy = train(&glyphs, logical(0, 2048), config).unwrap();
        let wall_heavy = t.elapsed();
        let heavy_proposals = 2048u64 * ISLANDS as u64 * 16 * PROPOSALS_PER_STATE as u64;
        let best = heavy.font.encoded_size();
        println!(
            "heavy  : wall {:?}, evals {}, accepted {}, best {best} B vs floor {floor_size} B \
             ({}), workers {workers}, proxy proposals {heavy_proposals}, \
             throughput {:.0} proxy/s/worker",
            wall_heavy,
            heavy.evaluations,
            heavy.accepted,
            if best < floor_size { "WINS" } else { "no win" },
            heavy_proposals as f64 / wall_heavy.as_secs_f64() / workers as f64,
        );

        // Exact full glyph decode of the returned font(s).
        for (tag, outcome) in [("serial", &serial), ("parallel", &par), ("heavy", &heavy)] {
            assert_eq!(outcome.font.glyph_count(), glyphs.len());
            for (r, want) in glyphs.iter().enumerate() {
                assert_eq!(
                    outcome.font.decode(r),
                    Some(*want),
                    "{tag}: rank {r} must decode exactly"
                );
            }
        }
        println!("exact full glyph decode: ok for serial/parallel/heavy outputs");
    }

    /// Diagnostic probe (#[ignore]): archive shape on the real font.
    #[test]
    #[ignore]
    fn probe_archive_shape_full_font() {
        let glyphs = real_font_glyphs();
        let cfgc = clamp_config(TrainConfig::default());
        let bits = RowBits::probe().unwrap();
        let order = donor_order(&glyphs);
        let orders: Vec<Vec<usize>> = (0..ISLANDS)
            .map(|i| island_donor_order(&order, i))
            .collect();
        let inits: Vec<Vec<Grid>> = orders
            .iter()
            .map(|o| initial_grids(&glyphs, o, cfgc, bits))
            .collect();
        let workers = effective_workers(0);
        let (niches, accepted) = explore_islands::<Proxy>(&glyphs, &inits, cfgc, 42, workers);
        let cands = collect_exact_candidates(&glyphs, &inits, &niches);
        println!(
            "DIAG accepted={accepted} niche_sizes={:?} candidates={} total_slots={}",
            niches.iter().map(|n| n.len()).collect::<Vec<usize>>(),
            cands.len(),
            niches.iter().map(|n| n.len()).sum::<usize>()
        );
        // Score distribution of archived finalists per niche.
        for (i, n) in niches.iter().enumerate() {
            let scores: Vec<i64> = n.iter().map(|f| f.score).collect();
            let inks: Vec<u64> = n
                .iter()
                .map(|f| {
                    f.grid
                        .rows
                        .iter()
                        .map(|r| r.count_ones() as u64)
                        .sum::<u64>()
                })
                .collect();
            println!("  niche {i}: scores {scores:?} inks {inks:?}");
        }
    }

    #[test]
    fn bit_order_probe_succeeds() {
        let bits = RowBits::probe().unwrap();
        // Whatever the packing is, a stamped glyph must read back correctly
        // through pixel() after a round-trip.
        let glyph = [0b10101010u8, 0b01010101, 0, 0, 0, 0, 0, 0b00000001];
        let mut grid = Grid::blank(16, 8, bits);
        grid.set_cell_glyph(1, 0, &glyph);
        let atlas = grid.to_atlas().unwrap();
        for (y, &row) in glyph.iter().enumerate() {
            for x in 0..8u8 {
                let expected = (row >> (7 - x)) & 1 == 1;
                assert_eq!(atlas.pixel(8 + x, y as u8), expected);
            }
        }
    }
}
