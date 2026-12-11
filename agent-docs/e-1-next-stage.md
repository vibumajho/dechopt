# e-1 next stage: trained emergent-window atlases

Status: **implemented and evaluated**. This page retains the original design
proposal. The parallel trainer, optional GPU scorer, verification, and measured
floor outcome are documented in
[`experiments/e-1/TRAINING.md`](../experiments/e-1/TRAINING.md). Learned
initialization/noise and actor–critic results are in
[`experiments/e-1/ML.md`](../experiments/e-1/ML.md). Current format results and
benchmarks live in [`experiments/e-1/RESULTS.md`](../experiments/e-1/RESULTS.md).

## Core idea

Treat atlas construction as **dictionary learning with a fixed, simple decoder**.
A neural-network framework is not required: stochastic integer/combinatorial
optimization is the first approach to try.

The atlas is a learned 1-bit image. Any axis-aligned window into that image may
be a reusable part, including a window that:

- was never explicitly declared during initial part discovery;
- cuts across several placed seed parts;
- becomes useful only because those seed parts overlap; or
- references pixels already paid for by another part or donor glyph.

For example, after placing parts at `(0..6, 0..4)` and `(5..9, 0..5)` in a 9×9
atlas, `(2..7, 3..6)` is also a valid candidate part. The atlas is therefore a
shared canvas, not merely a container for predeclared rectangles that happen to
overlap.

Transforms (initially mirror, vertical flip, and 180° rotation, then the rest of
D4 when economical) may apply to every atlas window. Exact residuals preserve
all source pixels.

## Learned state

An optimizer may vary:

- Atlas dimensions and pixels
- Seed parts and donor glyphs
- Arbitrary window coordinates and dimensions
- Placement and transform choices
- Per-glyph window selections
- Exact residual and fallback records
- Optional generalized row/column addressing patterns, but only as a later
  independent experiment

The shipped binary remains an ordinary atlas/window/reference representation.
Training is generation-only and adds no runtime machinery to an embedded
device.

## Objective and hard constraints

Optimize actual encoded cost, not pixel mean-squared error:

```text
loss =
    atlas bytes
  + window descriptors
  + glyph references
  + residual streams
  + entropy/model tables
  + seek tables
  + an optional explicit decode-cost penalty
```

Exact reconstruction is mandatory. A candidate is accepted only after every
atlas bit, descriptor, model, residual, and lookup table is included in its
cost.

The training corpus is the entire fixed font. Overfitting is desirable because
the objective is to encode this corpus, not to generalize to unseen glyphs;
counting the atlas/model bits prevents a zero-cost memorization assumption.

Acceptance must also preserve:

- Deterministic bytes for a fixed encoder configuration and seed
- Bounded single-glyph lookup, with acyclic references
- Exact full-font verification
- A measured size improvement over the then-current baseline linked above
- Acceptable lookup cost measured by the common e-1 benchmark

## Initial populations and search

Useful starting points include:

- The deterministic greedy parts atlas
- Frequent glyph patches and their transformed forms
- Selected donor glyphs, whose already-stored pixels can back windows
- The best deterministic emergent-window result
- Reproducibly randomized variants of those structured seeds

Purely random pixels are not expected to be productive; randomness should guide
search around structured candidates.

Candidate optimizers, roughly in implementation order:

1. Iterated local search
2. Simulated annealing
3. Beam search over partial atlases
4. Population/evolutionary search with crossover
5. Large-neighborhood destroy-and-rebuild passes

Useful mutations include:

- Flip or move a small atlas region
- Grow or shrink the atlas
- Add, remove, move, resize, merge, or split a seed part
- Add or replace a donor glyph
- Add an arbitrary or cross-cutting window
- Change placement or transform
- Reassign glyphs to cheaper windows
- Exchange regions between successful population members

After each mutation, rediscover useful windows and rebuild or incrementally
update glyph covers. A fast integer proxy may screen candidates, but promising
candidates must be ranked by exact serialization before acceptance.

## Optional GPU search

The optimizer can evaluate many mutations and windows in parallel using integer
bitsets and AND/OR/XOR/popcount operations. Consider compute shaders only after
profiling demonstrates a CPU bottleneck in a real, sufficiently large search.

Reproducibility requires fixed seeds, integer scoring, explicit iteration order,
and deterministic tie-breaking and reductions. Avoid floating-point races and
unordered atomic accumulation. GPU and CPU paths must either produce identical
bytes or be explicitly separate deterministic configurations with recorded
results.

## Validation

In addition to the common codec tests, the next stage needs tests for:

- The cross-cutting-window example above, proving no duplicate bitmap payload
- Windows emerging from overlapping seed parts
- Transformed cross-cutting windows
- Conflicting and out-of-bounds windows
- Single-use windows that win only because their atlas pixels are already paid
  for
- Donor-reference acyclicity and bounded lookup
- Exact roundtrips after every optimizer operation
- Same-seed determinism across independent processes
- Malformed window, transform, offset, and pattern identifiers
- Total-size accounting, including cases where a visually smaller atlas loses
  because its descriptors grow

## Non-goals for the first trained-atlas attempt

- No neural framework or differentiable relaxation before integer search has
  been evaluated
- No runtime training or GPU requirement for font lookup
- No acceptance based on atlas area, residual popcount, or proxy score alone
- No forced patch/window output when the deterministic floor is smaller
- No generalized z-index/row-address patterns until the trained 2D window atlas
  has demonstrated a real-font benefit

## Implementation reference points

The deterministic parts/atlas mechanism and its canonical layout live in
[`experiments/e-1/src/parts.rs`](../experiments/e-1/src/parts.rs). The next stage
should begin from that exact decoder and retain its raw-floor guarantee, rather
than introducing a second incompatible parts format.
