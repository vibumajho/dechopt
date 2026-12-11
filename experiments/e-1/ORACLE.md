# e-1 transform and emergent-window oracle

Status: exploratory analysis, **not a shipped encoding**. Shipped format sizes and
benchmarks live in [`RESULTS.md`](RESULTS.md). The deferred trained-atlas design
lives in
[`agent-docs/e-1-next-stage.md`](../../agent-docs/e-1-next-stage.md).

## Questions

1. Can exact whole-glyph mirroring, flipping, and rotation materially reduce the
   font?
2. Does treating the atlas as a shared image—where **any** axis-aligned window
   may become a part—create useful candidates beyond standard donor halves?
3. Are cross-cutting windows that emerge from overlapping donors economically
   useful enough to justify a new encoder?

The analysis used the same 6,953 exact 8×8 glyphs as the shipped formats. Glyph
bit orientation, the raw artifact checksum, the assigned blank glyph, and the 31
outer-ring users were validated before analysis.

## Whole-glyph transforms

Transforms were checked on every single-pixel position, corners, composition,
and inverses. Earlier-donor references were then counted independently.

- The corpus has 6,912 distinct bitmaps: 41 duplicate records.
- Exact identity plus the full eight-element dihedral group gives 6,886 classes,
  or 67 usable earlier references.
- D4 therefore adds only 26 classes beyond exact identity deduplication.
- Even a zero-overhead 13-bit rank plus three-bit transform has a theoretical
  body-only saving of at most about 0.4 KB, before tags, tables, framing, or the
  Unicode index.

**Conclusion:** whole-glyph transforms are a small optimization, not an
independent route to beating the Huffman leader. The MPT3 implementation retains
them because they are exact and improve its floor, but further whole-glyph
transform tuning is not justified.

## Donor views

Standard left/right/top/bottom crops provide much more raw reuse than whole
glyphs. In the transform analysis, 87.4% of glyphs have at least one repeated
identity view among the primary whole/body/half views, rising to 90.0% under D4.
The distribution is long-tailed, and D4 adds little beyond identity cropping.
Repeated views therefore justify investigating shared storage, but their raw
occurrence counts are not compressed-size savings.

## Emergent-window model

The important distinction from the original overlapping-parts experiment is:

> Seed rectangles are not the only available parts. After building a canvas,
> every exact rectangular window is a candidate, including windows crossing
> seed/donor boundaries and windows created by compatible overlap.

The synthetic check placed equivalents of the principal's `(0..6, 0..4)` and
`(5..9, 0..5)` rectangles and verified that the enumerator found the
cross-cutting `(2..7, 3..6)` window pixel-for-pixel. A pure-subcrop negative
control also passed.

The bounded oracle used identity orientation and:

- Deterministic donor sets of 16, 32, and 64 glyphs, ranked by repeated standard
  half reuse
- Nonoverlapping donor grids, first-fit compatible overlap, and best-fit
  compatible overlap canvases
- Canvases bounded to 64×64 pixels
- Every nonblank rectangular window with width and height in 2..=8
- Exact matching against glyph patches at arbitrary positions

The shared patch index covered 5.45 million glyph-patch instances and 1.32
million distinct `(width, height, content)` keys. All nine donor/layout scenarios
completed in 3.7 s after the shared index build. GPU execution was considered
but could not improve the economic answer for this small deterministic search;
no GPU code was added.

## Candidate-richness results

Almost every useful window was non-standard: 99.7–100% across the scenarios.
Cross-boundary matches were real and numerous, accounting for 12.1–16.9% of
window occurrences depending on layout.

For the 64-donor scenarios:

| Layout | Useful windows | Non-standard windows | Cross-boundary occurrences | Lean raw-bit proxy |
|---|---:|---:|---:|---:|
| Nonoverlapping grid | 82,234 | 99.8% | 14.3% | 94.3% |
| First-fit overlap | 81,225 | 99.8% | 14.5% | 94.2% |
| Best-fit overlap | 65,628 | 100.0% | 16.9% | 94.5% |

Across all nine scenarios the lean full-window probes fell between 93.7% and
94.5% of raw glyph bits, while standard-half-only probes remained around
99–100%.

### Why these are not promised compressed sizes

The percentages come from deliberately simplified descriptor/reference models
and greedy area-first covers. They are not complete deterministic font
encodings:

- Window uses overlap and their individually positive savings are not jointly
  additive.
- The probes charge raw residual pixels, not MPT3's existing entropy-coded
  residual stream.
- Donor forcing, final Huffman tables, framing, and lookup costs are not a
  complete shipped-format measurement.
- The best-fit 64-donor canvas saturated its 64×64 bound and omitted 22 donors.

The correct interpretation is an optimistic economic signal, not a predicted
artifact size.

## Decision

The clarification is validated: **arbitrary and cross-cutting atlas windows do
create genuinely new candidates**. However, most positive value comes from
small arbitrary sub-crops of already stored donors, not from cross-boundary
mixtures. The feasible raw-bit signal is only a few percent and would shrink
when composed with the existing entropy-coded residual representation.

The current MPT3 encoder therefore does **not** add emergent-window encoding.
If this direction is revisited before the trained-atlas stage, the smallest
useful experiment is arbitrary sub-rectangle views into already shipped donor
glyphs, without atlas packing or compatibility machinery. The trained
next-stage proposal remains a separate decision and must beat the actual
serialized baseline rather than these proxy scores.
