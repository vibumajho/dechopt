# e-1 Results

## Outcome

The experiment implements and compares **22 deterministic representations** of
`misaki_mincho.png`, including an uncompressed baseline, exact deduplication,
row dictionaries, packed 7×7 bodies, canonical Huffman coding, predictive
binary arithmetic coding, and heuristic parts with transform-aware references
and an overlapping-atlas option.

Recommended formats:

- **Minimum format size: `huf7-band64`** — **39,369 B** for glyphs and
  **42,786 B including the Unicode index**, 27.5% below the complete raw
  baseline. It uses three Huffman models for rows 0–1, rows 2–5, and row 6;
  64-glyph seek blocks; and exact outer-ring exceptions.
- **Fastest compressed lookup: `packed7`** — **46,151 B including the index**,
  with 20.9 ns/glyph direct decode in the final host run. Each 7×7 body is 49
  bits at the directly computable offset `rank × 49`; only 31 glyphs need an
  outer-ring exception.
- **Intermediate size/latency: `huf7-row16`** — **44,575 B including the
  index**, 789.0 ns/glyph direct decode and at most 15 preceding glyph decodes
  per lookup.
- **Uncompressed baseline: `raw`** — 59,059 B including the index and 1.7
  ns/glyph direct decode.

Every representation keeps glyph data compressed or packed in memory and can
decode one glyph without inflating the whole font. Entropy formats use bounded
independent blocks rather than requiring a scan from the start of the font.

## Input normalization

The 752×752 image is a 94×94 grid of 8×8 JIS cells:

- 6,961 cells are nonblank.
- One additional assigned blank, U+3000 IDEOGRAPHIC SPACE, is retained.
- 1,874 unassigned blank cells are excluded.
- Nine Unicode duplicates are resolved deterministically to the first JIS cell;
  all nine duplicate bitmap pairs are identical.
- The result is **6,953 distinct Unicode scalars**, with no unmappable nonblank
  cells.
- Thirty-one glyphs use the eighth row or column, so formats must not blindly
  crop every glyph to 7×7.

The shared **3,417 B** Unicode index has 96 high-byte pages: 88 dense 256-bit
pages and eight sparse sorted-low-byte pages. It supports exact missing-scalar
rejection, popcount or binary-search ranking, and reverse scalar lookup.
Surrogate pages, inconsistent counts, noncanonical pages, and excessive ranks
are rejected by the checked loader.

## Final measurements

`Blob` is the complete framed glyph representation. `Total` is `Blob` plus the
shared 3,417 B Unicode index. Encoding is deterministic generation time;
`Decode` is rank-to-glyph time; `Lookup` combines Unicode lookup and decoding.
All timings are nanoseconds except the encoding column.

| ID | Format | Blob B | Total B | Encode ms | Decode ns/g | Lookup ns/g |
|---:|---|---:|---:|---:|---:|---:|
| 0 | raw | 55,642 | 59,059 | 0.11 | 1.7 | 11.6 |
| 1 | dedup | 69,222 | 72,639 | 0.38 | 1.8 | 11.6 |
| 2 | huf-row8 | 43,682 | 47,099 | 1.45 | 459.6 | 410.1 |
| 3 | huf-prevrow32 | 52,762 | 56,179 | 2.03 | 1,331.3 | 1,345.9 |
| 4 | rowdict6 | 59,256 | 62,673 | 0.46 | 50.5 | 59.8 |
| 5 | packed7 | 42,734 | 46,151 | 0.23 | **20.9** | **40.1** |
| 6 | huf-row16 | 41,942 | 45,359 | 1.12 | 769.6 | 715.1 |
| 7 | huf-row64 | 40,638 | 44,055 | 0.82 | 2,562.1 | 2,623.3 |
| 8 | position-b64-p12-a2 | 41,534 | 44,951 | 4.40 | 7,659.9 | 11,325.0 |
| 9 | edge-b32-p10-a4 | 41,283 | 44,700 | 4.43 | 4,305.4 | 6,970.5 |
| 10 | neighborhood-b64-p12-a2 | 40,543 | 43,960 | 4.75 | 8,070.9 | 14,885.4 |
| 11 | wide-b128-p14-a8 | 40,842 | 44,259 | 4.84 | 15,489.6 | 29,111.9 |
| 12 | parts-small | 39,800 | 43,217 | 522.57 | 1,441.1 | 1,466.5 |
| 13 | parts-wide | 39,779 | 43,196 | 1,993.57 | 1,435.0 | 1,449.8 |
| 14 | parts-atlas | 39,779 | 43,196 | 2,003.54 | 1,429.6 | 1,462.4 |
| 15 | parts-atlas-max | 39,800 | 43,217 | 3,979.11 | 1,448.6 | 1,474.5 |
| 16 | parts-minimal | 39,799 | 43,216 | 539.03 | 1,434.7 | 1,445.2 |
| 17 | huf7-row16 | 41,158 | 44,575 | 0.62 | 789.0 | 715.9 |
| 18 | huf7-row64 | 39,854 | 43,271 | 0.59 | 2,714.1 | 2,599.4 |
| 19 | huf7-shared64 | 39,436 | 42,853 | 0.54 | 2,708.6 | 2,649.9 |
| 20 | **huf7-band64** | **39,369** | **42,786** | 0.56 | 2,768.9 | 2,712.0 |
| 21 | huf7-band64-transpose | 40,066 | 43,483 | 0.60 | 2,941.5 | 2,834.1 |

These are comparative host timings, not measurements on the 240 MHz embedded
target. No embedded timing is inferred by scaling these numbers.

The size columns measure canonical format bytes, not process RSS. They include
framing, models, seek tables, checksums, and the Unicode index; they exclude
Rust allocator/object metadata and transient encoding buffers. Parsed Huffman
decoders retain compact decode-only tables (112 B inline per context plus their
symbol vectors), not the 256-symbol encoder maps or whole-font expanded glyphs.

## What worked

### Packed bodies

A 49-bit body is the simplest effective representation. Direct bit seeking
removed an unnecessary block-offset layer, saving about 3.5 KB and reducing
packed7 decode from an intermediate 94.9 ns/glyph to about 21 ns/glyph. The
sparse exception table costs only 124 B and preserves every source pixel.

### Seven-bit Huffman models

Removing the mostly blank eighth row and impossible odd seven-bit symbols saves
784 B from the corresponding eight-row variants. Sharing models helps further:

- Seven row-position models: 39,854 B blob.
- One shared model: 39,436 B blob.
- Three fixed bands: **39,369 B blob**.

The band model's larger coded stream is more than paid for by its smaller model
tables. Its 64-glyph blocks cost 436 B and bound random-access work.

Transposing every glyph before applying the same band model was also tested.
`huf7-band64-transpose` produces a 40,066 B blob: 697 B larger than the original
orientation, with additional transpose work during decode. Column-oriented
modeling is therefore retained as a negative variant, not a recommendation.

### Predictive arithmetic coding

The arithmetic formats are real static-context binary arithmetic coders, with
position, edge, four-neighbor, and wider causal 2D models. The best,
`neighborhood-b64-p12-a2`, is 1,174 B larger than `huf7-band64` and about 2.9×
slower to decode in the final run. None of the arithmetic variants offers a
compelling size/speed trade-off here, but they remain useful controlled
experiments.

## Heuristic parts and overlapping atlas: negative real-font result

`src/parts.rs` implements:

- Frequency-ranked placed rectangular patches with exact D4 transform aliases.
- Whole-glyph transformed references to bounded, earlier non-reference roots.
- Marginal-cost admission that considers two-use candidates rather than requiring
  every candidate to occur at least three times.
- Greedy OR-composition with an exact XOR residual.
- Duplicate and raw escape records.
- Huffman-coded identifiers and layered entropy-coded streams.
- A shared 1-bit atlas in which rectangles may overlap only when all
  overlapping pixels, including zeros, agree.
- A deterministic smaller-of-parts/floor choice, so a failed dictionary cannot
  make the output larger than the structural floor.

The mechanism works on synthetic radical-heavy data. Tests demonstrate nonzero
parts usage, transformed references, and overlapping-atlas behavior, plus exact
rejection of conflicting overlaps. Exhaustive transform tests against a naive
reference protect all D4 orientations and non-square rectangles.

On the actual 6,953-scalar font, **all five final candidates still choose zero
patches, aliases, and atoms**. The 26 whole-glyph transformed references do
engage, improving the best common artifact from 39,881 B under MPT2 to 39,779 B
under MPT3. That floor remains 410 B larger than `huf7-band64`. Dictionary and
record costs therefore still do not amortize for sufficiently many exactly
reusable patches; transformed whole-glyph references alone do not close the gap.

A separate bounded oracle tested the broader interpretation of the atlas as a
shared canvas in which any arbitrary or cross-cutting window may become a part.
It found genuine candidate richness but weak economics under explicit simplified
cost models, so emergent-window encoding was not added. The methodology,
validation, proxy results, and caveats are recorded in [`ORACLE.md`](ORACLE.md).

The trained/emergent-atlas idea is deliberately saved for a later stage in
[`agent-docs/e-1-next-stage.md`](../../agent-docs/e-1-next-stage.md). GPU/wgpu
population search is a first-class option for that larger search space, with
integer scoring, deterministic reductions, and CPU verification. No GPU was
needed for the small bounded oracle or the current deterministic encoders.

## Verification and reproduction

Run from the repository root:

```sh
cargo test -p e-1
cargo run --release -p e-1 -- --verify-only
cargo run --release -p e-1
```

The default command verifies exact all-rank decode and deterministic encoding,
writes all format artifacts and the shared index under `target/e-1`, then runs
the benchmarks. `--list-formats` lists the registry; `--format` selects a
comma-separated subset; `--help` shows the remaining options.

Benchmark calibration targets 60 ms per scenario, followed by five timed rounds
and median reporting. The lookup set contains all 6,953 present scalars and
2,231 deterministic missing scalars. Independent generation runs produced
byte-identical artifacts.

Final checks:

- **180 tests pass** in debug and release configurations.
- Test execution measured about 3.38 s in debug and 0.37 s in release after the
  shared build, below the 20 s per-scenario ceiling.
- All 22 formats pass exact full-font roundtrip and determinism gates.
- `cargo fmt --check` and `git diff --check` pass; builds emit no warnings.
- No `unsafe` code is used.

The canonical layout documentation lives beside each encoder/decoder:
`src/index.rs`, `src/formats/packed7.rs`, `src/formats/huffman.rs`,
`src/range.rs`, and `src/parts.rs`. `src/main.rs` owns artifact production and
the common benchmark procedure.
