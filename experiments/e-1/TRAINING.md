# e-1 trained atlas results

## Outcome

The trained-atlas stage is implemented and evaluated. It did **not** find a
smaller representation of this font.

`trained-parts` returns the deterministic parts-wide floor exactly:

- Trained MPT3 payload: **39,765 B**
- Common framed blob: **39,779 B**, identical to `parts-wide`
- Total with the shared Unicode index: **43,196 B**
- Final default training encode: **5.49 s**
- Exact full-glyph decoding and independent same-seed generation verified

This is a strict floor guarantee: candidates equal to or larger than the floor do
not displace it. The best overall representation remains `huf7-band64`; see
[`RESULTS.md`](RESULTS.md) for the complete format comparison.

## Trainable representation

`src/parts.rs` now exposes `TrainedAtlas` and two supplied-atlas paths:

- `encode_atlas_candidate` encodes only the supplied candidate.
- `encode_with_atlas` compares the candidate with the deterministic floor.

The representation stores the atlas once and permits arbitrary axis-aligned
windows, including windows that cross donor boundaries or emerge from overlap.
D4 transforms and exact residuals are preserved. A failed candidate therefore
cannot make the shipped font larger.

Work on this path also found and fixed an existing MPT3 atlas-mode parser /
serializer mismatch. Arbitrary descriptor fuzzing and byte-stable roundtrips now
cover true atlas fonts as well as the raw floor.

## Parallel-first search

`src/train.rs` implements a generational island model rather than a serial
hill-climber:

- Four islands with distinct donor permutations and derived seeds
- Sixteen individuals per island and eight proposals per individual per
  generation
- Eight density/depth niches with a bounded finalist archive
- Deterministic elite migration every eight generations
- Cheap proxy exploration followed by parallel exact finalist encoding
- Strict floor selection and exact full-glyph verification of returned fonts

Every mutation seed derives from run seed, generation, island, individual, and
mutation kind. Worker scheduling cannot change a mutation. Atomic work claiming
only assigns independent indices; scores and exact results are reduced in index
order. Tests compare one worker against multiple workers and require identical
bytes.

The default uses 128 proxy generations. The heavy probe uses 2,048 generations.
`evaluations` counts exact candidate encodings; `accepted` counts finalist
archive admissions.

### Corrected probe results

An independent review found an island-slice bug that had prevented islands 1–3
from contributing finalists or participating in migration. The following
measurements are **after** fixing that bug, the rightmost proxy-window bound,
signed clipping, and floor-tie behavior:

| Run | Proxy proposals | Exact evaluations | Archive admissions | Workers | Wall | Result |
|---|---:|---:|---:|---:|---:|---|
| Default, serial | 65,536 | 26 | 82 | 1 | 52.1 s | Floor |
| Default, parallel | 65,536 | 26 | 82 | 14 | 5.64 s | Floor |
| Heavy, parallel | 1,048,576 | 26 | 494 | 14 | 5.97 s | Floor |

The serial and parallel runs produce identical bytes. Full glyph decode was
verified for serial, parallel, and heavy outputs. These are measurements of the
actual island algorithm with functioning migration, not the earlier invalid
island-0-only selection.

## Proxy evaluation

The initial supply-only proxy was an anti-signal: it favored dense atlases whose
window richness was more than offset by bitmap and depth costs. On disjoint
real-font samples its correlation with better exact size was approximately
−0.92, −0.91, and −0.84.

The shipped cost-aware proxy uses:

```text
byte_supply − 2 × atlas_ink − 8 × atlas_depth
```

Its validation correlations on disjoint samples were +0.83, +0.78, and +0.93.
The heavy search therefore evaluates a substantially better proxy than simple
window abundance, while still accepting only exact serialized-size wins.

## Optional GPU compute

The `gpu-training` feature adds `src/train_gpu.rs` and `src/train_gpu.wgsl`.
Default builds do not compile this path.

The GPU scorer:

- Enumerates exact nonblank 2×2, 3×3, 4×4, and 5×5 windows at arbitrary positions
- Compares them with glyph patches at arbitrary positions
- Dispatches independent `(atlas, window, 64-glyph chunk)` work items
- Uses integer-only WGSL with one `u32` output per work item and no atomics
- Reduces results to `u64` on the CPU in stable index order
- Supports bounded multi-pass batches and partial final workgroups
- Synchronizes reusable scorer access and validates device buffer limits
- Has an independent CPU reference and repeated-run parity tests

### Measured GPU behavior

Before 5×5 support was added, the 2×2–4×4 kernel processed a 1,024-atlas batch
against all 6,953 glyphs: **1,287,378,944 work items** in approximately
117–120 s, bit-identical across runs. Setup measured 45–92 ms. The checked CPU
reference subset implied roughly 2.8 hours for the scalar full batch, making the
GPU approximately 84× faster at that batch scale. The later 5×5 extension and
multi-pass hardening were validated by targeted tests rather than another full
120 s benchmark.

### Why GPU scoring is not the trainer's selector

A separate 256-candidate probe selected 17 finalists and exact-encoded them in
parallel. None beat the floor. GPU match-richness favored dense atlases and
correlated with **larger** outputs; weighted matches had a +0.89 directional rank
correlation with raw encoded size in that finalist set. CPU cost-aware proxy
selection landed closer to the floor.

The GPU score is therefore retained as validated optional infrastructure, not
integrated as the production trainer's ranking function. Faster evaluation of a
misaligned objective does not improve compression.

## Conclusion

Parallel CPU search explored more than one million atlas topologies in seconds,
and the GPU path demonstrated deterministic large-batch window evaluation. Both
are useful infrastructure for future representations. Neither produced an atlas
whose complete serialized cost beat the deterministic parts floor on this font.

The negative result is now supported by a functioning, audited parallel search,
not by a small serial sample or an unmeasured assumption about GPU usefulness.
Learned initialization, binary noise, and exact-reward actor–critic experiments
are documented separately in [`ML.md`](ML.md).

## Reproduction

Run from the repository root:

```sh
# Default trained artifact, exact verification, and determinism gate
cargo run --release -p e-1 -- --format trained-parts --verify-only

# Serial/parallel/heavy real-font training probe with full glyph verification
cargo test --release -p e-1 probe_island_search_full_font -- --ignored --nocapture

# Default and optional GPU tests
cargo test --release -p e-1
cargo test --release -p e-1 --features gpu-training

# GPU-guided finalist diagnostic
cargo test --release -p e-1 --features gpu-training \
  gpu_probe_finalist_selection -- --ignored --nocapture
```

Ignored probes are measurement harnesses and are not part of the default test
suite. Each ordinary test scenario remains within the 20 s execution ceiling.
