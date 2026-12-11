// Compute shader behind `train_gpu.rs`: parallel atlas-population window
// scoring for generational/island trainer batches.
//
// # Work decomposition
//
// One invocation scores exactly one work item, an (atlas, window,
// glyph-chunk) triple, so a batch of thousands of candidate atlases saturates
// the GPU instead of serializing on per-atlas dispatches. Every invocation
// writes exactly one u32 into `out[item]` — its own slot, no atomics, no
// cross-invocation communication. The host copies `out` back and reduces the
// per-item counts to per-atlas `u64` sums in stable index order, so the
// result is bit-identical across runs, backends, and group sizes.
//
// # Scored quantity
//
// For window size `s` at atlas position `(wx, wy)` the shader builds a
// row-major `s*s`-bit pattern, bit `j*s + k` = atlas pixel `(wx+k, wy+j)`.
// It then counts glyph placements whose same-shaped window pattern equals
// it (a "match"). Blank (all-zero) atlas windows never match. The host
// aggregates per-item counts into
//   matches         = #windows with >= 1 matching placement,
//   weighted_matches= total number of matching placements,
// summed over the host-selected window sizes (see `WINDOW_SIZES` in
// `train_gpu.rs`; sizes and their per-size position counts arrive as params,
// so this shader is independent of the concrete size set).
//
// # Integer-only determinism
//
// All arithmetic is u32 (WGSL has no u64); no floats, no RNG, no wall clock.
// Patterns fit u32 because the host validates `s*s <= 32` bits per window.
//
// # Bit conventions
//
// - Atlas rows are uploaded as little-endian u32 pairs (lo = bits 0..=31,
//   hi = bits 32..=63) with atlas bit `x` = `1 << x` — the `TrainedAtlas`
//   convention.
// - Glyph rows keep the font's MSB-left byte convention (bit 7 = column 0),
//   packed two little-endian u32 words per glyph (bytes 0..=3 then 4..=7).
// Both are re-based inside the shader to a common "field bit k = pixel
// column k within the window" layout before comparison, so the same helper
// shape can be mirrored exactly by the CPU reference in `train_gpu.rs`.

/// Host-mirrored run parameters (train_gpu.rs `Params`): eighteen u32 words,
/// passed as a read-only storage buffer so plain scalar alignment applies.
struct Params {
    /// Total number of glyphs uploaded in `glyph_words`.
    glyph_count: u32,
    /// Glyphs scored per work item (host-side chunking constant).
    glyphs_per_chunk: u32,
    /// First glyph-chunk index covered by this pass.
    chunk_base: u32,
    /// Number of glyph-chunk indices covered by this pass (1..=MAX_PASS_ITEMS).
    chunk_span: u32,
    /// Total window positions per atlas, summed over all sizes.
    windows_per_atlas: u32,
    /// Atlas index of the first (atlas, window) pair in this pass.
    atlas_base: u32,
    /// Pair index relative to `atlas_base` at the start of this pass.
    pair_base_rel: u32,
    /// Work items dispatched in this pass (bounded by the host).
    pass_items: u32,
    /// Shared batch atlas shape (all atlases share it; host-validated).
    atlas_width: u32,
    /// Shared batch atlas shape.
    atlas_height: u32,
    /// Window size slot 0 (host-validated: 1..=5, `s*s <= 32`).
    size0: u32,
    /// Number of positions for `size0` (0 when it does not fit the shape).
    count0: u32,
    /// Window size slot 1.
    size1: u32,
    /// Number of positions for `size1`.
    count1: u32,
    /// Window size slot 2.
    size2: u32,
    /// Number of positions for `size2`.
    count2: u32,
    /// Window size slot 3.
    size3: u32,
    /// Number of positions for `size3`.
    count3: u32,
}

@group(0) @binding(0) var<storage, read> params: Params;
/// One u32 match count per work item; slot `i` is written by exactly the
/// invocation handling item `i` of this pass.
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
/// Glyph bytes: two little-endian u32 words per glyph, MSB-left row bytes.
@group(0) @binding(2) var<storage, read> glyph_words: array<u32>;
/// Atlas rows: two little-endian u32 words per row, bit `x` = `1 << x`,
/// atlases concatenated back to back (`atlas_height * 2` words each).
@group(0) @binding(3) var<storage, read> atlas_words: array<u32>;

/// The `s` consecutive atlas-row bits starting at column `ax`, with bit 0 =
/// leftmost window column. Handles windows straddling the u32 row halves.
fn atlas_row_field(row: u32, ax: u32, s: u32) -> u32 {
    let lo = atlas_words[row * 2u];
    let hi = atlas_words[row * 2u + 1u];
    let mask = (1u << s) - 1u;
    if (ax + s) <= 32u {
        return (lo >> ax) & mask;
    }
    if (ax >= 32u) {
        return (hi >> (ax - 32u)) & mask;
    }
    // Window straddles the halves: stitch low tail and high head.
    return ((lo >> ax) | (hi << (32u - ax))) & mask;
}

/// The `s*s` atlas window pattern at `(wx, wy)` of atlas `atlas`:
/// bit `j*s + k` = pixel `(wx+k, wy+j)`.
fn atlas_window_pattern(atlas: u32, wx: u32, wy: u32, s: u32) -> u32 {
    var pattern = 0u;
    var j = 0u;
    loop {
        if (j >= s) {
            break;
        }
        let row = atlas * params.atlas_height + wy + j;
        pattern = pattern | (atlas_row_field(row, wx, s) << (j * s));
        j = j + 1u;
    }
    return pattern;
}

/// One glyph row byte (rows 0..=7 top to bottom, bit 7 = column 0).
fn glyph_row_byte(glyph: u32, row: u32) -> u32 {
    let word = glyph_words[glyph * 2u + row / 4u];
    return (word >> (24u - (row % 4u) * 8u)) & 0xFFu;
}

/// The `s*s` glyph window pattern at `(gx, gy)`: bit `j*s + k` = pixel
/// `(gx+k, gy+j)` — the same orientation as `atlas_window_pattern`.
fn glyph_window_pattern(glyph: u32, gx: u32, gy: u32, s: u32) -> u32 {
    var pattern = 0u;
    var j = 0u;
    loop {
        if (j >= s) {
            break;
        }
        let byte = glyph_row_byte(glyph, gy + j);
        var k = 0u;
        loop {
            if (k >= s) {
                break;
            }
            let bit = (byte >> (7u - gx - k)) & 1u;
            pattern = pattern | (bit << (j * s + k));
            k = k + 1u;
        }
        j = j + 1u;
    }
    return pattern;
}

// WORKGROUP_SIZE in train_gpu.rs is the dispatch-math mirror of this
// constant; keep the two in sync.
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let item = gid.x;
    if (item >= params.pass_items) {
        return; // tail invocation of the last workgroup
    }

    // Decode this pass's contiguous item range: low index = glyph chunk,
    // high index = (atlas, window) pair. All u32; the host keeps every
    // intermediate below 2^32 (see the pass plan in train_gpu.rs).
    let chunk = params.chunk_base + item % params.chunk_span;
    let pair_rel = params.pair_base_rel + item / params.chunk_span;
    let atlas = params.atlas_base + pair_rel / params.windows_per_atlas;
    let rem = pair_rel % params.windows_per_atlas;

    // Linear window index -> (size, position within that size). Sizes are
    // stored as prefix-sum slots: counts of 0 (size does not fit) skip
    // naturally.
    var size: u32;
    var pos: u32;
    if (rem < params.count0) {
        size = params.size0;
        pos = rem;
    } else if (rem - params.count0 < params.count1) {
        size = params.size1;
        pos = rem - params.count0;
    } else if (rem - params.count0 - params.count1 < params.count2) {
        size = params.size2;
        pos = rem - params.count0 - params.count1;
    } else {
        size = params.size3;
        pos = rem - params.count0 - params.count1 - params.count2;
    }
    let x_span = params.atlas_width - size + 1u;
    let wy = pos / x_span;
    let wx = pos % x_span;

    var count = 0u;
    let pattern = atlas_window_pattern(atlas, wx, wy, size);
    if (pattern != 0u) {
        let g0 = chunk * params.glyphs_per_chunk;
        let g1 = min(g0 + params.glyphs_per_chunk, params.glyph_count);
        var glyph = g0;
        loop {
            if (glyph >= g1) {
                break;
            }
            // Every glyph placement where the window fits the 8x8 cell.
            var gy = 0u;
            loop {
                if (gy > 8u - size) {
                    break;
                }
                var gx = 0u;
                loop {
                    if (gx > 8u - size) {
                        break;
                    }
                    if (glyph_window_pattern(glyph, gx, gy, size) == pattern) {
                        count = count + 1u;
                    }
                    gx = gx + 1u;
                }
                gy = gy + 1u;
            }
            glyph = glyph + 1u;
        }
    }
    out[item] = count;
}
