//! Optional GPU (wgpu compute) scorer for parallel atlas-population window
//! scoring, sized for generational/island trainer batches that must rank
//! thousands of candidate [`TrainedAtlas`] grids against the full glyph set.
//!
//! This module is compiled only under the `gpu-training` cargo feature
//! (default off), so plain builds and tests never link wgpu. The CPU
//! reference in this module is available independently of any GPU device and
//! produces exactly the scores the GPU path produces.
//!
//! # Score semantics (identical on CPU and GPU)
//!
//! For every window size `s` in [`WINDOW_SIZES`] that fits the shared batch
//! atlas shape `(w, h)` (i.e. `s <= min(w, h)`), the scorer enumerates every
//! window position `(wx, wy)` with `wx + s <= w`, `wy + s <= h` — windows
//! may cross the 8-px cell grid freely. Each window is scored against the
//! glyph corpus at arbitrary glyph positions:
//!
//! - **Pattern** — a window's `s*s` bits packed row-major into a `u32`, bit
//!   `j*s + k` = pixel `(wx+k, wy+j)`. A window is *blank* iff its pattern
//!   is 0; blank windows are never counted on either side.
//! - **Occurrences** — the number of glyph placements whose same-shaped
//!   window pattern equals the atlas window pattern: every glyph and every
//!   `(gx, gy)` with `gx + s <= 8`, `gy + s <= 8` is tested, so patterns
//!   match at arbitrary positions inside glyphs, not only cell-aligned
//!   offsets.
//!
//! Per atlas:
//! - `matches` — number of nonblank window positions with at least one
//!   occurrence in the corpus (`u64`).
//! - `weighted_matches` — total occurrence count over those window
//!   positions (`u64`): positions matching frequent patches weigh more.
//!
//! Results are exact, integer-only, and independent of batch size, workgroup
//! size, and iteration count. One [`GpuWindowScore`] is returned per input
//! atlas, in input order.
//!
//! # GPU dispatch and reduction determinism
//!
//! The batch is decomposed into independent work items
//! `(atlas, window, glyph-chunk)`; with the default [`GLYPHS_PER_CHUNK`]
//! chunking, a 64x64 batch of a few thousand candidates yields tens of
//! millions of work items, so the GPU stays saturated (no per-atlas
//! dispatches). The WGSL kernel (`train_gpu.wgsl`, embedded via
//! `include_str!`) writes exactly one `u32` occurrence count per work item
//! into its own output slot — no atomics, no inter-invocation traffic, no
//! floating point. The host copies the `u32` slots back and reduces them
//! into the `u64` per-atlas sums in stable index order, which makes results
//! bit-identical across runs, adapters, and workgroup sizes.
//!
//! Large batches are cut into bounded passes of at most [`MAX_PASS_ITEMS`]
//! output slots each; every pass covers *all* glyph chunks of its
//! `(atlas, window)` pair range, so pair scores are finalized per pass and
//! accumulation is plain integer addition on the CPU. Concurrent
//! [`GpuScorer::score_atlases`] calls on one scorer are serialized
//! internally (the shared pass buffers are mutex-protected), so results
//! stay bit-identical regardless of thread interleaving.
//!
//! # Errors
//!
//! - Empty `glyphs` or empty `atlases` yield `Ok(vec![])` (nothing to
//!   score) — before any other check.
//! - Atlases that do not all share one `(width, height)` shape yield
//!   `Err("score_atlases: …")` (the kernel enumerates one shared shape).
//!   Atlas dimensions themselves are always 1..=64 by [`TrainedAtlas`]
//!   construction; shapes smaller than the smallest window size are legal
//!   and simply score all-zero.
//! - Batch-size caps ([`MAX_BATCH_ATLASES`], [`MAX_BATCH_GLYPHS`]) yield
//!   `Err` with the same `score_atlases:` prefix rather than overflowing the
//!   kernel's `u32` indexing. Upload sizes are additionally checked against
//!   the acquired device's actual storage-buffer binding limit and fail
//!   with the same prefix, so an oversized batch returns a documented
//!   `Err` instead of a wgpu validation panic.
//! - GPU acquisition failures yield `Err("gpu unavailable: …")` — callers
//!   and tests match on the [`UNAVAILABLE_PREFIX`] to fall back to
//!   [`score_atlases_cpu`]. Runtime device failures after acquisition are
//!   prefixed `"gpu error: …"` instead, so a real defect can never masquerade
//!   as "no GPU here"; that prefix also covers a poisoned pass lock (a panic
//!   while a pass was in flight), which subsequent calls report as `Err`
//!   rather than panicking themselves.
//! - Readback buffers are always unmapped once mapped, on success and on
//!   every error path, so a single failed readback cannot poison later
//!   calls.
//!
//! # Example
//!
//! ```ignore
//! let scores = train_gpu::score_atlases(&glyphs, &candidates)?;
//! let best = scores.iter().enumerate().max_by_key(|(_, s)| s.matches);
//! ```

use std::sync::{Mutex, mpsc};
use std::task::{Context, Poll, Waker};

use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferSize,
    BufferUsages, CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline,
    ComputePipelineDescriptor, Device, DeviceDescriptor, Instance, InstanceDescriptor, Limits,
    MapMode, PipelineLayout, PipelineLayoutDescriptor, PollType, Queue, RequestAdapterOptions,
    ShaderModuleDescriptor, ShaderSource, ShaderStages,
};

use crate::parts::TrainedAtlas;

/// Window sizes (square, in pixels) scored against every atlas position.
///
/// 2..=5 matches the trained parts codec's slot-2 patch range
/// (`max_patch_size = 5`), and the largest pattern needs 5*5 = 25 bits, so
/// every window still packs into a single `u32` on both the CPU reference
/// and the WGSL kernel. Sizes >= 6 would overflow that packing and require
/// a coordinated `u64` repack on both sides; grow this array only together
/// with the `Params` size slots in `train_gpu.wgsl`.
pub const WINDOW_SIZES: [u8; 4] = [2, 3, 4, 5];

/// Glyphs scored per GPU work item. The chunk size balances parallelism
/// (more, smaller work items) against per-item overhead; 64 keeps each
/// item's `u32` occurrence count far below overflow (64 glyphs x 126
/// placements across sizes 2..=5 = 8064) and turns a 6953-glyph corpus
/// into 109 independent chunks.
pub const GLYPHS_PER_CHUNK: usize = 64;

/// Per-pass bound on GPU work items (= output slots copied back per
/// submission). Bounded, not batch-sized: any batch is cut into consecutive
/// passes.
const MAX_PASS_ITEMS: u32 = 1 << 22;

/// Largest atlas batch accepted (keeps every kernel-side index in `u32`).
pub const MAX_BATCH_ATLASES: usize = 1 << 20;

/// Largest glyph count accepted. `GLYPHS_PER_CHUNK * MAX_PASS_ITEMS` keeps
/// the whole corpus inside a single pass-level chunk range, which is what
/// lets each pass finalize whole `(atlas, window)` pairs without cross-pass
/// pair state.
pub const MAX_BATCH_GLYPHS: usize = GLYPHS_PER_CHUNK * MAX_PASS_ITEMS as usize;

/// Error prefix for "no usable GPU adapter/device" outcomes. Callers and
/// tests match on this prefix to fall back to the CPU path.
pub const UNAVAILABLE_PREFIX: &str = "gpu unavailable";

/// Error prefix for runtime device failures after a scorer was acquired.
const ERROR_PREFIX: &str = "gpu error";

/// The WGSL kernel, embedded into the crate binary.
const SHADER: &str = include_str!("train_gpu.wgsl");

/// Invocations per workgroup. Every invocation handles one work item, so
/// this is purely a scheduling granularity choice.
const WORKGROUP_SIZE: u32 = 256;

/// Per-atlas window-match score (one per input atlas, in input order).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuWindowScore {
    /// Nonblank window positions that occur at least once in the corpus.
    pub matches: u64,
    /// Total corpus occurrences over those window positions.
    pub weighted_matches: u64,
}

/// Number of window positions scored per atlas of the given shape (all
/// [`WINDOW_SIZES`] that fit). Useful for sizing batches before scoring.
pub fn windows_per_atlas(width: u8, height: u8) -> u64 {
    let (w, h) = (u32::from(width), u32::from(height));
    WINDOW_SIZES
        .iter()
        .filter(|&&s| u32::from(s) <= w && u32::from(s) <= h)
        .map(|&s| {
            let s = u32::from(s);
            u64::from(w - s + 1) * u64::from(h - s + 1)
        })
        .sum()
}

// ---------------------------------------------------------------------------
// Shared batch validation
// ---------------------------------------------------------------------------

/// All atlases in a batch must share one shape (the kernel enumerates a
/// single window layout). Dimensions are already validated 1..=64 by
/// `TrainedAtlas` construction.
fn uniform_shape(atlases: &[TrainedAtlas]) -> Result<(u8, u8), String> {
    let first = &atlases[0];
    let (w, h) = (first.width(), first.height());
    for (i, atlas) in atlases.iter().enumerate() {
        if atlas.width() != w || atlas.height() != h {
            return Err(format!(
                "score_atlases: batch atlases must share one shape, \
                 but atlas 0 is {w}x{h} and atlas {i} is {}x{}",
                atlas.width(),
                atlas.height()
            ));
        }
    }
    Ok((w, h))
}

/// Shared input validation for both paths. `Ok(Some((w, h)))` = proceed;
/// `Ok(None)` = empty input, the caller returns an empty result.
fn validate_batch(
    glyphs: &[[u8; 8]],
    atlases: &[TrainedAtlas],
) -> Result<Option<(u8, u8)>, String> {
    if glyphs.is_empty() || atlases.is_empty() {
        return Ok(None);
    }
    if glyphs.len() > MAX_BATCH_GLYPHS {
        return Err(format!(
            "score_atlases: glyph count {} exceeds the supported maximum {MAX_BATCH_GLYPHS}",
            glyphs.len()
        ));
    }
    if atlases.len() > MAX_BATCH_ATLASES {
        return Err(format!(
            "score_atlases: atlas count {} exceeds the supported maximum {MAX_BATCH_ATLASES}",
            atlases.len()
        ));
    }
    Ok(Some(uniform_shape(atlases)?))
}

// ---------------------------------------------------------------------------
// CPU reference path
// ---------------------------------------------------------------------------

/// The `s*s` atlas window pattern at `(wx, wy)`: bit `j*s + k` = pixel
/// `(wx+k, wy+j)`, with atlas bit `x` = `1 << x` (the `TrainedAtlas`
/// convention). Mirrors the WGSL `atlas_window_pattern` exactly.
fn atlas_window_pattern(rows: &[u64], wx: u32, wy: u32, s: u8) -> u32 {
    let mask = (1u64 << s) - 1;
    let mut pattern = 0u32;
    for j in 0..u32::from(s) {
        let field = ((rows[(wy + j) as usize] >> wx) & mask) as u32;
        pattern |= field << (j * u32::from(s));
    }
    pattern
}

/// The `s*s` glyph window pattern at `(gx, gy)`: bit `j*s + k` = pixel
/// `(gx+k, gy+j)`, with glyph row bytes MSB-left (bit 7 = column 0).
/// Mirrors the WGSL `glyph_window_pattern` exactly.
fn glyph_window_pattern(glyph: &[u8; 8], gx: u32, gy: u32, s: u8) -> u32 {
    let mut pattern = 0u32;
    for j in 0..u32::from(s) {
        let byte = u32::from(glyph[(gy + j) as usize]);
        for k in 0..u32::from(s) {
            let bit = (byte >> (7 - gx - k)) & 1;
            pattern |= bit << (j * u32::from(s) + k);
        }
    }
    pattern
}

/// Occurrences of `pattern` across every glyph placement it fits. `u64`
/// because the host reduction sums into `u64` per-atlas totals: at the
/// batch cap (268M glyphs x 126 placements) a `u32` counter would wrap.
fn glyph_occurrences(glyphs: &[[u8; 8]], pattern: u32, s: u8) -> u64 {
    let max = 8 - u32::from(s);
    let mut count = 0u64;
    for glyph in glyphs {
        for gy in 0..=max {
            for gx in 0..=max {
                if glyph_window_pattern(glyph, gx, gy, s) == pattern {
                    count += 1;
                }
            }
        }
    }
    count
}

/// CPU reference implementation of the scoring contract; the GPU path must
/// produce exactly this output (see the module docs for the semantics).
/// Deliberately direct: it is a validation oracle, not an optimized scorer.
pub fn score_atlases_cpu(
    glyphs: &[[u8; 8]],
    atlases: &[TrainedAtlas],
) -> Result<Vec<GpuWindowScore>, String> {
    let Some((w, h)) = validate_batch(glyphs, atlases)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(atlases.len());
    for atlas in atlases {
        let rows = atlas.rows();
        let mut score = GpuWindowScore::default();
        for &s in &WINDOW_SIZES {
            let s32 = u32::from(s);
            if s32 > u32::from(w) || s32 > u32::from(h) {
                continue; // size does not fit this shape
            }
            for wy in 0..=(u32::from(h) - s32) {
                for wx in 0..=(u32::from(w) - s32) {
                    let pattern = atlas_window_pattern(rows, wx, wy, s);
                    if pattern == 0 {
                        continue; // blank windows never count
                    }
                    let occurrences = glyph_occurrences(glyphs, pattern, s);
                    if occurrences > 0 {
                        score.matches += 1;
                        score.weighted_matches += occurrences;
                    }
                }
            }
        }
        out.push(score);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// GPU data layout (mirrors the WGSL bindings)
// ---------------------------------------------------------------------------

/// Per-pass parameter block, field-for-field mirror of the WGSL `Params`
/// struct (eighteen little-endian u32 words, read as a storage buffer).
struct Params([u32; 18]);

impl Params {
    fn bytes(&self) -> Vec<u8> {
        self.0.iter().flat_map(|word| word.to_le_bytes()).collect()
    }
}

/// Glyphs as two little-endian u32 words per glyph: word 0 packs row bytes
/// 0..=3 MSB-first (`(b0<<24)|(b1<<16)|(b2<<8)|b3`), word 1 rows 4..=7.
fn glyph_words(glyphs: &[[u8; 8]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(glyphs.len() * 8);
    for glyph in glyphs {
        for half in [&glyph[0..4], &glyph[4..8]] {
            let word = (u32::from(half[0]) << 24)
                | (u32::from(half[1]) << 16)
                | (u32::from(half[2]) << 8)
                | u32::from(half[3]);
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    out
}

/// Atlas rows as two little-endian u32 words per row (lo = bits 0..=31,
/// hi = bits 32..=63; bit `x` = `1 << x`), atlases concatenated.
fn atlas_words(atlases: &[TrainedAtlas]) -> Vec<u8> {
    let rows_per_atlas = atlases[0].height() as usize;
    let mut out = Vec::with_capacity(atlases.len() * rows_per_atlas * 8);
    for atlas in atlases {
        for &row in atlas.rows() {
            out.extend_from_slice(&(row as u32).to_le_bytes());
            out.extend_from_slice(&((row >> 32) as u32).to_le_bytes());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// GPU path
// ---------------------------------------------------------------------------

/// One bounded GPU submission: a contiguous `(atlas, window)` pair range
/// times the full glyph-chunk range. Work items are laid out pair-major so
/// each pair's per-chunk counts are contiguous on readback.
struct PassPlan {
    chunk_count: u32,
    atlas_base: u32,
    pair_base_rel: u32,
    items: u32,
}

impl PassPlan {
    /// Global pair index of this pass's first `(atlas, window)` pair.
    fn pair_base(&self, windows: u32) -> u64 {
        u64::from(self.atlas_base) * u64::from(windows) + u64::from(self.pair_base_rel)
    }
}

/// Static per-batch scoring shape shared by every pass of one batch.
struct BatchShape {
    glyph_count: u32,
    chunk_count: u32,
    sizes: [u32; 4],
    size_counts: [u32; 4],
    windows: u32,
    width: u8,
    height: u8,
}

impl BatchShape {
    /// The pass parameter block for one submission.
    fn params(&self, plan: &PassPlan) -> Params {
        Params([
            self.glyph_count,        // glyph_count
            GLYPHS_PER_CHUNK as u32, // glyphs_per_chunk
            0,                       // chunk_base: one pass covers all chunks
            plan.chunk_count,        // chunk_span
            self.windows,            // windows_per_atlas
            plan.atlas_base,         // atlas_base
            plan.pair_base_rel,      // pair_base_rel
            plan.items,              // pass_items
            u32::from(self.width),   // atlas_width
            u32::from(self.height),  // atlas_height
            self.sizes[0],           // size0
            self.size_counts[0],     // count0
            self.sizes[1],           // size1
            self.size_counts[1],     // count1
            self.sizes[2],           // size2
            self.size_counts[2],     // count2
            self.sizes[3],           // size3
            self.size_counts[3],     // count3
        ])
    }
}

/// Cut `total_pairs` into passes of at most `pass_limit` items each (the
/// production caller passes [`MAX_PASS_ITEMS`; tests inject small bounds to
/// exercise real multi-pass batches). Requires `chunk_count <= pass_limit`
/// (enforced by [`MAX_BATCH_GLYPHS`] for production), so one pass
/// finalizes whole pairs.
fn pass_plans(total_pairs: u64, chunk_count: u32, windows: u32, pass_limit: u32) -> Vec<PassPlan> {
    let pairs_per_pass = (u64::from(pass_limit) / u64::from(chunk_count)).max(1);
    let mut plans = Vec::new();
    let mut pos = 0u64;
    while pos < total_pairs {
        let pairs = (total_pairs - pos).min(pairs_per_pass);
        plans.push(PassPlan {
            chunk_count,
            atlas_base: (pos / u64::from(windows)) as u32,
            pair_base_rel: (pos % u64::from(windows)) as u32,
            items: (pairs * u64::from(chunk_count)) as u32,
        });
        pos += pairs;
    }
    plans
}

/// Reduce one pass's per-work-item `u32` counts into the per-atlas `u64`
/// sums. Counts arrive pair-major and each pass covers all chunks of its
/// pairs, so a pair's occurrences are finalized right here — plain integer
/// addition in stable index order, no floating point anywhere.
fn attribute_pass(
    scores: &mut [GpuWindowScore],
    pair_base: u64,
    windows: u32,
    chunk_count: u32,
    counts: &[u32],
) {
    let chunks = u64::from(chunk_count);
    let windows64 = u64::from(windows);
    let pairs = counts.len() as u64 / chunks;
    for p in 0..pairs {
        let mut occurrences = 0u64;
        for item in 0..chunks as usize {
            occurrences += u64::from(counts[p as usize * chunks as usize + item]);
        }
        if occurrences > 0 {
            let atlas = ((pair_base + p) / windows64) as usize;
            scores[atlas].matches += 1;
            scores[atlas].weighted_matches += occurrences;
        }
    }
}

/// Drives a wgpu future that resolves immediately on native backends.
/// `None` = the future stayed pending (no native adapter resolved), which
/// callers report as an availability error.
fn block_ready<F: Future>(future: F) -> Option<F::Output> {
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let mut future = std::pin::pin!(future);
    match future.as_mut().poll(&mut context) {
        Poll::Ready(output) => Some(output),
        Poll::Pending => None,
    }
}

/// A reusable GPU scoring context: device, pipeline, and the two fixed-size
/// pass buffers. Create one and reuse it across batches to amortize device
/// setup; [`score_atlases`] is the one-shot convenience wrapper.
///
/// Scoring borrows no external state and every call is deterministic.
/// Concurrent [`GpuScorer::score_atlases`] calls on one scorer are safe:
/// the shared pass output/readback buffers are serialized internally by a
/// mutex, and interleaved calls still produce bit-identical per-batch
/// results. If that mutex is ever poisoned (a panic while a pass is in
/// flight), later calls return an `Err` under the `"gpu error"` prefix
/// instead of panicking themselves.
pub struct GpuScorer {
    device: Device,
    queue: Queue,
    pipeline: ComputePipeline,
    /// Output slots for one pass (`MAX_PASS_ITEMS` u32 words).
    out_buf: Buffer,
    /// Copy target for readback of one pass.
    read_buf: Buffer,
    /// Serializes the submit → copy → map → read → unmap sequence that
    /// touches [`GpuScorer::out_buf`] and [`GpuScorer::read_buf`].
    pass_lock: Mutex<()>,
}

impl GpuScorer {
    /// Acquires a compute device and compiles the scoring pipeline.
    ///
    /// Fails with the [`UNAVAILABLE_PREFIX`] error prefix when no adapter or
    /// device can be acquired (headless machines, no backend compiled in),
    /// and with the `"gpu error"` prefix when the fixed pass buffers exceed
    /// the acquired device's limits.
    pub fn new() -> Result<Self, String> {
        Self::new_inner(Limits::default())
    }

    /// Device-limit-parameterized constructor. Production uses default
    /// limits; tests shrink the storage-binding limit to exercise the
    /// documented oversized-batch error path.
    fn new_inner(limits: Limits) -> Result<Self, String> {
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
        let adapter = block_ready(instance.request_adapter(&RequestAdapterOptions::default()))
            .ok_or_else(|| {
                format!(
                    "{UNAVAILABLE_PREFIX}: adapter request did not resolve \
                     (no native adapter available)"
                )
            })?
            .map_err(|e| format!("{UNAVAILABLE_PREFIX}: {e}"))?;
        let (device, queue) = block_ready(adapter.request_device(&DeviceDescriptor {
            required_limits: limits,
            ..DeviceDescriptor::default()
        }))
        .ok_or_else(|| format!("{UNAVAILABLE_PREFIX}: device request did not resolve"))?
        .map_err(|e| format!("{UNAVAILABLE_PREFIX}: {e}"))?;

        let bytes = u64::from(MAX_PASS_ITEMS) * 4;
        let device_limits = device.limits();
        if bytes > device_limits.max_storage_buffer_binding_size
            || bytes > device_limits.max_buffer_size
        {
            return Err(format!(
                "{ERROR_PREFIX}: pass output buffer ({bytes} B) exceeds the \
                 device limits (binding {}, buffer {} B)",
                device_limits.max_storage_buffer_binding_size, device_limits.max_buffer_size
            ));
        }

        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("train_gpu.wgsl"),
            source: ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = Self::pipeline_layout(&device);
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("train_gpu score"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let out_buf = device.create_buffer(&BufferDescriptor {
            label: Some("train_gpu out"),
            size: bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buf = device.create_buffer(&BufferDescriptor {
            label: Some("train_gpu read"),
            size: bytes,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(GpuScorer {
            device,
            queue,
            pipeline,
            out_buf,
            read_buf,
            pass_lock: Mutex::new(()),
        })
    }

    fn pipeline_layout(device: &Device) -> PipelineLayout {
        let storage = |read_only: bool, min_bytes: u64| BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: Some(
                BufferSize::new(min_bytes).expect("binding sizes are static and non-zero"),
            ),
        };
        let entries = [
            // 0: params (read-only storage to keep plain u32 alignment).
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                ty: storage(true, 72),
                count: None,
            },
            // 1: per-work-item output counts.
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::COMPUTE,
                ty: storage(false, 4),
                count: None,
            },
            // 2: glyph corpus words.
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::COMPUTE,
                ty: storage(true, 4),
                count: None,
            },
            // 3: atlas candidate words.
            BindGroupLayoutEntry {
                binding: 3,
                visibility: ShaderStages::COMPUTE,
                ty: storage(true, 4),
                count: None,
            },
        ];
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("train_gpu bgl"),
            entries: &entries,
        });
        device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("train_gpu pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        })
    }

    /// Scores one batch on the GPU. See the module docs for semantics,
    /// error cases, and the reduction contract.
    pub fn score_atlases(
        &self,
        glyphs: &[[u8; 8]],
        atlases: &[TrainedAtlas],
    ) -> Result<Vec<GpuWindowScore>, String> {
        self.score_atlases_with_pass_limit(glyphs, atlases, MAX_PASS_ITEMS)
    }

    /// Scoring core. `pass_limit` bounds the per-pass work-item count
    /// (≤ [`MAX_PASS_ITEMS`], which sizes the fixed pass buffers);
    /// production always passes [`MAX_PASS_ITEMS`], tests inject small
    /// bounds to exercise real multi-pass batches.
    fn score_atlases_with_pass_limit(
        &self,
        glyphs: &[[u8; 8]],
        atlases: &[TrainedAtlas],
        pass_limit: u32,
    ) -> Result<Vec<GpuWindowScore>, String> {
        let Some((w, h)) = validate_batch(glyphs, atlases)? else {
            return Ok(Vec::new());
        };

        // Per-size position counts in the shader's prefix-sum slot order.
        let mut sizes = [0u32; 4];
        let mut size_counts = [0u32; 4];
        let mut windows = 0u32;
        for (slot, &s) in WINDOW_SIZES.iter().enumerate() {
            let s32 = u32::from(s);
            sizes[slot] = s32;
            size_counts[slot] = if s32 <= u32::from(w) && s32 <= u32::from(h) {
                let n = (u32::from(w) - s32 + 1) * (u32::from(h) - s32 + 1);
                windows += n;
                n
            } else {
                0
            };
        }
        if windows == 0 {
            // Shape smaller than the smallest window: all scores zero.
            return Ok(vec![GpuWindowScore::default(); atlases.len()]);
        }

        // Pre-check the uploads against the acquired device's actual
        // storage-binding limit so oversized batches get the documented
        // `score_atlases:` Err instead of a wgpu validation panic at bind.
        let device_limits = self.device.limits();
        let storage_limit = device_limits.max_storage_buffer_binding_size;
        let glyph_bytes = glyphs.len() * 8;
        let atlas_bytes = atlases.len() * usize::from(h) * 8;
        if u64::try_from(glyph_bytes).unwrap_or(u64::MAX) > storage_limit {
            return Err(format!(
                "score_atlases: glyph upload ({glyph_bytes} B) exceeds the device \
                 storage-buffer binding limit ({storage_limit} B)"
            ));
        }
        if u64::try_from(atlas_bytes).unwrap_or(u64::MAX) > storage_limit {
            return Err(format!(
                "score_atlases: atlas upload ({atlas_bytes} B) exceeds the device \
                 storage-buffer binding limit ({storage_limit} B)"
            ));
        }

        let chunk_count = glyphs.len().div_ceil(GLYPHS_PER_CHUNK) as u32;
        if pass_limit == 0 || u64::from(pass_limit) < u64::from(chunk_count) {
            // Internal contract (production caps guarantee it; tests honor
            // it): every pass must cover whole pairs within the pass
            // buffers.
            return Err(format!(
                "score_atlases: pass limit {pass_limit} below the batch glyph-chunk \
                 count {chunk_count}"
            ));
        }
        let total_pairs = atlases.len() as u64 * u64::from(windows);
        let plans = pass_plans(total_pairs, chunk_count, windows, pass_limit);

        // Upload corpus + candidates once, reuse across passes (buffer
        // conventions documented at the WGSL bindings and packers above).
        let glyph_buf = self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some("train_gpu glyphs"),
            contents: &glyph_words(glyphs),
            usage: BufferUsages::STORAGE,
        });
        let atlas_buf = self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some("train_gpu atlases"),
            contents: &atlas_words(atlases),
            usage: BufferUsages::STORAGE,
        });
        let params_buf = self.device.create_buffer(&BufferDescriptor {
            label: Some("train_gpu params"),
            size: 72,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = self.bind_group(&glyph_buf, &atlas_buf, &params_buf);

        let mut scores = vec![GpuWindowScore::default(); atlases.len()];
        let batch = BatchShape {
            glyph_count: glyphs.len() as u32,
            chunk_count,
            sizes,
            size_counts,
            windows,
            width: w,
            height: h,
        };
        for plan in &plans {
            let counts = self.run_pass(&batch.params(plan), plan, &params_buf, &bind)?;
            attribute_pass(
                &mut scores,
                plan.pair_base(windows),
                windows,
                chunk_count,
                &counts,
            );
        }
        Ok(scores)
    }

    fn bind_group(&self, glyph_buf: &Buffer, atlas_buf: &Buffer, params_buf: &Buffer) -> BindGroup {
        let bgl = self.pipeline.get_bind_group_layout(0);
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("train_gpu bg"),
            layout: &bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.out_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: glyph_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: atlas_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Submits one pass and returns its per-work-item `u32` counts in
    /// dispatch order (pair-major, then chunk).
    ///
    /// The whole submit → copy → map → read → unmap sequence holds
    /// [`GpuScorer::pass_lock`]: the shared output/readback buffers must
    /// not interleave between concurrent scoring calls. A poisoned lock
    /// (panic while a pass was in flight) becomes an `Err`, never a panic.
    fn run_pass(
        &self,
        params: &Params,
        plan: &PassPlan,
        params_buf: &Buffer,
        bind: &BindGroup,
    ) -> Result<Vec<u32>, String> {
        let _pass_guard = match self.pass_lock.lock() {
            Ok(guard) => guard,
            Err(_) => {
                return Err(format!(
                    "{ERROR_PREFIX}: scorer pass lock poisoned by a previous panic"
                ));
            }
        };
        self.queue.write_buffer(params_buf, 0, &params.bytes());

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("train_gpu pass"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("train_gpu score"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind, &[]);
            let workgroups = plan.items.div_ceil(WORKGROUP_SIZE);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        let bytes = u64::from(plan.items) * 4;
        encoder.copy_buffer_to_buffer(&self.out_buf, 0, &self.read_buf, 0, bytes);
        let submission = self.queue.submit(Some(encoder.finish()));

        let (sender, receiver) = mpsc::channel();
        self.read_buf
            .slice(0..bytes)
            .map_async(MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        // Wait for THIS submission specifically, not "whatever is most
        // recent at poll time": the dispatch and the copy back are one
        // submission, and the map callback must not fire before both land.
        let wait = match submission {
            Some(index) => PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            },
            None => PollType::wait_indefinitely(),
        };
        self.device
            .poll(wait)
            .map_err(|e| format!("{ERROR_PREFIX}: device poll failed: {e}"))?;
        receiver
            .recv()
            .map_err(|_| format!("{ERROR_PREFIX}: map callback was dropped"))?
            .map_err(|e| format!("{ERROR_PREFIX}: buffer map failed: {e}"))?;
        // From here the buffer IS mapped: read through a closure so the
        // guaranteed `unmap` runs on every exit path — one failed readback
        // must not leave the read buffer mapped (and poisoned) for all
        // later calls.
        let counts = (|| -> Result<Vec<u32>, String> {
            let view = self
                .read_buf
                .get_mapped_range(0..bytes)
                .map_err(|e| format!("{ERROR_PREFIX}: buffer view failed: {e}"))?;
            let mut counts = Vec::with_capacity(plan.items as usize);
            // Readback words are little-endian u32s; plain index slicing
            // keeps this cast-free without the unstable `array_chunks`.
            for i in 0..view.len() / 4 {
                let word: [u8; 4] = view[i * 4..i * 4 + 4]
                    .try_into()
                    .expect("slices are 4 bytes");
                counts.push(u32::from_le_bytes(word));
            }
            drop(view);
            Ok(counts)
        })();
        self.read_buf.unmap();
        counts
    }
}

/// One-shot convenience: acquire a device, score one batch, drop the
/// context. Prefer reusing a [`GpuScorer`] across batches — device setup
/// dominates small batches (measured in the ignored `gpu_bench_*` tests).
pub fn score_atlases(
    glyphs: &[[u8; 8]],
    atlases: &[TrainedAtlas],
) -> Result<Vec<GpuWindowScore>, String> {
    let scorer = GpuScorer::new()?;
    scorer.score_atlases(glyphs, atlases)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use crate::parts::PartsFont;

    use super::*;

    /// Deterministic xorshift64* for test data (mirrors the trainer's PRNG
    /// shape; no crate-internal dependency needed).
    struct Xor(u64);

    impl Xor {
        fn new(seed: u64) -> Self {
            Xor(seed | 1)
        }

        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, n: u64) -> u64 {
            if n == 0 { 0 } else { self.next() % n }
        }
    }

    fn atlas(width: u8, rows: &[u64]) -> TrainedAtlas {
        TrainedAtlas::from_rows(width, rows.to_vec()).expect("valid test atlas")
    }

    /// A deterministic pseudo-random atlas with the given ink density.
    fn filled(seed: u64, width: u8, height: u8, density_pct: u64) -> TrainedAtlas {
        let mask = if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        let mut rng = Xor::new(seed);
        let rows = (0..height)
            .map(|_| {
                let mut row = 0u64;
                for x in 0..width {
                    if rng.below(100) < density_pct {
                        row |= 1 << x;
                    }
                }
                row & mask
            })
            .collect::<Vec<u64>>();
        atlas(width, &rows)
    }

    fn random_glyphs(seed: u64, count: usize, density_pct: u64) -> Vec<[u8; 8]> {
        let mut rng = Xor::new(seed);
        (0..count)
            .map(|_| {
                let mut glyph = [0u8; 8];
                for row in &mut glyph {
                    let mut byte = 0u8;
                    for x in 0..8 {
                        if rng.below(100) < density_pct {
                            byte |= 0x80 >> x;
                        }
                    }
                    *row = byte;
                }
                glyph
            })
            .collect()
    }

    /// An independent, pixel-loop oracle written against the documented
    /// semantics without reusing any scoring helper — a second opinion for
    /// the CPU reference.
    fn oracle_scores(glyphs: &[[u8; 8]], atlases: &[TrainedAtlas]) -> Vec<GpuWindowScore> {
        let glyph_bit =
            |g: &[u8; 8], x: u32, y: u32| -> bool { (g[y as usize] >> (7 - x)) & 1 == 1 };
        let atlas_bit = |a: &TrainedAtlas, x: u32, y: u32| -> bool { a.pixel(x as u8, y as u8) };
        let mut out = Vec::new();
        for a in atlases {
            let (w, h) = (u32::from(a.width()), u32::from(a.height()));
            let mut matches = 0u64;
            let mut weighted = 0u64;
            for &s in &WINDOW_SIZES {
                let s = u32::from(s);
                if s > w || s > h {
                    continue;
                }
                for wy in 0..=(h - s) {
                    for wx in 0..=(w - s) {
                        let mut blank = true;
                        let mut pattern = 0u64;
                        for j in 0..s {
                            for k in 0..s {
                                if atlas_bit(a, wx + k, wy + j) {
                                    blank = false;
                                    pattern |= 1 << (j * s + k);
                                }
                            }
                        }
                        if blank {
                            continue;
                        }
                        let mut occurrences = 0u64;
                        for g in glyphs {
                            for gy in 0..=(8 - s) {
                                for gx in 0..=(8 - s) {
                                    let mut same = true;
                                    'outer: for j in 0..s {
                                        for k in 0..s {
                                            let want = (pattern >> (j * s + k)) & 1 == 1;
                                            if glyph_bit(g, gx + k, gy + j) != want {
                                                same = false;
                                                break 'outer;
                                            }
                                        }
                                    }
                                    if same {
                                        occurrences += 1;
                                    }
                                }
                            }
                        }
                        if occurrences > 0 {
                            matches += 1;
                            weighted += occurrences;
                        }
                    }
                }
            }
            out.push(GpuWindowScore {
                matches,
                weighted_matches: weighted,
            });
        }
        out
    }

    // -- CPU-only tests (run whenever the feature is compiled) --------------

    #[test]
    fn window_counts_match_documented_layout() {
        // 64x64: 63^2 + 62^2 + 61^2 + 60^2.
        assert_eq!(
            windows_per_atlas(64, 64),
            63 * 63 + 62 * 62 + 61 * 61 + 60 * 60
        );
        assert_eq!(windows_per_atlas(8, 8), 7 * 7 + 6 * 6 + 5 * 5 + 4 * 4);
        assert_eq!(windows_per_atlas(13, 9), 12 * 8 + 11 * 7 + 10 * 6 + 9 * 5);
        // Shapes smaller than the smallest window score nothing.
        assert_eq!(windows_per_atlas(1, 1), 0);
        assert_eq!(windows_per_atlas(1, 64), 0);
        assert_eq!(windows_per_atlas(64, 1), 0);
    }

    #[test]
    fn cpu_blank_atlases_and_empty_inputs() {
        let glyphs = random_glyphs(7, 64, 30);
        let blank = TrainedAtlas::new(64, 64).expect("blank atlas");
        let blank_small = TrainedAtlas::new(8, 8).expect("blank atlas");
        for blank_atlas in [&blank, &blank_small] {
            let scores =
                score_atlases_cpu(&glyphs, std::slice::from_ref(blank_atlas)).expect("cpu scores");
            assert_eq!(scores, vec![GpuWindowScore::default()]);
        }
        // Empty inputs return empty results, on both paths' shared contract.
        assert_eq!(
            score_atlases_cpu(&[], &[blank.clone()]).unwrap(),
            Vec::new()
        );
        assert_eq!(score_atlases_cpu(&glyphs, &[]).unwrap(), Vec::new());
        assert_eq!(score_atlases_cpu(&[], &[]).unwrap(), Vec::new());
    }

    #[test]
    fn cpu_single_pixel_atlas_hand_computed() {
        // One ink pixel at (0, 0). Only the top-left window of each size is
        // nonblank (pattern bit 0); a glyph carrying exactly that pixel
        // matches it once per size (window position (0, 0) only), i.e.
        // once for each of sizes 2..=5.
        let glyph = [0b1000_0000u8, 0, 0, 0, 0, 0, 0, 0];
        let rows = vec![1u64, 0, 0, 0, 0, 0, 0, 0];
        let single = atlas(8, &rows);

        let scores = score_atlases_cpu(&[glyph], &[single]).expect("cpu scores");
        assert_eq!(
            scores,
            vec![GpuWindowScore {
                matches: 4,
                weighted_matches: 4
            }]
        );
        // The same atlas against blank glyphs: nothing matches.
        let scores = score_atlases_cpu(&[[0u8; 8]], &[atlas(8, &rows)]).expect("cpu scores");
        assert_eq!(scores, vec![GpuWindowScore::default()]);
    }

    #[test]
    fn cpu_matches_pixel_loop_oracle_on_hand_and_random_inputs() {
        // Cross-cutting window: ink at atlas columns 7..=9 spans the cell
        // boundary at x = 8; a glyph with columns 0..=2 inked matches it at
        // arbitrary offset.
        let glyphs = vec![
            [0b1110_0000u8, 0, 0, 0, 0, 0, 0, 0],
            [0u8; 8],
            [0b0001_1100u8, 0b1110_0000, 0, 0, 0, 0, 0, 0],
        ];
        let mut cross_rows = vec![0u64; 8];
        cross_rows[0] = (1 << 7) | (1 << 8) | (1 << 9);
        cross_rows[3] = (1 << 12) | (1 << 15);
        let cross = atlas(16, &cross_rows);
        let expect = oracle_scores(&glyphs, &[cross.clone()]);
        let got = score_atlases_cpu(&glyphs, &[cross.clone()]).expect("cpu scores");
        assert_eq!(got, expect, "cross-cutting window vs oracle");
        assert!(got[0].matches > 0, "cross-cutting case must match");

        // Random atlases over a spread of shapes (including non-64 widths)
        // must equal the independent oracle exactly.
        for (seed, (w, h)) in [
            (1u64, (8u8, 8u8)),
            (2, (13, 9)),
            (3, (24, 16)),
            (4, (37, 24)),
            (5, (64, 64)),
            (6, (64, 8)),
            (7, (9, 64)),
        ] {
            let atlas = filled(seed, w, h, 25);
            let glyphs = random_glyphs(seed + 100, 64, 30);
            let atlases = [atlas];
            let got = score_atlases_cpu(&glyphs, &atlases).expect("cpu scores");
            let expect = oracle_scores(&glyphs, &atlases);
            assert_eq!(got, expect, "oracle parity on {w}x{h}");
        }
    }

    #[test]
    fn cpu_rejects_mixed_shapes_with_clear_error() {
        let glyphs = random_glyphs(3, 8, 40);
        let a = TrainedAtlas::new(8, 8).expect("8x8");
        let b = TrainedAtlas::new(16, 8).expect("16x8");
        let err = score_atlases_cpu(&glyphs, &[a, b]).expect_err("mixed shapes");
        assert!(err.contains("shape"), "error should mention shape: {err}");
        assert!(
            !err.starts_with(UNAVAILABLE_PREFIX),
            "validation errors must not look like availability errors: {err}"
        );
    }

    #[test]
    fn cpu_determinism_across_repeated_calls() {
        let glyphs = random_glyphs(11, 128, 30);
        let atlases: Vec<TrainedAtlas> = (0..4)
            .map(|i| filled(20 + i, 24, 16, 20 + i * 10))
            .collect();
        let a = score_atlases_cpu(&glyphs, &atlases).expect("cpu scores");
        let b = score_atlases_cpu(&glyphs, &atlases).expect("cpu scores");
        assert_eq!(a, b);
    }

    // -- GPU tests (skip cleanly when no adapter/device is available) ------

    /// Shared scorer so the many parity tests pay device setup only once
    /// (each scenario itself stays far below the 20 s budget). Deliberately
    /// shared *without* an outer mutex: [`GpuScorer`] serializes its pass
    /// buffers internally, so tests running in parallel both exercise and
    /// verify that guarantee.
    static SCORER: OnceLock<Result<GpuScorer, String>> = OnceLock::new();

    /// Returns the shared scorer, or `None` when no adapter/device can be
    /// acquired (the test then skips cleanly).
    fn shared_scorer() -> Option<&'static GpuScorer> {
        let result = SCORER.get_or_init(GpuScorer::new);
        match result {
            Ok(scorer) => Some(scorer),
            Err(e) => {
                assert!(
                    e.starts_with(UNAVAILABLE_PREFIX),
                    "scorer failure must be availability-prefixed, got: {e}"
                );
                eprintln!("skipping GPU test: {e}");
                None
            }
        }
    }

    /// Runs a GPU test body against the shared scorer (no-op skip when no
    /// adapter/device is available).
    fn run_gpu_test(body: impl FnOnce(&GpuScorer)) {
        if let Some(scorer) = shared_scorer() {
            body(scorer);
        }
    }

    fn assert_parity(scorer: &GpuScorer, glyphs: &[[u8; 8]], atlases: &[TrainedAtlas]) {
        let cpu = score_atlases_cpu(glyphs, atlases).expect("cpu reference scores");
        let gpu = scorer.score_atlases(glyphs, atlases).expect("gpu scores");
        assert_eq!(cpu.len(), atlases.len(), "one CPU score per atlas");
        assert_eq!(gpu.len(), atlases.len(), "one GPU score per atlas");
        assert_eq!(cpu, gpu, "GPU must reproduce the CPU reference exactly");
        let oracle = oracle_scores(glyphs, atlases);
        assert_eq!(cpu, oracle, "CPU reference must agree with the oracle");
    }

    /// GPU-vs-CPU parity without the (debug-slow) independent oracle; used
    /// for the heavy shapes where the reference itself already dominates.
    fn assert_gpu_cpu(scorer: &GpuScorer, glyphs: &[[u8; 8]], atlases: &[TrainedAtlas]) {
        let cpu = score_atlases_cpu(glyphs, atlases).expect("cpu reference scores");
        let gpu = scorer.score_atlases(glyphs, atlases).expect("gpu scores");
        assert_eq!(cpu, gpu, "GPU must reproduce the CPU reference exactly");
    }

    #[test]
    fn gpu_matches_cpu_on_blank_single_pixel_and_cross_cutting() {
        run_gpu_test(|scorer| {
            let glyphs = vec![
                [0b1000_0000u8, 0, 0, 0, 0, 0, 0, 0],
                [0b1110_0000u8, 0, 0, 0, 0, 0, 0, 0],
                [0u8; 8],
            ];
            let blank = TrainedAtlas::new(64, 64).expect("blank");
            let single = atlas(8, &[1u64, 0, 0, 0, 0, 0, 0, 0]);
            let mut cross_rows = vec![0u64; 8];
            cross_rows[0] = (1 << 7) | (1 << 8) | (1 << 9);
            let cross = atlas(16, &cross_rows);
            // One shape per call: batches must be shape-uniform.
            assert_parity(scorer, &glyphs, &[blank]);
            assert_parity(scorer, &glyphs, &[single]);
            assert_parity(scorer, &glyphs, &[cross]);
        });
    }

    #[test]
    fn gpu_matches_cpu_on_random_batches_across_shapes() {
        run_gpu_test(|scorer| {
            // (seed, shape, atlas count, compare independent oracle). Heavy
            // shapes keep fewer atlases / skip the debug-slow oracle; the
            // oracle still covers the small shapes plus the hand cases.
            for (seed, (w, h), count, oracle) in [
                (1u64, (8u8, 8u8), 4usize, true),
                (2, (13, 9), 4, true),
                (3, (24, 16), 2, true),
                (4, (37, 24), 2, true),
                (5, (64, 64), 1, false),
                (6, (64, 8), 4, true),
                (7, (9, 64), 4, true),
            ] {
                let atlases: Vec<TrainedAtlas> = (0..count)
                    .map(|i: usize| filled(seed + i as u64, w, h, (20 + i * 15) as u64))
                    .collect();
                let glyphs = random_glyphs(seed + 50, 64, 30);
                if oracle {
                    assert_parity(scorer, &glyphs, &atlases);
                } else {
                    assert_gpu_cpu(scorer, &glyphs, &atlases);
                }
            }
        });
    }

    #[test]
    fn gpu_batch_order_and_partial_final_workgroups() {
        run_gpu_test(|scorer| {
            // 131 atlases (prime-ish: items never align with workgroup size),
            // 100 glyphs -> 2 chunks with a partial final chunk.
            let glyphs = random_glyphs(77, 100, 30);
            let atlases: Vec<TrainedAtlas> = (0..131)
                .map(|i| filled(500 + i, 16, 16, 15 + i % 40))
                .collect();
            let batched = scorer.score_atlases(&glyphs, &atlases).expect("gpu scores");
            // CPU parity on a subset (the debug reference over all 131
            // candidates dominates the runtime); batch-composition
            // invariance is checked for every atlas below.
            let cpu = score_atlases_cpu(&glyphs, &atlases[..8]).expect("cpu scores");
            assert_eq!(batched[..8], cpu[..], "batched GPU scores must match CPU");
            // Input order: each batched score equals the same atlas scored
            // alone (GPU-only, so all 131 stay cheap to verify).
            for (i, atlas) in atlases.iter().enumerate() {
                let alone = scorer
                    .score_atlases(&glyphs, std::slice::from_ref(atlas))
                    .expect("gpu singleton");
                assert_eq!(batched[i], alone[0], "score {i} must stay in input order");
            }
        });
    }

    #[test]
    fn gpu_repeated_runs_are_bit_identical() {
        run_gpu_test(|scorer| {
            let glyphs = random_glyphs(9, 256, 25);
            let atlases: Vec<TrainedAtlas> = (0..16)
                .map(|i| filled(900 + i, 32, 32, 10 + i * 5))
                .collect();
            let a = scorer.score_atlases(&glyphs, &atlases).expect("gpu run a");
            let b = scorer.score_atlases(&glyphs, &atlases).expect("gpu run b");
            assert_eq!(a, b, "repeated GPU runs must be bit-identical");
        });
    }

    #[test]
    fn gpu_validation_errors_are_not_availability_errors() {
        run_gpu_test(|scorer| {
            let glyphs = random_glyphs(5, 16, 30);
            let a = TrainedAtlas::new(8, 8).expect("8x8");
            let b = TrainedAtlas::new(16, 8).expect("16x8");
            let pair = [a.clone(), b];
            let err = scorer
                .score_atlases(&glyphs, &pair)
                .expect_err("mixed shapes must error on the GPU path too");
            assert!(err.contains("shape"), "error should mention shape: {err}");
            assert!(!err.starts_with(UNAVAILABLE_PREFIX));
            assert!(!err.starts_with(ERROR_PREFIX));

            // Empty inputs stay empty on the GPU path as well.
            assert_eq!(scorer.score_atlases(&[], &[a.clone()]).unwrap(), Vec::new());
            assert_eq!(scorer.score_atlases(&glyphs, &[]).unwrap(), Vec::new());
            // Minimal shapes still score (1 atlas, 1 glyph, 2x2 atlas).
            let tiny = atlas(2, &[1u64]);
            let glyph = [0b1000_0000u8, 0, 0, 0, 0, 0, 0, 0];
            assert_parity(scorer, &[glyph], &[tiny]);
        });
    }

    #[test]
    fn gpu_multi_pass_batches_match_cpu_exactly() {
        run_gpu_test(|scorer| {
            // 100 glyphs -> 2 chunks with a partial final chunk (36 glyphs);
            // 8 atlases x 16x16 = 734 windows each. At a 256-item pass
            // limit the batch spans 46 sequential GPU passes, each smaller
            // than one atlas — the opposite of the production single-pass
            // regime — and must still reduce to exactly the CPU scores.
            let glyphs = random_glyphs(123, 100, 30);
            let atlases: Vec<TrainedAtlas> = (0..8)
                .map(|i| filled(400 + i, 16, 16, 15 + i * 5))
                .collect();
            let windows = windows_per_atlas(16, 16);
            let items = 8 * windows * 2; // 11_744 items
            let passes = items.div_ceil(256);
            assert_eq!(passes, 46, "batch must actually cross multiple passes");
            assert!(items % 256 != 0, "the final pass must be partial");

            let cpu = score_atlases_cpu(&glyphs, &atlases).expect("cpu scores");
            let multi_a = scorer
                .score_atlases_with_pass_limit(&glyphs, &atlases, 256)
                .expect("gpu multi-pass");
            assert_eq!(multi_a, cpu, "multi-pass GPU must match CPU exactly");
            let multi_b = scorer
                .score_atlases_with_pass_limit(&glyphs, &atlases, 256)
                .expect("gpu multi-pass rerun");
            assert_eq!(
                multi_a, multi_b,
                "repeated multi-pass runs must be bit-identical"
            );
            // The default (single-pass) path must agree with the multi-pass
            // path: pass boundaries never change results.
            let single = scorer
                .score_atlases(&glyphs, &atlases)
                .expect("gpu default");
            assert_eq!(multi_a, single);
        });
    }

    #[test]
    fn gpu_concurrent_calls_share_one_scorer_stably() {
        run_gpu_test(|scorer| {
            // Several threads score interleaved on the one shared scorer;
            // the internal pass-lock serialization must keep every call
            // bit-identical to the CPU reference and to every other call.
            let glyphs = random_glyphs(31, 96, 30); // 2 chunks, partial final
            let atlases: Vec<TrainedAtlas> = (0..6)
                .map(|i| filled(300 + i, 16, 16, 15 + i * 8))
                .collect();
            let cpu = score_atlases_cpu(&glyphs, &atlases).expect("cpu scores");
            let expected = std::sync::Arc::new(cpu);
            let glyphs_ref: &[[u8; 8]] = &glyphs;
            let atlases_ref: &[TrainedAtlas] = &atlases;
            std::thread::scope(|scope| {
                for thread in 0..4 {
                    let expected = std::sync::Arc::clone(&expected);
                    scope.spawn(move || {
                        for run in 0..3 {
                            let got = scorer
                                .score_atlases(glyphs_ref, atlases_ref)
                                .expect("gpu concurrent call");
                            assert_eq!(
                                got, *expected,
                                "thread {thread} run {run} diverged under concurrency"
                            );
                        }
                    });
                }
            });
        });
    }

    #[test]
    fn gpu_device_limit_and_poisoned_lock_are_recoverable_errors() {
        // A dedicated scorer with a deliberately small storage-binding
        // limit: large uploads must return the documented `score_atlases:`
        // Err (not a wgpu validation panic), and the scorer must stay
        // usable afterwards.
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffer_binding_size = 32 * 1024 * 1024;
        let scorer = GpuScorer::new_inner(limits).expect("limited device");

        let glyphs = random_glyphs(41, 64, 30);
        let atlases: Vec<TrainedAtlas> = (0..4).map(|i| filled(60 + i, 16, 16, 20)).collect();
        let cpu = score_atlases_cpu(&glyphs, &atlases).expect("cpu scores");

        // Small batches work on the limited device.
        let got = scorer
            .score_atlases(&glyphs, &atlases)
            .expect("small batch");
        assert_eq!(got, cpu);

        // Oversized batch: 70_000 x (64 rows x 8 B) = ~34.4 MB > 32 MiB.
        let row = [0x0F0F_0F0F_0F0F_0F0Fu64; 64];
        let big: Vec<TrainedAtlas> = (0..70_000).map(|_| atlas(64, &row)).collect();
        let err = scorer
            .score_atlases(&glyphs, &big)
            .expect_err("upload must exceed the device limit");
        assert!(
            err.starts_with("score_atlases:") && err.contains("exceeds"),
            "oversized batch must fail with the documented error: {err}"
        );

        // The failed call must not have poisoned anything: the scorer is
        // still fully usable.
        let got = scorer
            .score_atlases(&glyphs, &atlases)
            .expect("still usable");
        assert_eq!(got, cpu);

        // A poisoned pass lock (panic while holding it) must turn into an
        // Err on later calls — never a panic in the caller's thread.
        let poisoned = std::thread::scope(|scope| {
            let handle = scope.spawn(|| {
                let _guard = scorer.pass_lock.lock().expect("lock before panic");
                panic!("deliberately poison the pass lock");
            });
            handle.join().is_err()
        });
        assert!(poisoned, "the poisoning thread must have panicked");
        let err = scorer
            .score_atlases(&glyphs, &atlases)
            .expect_err("poisoned pass lock must surface as Err");
        assert!(
            err.starts_with(ERROR_PREFIX) && err.contains("poisoned"),
            "poisoned lock must yield the documented gpu error: {err}"
        );
    }

    // -- Measurement (ignored; run explicitly in release) -------------------
    //
    //     cargo test -p e-1 --release --features gpu-training \
    //         -- --ignored --nocapture gpu_bench
    //
    // Reports one meaningful 1024-atlas 64x64 batch against the real
    // misaki glyph corpus: GPU setup separately from scoring, a small-batch
    // GPU run for the crossover picture, and the CPU reference timed on a
    // subset with an honest extrapolation to the full batch.

    /// Real misaki corpus via the atlas PNG (the same glyph bytes the
    /// `raw.bin` artifact encodes). `None` when the source tree is absent.
    fn real_glyphs() -> Option<Vec<[u8; 8]>> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../source-fonts/misaki_png_2021-05-05a/misaki_mincho.png");
        let atlas = crate::atlas::Atlas::load_png(&path).ok()?;
        let (font, _report) = crate::font::FontData::build(&atlas).ok()?;
        Some(font.glyphs().iter().map(|g| g.to_bytes()).collect())
    }

    /// Deterministic trainer-style candidates: each 64x64 atlas is tiled
    /// from corpus glyphs at a seeded offset (donor-grid tiling, like the
    /// trainer's initial population).
    fn donor_batch(glyphs: &[[u8; 8]], count: usize, seed: u64) -> Vec<TrainedAtlas> {
        let mut rng = Xor::new(seed);
        let mut atlases = Vec::with_capacity(count);
        for _ in 0..count {
            let mut rows = vec![0u64; 64];
            for cy in 0..8usize {
                for cx in 0..8usize {
                    let glyph = glyphs[rng.below(glyphs.len() as u64) as usize];
                    for (j, &row_byte) in glyph.iter().enumerate() {
                        let mut field = 0u64;
                        for k in 0..8u32 {
                            if (row_byte >> (7 - k)) & 1 == 1 {
                                field |= 1 << k;
                            }
                        }
                        rows[cy * 8 + j] |= field << (cx * 8);
                    }
                }
            }
            atlases.push(atlas(64, &rows));
        }
        atlases
    }

    fn fmt_ms(d: std::time::Duration) -> String {
        format!("{:.1} ms", d.as_secs_f64() * 1e3)
    }

    #[test]
    #[ignore = "measurement harness; run explicitly with --ignored --nocapture"]
    fn gpu_bench_real_corpus_batches() {
        let Some(glyphs) = real_glyphs() else {
            eprintln!("skipping: misaki source atlas not found");
            return;
        };
        println!(
            "corpus: {} glyphs; window sizes {WINDOW_SIZES:?}; windows/atlas(64x64) = {}",
            glyphs.len(),
            windows_per_atlas(64, 64)
        );

        let batch = donor_batch(&glyphs, 1024, 2024);
        assert_eq!(batch.len(), 1024);

        // GPU setup, measured separately from scoring.
        let setup = std::time::Instant::now();
        let scorer = GpuScorer::new().expect("gpu available");
        let setup = setup.elapsed();
        println!("gpu setup (adapter+device+pipeline): {}", fmt_ms(setup));

        // Small batch first: shows the fixed-overhead regime honestly.
        let small_wall = std::time::Instant::now();
        let small_scores = scorer
            .score_atlases(&glyphs, &batch[..4])
            .expect("small gpu batch");
        let small_elapsed = small_wall.elapsed();
        println!(
            "gpu small batch (4 atlases x 64x64 x {} glyphs): {}",
            glyphs.len(),
            fmt_ms(small_elapsed)
        );
        assert_eq!(small_scores.len(), 4);

        // The meaningful batch.
        let wall = std::time::Instant::now();
        let scores = scorer.score_atlases(&glyphs, &batch).expect("gpu batch");
        let gpu_elapsed = wall.elapsed();
        let windows = windows_per_atlas(64, 64);
        let chunks = glyphs.len().div_ceil(GLYPHS_PER_CHUNK) as u64;
        let work_items = 1024 * windows * chunks;
        println!(
            "gpu batch (1024 atlases x 64x64 x {} glyphs): {} \
             [{:.0} window-scores/s, {:.0} work items/s, {} work items]",
            glyphs.len(),
            fmt_ms(gpu_elapsed),
            (1024 * windows) as f64 / gpu_elapsed.as_secs_f64(),
            work_items as f64 / gpu_elapsed.as_secs_f64(),
            work_items
        );
        assert_eq!(scores.len(), 1024);

        // Determinism on real data: an identical second run must be
        // bit-identical (no floats, no atomics, stable-order reduction).
        let wall2 = std::time::Instant::now();
        let scores2 = scorer
            .score_atlases(&glyphs, &batch)
            .expect("gpu batch rerun");
        let rerun_elapsed = wall2.elapsed();
        assert_eq!(scores, scores2, "repeated GPU runs must be bit-identical");
        println!("gpu batch rerun: {} (bit-identical)", fmt_ms(rerun_elapsed));

        // CPU reference on a subset (full batch would take minutes); the
        // extrapolation to 1024 atlases is stated, not hidden. GPU scores
        // the same 512-glyph slice for exact parity on that subset.
        let subset: Vec<TrainedAtlas> = batch[..4].to_vec();
        let slice = &glyphs[..512];
        let cpu_start = std::time::Instant::now();
        let cpu_scores = score_atlases_cpu(slice, &subset).expect("cpu subset");
        let cpu_elapsed = cpu_start.elapsed();
        println!(
            "cpu reference subset (4 atlases x 64x64 x 512 glyphs): {}",
            fmt_ms(cpu_elapsed)
        );
        let gpu_slice_scores = scorer.score_atlases(slice, &subset).expect("gpu subset");
        assert_eq!(cpu_scores, gpu_slice_scores, "subset parity cpu vs gpu");
        let per_atlas_full = cpu_elapsed.as_secs_f64() / 4.0 * (glyphs.len() as f64 / 512.0);
        let gpu_per_atlas = gpu_elapsed.as_secs_f64() / 1024.0;
        println!(
            "cpu extrapolated per-atlas (full corpus): {:.1} s/atlas; \
             full 1024-atlas batch: {:.1} s",
            per_atlas_full,
            per_atlas_full * 1024.0
        );
        println!(
            "crossover: gpu {:.1} ms/atlas batched vs cpu {:.1} s/atlas \
             -> gpu is ~{:.0}x faster per atlas; even the 4-atlas small batch \
             ({}) beats the cpu subset ({}) on the same corpus slice",
            gpu_per_atlas * 1e3,
            per_atlas_full,
            per_atlas_full / gpu_per_atlas,
            fmt_ms(small_elapsed),
            fmt_ms(cpu_elapsed)
        );
    }

    // -- GPU-guided finalist-selection evaluation (one-shot probe; run
    //    explicitly with --ignored --nocapture in release) ------------------
    //
    // Question: does [`GpuWindowScore`] select candidate atlases whose
    // *exact* `encode_atlas_candidate` size is genuinely smaller than a
    // deterministic baseline and a CPU-proxy selection over the same
    // population — i.e. is the score useful for trainer finalist selection?
    //
    // Bounded by construction: exactly one scored population and one exact
    // finalist round. No train.rs integration happens here.

    /// Deterministic xorshift64* for probe data (mirrors the trainer PRNG).
    struct ProbeRng(u64);

    impl ProbeRng {
        fn new(seed: u64) -> Self {
            ProbeRng(seed | 1)
        }

        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
    }

    /// Stamps one 8x8 glyph (MSB-left row bytes) into cell (cx, cy) of a
    /// 64x64 atlas grid (atlas bit x = 1 << x).
    fn probe_stamp(rows: &mut [u64; 64], cx: usize, cy: usize, glyph: &[u8; 8]) {
        for (j, &row_byte) in glyph.iter().enumerate() {
            for k in 0..8usize {
                if (row_byte >> (7 - k)) & 1 == 1 {
                    rows[cy * 8 + j] |= 1 << (cx * 8 + k);
                }
            }
        }
    }

    /// Trainer-style donor tiling layouts (row-major / column-major /
    /// diagonal cyclic, unique identity, shallow top band).
    fn probe_tiling(glyphs: &[[u8; 8]], layout: usize, donor_count: usize) -> [u64; 64] {
        let cells = 8usize;
        let mut donors: Vec<&[u8; 8]> = Vec::new();
        match layout {
            3 => {
                // Unique glyphs in corpus order (up to 64).
                let mut seen = std::collections::HashSet::new();
                for glyph in glyphs {
                    if seen.insert(*glyph) {
                        donors.push(glyph);
                    }
                    if donors.len() == 64 {
                        break;
                    }
                }
            }
            _ => {
                let step = (glyphs.len() / donor_count).max(1);
                for i in 0..donor_count {
                    donors.push(&glyphs[i * step]);
                }
            }
        }
        let mut rows = [0u64; 64];
        for cy in 0..cells {
            for cx in 0..cells {
                let donor = match layout {
                    0 => donors[(cy * cells + cx) % donors.len()],
                    1 => donors[(cx * cells + cy) % donors.len()],
                    2 => donors[(cx + 2 * cy) % donors.len()],
                    4 => {
                        if cy == 0 {
                            donors[cx % donors.len()]
                        } else {
                            continue; // shallow top band: only the top row
                        }
                    }
                    _ => donors[(cy * cells + cx) % donors.len()],
                };
                probe_stamp(&mut rows, cx, cy, donor);
            }
        }
        rows
    }

    /// Seeded pixel-flip mutation of a base grid (trainer move style).
    fn probe_flipped(base: &[u64; 64], seed: u64) -> [u64; 64] {
        let mut rng = ProbeRng::new(seed);
        let mut rows = *base;
        let flips = 8 + (rng.next() % 40) as usize;
        for _ in 0..flips {
            let x = (rng.next() % 64) as u64;
            let y = (rng.next() % 64) as usize;
            rows[y] ^= 1 << x;
        }
        rows
    }

    /// Sparse pseudo-random grid.
    fn probe_random_grid(seed: u64, density_pct: u64) -> [u64; 64] {
        let mut rng = ProbeRng::new(seed);
        let mut rows = [0u64; 64];
        for row in &mut rows {
            for x in 0..64u64 {
                if rng.next() % 100 < density_pct {
                    *row |= 1 << x;
                }
            }
        }
        rows
    }

    fn probe_ink(rows: &[u64]) -> u64 {
        rows.iter().map(|r| r.count_ones() as u64).sum()
    }

    fn probe_depth(rows: &[u64]) -> u64 {
        rows.iter()
            .rposition(|&r| r != 0)
            .map_or(0, |y| (y + 1) as u64)
    }

    /// FNV-1a over the atlas row bytes (disclosed identity hash).
    fn probe_hash(rows: &[u64]) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for row in rows {
            for byte in row.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        hash
    }

    /// Exact reimplementation of the trainer's cost-aware v2 proxy score
    /// (`byte_supply - 2*ink - 8*depth`, demand cap 15) so CPU-proxy
    /// selection on this population is apples-to-apples with train.rs.
    /// train.rs's `Proxy` is private, so this is a local mimic, not a call.
    /// Unlike the original's `0..(w - 8)` scan (off-by-one, being fixed by
    /// the trainer's owner separately), this covers every full 8-column
    /// window start `0..=w - 8`.
    fn probe_proxy_score(rows: &[u64], glyph_demand: &[u16; 256]) -> i64 {
        let mut byte_supply = [0u16; 256];
        let mut bytes = 0i64;
        for row in rows {
            for x in 0..=(64usize - 8) {
                let b0 = (((row >> x) & 0xFF) as u8).reverse_bits();
                if b0 == 0 {
                    continue;
                }
                let demand = glyph_demand[b0 as usize];
                if demand > 0 {
                    let supply = &mut byte_supply[b0 as usize];
                    let room = demand.saturating_sub(*supply);
                    if room > 0 {
                        *supply += room;
                        bytes += room as i64;
                    }
                }
            }
        }
        bytes - 2 * probe_ink(rows) as i64 - 8 * probe_depth(rows) as i64
    }

    fn probe_demand_table(glyphs: &[[u8; 8]]) -> [u16; 256] {
        let mut demand = [0u16; 256];
        for g in glyphs {
            for &b in g {
                if b != 0 {
                    demand[usize::from(b)] = (demand[usize::from(b)] + 1).min(15);
                }
            }
        }
        demand
    }

    /// Spearman rank correlation (average-tie ranks); diagnostic print only.
    fn probe_rank_corr(xs: &[f64], ys: &[f64]) -> f64 {
        fn ranks(v: &[f64]) -> Vec<f64> {
            let mut order: Vec<usize> = (0..v.len()).collect();
            order.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).expect("finite"));
            let mut out = vec![0.0; v.len()];
            let mut i = 0;
            while i < order.len() {
                let mut j = i;
                while j + 1 < order.len() && v[order[j + 1]] == v[order[i]] {
                    j += 1;
                }
                let avg = (i + j) as f64 / 2.0 + 1.0;
                for slot in i..=j {
                    out[order[slot]] = avg;
                }
                i = j + 1;
            }
            out
        }
        let (rx, ry) = (ranks(xs), ranks(ys));
        let n = rx.len() as f64;
        let (mx, my) = (rx.iter().sum::<f64>() / n, ry.iter().sum::<f64>() / n);
        let (mut cov, mut vx, mut vy) = (0.0, 0.0, 0.0);
        for k in 0..rx.len() {
            cov += (rx[k] - mx) * (ry[k] - my);
            vx += (rx[k] - mx).powi(2);
            vy += (ry[k] - my).powi(2);
        }
        if vx > 0.0 && vy > 0.0 {
            cov / (vx.sqrt() * vy.sqrt())
        } else {
            0.0
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ProbeTag {
        GpuMatches,
        GpuWeighted,
        GpuNiche,
        Proxy,
        Baseline,
    }

    impl ProbeTag {
        fn label(self) -> &'static str {
            match self {
                ProbeTag::GpuMatches => "gpu-matches",
                ProbeTag::GpuWeighted => "gpu-weighted",
                ProbeTag::GpuNiche => "gpu-niche",
                ProbeTag::Proxy => "cpu-proxy",
                ProbeTag::Baseline => "baseline",
            }
        }
    }

    #[test]
    #[ignore = "one-shot GPU-guided finalist-selection evaluation; run explicitly \
                with --ignored --nocapture (release)"]
    fn gpu_probe_finalist_selection() {
        let Some(glyphs) = real_glyphs() else {
            eprintln!("skipping: misaki source atlas not found");
            return;
        };

        // -- population (disclosed: the 1024-atlas bench batch was not
        //    persisted, so this is a deterministic 256-candidate probe
        //    population instead; one scored population, one exact round).
        //    Composition: 10 trainer-style tilings (5 layouts x {8, 32}
        //    donors), 241 seeded pixel-flip mutations of those bases, 3
        //    sparse random grids, and the blank-atlas baseline.
        let mut rows_set: Vec<[u64; 64]> = Vec::with_capacity(256);
        for layout in 0..5usize {
            for donors in [8usize, 32] {
                rows_set.push(probe_tiling(&glyphs, layout, donors));
            }
        }
        let bases = rows_set.clone();
        for i in 0..242usize {
            rows_set.push(probe_flipped(&bases[i % bases.len()], 1000 + i as u64));
        }
        for (i, density) in [10u64, 25, 40].into_iter().enumerate() {
            rows_set.push(probe_random_grid(7000 + i as u64, density));
        }
        rows_set.push([0u64; 64]); // blank baseline (floor-equivalent atlas)
        assert_eq!(rows_set.len(), 256);
        let population: Vec<TrainedAtlas> = rows_set.iter().map(|rows| atlas(64, rows)).collect();
        println!(
            "population: 256 candidates = 10 tilings (5 layouts x {{8,32}} donors) \
             + 242 seeded flip-mutations + 3 random grids + 1 blank baseline \
             (deterministic; the earlier 1024-atlas bench batch was not persisted)"
        );

        // -- one GPU scoring round.
        let scorer = GpuScorer::new().expect("gpu available");
        let score_wall = std::time::Instant::now();
        let scores = scorer
            .score_atlases(&glyphs, &population)
            .expect("gpu scores");
        let score_elapsed = score_wall.elapsed();
        println!(
            "gpu scoring: 256 candidates x 64x64 x {} glyphs in {}",
            glyphs.len(),
            fmt_ms(score_elapsed)
        );

        // -- selection: small diverse finalist set.
        let demand = probe_demand_table(&glyphs);
        let proxies: Vec<i64> = rows_set
            .iter()
            .map(|rows| probe_proxy_score(rows, &demand))
            .collect();
        let ink_pct: Vec<u64> = rows_set
            .iter()
            .map(|rows| probe_ink(rows) * 100 / 4096)
            .collect();

        let mut by_matches: Vec<usize> = (0..256).collect();
        by_matches.sort_by_key(|&i| {
            std::cmp::Reverse((scores[i].matches, scores[i].weighted_matches, i))
        });
        let mut by_weighted: Vec<usize> = (0..256).collect();
        by_weighted.sort_by_key(|&i| {
            std::cmp::Reverse((scores[i].weighted_matches, scores[i].matches, i))
        });
        let mut by_proxy: Vec<usize> = (0..256).collect();
        by_proxy.sort_by_key(|&i| std::cmp::Reverse((proxies[i], i)));

        // Density niches: population split into ink quartiles, top of each
        // niche by either GPU score.
        let mut by_density: Vec<usize> = (0..256).collect();
        by_density.sort_by_key(|&i| (ink_pct[i], i));
        let quartile = 256 / 4;
        let mut finalists: Vec<(usize, ProbeTag)> = Vec::new();
        let push = |finalists: &mut Vec<(usize, ProbeTag)>, i: usize, tag: ProbeTag| {
            if !finalists.iter().any(|&(j, _)| j == i) {
                finalists.push((i, tag));
            }
        };
        for &i in &by_matches[..4] {
            push(&mut finalists, i, ProbeTag::GpuMatches);
        }
        for &i in &by_weighted[..4] {
            push(&mut finalists, i, ProbeTag::GpuWeighted);
        }
        for q in 0..4 {
            let niche = &by_density[q * quartile..(q + 1) * quartile];
            let best = |key: fn(&GpuWindowScore) -> u64| {
                *niche
                    .iter()
                    .max_by_key(|&&i| (key(&scores[i]), std::cmp::Reverse(i)))
                    .expect("quartile is non-empty")
            };
            push(&mut finalists, best(|s| s.matches), ProbeTag::GpuNiche);
            push(
                &mut finalists,
                best(|s| s.weighted_matches),
                ProbeTag::GpuNiche,
            );
        }
        for &i in &by_proxy[..4] {
            push(&mut finalists, i, ProbeTag::Proxy);
        }
        // Deterministic baselines: blank atlas (floor-equivalent) and the
        // canonical row-major 8-donor tiling (trainer initial style).
        push(&mut finalists, 255, ProbeTag::Baseline);
        push(&mut finalists, 0, ProbeTag::Baseline);

        // -- one exact finalist round, parallel CPU workers.
        let configs = crate::parts::candidate_configs();
        let config = configs[crate::formats::trained::TRAINED_CONFIG_SLOT];
        let floor_font = PartsFont::encode(&glyphs, config);
        let floor = floor_font.encoded_size();
        println!(
            "floor (no-atlas encode, slot {}): {} B",
            crate::formats::trained::TRAINED_CONFIG_SLOT,
            floor
        );

        let workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .saturating_sub(2)
            .max(1);
        let chunk_len = finalists.len().div_ceil(workers);
        let encode_wall = std::time::Instant::now();
        let glyphs_ref: &[[u8; 8]] = &glyphs;
        let population_ref: &[TrainedAtlas] = &population;
        let fonts: Vec<Option<PartsFont>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in finalists.chunks(chunk_len) {
                handles.push(scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|&(i, _)| {
                            PartsFont::encode_atlas_candidate(
                                glyphs_ref,
                                &population_ref[i],
                                config,
                            )
                            .ok()
                        })
                        .collect::<Vec<_>>()
                }));
            }
            let mut out = Vec::new();
            for handle in handles {
                out.extend(handle.join().expect("encoder worker did not panic"));
            }
            out
        });
        let encode_elapsed = encode_wall.elapsed();
        let rejected = fonts.iter().filter(|f| f.is_none()).count();
        println!(
            "exact encode: {} finalists on {workers} workers in {} ({} rejected)",
            finalists.len(),
            fmt_ms(encode_elapsed),
            rejected
        );

        // -- report per finalist (raw exact bytes; clamped output separately).
        println!(
            "{:>4} {:>17} {:>5} {:>5} {:>9} {:>10} {:>8} {:>7} {:>7}  {}",
            "idx",
            "atlas-hash",
            "ink%",
            "depth",
            "matches",
            "weighted",
            "proxy",
            "raw B",
            "vsfloor",
            "selection"
        );
        let mut sizes: Vec<usize> = Vec::new();
        let mut raw_sizes: Vec<usize> = Vec::new();
        for (slot, &(i, tag)) in finalists.iter().enumerate() {
            // Raw exact size of the candidate encoding; reported output is
            // clamped to the floor (never-worse-than-floor guarantee).
            let raw = fonts[slot]
                .as_ref()
                .map(|f| f.encoded_size())
                .unwrap_or(floor);
            raw_sizes.push(raw);
            let bytes = raw.min(floor);
            sizes.push(bytes);
            println!(
                "{:>4} {:>016x} {:>5} {:>5} {:>9} {:>10} {:>8} {:>7} {:>+7}  {}",
                i,
                probe_hash(&rows_set[i]),
                ink_pct[i],
                probe_depth(&rows_set[i]),
                scores[i].matches,
                scores[i].weighted_matches,
                proxies[i],
                raw,
                raw as i64 - floor as i64,
                tag.label(),
            );
        }
        let beats_floor: Vec<bool> = raw_sizes.iter().map(|&r| r < floor).collect();
        println!(
            "finalists beating floor: {}/{}",
            beats_floor.iter().filter(|&&b| b).count(),
            finalists.len()
        );

        // Score-vs-exact-size rank correlations over encoded finalists
        // (positive = higher score selects larger encodings; n is small, so
        // treat as a directional diagnostic only).
        let encoded: Vec<usize> = (0..finalists.len())
            .filter(|&s| fonts[s].is_some())
            .collect();
        let m: Vec<f64> = encoded
            .iter()
            .map(|&s| scores[finalists[s].0].matches as f64)
            .collect();
        let w: Vec<f64> = encoded
            .iter()
            .map(|&s| scores[finalists[s].0].weighted_matches as f64)
            .collect();
        let p: Vec<f64> = encoded
            .iter()
            .map(|&s| proxies[finalists[s].0] as f64)
            .collect();
        let y: Vec<f64> = encoded.iter().map(|&s| raw_sizes[s] as f64).collect();
        println!(
            "rank corr with raw size: matches {:+.2}, weighted {:+.2}, proxy {:+.2} (n={})",
            probe_rank_corr(&m, &y),
            probe_rank_corr(&w, &y),
            probe_rank_corr(&p, &y),
            encoded.len()
        );

        // -- comparison + verdict.
        let best_of = |tag: ProbeTag| -> Option<(usize, usize)> {
            finalists
                .iter()
                .enumerate()
                .filter(|(_, (_, t))| *t == tag)
                .filter(|(slot, _)| fonts[*slot].is_some())
                .min_by_key(|(slot, _)| sizes[*slot])
                .map(|(slot, &(i, _))| (i, sizes[slot]))
        };
        let best_gpu = [
            best_of(ProbeTag::GpuMatches),
            best_of(ProbeTag::GpuWeighted),
            best_of(ProbeTag::GpuNiche),
        ]
        .into_iter()
        .flatten()
        .min_by_key(|&(_, size)| size);
        let best_proxy = best_of(ProbeTag::Proxy);
        let blank_bytes = {
            let slot = finalists
                .iter()
                .position(|&(i, _)| i == 255)
                .expect("blank finalist");
            sizes[slot]
        };
        assert_eq!(
            blank_bytes, floor,
            "blank candidate must equal the floor exactly"
        );
        println!("blank candidate: {blank_bytes} B (floor {floor} B)");
        if let Some((i, size)) = best_gpu {
            println!(
                "best gpu-selected: idx {i} (matches {}, weighted {}) -> {} B ({} floor)",
                scores[i].matches,
                scores[i].weighted_matches,
                size,
                if size < floor { "beats" } else { "equals" }
            );
        }
        if let Some((i, size)) = best_proxy {
            println!(
                "best cpu-proxy-selected: idx {i} (proxy {}) -> {} B ({} floor)",
                proxies[i],
                size,
                if size < floor { "beats" } else { "equals" }
            );
        }

        // Exact all-glyph decode on any claimed winner (never fake wins).
        for (tag, winner) in [("gpu", best_gpu), ("proxy", best_proxy)] {
            if let Some((i, size)) = winner {
                if size < floor {
                    let slot = finalists
                        .iter()
                        .position(|&(j, _)| j == i)
                        .expect("winner is a finalist");
                    let font = fonts[slot].as_ref().expect("encoded");
                    for (g, want) in glyphs.iter().enumerate() {
                        assert_eq!(
                            font.decode(g),
                            Some(*want),
                            "winner {tag} idx {i}: glyph {g} decodes wrong"
                        );
                    }
                    println!(
                        "winner {tag} idx {i}: exact decode of all {} glyphs verified",
                        glyphs.len()
                    );
                }
            }
        }

        match (best_gpu, best_proxy) {
            (Some((_, gpu_size)), Some((_, proxy_size))) => {
                let verdict = if gpu_size < proxy_size && gpu_size < floor {
                    "WIN: gpu selection beats cpu-proxy selection and the floor"
                } else if gpu_size < floor && gpu_size == proxy_size {
                    "TIE: gpu and proxy selections reach the same smaller-than-floor size"
                } else if gpu_size < floor {
                    "PARTIAL: gpu beats floor but not cpu-proxy"
                } else {
                    "NO WIN: gpu selection did not beat the floor"
                };
                println!("verdict: {verdict}");
            }
            _ => println!("verdict: NO WIN (no encoded gpu finalists)"),
        }
    }
}
