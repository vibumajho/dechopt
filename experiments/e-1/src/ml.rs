//! Deterministic batch atlas-scoring interface for external experiment
//! drivers (the Python/PyTorch training loop), exposed as
//! `e-1 --ml-score <INPUT> <OUTPUT>`.
//!
//! One invocation reads one request file and writes one response file. The
//! wire format is a plain canonical little-endian binary; no FFI, no Python
//! dependencies, no shared state between invocations.
//!
//! # Request file (magic `MLA1`)
//!
//! ```text
//! 0..4    "MLA1"
//! 4..8    version: u32 = 1
//! 8..10   width:   u16, atlas width  in 1..=64
//! 10..12  height:  u16, atlas height in 1..=64
//! 12..16  atlas_count: u32
//! 16..    atlas_count * height u64 rows, atlases in input order
//! ```
//!
//! Every atlas is `height` consecutive u64 rows. Row bit `x` is `1 << x`
//! (column 0 = least significant bit), matching [`TrainedAtlas`]. Bits at or
//! beyond `width` must be zero. The file length must be exactly
//! `16 + atlas_count * height * 8` bytes; anything else is rejected before
//! any large allocation. Defense-in-depth caps: at most
//! [`MAX_ATLAS_COUNT`] atlases per batch, and the file reader refuses inputs
//! above [`MAX_INPUT_FILE_BYTES`].
//!
//! An empty batch (`atlas_count = 0`, file length exactly 16) is valid.
//!
//! # Response file (magic `MLS1`)
//!
//! ```text
//! 0..4    "MLS1"
//! 4..8    version: u32 = 1
//! 8..12   floor_size: u32
//! 12..16  atlas_count: u32 (same count and order as the request)
//! 16..    atlas_count u32 candidate encoded_size values, input order
//! ```
//!
//! Glyphs come from the real font: the raw artifact at
//! `target/e-1/raw.bin` (E1GF framing, format id 0) when present, otherwise
//! the source PNG via the ordinary atlas loader. Both produce the identical
//! glyph vector.
//!
//! # Score semantics
//!
//! All sizes are exact serialized MPT3 payload sizes in bytes (the same
//! unit as [`crate::parts::PartsFont::encoded_size`]; no E1GF framing added).
//!
//! - `floor_size` is computed once per invocation:
//!   [`PartsFont::encode`] (raw-floor-guarded) over the real glyphs with
//!   candidate-config slot [`CONFIG_SLOT`].
//! - Each candidate is [`PartsFont::encode_atlas_candidate`] (candidate-only,
//!   **no** floor clamping) over the same glyphs with the same slot config.
//!   Scores are therefore directly comparable with `floor_size`: a score
//!   strictly below the floor is a candidate that beats the deterministic
//!   parts-wide floor font on this font.
//!
//! Candidate encodes run in parallel over read-only shared glyphs on scoped
//! std threads (`max(1, available_parallelism - 2)` workers by default) and
//! are collected strictly by candidate index, so thread scheduling cannot
//! change a single output byte. The same invocation with any worker count
//! produces the same response bytes.
//!
//! # Failure behavior
//!
//! Malformed input, unwritable output, and an unexpectedly failing encoder
//! abort the whole invocation with a diagnostic on stderr and exit status 1
//! (usage errors exit 2). The response file is written atomically (temporary
//! file in the target directory, then rename) and re-read and validated
//! against the in-memory result before the invocation reports success.

use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use crate::parts::{PartsConfig, PartsFont, TrainedAtlas, candidate_configs};

/// Request-file magic.
pub const INPUT_MAGIC: [u8; 4] = *b"MLA1";
/// Response-file magic.
pub const OUTPUT_MAGIC: [u8; 4] = *b"MLS1";
/// Both file formats are at version 1.
pub const VERSION: u32 = 1;
/// Request header length in bytes.
pub const INPUT_HEADER: usize = 16;
/// Response header length in bytes.
pub const OUTPUT_HEADER: usize = 16;
/// Atlas width/height upper bound (the trainer's [`TrainedAtlas`] limit).
pub const MAX_ATLAS_DIM: u16 = 64;
/// Defense-in-depth batch cap. The exact-length check is the real bound;
/// this only makes absurd counts fail fast with a clear message.
pub const MAX_ATLAS_COUNT: u64 = 1 << 22;
/// File-reader cap: refuse inputs above 1 GiB instead of reading them.
pub const MAX_INPUT_FILE_BYTES: u64 = 1 << 30;

/// Candidate-config slot used for the floor and every candidate score: the
/// atlas-shared wide dictionary (the same slot the trained-parts codec uses,
/// `formats::trained::TRAINED_CONFIG_SLOT`).
pub const CONFIG_SLOT: usize = 2;

/// A validated score request: atlas dimensions plus one [`TrainedAtlas`]
/// per candidate, in input order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlScoreRequest {
    width: u16,
    height: u16,
    atlases: Vec<TrainedAtlas>,
}

impl MlScoreRequest {
    /// Atlas width in pixels (1..=64).
    pub fn width(&self) -> u16 {
        self.width
    }

    /// Atlas height in pixels (1..=64).
    pub fn height(&self) -> u16 {
        self.height
    }

    /// Number of candidate atlases.
    pub fn atlas_count(&self) -> usize {
        self.atlases.len()
    }

    /// The candidate atlases, in input order.
    pub fn atlases(&self) -> &[TrainedAtlas] {
        &self.atlases
    }
}

/// Score result: the once-computed floor plus one candidate size per input
/// atlas, in input order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlScoreResult {
    /// [`PartsFont::encode`] size of the real font under [`CONFIG_SLOT`].
    pub floor_size: u32,
    /// [`PartsFont::encode_atlas_candidate`] sizes, unclamped, input order.
    pub candidate_sizes: Vec<u32>,
}

// ---------------------------------------------------------------------------
// Request parsing
// ---------------------------------------------------------------------------

/// Parses and fully validates a request payload. All arithmetic is checked,
/// no allocation happens before the exact file length is proven consistent
/// with the header, and no input can cause a panic.
pub fn parse_score_request(bytes: &[u8]) -> Result<MlScoreRequest, String> {
    if bytes.len() < INPUT_HEADER {
        return Err(format!(
            "truncated: {} bytes, need at least the {INPUT_HEADER}-byte header",
            bytes.len()
        ));
    }
    if bytes[0..4] != INPUT_MAGIC {
        return Err(format!(
            "bad magic {:?} (expected {:?})",
            &bytes[0..4],
            std::str::from_utf8(&INPUT_MAGIC).expect("ASCII magic")
        ));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("length checked"));
    if version != VERSION {
        return Err(format!(
            "unsupported version {version} (expected {VERSION})"
        ));
    }
    let width = u16::from_le_bytes(bytes[8..10].try_into().expect("length checked"));
    let height = u16::from_le_bytes(bytes[10..12].try_into().expect("length checked"));
    if width == 0 || width > MAX_ATLAS_DIM {
        return Err(format!(
            "atlas width {width} out of range 1..={MAX_ATLAS_DIM}"
        ));
    }
    if height == 0 || height > MAX_ATLAS_DIM {
        return Err(format!(
            "atlas height {height} out of range 1..={MAX_ATLAS_DIM}"
        ));
    }
    let atlas_count = u32::from_le_bytes(bytes[12..16].try_into().expect("length checked"));
    if atlas_count as u64 > MAX_ATLAS_COUNT {
        return Err(format!(
            "atlas_count {atlas_count} exceeds the batch cap of {MAX_ATLAS_COUNT}"
        ));
    }

    // Exact length: 16 + atlas_count * height * 8. Checked arithmetic; the
    // allocation below only happens after this comparison passes, so it is
    // bounded by bytes already held in memory.
    let rows_total = (atlas_count as u64)
        .checked_mul(height as u64)
        .ok_or("atlas_count * height overflows")?;
    let body_bytes = rows_total
        .checked_mul(8)
        .ok_or("atlas_count * height * 8 overflows")?;
    let expected_len = INPUT_HEADER as u64 + body_bytes;
    if bytes.len() as u64 != expected_len {
        return Err(format!(
            "length mismatch: file holds {} bytes, header declares atlas_count {atlas_count} \
             x height {height} = {expected_len} bytes",
            bytes.len()
        ));
    }

    let mut atlases = Vec::with_capacity(atlas_count as usize);
    let mut chunk = bytes[INPUT_HEADER..].chunks_exact(8);
    for i in 0..atlas_count {
        let mut rows = Vec::with_capacity(height as usize);
        for _ in 0..height {
            let row = u64::from_le_bytes(
                chunk
                    .next()
                    .expect("row count proven by the exact-length check")
                    .try_into()
                    .expect("chunk is 8 bytes"),
            );
            rows.push(row);
        }
        let atlas =
            TrainedAtlas::from_rows(width as u8, rows).map_err(|e| format!("atlas {i}: {e}"))?;
        atlases.push(atlas);
    }
    debug_assert!(chunk.remainder().is_empty(), "exact length proven above");
    Ok(MlScoreRequest {
        width,
        height,
        atlases,
    })
}

/// Builds a request from already-validated parts (tests and callers that
/// hold [`TrainedAtlas`] values). Errors when a dimension is out of range or
/// an atlas disagrees with the dimensions.
pub fn request_from_atlases(
    width: u16,
    height: u16,
    atlases: Vec<TrainedAtlas>,
) -> Result<MlScoreRequest, String> {
    if width == 0 || width > MAX_ATLAS_DIM {
        return Err(format!(
            "atlas width {width} out of range 1..={MAX_ATLAS_DIM}"
        ));
    }
    if height == 0 || height > MAX_ATLAS_DIM {
        return Err(format!(
            "atlas height {height} out of range 1..={MAX_ATLAS_DIM}"
        ));
    }
    if atlases.len() as u64 > MAX_ATLAS_COUNT {
        return Err(format!(
            "atlas_count {} exceeds the batch cap of {MAX_ATLAS_COUNT}",
            atlases.len()
        ));
    }
    for (i, atlas) in atlases.iter().enumerate() {
        if atlas.width() as u16 != width || atlas.height() as u16 != height {
            return Err(format!(
                "atlas {i} is {}x{}, request declares {width}x{height}",
                atlas.width(),
                atlas.height()
            ));
        }
    }
    Ok(MlScoreRequest {
        width,
        height,
        atlases,
    })
}

/// Serializes a request to canonical request-file bytes (roundtrip helper
/// for tests and external-tool parity checks).
pub fn encode_score_request(request: &MlScoreRequest) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(INPUT_HEADER + request.atlases.len() * request.height as usize * 8);
    out.extend_from_slice(&INPUT_MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&request.width.to_le_bytes());
    out.extend_from_slice(&request.height.to_le_bytes());
    out.extend_from_slice(&(request.atlases.len() as u32).to_le_bytes());
    for atlas in &request.atlases {
        for &row in atlas.rows() {
            out.extend_from_slice(&row.to_le_bytes());
        }
    }
    out
}

/// Reads a request file. The header is validated against the file length
/// before the body is read, so no untrusted count ever drives an allocation.
pub fn load_score_request(path: &Path) -> Result<MlScoreRequest, String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("opening: {e}"))?;
    let len = file.metadata().map_err(|e| format!("metadata: {e}"))?.len();
    if len > MAX_INPUT_FILE_BYTES {
        return Err(format!(
            "file is {len} bytes, above the {MAX_INPUT_FILE_BYTES}-byte input cap"
        ));
    }
    if len < INPUT_HEADER as u64 {
        return Err(format!(
            "truncated: {len} bytes, need at least the {INPUT_HEADER}-byte header"
        ));
    }

    let mut header = [0u8; INPUT_HEADER];
    std::io::Read::read_exact(&mut file, &mut header)
        .map_err(|e| format!("reading header: {e}"))?;
    let expected_len = declared_request_len(&header, len)?;
    if len != expected_len {
        return Err(format!(
            "length mismatch: file holds {len} bytes, header declares {expected_len}"
        ));
    }

    let mut bytes = vec![0u8; expected_len as usize];
    bytes[..INPUT_HEADER].copy_from_slice(&header);
    std::io::Read::read_exact(&mut file, &mut bytes[INPUT_HEADER..])
        .map_err(|e| format!("reading body: {e}"))?;
    parse_score_request(&bytes)
}

/// The total request length declared by a validated header, as a u64.
fn declared_request_len(header: &[u8; INPUT_HEADER], _file_len: u64) -> Result<u64, String> {
    if header[0..4] != INPUT_MAGIC {
        return Err(format!("bad magic {:?} (expected \"MLA1\")", &header[0..4]));
    }
    let version = u32::from_le_bytes(header[4..8].try_into().expect("header length"));
    if version != VERSION {
        return Err(format!(
            "unsupported version {version} (expected {VERSION})"
        ));
    }
    let width = u16::from_le_bytes(header[8..10].try_into().expect("header length"));
    let height = u16::from_le_bytes(header[10..12].try_into().expect("header length"));
    if width == 0 || width > MAX_ATLAS_DIM {
        return Err(format!(
            "atlas width {width} out of range 1..={MAX_ATLAS_DIM}"
        ));
    }
    if height == 0 || height > MAX_ATLAS_DIM {
        return Err(format!(
            "atlas height {height} out of range 1..={MAX_ATLAS_DIM}"
        ));
    }
    let atlas_count = u32::from_le_bytes(header[12..16].try_into().expect("header length"));
    if atlas_count as u64 > MAX_ATLAS_COUNT {
        return Err(format!(
            "atlas_count {atlas_count} exceeds the batch cap of {MAX_ATLAS_COUNT}"
        ));
    }
    let rows_total = (atlas_count as u64)
        .checked_mul(height as u64)
        .ok_or("atlas_count * height overflows")?;
    let body_bytes = rows_total
        .checked_mul(8)
        .ok_or("atlas_count * height * 8 overflows")?;
    Ok(INPUT_HEADER as u64 + body_bytes)
}

// ---------------------------------------------------------------------------
// Real-font glyph loading
// ---------------------------------------------------------------------------

/// Parses an E1GF-framed raw font blob (format id 0, the `raw` artifact
/// written by the default CLI run) into glyph row bytes.
pub fn parse_real_raw_font(bytes: &[u8]) -> Result<Vec<[u8; 8]>, String> {
    let payload = crate::formats::blob::read(bytes, crate::formats::ids::RAW)
        .map_err(|e| format!("framing: {e}"))?;
    if payload.len() < 4 {
        return Err("payload shorter than the u32 glyph count".into());
    }
    let count = u32::from_le_bytes(payload[..4].try_into().expect("length checked")) as usize;
    let body = &payload[4..];
    let expected_body = count
        .checked_mul(crate::glyph::Glyph::RAW_BYTES)
        .ok_or("glyph count overflows the payload model")?;
    if body.len() != expected_body {
        return Err(format!(
            "payload holds {} glyph bytes, count {} declares {expected_body}",
            body.len(),
            count
        ));
    }
    let mut glyphs = Vec::with_capacity(count);
    for chunk in body.chunks_exact(crate::glyph::Glyph::RAW_BYTES) {
        let g = crate::glyph::Glyph::from_bytes(chunk).expect("chunk length checked");
        glyphs.push(g.to_bytes());
    }
    Ok(glyphs)
}

/// The glyph rows of the real font. Prefers the raw artifact written by the
/// ordinary default run; falls back to loading the source PNG when it is
/// absent. Both paths produce the identical glyph vector.
pub fn load_real_glyphs() -> Result<Vec<[u8; 8]>, String> {
    let raw_path = crate::default_out_dir().join("raw.bin");
    match std::fs::read(&raw_path) {
        Ok(bytes) => {
            parse_real_raw_font(&bytes).map_err(|e| format!("{}: {e}", raw_path.display()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            glyphs_from_png(&crate::default_font_path())
        }
        Err(e) => Err(format!("reading {}: {e}", raw_path.display())),
    }
}

/// Real glyphs straight from the source atlas PNG (the raw artifact's own
/// upstream).
fn glyphs_from_png(path: &Path) -> Result<Vec<[u8; 8]>, String> {
    let loaded = crate::atlas::Atlas::load_png(path)
        .map_err(|e| format!("loading {}: {e}", path.display()))?;
    let (font, _) = crate::font::FontData::build(&loaded)
        .map_err(|e| format!("atlas -> Unicode mapping failed: {e}"))?;
    Ok(font.glyphs().iter().map(|g| g.to_bytes()).collect())
}

// ---------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------

/// The candidate-config slot used for floor and candidate scores.
pub fn score_config() -> PartsConfig {
    let configs = candidate_configs();
    configs[CONFIG_SLOT]
}

/// Default parallel worker count: `max(1, available_parallelism - 2)`, the
/// same convention as the trainer.
pub fn default_workers() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .saturating_sub(2)
        .max(1)
}

/// Scores a batch with the default worker count.
pub fn score_candidates(
    glyphs: &[[u8; 8]],
    atlases: &[TrainedAtlas],
) -> Result<MlScoreResult, String> {
    score_candidates_with_workers(glyphs, atlases, 0)
}

/// Scores a batch, computing the floor once and every candidate
/// `encode_atlas_candidate` size.
///
/// `workers` is a pure performance knob (`0` = [`default_workers`]; the
/// trainer's convention). Every candidate is independent and results are
/// collected by index, so the output is identical for any worker count.
///
/// Accepts arbitrary glyph slices: callers holding a small synthetic font
/// can score without the real 6,953-glyph encode.
pub fn score_candidates_with_workers(
    glyphs: &[[u8; 8]],
    atlases: &[TrainedAtlas],
    workers: usize,
) -> Result<MlScoreResult, String> {
    let config = score_config();

    // The floor is candidate-independent: computed exactly once.
    let floor_size = checked_size(PartsFont::encode(glyphs, config).encoded_size(), "floor")?;

    let workers = if workers == 0 {
        default_workers()
    } else {
        workers.max(1)
    };
    let mut results: Vec<Option<Result<u32, String>>> = (0..atlases.len()).map(|_| None).collect();
    if workers <= 1 || atlases.len() <= 1 {
        for (i, atlas) in atlases.iter().enumerate() {
            results[i] = Some(candidate_size(glyphs, atlas, config));
        }
    } else {
        // Scoped std workers pulling candidate indices from an atomic
        // counter; each slot is written exactly once, by index, so the
        // completion schedule cannot change any score.
        let next = AtomicUsize::new(0);
        let shared = Mutex::new(&mut results);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= atlases.len() {
                            break;
                        }
                        let outcome = candidate_size(glyphs, &atlases[i], config);
                        let mut guard = shared.lock().expect("score worker mutex");
                        guard[i] = Some(outcome);
                    }
                });
            }
        });
    }

    // Serial index-ordered reduction: identical output for any schedule.
    let mut candidate_sizes = Vec::with_capacity(atlases.len());
    for (i, slot) in results.into_iter().enumerate() {
        match slot.expect("every candidate slot is filled exactly once") {
            Ok(size) => candidate_sizes.push(size),
            Err(e) => return Err(format!("candidate {i}: {e}")),
        }
    }
    Ok(MlScoreResult {
        floor_size,
        candidate_sizes,
    })
}

/// One candidate: candidate-only encode, no floor clamping, size checked
/// against the u32 response field.
fn candidate_size(
    glyphs: &[[u8; 8]],
    atlas: &TrainedAtlas,
    config: PartsConfig,
) -> Result<u32, String> {
    let font = PartsFont::encode_atlas_candidate(glyphs, atlas, config)?;
    checked_size(font.encoded_size(), "candidate")
}

fn checked_size(value: usize, what: &str) -> Result<u32, String> {
    u32::try_from(value)
        .map_err(|_| format!("{what} encoded size {value} does not fit the u32 score field"))
}

// ---------------------------------------------------------------------------
// Response encoding, validation, and atomic write
// ---------------------------------------------------------------------------

/// Canonical response bytes. Refuses batches whose count does not fit the
/// u32 response field (the sizes themselves are already u32).
pub fn encode_score_output(result: &MlScoreResult) -> Result<Vec<u8>, String> {
    let count = result.candidate_sizes.len();
    if count as u64 > u32::MAX as u64 {
        return Err(format!(
            "candidate count {count} does not fit the u32 response field"
        ));
    }
    let mut out = Vec::with_capacity(OUTPUT_HEADER + count * 4);
    out.extend_from_slice(&OUTPUT_MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&result.floor_size.to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    for &size in &result.candidate_sizes {
        out.extend_from_slice(&size.to_le_bytes());
    }
    Ok(out)
}

/// Structural validation of response bytes.
pub fn parse_score_output(bytes: &[u8]) -> Result<MlScoreResult, String> {
    if bytes.len() < OUTPUT_HEADER {
        return Err(format!(
            "truncated: {} bytes, need at least the {OUTPUT_HEADER}-byte header",
            bytes.len()
        ));
    }
    if bytes[0..4] != OUTPUT_MAGIC {
        return Err(format!(
            "bad magic {:?} (expected {:?})",
            &bytes[0..4],
            std::str::from_utf8(&OUTPUT_MAGIC).expect("ASCII magic")
        ));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("length checked"));
    if version != VERSION {
        return Err(format!(
            "unsupported version {version} (expected {VERSION})"
        ));
    }
    let floor_size = u32::from_le_bytes(bytes[8..12].try_into().expect("length checked"));
    let count = u32::from_le_bytes(bytes[12..16].try_into().expect("length checked")) as u64;
    let expected_len = OUTPUT_HEADER as u64 + count * 4;
    if bytes.len() as u64 != expected_len {
        return Err(format!(
            "length mismatch: file holds {} bytes, count {count} declares {expected_len}",
            bytes.len()
        ));
    }
    let candidate_sizes = bytes[OUTPUT_HEADER..]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().expect("chunk length")))
        .collect();
    Ok(MlScoreResult {
        floor_size,
        candidate_sizes,
    })
}

/// Validates that `bytes` are exactly the canonical encoding of `expected`.
pub fn validate_score_output(bytes: &[u8], expected: &MlScoreResult) -> Result<(), String> {
    let parsed = parse_score_output(bytes)?;
    if parsed.floor_size != expected.floor_size {
        return Err(format!(
            "floor_size mismatch: file holds {}, expected {}",
            parsed.floor_size, expected.floor_size
        ));
    }
    if parsed.candidate_sizes.len() != expected.candidate_sizes.len() {
        return Err(format!(
            "candidate count mismatch: file holds {}, expected {}",
            parsed.candidate_sizes.len(),
            expected.candidate_sizes.len()
        ));
    }
    for (i, (&got, &want)) in parsed
        .candidate_sizes
        .iter()
        .zip(expected.candidate_sizes.iter())
        .enumerate()
    {
        if got != want {
            return Err(format!(
                "candidate {i} size mismatch: file holds {got}, expected {want}"
            ));
        }
    }
    Ok(())
}

/// Writes the canonical response file: encode, temporary file in the target
/// directory, atomic rename, then re-read and validate against the in-memory
/// result. Refuses before touching the filesystem when the result cannot be
/// represented; leaves no temporary file behind on failure.
pub fn write_score_output(path: &Path, result: &MlScoreResult) -> Result<(), String> {
    let bytes = encode_score_output(result)?;
    // A bare relative file name (no directory component) writes into the
    // current directory.
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .ok_or_else(|| format!("output path {} has no file name", path.display()))?
        .to_owned();
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("creating output directory {}: {e}", parent.display()))?;
    let tmp = parent.join(format!(
        ".{}.{}.mls1-tmp",
        file_name.to_string_lossy(),
        std::process::id()
    ));
    if let Err(e) = std::fs::write(&tmp, &bytes) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("writing {}: {e}", tmp.display()));
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!(
            "renaming {} to {}: {e}",
            tmp.display(),
            path.display()
        ));
    }

    // Re-read and validate: what is on disk must be exactly the canonical
    // bytes this invocation produced.
    let read_back =
        std::fs::read(path).map_err(|e| format!("re-reading {}: {e}", path.display()))?;
    validate_score_output(&read_back, result)
}

// ---------------------------------------------------------------------------
// CLI entry point
// ---------------------------------------------------------------------------

/// Runs one `--ml-score <INPUT> <OUTPUT>` invocation: load the request,
/// load the real glyphs, score, write the validated response. Returns a
/// concise one-line summary for stdout.
pub fn run_ml_score(input: &Path, output: &Path) -> Result<String, String> {
    let t = Instant::now();
    let request =
        load_score_request(input).map_err(|e| format!("score request {}: {e}", input.display()))?;
    let glyphs = load_real_glyphs().map_err(|e| format!("loading real glyphs: {e}"))?;
    let result = score_candidates(glyphs.as_slice(), request.atlases())?;
    write_score_output(output, &result)
        .map_err(|e| format!("score response {}: {e}", output.display()))?;
    let best = result
        .candidate_sizes
        .iter()
        .min()
        .map(|s| s.to_string())
        .unwrap_or_else(|| "none".into());
    Ok(format!(
        "ml-score: {} atlas(es) {}x{}, {} glyphs, floor {} B, best candidate {best} B, \
         wrote {} in {:.2} s",
        request.atlas_count(),
        request.width(),
        request.height(),
        glyphs.len(),
        result.floor_size,
        output.display(),
        t.elapsed().as_secs_f64()
    ))
}

// ---------------------------------------------------------------------------
// Selftests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::GlyphFormat;
    use crate::glyph::Glyph;
    use std::path::PathBuf;

    /// A small but nontrivial glyph set: repetition, shared rows, blanks,
    /// duplicates, and a multi-block shape (two 32-glyph skip blocks).
    fn sample_glyphs() -> Vec<[u8; 8]> {
        (0..64usize)
            .map(|i| {
                let mut rows = [0u8; 8];
                if i % 8 != 7 {
                    for y in 0..7usize {
                        rows[y] = match (i + y) % 5 {
                            0 => 0x7E,
                            1 => 0x42,
                            2 => 0x24,
                            3 => 0x18,
                            _ => 0x3C,
                        };
                    }
                    rows[7] = if i % 16 == 0 { 0x80 } else { 0 };
                }
                rows
            })
            .collect()
    }

    /// Deterministic pseudo-random u64 (splitmix64 finalizer) for test
    /// patterns; not the trainer's derivation, just a fixed mixing function.
    fn test_row(seed: u64) -> u64 {
        let mut z = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A batch of atlases covering blank, full, single-pixel, and patterned
    /// shapes at a given size.
    fn sample_atlases(width: u16, height: u16) -> Vec<TrainedAtlas> {
        let mut atlases = Vec::new();
        // 0: blank, 1: full, 2: checkerboard, 3..: deterministic patterns.
        atlases.push(blank_atlas(width, height));
        atlases.push(full_atlas(width, height));
        let mut checker = TrainedAtlas::new(width as u8, height as u8).expect("dims");
        for y in 0..height as u8 {
            for x in 0..width as u8 {
                if (x + y) % 2 == 0 {
                    checker.set_pixel(x, y, true).expect("in range");
                }
            }
        }
        atlases.push(checker);
        for k in 0..4u64 {
            let rows: Vec<u64> = (0..height as u64)
                .map(|y| test_row((k + 1) * 0x5152_9D2A + y) & mask_for(width))
                .collect();
            atlases.push(TrainedAtlas::from_rows(width as u8, rows).expect("masked rows"));
        }
        atlases
    }

    fn mask_for(width: u16) -> u64 {
        if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        }
    }

    fn blank_atlas(width: u16, height: u16) -> TrainedAtlas {
        TrainedAtlas::new(width as u8, height as u8).expect("dims")
    }

    fn full_atlas(width: u16, height: u16) -> TrainedAtlas {
        TrainedAtlas::from_rows(width as u8, vec![mask_for(width); height as usize]).expect("rows")
    }

    fn request_bytes(width: u16, height: u16, atlases: &[TrainedAtlas]) -> Vec<u8> {
        let request = request_from_atlases(width, height, atlases.to_vec()).expect("valid");
        encode_score_request(&request)
    }

    // ---- request parsing -------------------------------------------------

    #[test]
    fn request_roundtrip_and_row_semantics() {
        let atlases = sample_atlases(8, 4);
        let bytes = request_bytes(8, 4, &atlases);
        assert_eq!(bytes.len(), INPUT_HEADER + atlases.len() * 4 * 8);
        let parsed = parse_score_request(&bytes).expect("valid request");
        assert_eq!(parsed.width(), 8);
        assert_eq!(parsed.height(), 4);
        assert_eq!(parsed.atlas_count(), atlases.len());
        assert_eq!(parsed.atlases(), &atlases[..]);

        // Row bit x = 1<<x: pixel (x, y) reads back exactly.
        let mut single = blank_atlas(9, 3);
        single.set_pixel(5, 2, true).expect("in range");
        let parsed = parse_score_request(&request_bytes(9, 3, &[single])).expect("valid");
        assert!(parsed.atlases()[0].pixel(5, 2));
        assert!(!parsed.atlases()[0].pixel(4, 2));
        assert!(!parsed.atlases()[0].pixel(6, 2));

        // Width 64 admits bit 63; width 63 must reject it.
        let wide = TrainedAtlas::from_rows(64, vec![u64::MAX; 2]).expect("full 64-wide");
        assert!(parse_score_request(&request_bytes(64, 2, &[wide])).is_ok());
        // A width-63 header whose row carries bit 63: rejected.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&INPUT_MAGIC);
        bytes.extend_from_slice(&VERSION.to_le_bytes());
        bytes.extend_from_slice(&63u16.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        assert!(
            parse_score_request(&bytes)
                .err()
                .expect("high bit beyond width")
                .contains("bits beyond atlas width"),
        );
    }

    #[test]
    fn malformed_requests_rejected() {
        let atlases = sample_atlases(8, 4);
        let good = request_bytes(8, 4, &atlases);

        // Every truncation of a valid file.
        for n in 0..good.len() {
            assert!(
                parse_score_request(&good[..n]).is_err(),
                "truncated at {n} must fail"
            );
        }
        // One trailing byte.
        let mut extended = good.clone();
        extended.push(0);
        assert!(parse_score_request(&extended).is_err());

        // Bad magic / version.
        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        assert!(
            parse_score_request(&bad_magic)
                .err()
                .expect("bad magic")
                .contains("bad magic")
        );
        let mut bad_version = good.clone();
        bad_version[4] = 2;
        assert!(
            parse_score_request(&bad_version)
                .err()
                .expect("bad version")
                .contains("version")
        );

        // Out-of-range dimensions.
        for (off, value, what) in [
            (8usize, 0u16, "width 0"),
            (8, 65, "width 65"),
            (8, u16::MAX, "width max"),
            (10, 0, "height 0"),
            (10, 65, "height 65"),
        ] {
            let mut bad = good.clone();
            bad[off..off + 2].copy_from_slice(&value.to_le_bytes());
            let err = parse_score_request(&bad).err().expect(what);
            assert!(err.contains("out of range"), "{what}: {err}");
        }

        // atlas_count larger than the body: exact-length mismatch, not an
        // over-allocation.
        let mut overcount = good.clone();
        overcount[12..16].copy_from_slice(&(atlases.len() as u32 + 1).to_le_bytes());
        assert!(
            parse_score_request(&overcount)
                .err()
                .expect("overcount")
                .contains("length mismatch")
        );
        // atlas_count smaller than the body.
        let mut undercount = good.clone();
        undercount[12..16].copy_from_slice(&1u32.to_le_bytes());
        assert!(parse_score_request(&undercount).is_err());

        // Absurd count with a tiny file: rejected by the batch cap before
        // any arithmetic, no allocation attempted.
        let mut absurd = good[..INPUT_HEADER].to_vec();
        absurd[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(
            parse_score_request(&absurd)
                .err()
                .expect("absurd count")
                .contains("exceeds the batch cap")
        );
        // A count inside the cap but inconsistent with the tiny file:
        // rejected by the exact-length check (checked arithmetic, no
        // overflow, no allocation).
        let mut big = good[..INPUT_HEADER].to_vec();
        big[12..16].copy_from_slice(&(MAX_ATLAS_COUNT as u32).to_le_bytes());
        big.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(
            parse_score_request(&big)
                .err()
                .expect("big count")
                .contains("length mismatch")
        );

        // Empty batch: valid, exactly the header.
        let empty = request_bytes(8, 4, &[]);
        assert_eq!(empty.len(), INPUT_HEADER);
        let parsed = parse_score_request(&empty).expect("empty batch valid");
        assert_eq!(parsed.atlas_count(), 0);
        // ...but a stray byte after an empty batch is not.
        let mut stray = empty.clone();
        stray.push(0);
        assert!(parse_score_request(&stray).is_err());

        // request_from_atlases refuses dimensional disagreement.
        assert!(request_from_atlases(8, 4, vec![full_atlas(8, 5)]).is_err());
        assert!(request_from_atlases(0, 4, vec![]).is_err());
    }

    #[test]
    fn load_score_request_file_roundtrip() {
        let dir = unique_test_dir("load-request");
        let atlases = sample_atlases(16, 8);
        let bytes = request_bytes(16, 8, &atlases);
        let path = dir.join("batch.mla1");
        std::fs::write(&path, &bytes).expect("write request file");

        let loaded = load_score_request(&path).expect("valid request file");
        assert_eq!(
            loaded,
            request_from_atlases(16, 8, atlases.clone()).expect("valid")
        );

        // Truncated file: header declares more than the file holds.
        std::fs::write(&path, &bytes[..bytes.len() - 1]).expect("truncate");
        assert!(
            load_score_request(&path)
                .err()
                .expect("truncated file")
                .contains("length mismatch")
        );

        // Header with a count that would overflow any real file.
        let mut absurd = bytes[..INPUT_HEADER].to_vec();
        absurd[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&path, &absurd).expect("write absurd header");
        assert!(
            load_score_request(&path)
                .err()
                .expect("absurd declared length")
                .contains("exceeds the batch cap")
        );

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    // ---- scoring ----------------------------------------------------------

    #[test]
    fn scores_match_serial_reference_in_input_order() {
        let glyphs = sample_glyphs();
        let atlases = sample_atlases(8, 8);
        let config = score_config();

        // Direct serial reference, computed independently per index.
        let reference_floor = PartsFont::encode(&glyphs, config).encoded_size();
        let reference: Vec<u32> = atlases
            .iter()
            .map(|a| {
                u32::try_from(
                    PartsFont::encode_atlas_candidate(&glyphs, a, config)
                        .expect("candidate encodes")
                        .encoded_size(),
                )
                .expect("test font sizes fit u32")
            })
            .collect();

        let serial = score_candidates_with_workers(&glyphs, &atlases, 1).expect("serial");
        let parallel = score_candidates_with_workers(&glyphs, &atlases, 4).expect("parallel");
        let default = score_candidates(&glyphs, &atlases).expect("default workers");

        assert_eq!(serial.floor_size as usize, reference_floor);
        assert_eq!(serial.candidate_sizes, reference);
        assert_eq!(parallel, serial, "schedule must not change scores");
        assert_eq!(default, serial);
        assert_eq!(
            encode_score_output(&parallel).expect("encode"),
            encode_score_output(&serial).expect("encode"),
            "worker count must not change output bytes"
        );
    }

    #[test]
    fn tiny_and_extreme_atlas_shapes_do_not_panic() {
        let glyphs = sample_glyphs();
        let mut atlases = Vec::new();
        for (w, h) in [
            (1u16, 1u16),
            (1, 64),
            (64, 1),
            (2, 2),
            (3, 5),
            (7, 9),
            (64, 64),
        ] {
            atlases.push(blank_atlas(w, h));
            atlases.push(full_atlas(w, h));
            let patterned = sample_atlases(w, h);
            atlases.push(patterned[3].clone());
        }
        let result = score_candidates_with_workers(&glyphs, &atlases, 1).expect("all shapes score");
        assert_eq!(result.candidate_sizes.len(), atlases.len());
        // The floor equals the slot-2 raw-floor-guarded encode.
        assert_eq!(
            result.floor_size as usize,
            PartsFont::encode(&glyphs, score_config()).encoded_size()
        );
        // Spot checks against direct serial encodes.
        for i in [0usize, 1, atlases.len() / 2, atlases.len() - 1] {
            let direct = PartsFont::encode_atlas_candidate(&glyphs, &atlases[i], score_config())
                .expect("candidate encodes")
                .encoded_size();
            assert_eq!(result.candidate_sizes[i] as usize, direct, "atlas {i}");
        }
    }

    #[test]
    fn empty_batch_and_empty_glyphs() {
        let glyphs = sample_glyphs();
        // Empty batch: floor only, no candidate sizes.
        let empty = score_candidates(&glyphs, &[]).expect("empty batch");
        assert!(empty.candidate_sizes.is_empty());
        assert_eq!(
            empty.floor_size as usize,
            PartsFont::encode(&glyphs, score_config()).encoded_size()
        );
        assert_eq!(
            encode_score_output(&empty).expect("encode").len(),
            OUTPUT_HEADER
        );

        // Empty glyph slice: the floor is the empty font; every candidate
        // still encodes (to the atlas-shipping empty font).
        let atlases = sample_atlases(8, 8);
        let result = score_candidates_with_workers(&[], &atlases, 1).expect("empty glyphs");
        assert_eq!(
            result.floor_size as usize,
            PartsFont::encode(&[], score_config()).encoded_size()
        );
        for (i, atlas) in atlases.iter().enumerate() {
            let direct = PartsFont::encode_atlas_candidate(&[], atlas, score_config())
                .expect("candidate")
                .encoded_size() as u32;
            assert_eq!(result.candidate_sizes[i], direct, "atlas {i}");
        }
    }

    // ---- response encoding, validation, writer ----------------------------

    #[test]
    fn response_roundtrip_and_refusals() {
        let glyphs = sample_glyphs();
        let atlases = sample_atlases(8, 8);
        let result = score_candidates_with_workers(&glyphs, &atlases, 1).expect("scores");
        let bytes = encode_score_output(&result).expect("encode");
        assert_eq!(bytes.len(), OUTPUT_HEADER + atlases.len() * 4);
        assert_eq!(&bytes[0..4], b"MLS1");
        let parsed = parse_score_output(&bytes).expect("parse");
        assert_eq!(parsed, result);
        assert!(validate_score_output(&bytes, &result).is_ok());

        // Truncations.
        for n in 0..bytes.len() {
            assert!(
                parse_score_output(&bytes[..n]).is_err(),
                "truncated at {n} must fail"
            );
        }
        // Trailing byte.
        let mut extended = bytes.clone();
        extended.push(0);
        assert!(parse_score_output(&extended).is_err());
        // Magic and version.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(parse_score_output(&bad_magic).is_err());
        let mut bad_version = bytes.clone();
        bad_version[4] = 9;
        assert!(
            parse_score_output(&bad_version)
                .err()
                .expect("version")
                .contains("version")
        );
        // Value corruption is detected against the expected result.
        for off in [8usize, 12, OUTPUT_HEADER, bytes.len() - 1] {
            let mut flipped = bytes.clone();
            flipped[off] ^= 0x01;
            assert!(
                validate_score_output(&flipped, &result).is_err(),
                "flipped byte at {off} must mismatch"
            );
        }
        // Structural count mismatch inside an otherwise well-formed header.
        let mut bad_count = bytes.clone();
        bad_count[12..16].copy_from_slice(&(atlases.len() as u32 + 1).to_le_bytes());
        assert!(
            parse_score_output(&bad_count)
                .err()
                .expect("count")
                .contains("length mismatch")
        );
    }

    #[test]
    fn writer_atomic_write_reread_and_refusals() {
        let dir = unique_test_dir("writer");
        let glyphs = sample_glyphs();
        let atlases = sample_atlases(8, 8);
        let result = score_candidates_with_workers(&glyphs, &atlases, 1).expect("scores");
        let path = dir.join("nested").join("scores.mls1");

        // Writes through a not-yet-existing directory and validates on disk.
        write_score_output(&path, &result).expect("write");
        let on_disk = std::fs::read(&path).expect("read back");
        assert_eq!(on_disk, encode_score_output(&result).expect("encode"));
        // Overwriting an existing file reproduces identical bytes.
        write_score_output(&path, &result).expect("rewrite");
        assert_eq!(std::fs::read(&path).expect("read back"), on_disk);
        // No temporary files left behind.
        assert_eq!(
            std::fs::read_dir(path.parent().expect("parent"))
                .expect("dir")
                .count(),
            1
        );

        // Refusal: an output path that is an existing directory must fail
        // without leaving a temporary file behind.
        let dir_path = dir.join("is-a-directory");
        std::fs::create_dir(&dir_path).expect("dir");
        assert!(write_score_output(&dir_path, &result).is_err());
        assert!(
            !std::fs::read_dir(&dir)
                .expect("dir")
                .filter_map(|e| e.ok())
                .any(|e| e.file_name().to_string_lossy().contains("mls1-tmp")),
            "the refused write must clean up its temporary file"
        );

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn end_to_end_small_batch_through_temp_files() {
        let dir = unique_test_dir("end-to-end");
        let glyphs = sample_glyphs();

        // Build the request file from the sample atlases.
        let atlases = sample_atlases(8, 8);
        let request = request_from_atlases(8, 8, atlases).expect("valid");
        let input_path = dir.join("batch.mla1");
        std::fs::write(&input_path, encode_score_request(&request)).expect("write request");

        // Score exactly as run_ml_score would, but with the small glyph set
        // (the full real-font path is an ignored, slow test).
        let result = score_candidates(&glyphs, request.atlases()).expect("scores");
        let output_path = dir.join("scores.mls1");
        write_score_output(&output_path, &result).expect("write response");

        // The response on disk parses back to the same scores.
        let on_disk = std::fs::read(&output_path).expect("read response");
        let parsed = parse_score_output(&on_disk).expect("parse response");
        assert_eq!(parsed, result);
        assert_eq!(parsed.candidate_sizes.len(), request.atlas_count());

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    // ---- real-font blob loader ---------------------------------------------

    #[test]
    fn raw_blob_loader_roundtrip_and_refusals() {
        let glyphs = sample_glyphs();
        let glyph_objs: Vec<Glyph> = glyphs.iter().map(|rows| Glyph::from_rows(*rows)).collect();
        let scalars: Vec<char> = (0u32..glyphs.len() as u32)
            .map(|i| char::from_u32(0x4E00 + i * 3).expect("scalar"))
            .collect();
        let (font, _) = crate::font::FontData::synthetic(&scalars, &glyph_objs);
        let blob_bytes = crate::formats::raw::Raw.encode(&font).expect("raw encode");
        let parsed = parse_real_raw_font(&blob_bytes).expect("parse raw blob");
        assert_eq!(parsed, glyphs);

        // Truncations.
        for n in 0..blob_bytes.len() {
            assert!(
                parse_real_raw_font(&blob_bytes[..n]).is_err(),
                "truncated at {n} must fail"
            );
        }
        // Checksum.
        let mut corrupt = blob_bytes.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 0x5A;
        assert!(parse_real_raw_font(&corrupt).is_err());
        // Wrong format id.
        let mut wrong_id = blob_bytes.clone();
        wrong_id[4] = 1;
        assert!(parse_real_raw_font(&wrong_id).is_err());
        // Count/payload mismatch inside otherwise valid framing.
        let payload =
            crate::formats::blob::read(&blob_bytes, crate::formats::ids::RAW).expect("framing");
        let short_payload = &payload[..payload.len() - 8];
        let short = crate::formats::blob::write(crate::formats::ids::RAW, short_payload);
        assert!(
            parse_real_raw_font(&short)
                .err()
                .expect("count mismatch")
                .contains("declares"),
        );
    }

    /// Unique per-test temporary directory outside the repository: generated
    /// score and request files never land in the repo.
    fn unique_test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("e1-ml-tests-{}-{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");
        dir
    }

    // ---- ignored real-font scenarios (not part of the default suite) ------

    /// LONG TEST (ignored): the full production path on the real 6,953-glyph
    /// font. Run with `cargo test -p e-1 ml_real_font -- --ignored
    /// --nocapture` in release mode. Verifies that the raw.bin artifact and
    /// the PNG fallback produce identical glyph vectors and that one real
    /// batch scores and writes end to end.
    #[test]
    #[ignore]
    fn ml_real_font_end_to_end() {
        let raw_glyphs = load_real_glyphs().expect("raw.bin glyphs");
        let png_glyphs = glyphs_from_png(&crate::default_font_path()).expect("PNG glyphs");
        assert_eq!(
            raw_glyphs.len(),
            6_953,
            "unexpected real glyph count; raw.bin may be stale"
        );
        assert_eq!(raw_glyphs, png_glyphs, "loaders must agree");

        let dir = std::env::temp_dir().join(format!("e1-ml-real-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create dir");
        let atlases = sample_atlases(64, 64);
        let request = request_from_atlases(64, 64, atlases).expect("valid");
        let input_path = dir.join("real-batch.mla1");
        std::fs::write(&input_path, encode_score_request(&request)).expect("write");
        let output_path = dir.join("real-scores.mls1");
        let summary = run_ml_score(&input_path, &output_path).expect("real scoring");
        println!("{summary}");
        let on_disk = std::fs::read(&output_path).expect("read");
        println!("response bytes: {}", on_disk.len());
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
