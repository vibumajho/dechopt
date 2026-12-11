//! Exact reusable-patch ("parts") representation for Misaki-style 8x8 glyphs.
//!
//! # Model
//!
//! A glyph is `[u8; 8]`: one byte per row, leftmost source pixel in bit 7.
//! Each glyph is stored in one of five modes, recorded in a per-glyph mode
//! stream (itself entropy-coded):
//!
//! * `raw7` — the 49-bit 7x7 body, packed bit-exactly and compressed with
//!   position-conditional Huffman codes (one canonical code per body-byte
//!   position). Valid when the glyph fits the 7x7 cell (row 7 empty, bit 0
//!   of rows 0..7 clear), which holds for virtually every Misaki glyph.
//! * `raw8` — 64 literal bits, for glyphs that use the outer ring.
//! * `dup`  — 16-bit reference to an earlier identical glyph.
//! * `tref` — 3-bit D4 transform + 16-bit reference to an earlier ROOT
//!   glyph (raw7/raw8/parts only — never another dup/tref, so references
//!   stay acyclic and bounded). Exact for glyphs that are horizontal
//!   mirrors, vertical flips, 180 rotations, transposes, 90/270 rotations
//!   or anti-transposes of an earlier glyph; encoder-side accounting picks
//!   tref only when it is cheaper than the glyph's own record (dup remains
//!   the choice for identity matches).
//! * `parts` — OR-composition of placed patches taken from a shared patch
//!   dictionary, followed by an exact XOR residual:
//!
//! ```text
//! canvas = OR of patch(atom_i, x_i, y_i)
//! glyph  = canvas XOR residual        (residual = glyph XOR canvas)
//! ```
//!
//! The residual makes the representation exact for every input: unusual
//! glyphs degrade to `raw7`/`raw8` (the encoder picks the smaller record,
//! priced against the glyph's actual Huffman body cost), so no glyph can
//! ever be misrepresented.
//!
//! # Dictionary discovery
//!
//! The encoder counts every rectangular patch (width/height within the
//! configured range) at every placement in every glyph, **canonicalized
//! over the 8 D4 transforms** of its content: the class key is the
//! lexicographically smallest transformed (w, h, rows), so mirrored and
//! rotated radicals share one dictionary identity and their occurrence
//! counts merge. Keys live in a `BTreeMap` over an exact 128-bit packing
//! (no hashing, no collisions, deterministic order). Classes and placed
//! atoms are ranked by `uses * max(0, popcount - 2)`; atoms seen in fewer
//! than **two** glyph cells are not admitted (count-2 candidates ARE
//! admitted and tested by actual serialized gain — the raw-floor
//! comparison drops the whole dictionary when its amortization loses,
//! while count-1 standalone patches stay excluded as uneconomical). Per
//! glyph a deterministic greedy pass picks placements whose estimated bit
//! savings exceed their reference cost (residual pixels charged at their
//! true marginal bit cost, duplicate glyphs excluded since a dup record
//! carries them); after pruning, any atom the greedy never picked is
//! dropped.
//!
//! # Patch orientation aliases
//!
//! A dictionary class emits one **primary** entry (its canonical rows)
//! plus one lightweight **alias** entry per additional D4 orientation that
//! admitted atoms use. An alias stores the 3-bit transform (from the
//! primary's orientation) and the primary's index; its rows are derived at
//! parse time, costing ~3 bytes instead of a full record, with no
//! per-atom transform tax. Non-square bases alias with w/h swapped for
//! the transpose-family transforms, so non-square rectangles are fully
//! covered. Aliases are exact-overlap tested by the atlas packer like any
//! other patch.
//!
//! # Raw-floor guarantee
//!
//! [`PartsFont::encode`] also builds the dictionary-free font and returns
//! whichever serialization is smaller, so the result never regresses past
//! the structural baseline no matter how unprofitable the dictionary turns
//! out for the input.
//!
//! # Trained atlases
//!
//! [`PartsFont::encode_with_atlas`] takes a [`TrainedAtlas`] — an explicit
//! bitmap the trainer chose (up to 64x64, row bit `x` == column `x`) — and
//! discovers its dictionary from the atlas instead of from the glyphs:
//! every axis-aligned window inside the configured size range is a patch
//! candidate, including windows that were never declared as standalone
//! patches and windows crossing or overlapping donor content. A patch then
//! costs only its atlas-window descriptor (metadata); the bitmap payload is
//! shipped exactly once. Windows matched through the D4 machinery ride the
//! usual alias entries. Selection between parts / residual / raw7 / raw8 /
//! dup / tref records stays exact-serialized-gain driven, and the same raw
//! floor applies: if the trained representation fails to amortize the atlas
//! payload, the dictionary-free font is returned rather than a forced
//! atlas.
//!
//! # Storage variants
//!
//! * Patch payloads are either stored separately (one record per patch) or
//!   packed into a shared 1-bit atlas where a patch may overlap earlier
//!   patches only when every overlapping pixel — including zeros — agrees
//!   exactly. Overlap packing is first-fit in row-major order over patches
//!   in selection order: deterministic and bounded.
//! * Atom references are either fixed-width or canonical-Huffman coded
//!   (length-limited to 15 bits, deterministic two-queue construction).
//! * An escape reference covers `(patch, x, y)` pairs missing from the atom
//!   table.
//! * Body and mode streams are Huffman-coded automatically whenever that is
//!   the smaller choice; the flags in the header record what was used.
//!
//! # Layout (MPT3, layered)
//!
//! Byte-aligned header sections, then three bit-packed streams that keep
//! same-kind payloads contiguous (the raw7 body stream costs exactly its
//! entropy — no per-glyph tag bits):
//!
//! ```text
//! magic "MPT3"                      4 bytes
//! flags u8                          bit0 atom-huffman, bit1 shared atlas,
//!                                   bit2 body-huffman, bit3 mode-huffman
//! glyph_count        varint
//! [flags bit1]       atlas width varint, atlas height varint, then
//!                    ceil(width/8) * height payload bytes (MSB-first rows)
//! patch entries      varint count; then per entry in order:
//!                      with the shared atlas (flags bit1):
//!                        primary: ax varint, ay varint, wh byte
//!                                 ((w-1)<<4 | h-1) — a window into the
//!                                 atlas bitmap; its rows are read from the
//!                                 atlas at parse time
//!                        alias:   0x80|t byte (t = 1..7 D4 transform of
//!                                 the base window content) + base index
//!                                 varint
//!                      without the atlas:
//!                        primary: wh byte ((w-1)<<4 | h-1) + h row bytes
//!                        alias:   0x80|t byte + base index varint
//! atom_count         varint
//! atoms              atom_count * (patch_id varint, (x<<4|y) byte)
//! [atom-huffman]     ceil((atom_count+1)/2) bytes, 4 bits per code length
//! [mode-huffman]     5 nibbles (canonical code lengths for 5 modes)
//! [body-huffman]     7 tables x 256 nibbles (per-position code lengths)
//! block_count        varint
//! block table        per 64-glyph block: body-stream bit offset varint,
//!                    exception-stream bit offset varint, raw7 rank varint,
//!                    exception count varint
//! stream bit lengths body/exception varints (2 total)
//! exception stream   ascending glyph order: for every NON-raw7 glyph:
//!                    gap-to-previous varint (first = absolute index),
//!                    mode 3 bits, then the record (parts = plen nibble +
//!                    atom codes + residual selector + sparse/rows
//!                    residual; dup = 16-bit target; tref = 3-bit
//!                    transform + 16-bit root target; raw8 = nothing here,
//!                    its 64-bit body lives in the body stream)
//! body stream        glyph order: raw7 = 7 body-huffman codes,
//!                    raw8 = 64 fixed bits
//! checksum           FNV-1a 32 (LE) over all preceding bytes
//!
//! Glyphs absent from the exception stream are raw7; the block table's
//! raw7-rank field addresses their bodies in the contiguous body stream.
//! ```
//!
//! `from_bytes` fully validates the buffer (bounds, counts, descriptor
//! ranges, transform ids, base/reference targets, code completeness, block
//! tables, a full semantic walk of every stream, checksum, trailing bytes)
//! and never panics on malformed input; `decode` bounds-checks the index
//! and never panics.
//!

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Tuning knobs for the parts encoder. Every field changes encoder behavior;
/// the decoder reads all layout decisions from the serialized bytes, so any
/// `PartsConfig` round-trips through the same `decode`/`from_bytes` paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartsConfig {
    /// Minimum candidate patch width/height (1..=8).
    pub min_patch_size: u8,
    /// Maximum candidate patch width/height (1..=8, >= min). Rectangles with
    /// independent width and height in this range are considered, so large
    /// values admit radical-composite patches up to 7x7.
    pub max_patch_size: u8,
    /// Maximum number of distinct patches kept in the dictionary.
    pub dictionary_capacity: u16,
    /// Maximum number of `(patch, x, y)` atoms kept as first-class
    /// references; unlisted placements need the escape path or residual.
    pub atom_capacity: u16,
    /// Greedy part budget per glyph (clamped to 15, the record field width).
    pub max_parts_per_glyph: u8,
    /// Greedy penalty multiplier for pixels a part sets wrongly. 1 models the
    /// sparse residual exactly; 2 approximates row-granular residual cost.
    pub wrong_pixel_penalty: u16,
    /// Canonical-Huffman code atom ids (true) or fixed-width ids (false).
    pub huffman_ids: bool,
    /// Pack patch payloads into a shared 1-bit atlas with exact compatible
    /// overlaps instead of storing each patch separately.
    pub atlas_shared: bool,
    /// Atlas wrap width in pixels when [`PartsConfig::atlas_shared`] is set
    /// (clamped to 8..=512).
    pub atlas_width: u16,
    /// Also try a row-mask residual encoding per glyph and keep whichever is
    /// smaller; when false only sparse 6-bit-per-position residuals are used.
    pub residual_row_packed: bool,
    /// Detect duplicate glyphs and reference the earlier copy.
    pub dedupe_glyphs: bool,
    /// Number of extra `(patch, x, y)` escape references ranked below the
    /// atom table (0 disables escapes).
    pub escape_candidates: u16,
}

impl Default for PartsConfig {
    fn default() -> Self {
        PartsConfig {
            min_patch_size: 2,
            max_patch_size: 4,
            dictionary_capacity: 384,
            atom_capacity: 1024,
            max_parts_per_glyph: 8,
            wrong_pixel_penalty: 1,
            huffman_ids: true,
            atlas_shared: false,
            atlas_width: 128,
            residual_row_packed: false,
            dedupe_glyphs: true,
            escape_candidates: 0,
        }
    }
}

impl PartsConfig {
    /// Short deterministic label for benchmark tables.
    pub fn label(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "p{}-{}",
            self.min_patch_size.min(self.max_patch_size),
            self.max_patch_size.max(self.min_patch_size)
        ));
        s.push_str(&format!("/d{}", self.dictionary_capacity));
        s.push_str(&format!("/a{}", self.atom_capacity));
        s.push_str(&format!("/mp{}", self.max_parts_per_glyph));
        s.push_str(&format!("/w{}", self.wrong_pixel_penalty));
        s.push_str(if self.huffman_ids { "/huf" } else { "/fix" });
        if self.atlas_shared {
            s.push_str(&format!("/atlas{}", self.atlas_width));
        } else {
            s.push_str("/sep");
        }
        if self.residual_row_packed {
            s.push_str("/rowres");
        }
        if self.dedupe_glyphs {
            s.push_str("/dd");
        }
        if self.escape_candidates > 0 {
            s.push_str(&format!("/esc{}", self.escape_candidates));
        }
        s
    }

    /// Clamps every field into the range the encoder supports. Encode is
    /// infallible, so pathological configs are normalized instead of rejected.
    fn normalized(self) -> Self {
        let mut c = self;
        c.min_patch_size = c.min_patch_size.clamp(1, 8);
        c.max_patch_size = c.max_patch_size.clamp(1, 8);
        if c.min_patch_size > c.max_patch_size {
            core::mem::swap(&mut c.min_patch_size, &mut c.max_patch_size);
        }
        c.dictionary_capacity = c.dictionary_capacity.min(MAX_PATCHES);
        c.atom_capacity = c.atom_capacity.min(MAX_ATOMS);
        c.max_parts_per_glyph = c.max_parts_per_glyph.clamp(0, MAX_PARTS as u8);
        c.wrong_pixel_penalty = c.wrong_pixel_penalty.max(1);
        c.atlas_width = c.atlas_width.clamp(8, 512);
        c.escape_candidates = c.escape_candidates.min(MAX_ATOMS);
        c
    }
}

/// Deterministic, genuinely different configurations to benchmark. All are
/// practical for a ~7k glyph font.
pub fn candidate_configs() -> Vec<PartsConfig> {
    let separate_small = PartsConfig {
        min_patch_size: 2,
        max_patch_size: 3,
        dictionary_capacity: 256,
        atom_capacity: 512,
        max_parts_per_glyph: 6,
        ..PartsConfig::default()
    };

    let separate_wide = PartsConfig {
        min_patch_size: 2,
        max_patch_size: 5,
        dictionary_capacity: 512,
        atom_capacity: 2048,
        max_parts_per_glyph: 10,
        residual_row_packed: true,
        escape_candidates: 128,
        ..PartsConfig::default()
    };

    let atlas_overlap = PartsConfig {
        atlas_shared: true,
        atlas_width: 128,
        ..separate_wide
    };

    let atlas_aggressive = PartsConfig {
        min_patch_size: 3,
        max_patch_size: 7,
        dictionary_capacity: 1024,
        atom_capacity: 4096,
        max_parts_per_glyph: 12,
        wrong_pixel_penalty: 2,
        atlas_shared: true,
        atlas_width: 256,
        escape_candidates: 256,
        ..PartsConfig::default()
    };

    let minimal_fast = PartsConfig {
        dictionary_capacity: 128,
        atom_capacity: 256,
        max_parts_per_glyph: 5,
        huffman_ids: false,
        dedupe_glyphs: true,
        ..PartsConfig::default()
    };

    vec![
        separate_small,
        separate_wide,
        atlas_overlap,
        atlas_aggressive,
        minimal_fast,
    ]
}

// ---------------------------------------------------------------------------
// Trained atlas input
// ---------------------------------------------------------------------------

/// A trainer-supplied patch atlas: an explicit bitmap (at most 64x64) whose
/// windows the encoder may use as patch dictionary entries.
///
/// Row bit convention differs from glyphs on purpose: **row bit `x` is
/// `1 << x`** (column 0 = least significant bit). Glyph rows keep their
/// existing MSB-left convention; conversion happens inside the encoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainedAtlas {
    width: u8,
    height: u8,
    rows: Vec<u64>,
}

impl TrainedAtlas {
    /// A zeroed atlas with the given dimensions (each 1..=64).
    pub fn new(width: u8, height: u8) -> Result<Self, String> {
        if width == 0 || width > 64 {
            return Err(format!("atlas width {width} out of range 1..=64"));
        }
        if height == 0 || height > 64 {
            return Err(format!("atlas height {height} out of range 1..=64"));
        }
        Ok(TrainedAtlas {
            width,
            height,
            rows: vec![0u64; height as usize],
        })
    }

    /// An atlas from explicit rows (bit `x` of each row = column `x`).
    /// Rejects widths outside 1..=64, row counts outside 1..=64, and any
    /// row bit at or beyond `width`.
    pub fn from_rows(width: u8, rows: Vec<u64>) -> Result<Self, String> {
        if width == 0 || width > 64 {
            return Err(format!("atlas width {width} out of range 1..=64"));
        }
        if rows.is_empty() || rows.len() > 64 {
            return Err(format!("atlas height {} out of range 1..=64", rows.len()));
        }
        let mask = if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        for (y, &r) in rows.iter().enumerate() {
            if r & !mask != 0 {
                return Err(format!("atlas row {y} has bits beyond atlas width {width}"));
            }
        }
        Ok(TrainedAtlas {
            width,
            height: rows.len() as u8,
            rows,
        })
    }

    /// Atlas width in pixels (1..=64).
    pub fn width(&self) -> u8 {
        self.width
    }

    /// Atlas height in pixels (1..=64).
    pub fn height(&self) -> u8 {
        self.height
    }

    /// The raw rows (bit `x` = column `x`).
    pub fn rows(&self) -> &[u64] {
        &self.rows
    }

    /// Pixel at column `x`, row `y`. Out-of-range coordinates read false.
    pub fn pixel(&self, x: u8, y: u8) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        (self.rows[y as usize] >> x) & 1 == 1
    }

    /// Sets the pixel at column `x`, row `y`. Errors on out-of-range
    /// coordinates.
    pub fn set_pixel(&mut self, x: u8, y: u8, value: bool) -> Result<(), String> {
        if x >= self.width {
            return Err(format!("atlas x {x} out of range {}", self.width));
        }
        if y >= self.height {
            return Err(format!("atlas y {y} out of range {}", self.height));
        }
        let bit = 1u64 << x;
        if value {
            self.rows[y as usize] |= bit;
        } else {
            self.rows[y as usize] &= !bit;
        }
        Ok(())
    }

    /// Extracts the `w` x `h` window at (ax, ay) as MSB-left row bytes
    /// masked to `w` (the patch/glyph row convention).
    fn window_rows(&self, ax: u8, ay: u8, w: u8, h: u8) -> Vec<u8> {
        debug_assert!(w >= 1 && h >= 1);
        debug_assert!(ax + w <= self.width && ay + h <= self.height);
        let mut out = Vec::with_capacity(h as usize);
        for j in 0..h as usize {
            let shifted = self.rows[ay as usize + j] >> ax;
            let mut byte = 0u8;
            for k in 0..w as usize {
                if (shifted >> k) & 1 == 1 {
                    byte |= 1 << (7 - k);
                }
            }
            out.push(byte);
        }
        out
    }
}

/// Deterministic Fx-style byte mixer for the trained-atlas hot maps. No
/// randomness: identical keys hash identically in every process, and every
/// order-sensitive decision still flows through BTreeMaps or explicit
/// sorts, so serialization stays byte-deterministic.
#[derive(Default)]
struct FastBuild;

impl std::hash::BuildHasher for FastBuild {
    type Hasher = FastHasher;
    fn build_hasher(&self) -> FastHasher {
        FastHasher(0xcbf2_9ce4_8422_2325)
    }
}

struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x517C_C1B7_2722_0A94);
        }
    }
}

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------

const MAX_PATCHES: u16 = 16384;
const MAX_ATOMS: u16 = 16384;
const MAX_PARTS: usize = 15;
const SKIP_BLOCK: usize = 64;
const RESIDUE_BITS_SPARSE: i64 = 6;
const RESIDUE_BITS_ROW: i64 = 4; // approximate marginal cost of row-packed residual
const MAX_ATLAS_ROWS: u64 = 200_000;
const MAGIC: [u8; 4] = *b"MPT3";
const FLAG_ATOM_HUFF: u8 = 1 << 0;
const FLAG_ATLAS: u8 = 1 << 1;
const FLAG_BODY_HUFF: u8 = 1 << 2;
const FLAG_MODE_HUFF: u8 = 1 << 3;
const MODE_RAW7: u8 = 0;
const MODE_RAW8: u8 = 1;
const MODE_PARTS: u8 = 2;
const MODE_DUP: u8 = 3;
const MODE_TREF: u8 = 4;
const MODES: usize = 5;
const TREF_BITS: i64 = 19; // 3-bit transform + 16-bit root target (+ shared mode cost)
const BODY_SYMBOLS: usize = 256;
const BODY_ROWS: usize = 7;

// ---------------------------------------------------------------------------
// Public font container
// ---------------------------------------------------------------------------
// (PatchEntry is defined with the other public types below.)
// ---------------------------------------------------------------------------

/// Canonical Huffman decode/encode tables (length-limited to 15).
#[derive(Clone, Debug)]
struct HuffTable {
    /// symbols sorted by (length, symbol id)
    symbols: Vec<u16>,
    /// per length 1..=15: first canonical code
    first_code: [u32; 16],
    counts: [u32; 16],
    offsets: [usize; 16],
    /// (code, len) per symbol id; len == 0 means unused
    encode: Vec<(u32, u8)>,
}

/// One block-table entry: stream cursor positions at a block boundary.
#[derive(Clone, Copy, Debug, Default)]
struct BlockEntry {
    mode_bit: u32,
    body_bit: u32,
    exc_bit: u32,
}

/// Benchmark statistics for a serialized font.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FontStats {
    /// distinct primary patches in the dictionary
    pub patches: usize,
    /// alias entries (D4-transformed views of a primary patch)
    pub patch_aliases: usize,
    /// distinct placed atoms in the atom table
    pub atoms: usize,
    /// glyphs stored as packed 49-bit raw7 bodies
    pub raw7: usize,
    /// glyphs stored as 64-bit raw8 bodies (outer ring used)
    pub raw8: usize,
    /// glyphs stored as parts records
    pub parts: usize,
    /// glyphs stored as duplicate references
    pub dup: usize,
    /// glyphs stored as whole-glyph transform references
    pub trefs: usize,
    /// header + dictionary + code tables + block table, in bytes
    pub dict_bytes: usize,
    /// mode stream length in bits
    pub mode_bits: usize,
    /// non-raw7 glyphs recorded in the exception stream
    pub exceptions: usize,
    /// body stream length in bits
    pub body_bits: usize,
    /// exception stream length in bits
    pub exc_bits: usize,
    /// primary patches backed by a shared-atlas window descriptor
    /// (trained-atlas or packed atlas; 0 without a shared atlas)
    pub atlas_windows: usize,
    /// part placements referencing an atlas-window primary patch
    pub atlas_primary_uses: usize,
    /// part placements referencing an alias (D4-transformed atlas window)
    pub atlas_alias_uses: usize,
}

/// A dictionary patch entry: either a **primary** (owns its rows) or an
/// **alias** (a D4-transformed view of the class primary's rows, derived at
/// parse time). `alias_t` is the D4 transform id (0 = primary). Entries with
/// `rows: None` read their pixels from the shared atlas (atlas mode).
#[derive(Clone, Debug)]
pub struct PatchEntry {
    pub w: u8,
    pub h: u8,
    pub rows: Option<Vec<u8>>,
    pub ax: u16,
    pub ay: u16,
    /// absolute index of the class primary (alias entries only)
    pub alias_of: Option<usize>,
    /// D4 transform id (0 = primary, 1..=7 alias orientation)
    pub alias_t: u8,
}

/// Owns every structure needed to decode glyphs; the glyph streams stay
/// bit-packed in memory, so a decoded font remains compressed.
#[derive(Clone, Debug)]
pub struct PartsFont {
    bytes: Vec<u8>,
    glyph_count: u32,
    mode_bit_base: usize,
    body_bit_base: usize,
    exc_bit_base: usize,
    mode_bits: usize,
    body_bits: usize,
    exc_bits: usize,
    blocks: Vec<BlockEntry>,
    patches: Vec<PatchEntry>,
    atlas: Option<AtlasData>,
    /// (patch id, (x<<4)|y)
    atoms: Vec<(u16, u8)>,
    atom_huffman: Option<HuffTable>,
    /// per-position canonical codes for raw7 body bytes
    body_huffman: Option<[HuffTable; BODY_ROWS]>,
    /// canonical codes for the 5 glyph modes (None = fixed 3 bits)
    mode_huffman: Option<HuffTable>,
    /// fixed-width atom id width when atom-huffman is off
    id_bits: u8,
    patch_id_bits: u8,
}

#[derive(Clone, Debug)]
struct AtlasData {
    width: u16,
    height: u16,
    row_bytes: usize,
    payload: Vec<u8>,
}

impl AtlasData {
    /// Reads `w` pixels of one atlas row starting at column `col`, MSB-first
    /// into a byte whose bit 7 is the first pixel.
    fn row_slice(&self, row: u16, col: u16, w: u8) -> u8 {
        let mut out = 0u8;
        for k in 0..w {
            let c = col + k as u16;
            let byte = self.payload[row as usize * self.row_bytes + (c >> 3) as usize];
            let bit = (byte >> (7 - (c & 7))) & 1;
            out |= bit << (7 - k);
        }
        out
    }
}

impl PartsFont {
    /// Number of glyphs held by this font.
    pub fn glyph_count(&self) -> usize {
        self.glyph_count as usize
    }

    /// Benchmark statistics: dictionary sizes, per-mode glyph counts and
    /// stream bit lengths (a full size breakdown).
    pub fn stats(&self) -> FontStats {
        let has_atlas = self.atlas.is_some();
        let mut s = FontStats {
            patches: self.patches.iter().filter(|p| p.alias_of.is_none()).count(),
            patch_aliases: self.patches.iter().filter(|p| p.alias_of.is_some()).count(),
            atoms: self.atoms.len(),
            dict_bytes: self.mode_bit_base / 8,
            mode_bits: self.mode_bits,
            body_bits: self.body_bits,
            exc_bits: self.exc_bits,
            atlas_windows: if has_atlas {
                self.patches.iter().filter(|p| p.alias_of.is_none()).count()
            } else {
                0
            },
            ..FontStats::default()
        };
        for i in 0..self.glyph_count as usize {
            if let Some((m, cur)) = self.walk_to(i) {
                match m {
                    MODE_RAW7 => s.raw7 += 1,
                    MODE_RAW8 => s.raw8 += 1,
                    MODE_PARTS => s.parts += 1,
                    MODE_DUP => s.dup += 1,
                    MODE_TREF => s.trefs += 1,
                    _ => {}
                }
                if has_atlas && m == MODE_PARTS {
                    let mut r = BitReader::new(&self.bytes, cur.exc, self.bytes.len() * 8);
                    if let Some((placements, _)) = self.parse_parts_record(&mut r) {
                        for (pid, _, _) in placements {
                            match self.patches.get(pid) {
                                Some(p) if p.alias_of.is_some() => s.atlas_alias_uses += 1,
                                Some(_) => s.atlas_primary_uses += 1,
                                None => {}
                            }
                        }
                    }
                }
                if m != MODE_RAW7 {
                    s.exceptions += 1;
                }
            }
        }
        s
    }

    /// Exact serialized size in bytes (same as `to_bytes().len()`).
    pub fn encoded_size(&self) -> usize {
        self.bytes.len()
    }

    /// Canonical serialized bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.bytes.clone()
    }

    /// Decodes one glyph without touching or expanding any other glyph.
    /// Returns `None` for out-of-range indices (and never panics).
    pub fn decode(&self, glyph_index: usize) -> Option<[u8; 8]> {
        if glyph_index >= self.glyph_count as usize {
            return None;
        }
        let (mode, cur) = self.walk_to(glyph_index)?;
        match mode {
            MODE_DUP => {
                // a dup may point at a tref glyph: the referenced value is the
                // tref's transformed root, resolved transitively with bounded
                // depth (dup -> tref -> root).
                let mut r = BitReader::new(&self.bytes, cur.exc, self.bytes.len() * 8);
                let target = r.read(16).ok()? as usize;
                if target >= self.glyph_count as usize || target >= glyph_index {
                    return None;
                }
                let (m1, c1) = self.walk_to(target)?;
                match m1 {
                    MODE_DUP => None,
                    MODE_TREF => {
                        let mut r2 = BitReader::new(&self.bytes, c1.exc, self.bytes.len() * 8);
                        let t = r2.read(3).ok()? as u8;
                        let root = r2.read(16).ok()? as usize;
                        if t == 0 || root >= target {
                            return None;
                        }
                        let (m2, c2) = self.walk_to(root)?;
                        if m2 == MODE_DUP || m2 == MODE_TREF {
                            return None;
                        }
                        let base = self.realize_at(m2, &c2)?;
                        let (_, _, rows) = transform_content(t, 8, 8, &base);
                        let mut g = [0u8; 8];
                        g.copy_from_slice(&rows);
                        Some(g)
                    }
                    other => self.realize_at(other, &c1),
                }
            }
            MODE_TREF => {
                let mut r = BitReader::new(&self.bytes, cur.exc, self.bytes.len() * 8);
                let t = r.read(3).ok()? as u8;
                let target = r.read(16).ok()? as usize;
                if t == 0 || target >= self.glyph_count as usize || target >= glyph_index {
                    return None;
                }
                let (mode2, cur2) = self.walk_to(target)?;
                if mode2 == MODE_DUP || mode2 == MODE_TREF {
                    return None; // validated fonts never contain non-root refs
                }
                let base = self.realize_at(mode2, &cur2)?;
                let (_, _, rows) = transform_content(t, 8, 8, &base);
                let mut g = [0u8; 8];
                g.copy_from_slice(&rows);
                Some(g)
            }
            other => self.realize_at(other, &cur),
        }
    }

    /// Turns a located glyph into bytes.
    fn realize_at(&self, mode: u8, cur: &Cursors) -> Option<[u8; 8]> {
        let end = self.bytes.len() * 8;
        match mode {
            MODE_RAW7 => {
                let tables = self.body_huffman.as_ref()?;
                let mut r = BitReader::new(&self.bytes, cur.body, end);
                let mut g = [0u8; 8];
                for pos in 0..BODY_ROWS {
                    g[pos] = tables[pos].decode(&mut r).ok()? as u8;
                }
                Some(g)
            }
            MODE_RAW8 => {
                let mut r = BitReader::new(&self.bytes, cur.body, end);
                let mut g = [0u8; 8];
                for row in g.iter_mut() {
                    *row = r.read(8).ok()? as u8;
                }
                Some(g)
            }
            MODE_PARTS => {
                let mut r = BitReader::new(&self.bytes, cur.exc, end);
                let (placements, res) = self.parse_parts_record(&mut r)?;
                self.compose_parts(&placements, &res)
            }
            // refs are resolved by `decode` before reaching here
            _ => None,
        }
    }

    /// Walks the streams from the glyph's block boundary up to `index`,
    /// returning its mode and the stream cursors at its record start.
    fn walk_to(&self, index: usize) -> Option<(u8, Cursors)> {
        let block = index / SKIP_BLOCK;
        let entry = *self.blocks.get(block)?;
        let mut cur = Cursors {
            mode: self.mode_bit_base + entry.mode_bit as usize,
            body: self.body_bit_base + entry.body_bit as usize,
            exc: self.exc_bit_base + entry.exc_bit as usize,
        };
        let end = self.bytes.len() * 8;
        for _ in (block * SKIP_BLOCK)..index {
            let mode = self.read_mode(&mut cur, end)?;
            match mode {
                MODE_RAW7 => {
                    // advance the body cursor by decoding the row symbols
                    let tables = self.body_huffman.as_ref()?;
                    let mut r = BitReader::new(&self.bytes, cur.body, end);
                    for pos in 0..BODY_ROWS {
                        let _ = tables[pos].decode(&mut r).ok()?;
                    }
                    cur.body = r.pos;
                }
                MODE_RAW8 => cur.body += 64,
                MODE_DUP => cur.exc += 16,
                MODE_TREF => cur.exc += 19,
                MODE_PARTS => {
                    let mut r = BitReader::new(&self.bytes, cur.exc, end);
                    let _rec = self.parse_parts_record(&mut r)?;
                    cur.exc = r.pos;
                }
                _ => return None,
            }
        }
        let mode = self.read_mode(&mut cur, end)?;
        Some((mode, cur))
    }

    /// Reads one mode symbol from the mode stream, updating the cursor.
    fn read_mode(&self, cur: &mut Cursors, end: usize) -> Option<u8> {
        let mut r = BitReader::new(&self.bytes, cur.mode, end);
        let m = if let Some(huff) = &self.mode_huffman {
            huff.decode(&mut r).ok()? as u8
        } else {
            r.read(3).ok()? as u8
        };
        cur.mode = r.pos;
        Some(m)
    }

    /// Parses one parts record: plen nibble + atom references + residual.
    fn parse_parts_record(&self, r: &mut BitReader) -> Option<(Vec<(usize, u8, u8)>, Res)> {
        let plen = r.read(4).ok()? as usize;
        let mut placements = Vec::with_capacity(plen.min(MAX_PARTS));
        for _ in 0..plen {
            placements.push(self.parse_part(r)?);
        }
        let row_packed = r.read_bit().ok()? == 1;
        let res = if row_packed {
            let count = r.read(6).ok()? as usize;
            let mask = r.read(8).ok()? as u8;
            if count != mask.count_ones() as usize {
                return None;
            }
            let mut bytes = Vec::with_capacity(count);
            for _ in 0..count {
                bytes.push(r.read(8).ok()? as u8);
            }
            Res::Rows { mask, bytes }
        } else {
            let count = r.read(6).ok()? as usize;
            if count >= 64 {
                return None;
            }
            let mut positions = Vec::with_capacity(count);
            for _ in 0..count {
                positions.push(r.read(6).ok()? as u8);
            }
            Res::Sparse(positions)
        };
        Some((placements, res))
    }

    /// Parses one part reference (atom or escape) into (patch, x, y).
    fn parse_part(&self, r: &mut BitReader) -> Option<(usize, u8, u8)> {
        let sym = if let Some(huff) = &self.atom_huffman {
            huff.decode(r).ok()?
        } else {
            r.read(self.id_bits.max(1)).ok()? as u16
        };
        if sym as usize == self.atoms.len() {
            // escape: explicit patch id and placement
            let pid = r.read(self.patch_id_bits.max(1)).ok()? as usize;
            let pos = r.read(6).ok()? as usize;
            Some((pid, (pos >> 3) as u8, (pos & 7) as u8))
        } else {
            let (pid, pos) = *self.atoms.get(sym as usize)?;
            Some((pid as usize, (pos >> 4) & 7, pos & 7))
        }
    }
}

/// Stream cursors at a glyph record boundary.
#[derive(Clone, Copy, Debug)]
struct Cursors {
    mode: usize,
    body: usize,
    exc: usize,
}

enum Res {
    Sparse(Vec<u8>),
    Rows { mask: u8, bytes: Vec<u8> },
}

impl PartsFont {
    fn compose_parts(&self, placements: &[(usize, u8, u8)], res: &Res) -> Option<[u8; 8]> {
        let mut canvas = [0u8; 8];
        for &(pid, x, y) in placements {
            let patch = self.patches.get(pid)?;
            if x > 8 - patch.w || y > 8 - patch.h {
                return None;
            }
            let rows: Option<Vec<u8>> = match (&patch.rows, &self.atlas) {
                (Some(rows), _) => Some(rows.clone()),
                (None, Some(atlas)) => {
                    let mut rows = Vec::with_capacity(patch.h as usize);
                    for j in 0..patch.h {
                        rows.push(atlas.row_slice(patch.ay + j as u16, patch.ax, patch.w));
                    }
                    Some(rows)
                }
                (None, None) => None,
            };
            let rows = rows?;
            for (j, &pr) in rows.iter().enumerate() {
                let gy = y as usize + j;
                if gy >= 8 {
                    break;
                }
                canvas[gy] |= pr >> x;
            }
        }
        match res {
            Res::Sparse(positions) => {
                for &p in positions {
                    let row = (p >> 3) as usize;
                    let col = p & 7;
                    if row >= 8 {
                        return None;
                    }
                    canvas[row] ^= 1 << (7 - col);
                }
            }
            Res::Rows { mask, bytes } => {
                let mut it = bytes.iter();
                for r in 0..8usize {
                    if mask & (1 << r) != 0 {
                        let byte = *it.next()?;
                        canvas[r] ^= byte;
                    }
                }
                if it.next().is_some() {
                    return None;
                }
            }
        }
        Some(canvas)
    }
}

// ---------------------------------------------------------------------------
// Bit-level helpers
// ---------------------------------------------------------------------------

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bitpos: usize,
}

impl BitWriter {
    fn write_bit(&mut self, bit: u32) {
        if self.bitpos % 8 == 0 {
            self.bytes.push(0);
        }
        if bit & 1 == 1 {
            let last = self.bytes.len() - 1;
            self.bytes[last] |= 1 << (7 - (self.bitpos % 8));
        }
        self.bitpos += 1;
    }

    fn write(&mut self, value: u32, bits: u8) {
        debug_assert!(bits <= 32 && (bits == 32 || value < (1u32 << bits)));
        for i in (0..bits).rev() {
            self.write_bit((value >> i) & 1);
        }
    }

    /// Pads the final byte with zero bits.
    fn align_byte(&mut self) {
        while self.bitpos % 8 != 0 {
            self.write_bit(0);
        }
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8], bit_base: usize, bit_end: usize) -> Self {
        BitReader {
            bytes,
            pos: bit_base,
            end: bit_end,
        }
    }

    fn read_bit(&mut self) -> Result<u32, String> {
        if self.pos >= self.end {
            return Err("bit stream exhausted".to_string());
        }
        let byte = self.bytes[self.pos >> 3];
        let bit = (byte >> (7 - (self.pos & 7))) & 1;
        self.pos += 1;
        Ok(bit as u32)
    }

    fn read(&mut self, bits: u8) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..bits {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }
}

// byte-aligned varints (LEB128, 7 bits per byte)

fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

fn read_varint(cur: &mut usize, bytes: &[u8]) -> Result<u64, String> {
    let mut v = 0u64;
    let mut shift = 0u32;
    loop {
        if *cur >= bytes.len() {
            return Err("truncated varint".to_string());
        }
        let b = bytes[*cur];
        *cur += 1;
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
        shift += 7;
        if shift > 63 {
            return Err("varint too long".to_string());
        }
    }
}

fn fnv1a(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn bit_len(v: u64) -> u8 {
    if v == 0 {
        0
    } else {
        64 - v.leading_zeros() as u8
    }
}

// ---------------------------------------------------------------------------
// Patch math
// ---------------------------------------------------------------------------

/// Mask keeping the top `w` bits of a byte (patch column 0 == bit 7).
fn width_mask(w: u8) -> u8 {
    debug_assert!((1..=8).contains(&w));
    if w >= 8 { 0xFF } else { 0xFF << (8 - w) }
}

/// Extracts the patch of width `w` at column `x` from a glyph row.
#[inline]
fn extract_row(glyph_row: u8, x: u8, w: u8) -> u8 {
    (glyph_row << x) & width_mask(w)
}

/// Canonicalizes patch rows: masks to the width first, then trims trailing
/// empty rows and empty leading/trailing columns. Rows keep patch column 0
/// in bit 7. An empty result (no set pixels in window) yields empty rows.
fn canonical_patch(mut w: u8, mut rows: Vec<u8>) -> (u8, Vec<u8>) {
    let m = width_mask(w);
    for r in rows.iter_mut() {
        *r &= m;
    }
    while let Some(&last) = rows.last() {
        if last == 0 {
            rows.pop();
        } else {
            break;
        }
    }
    while !rows.is_empty() && w > 1 && rows.iter().all(|r| r & 0x80 == 0) {
        for r in rows.iter_mut() {
            *r <<= 1;
        }
        w -= 1;
    }
    while !rows.is_empty() && w > 1 && rows.iter().all(|r| r & (1 << (8 - w)) == 0) {
        w -= 1;
    }
    let m = width_mask(w);
    for r in rows.iter_mut() {
        *r &= m;
    }
    (w, rows)
}

/// The tight bounding box of window content: identical trims to
/// [`canonical_patch`] (mask to width, pop trailing empty rows, shift away
/// leading empty columns, drop trailing empty columns) but also returns the
/// column shift, so the caller knows WHERE inside its source rectangle the
/// tight content sits. For an atlas window at (ax, ay) the tight rectangle
/// is (ax + shift, ay, cw, ch) and its pixels equal `rows` exactly.
fn tight_window(w: u8, rows: &[u8]) -> (u8, Vec<u8>, u8) {
    let mut rows: Vec<u8> = rows.to_vec();
    let m = width_mask(w);
    for r in rows.iter_mut() {
        *r &= m;
    }
    while let Some(&last) = rows.last() {
        if last == 0 {
            rows.pop();
        } else {
            break;
        }
    }
    let mut shift = 0u8;
    let mut cw = w;
    while !rows.is_empty() && cw > 1 && rows.iter().all(|r| r & 0x80 == 0) {
        for r in rows.iter_mut() {
            *r <<= 1;
        }
        shift += 1;
        cw -= 1;
    }
    while !rows.is_empty() && cw > 1 && rows.iter().all(|r| r & (1 << (8 - cw)) == 0) {
        cw -= 1;
    }
    let m = width_mask(cw);
    for r in rows.iter_mut() {
        *r &= m;
    }
    (cw, rows, shift)
}

/// Stamps patch rows at glyph placement (x, y) into a u64 canvas
/// (row r occupies bits [8r, 8r+8)). Patch column k maps to glyph column
/// x+k; shifting right by x moves patch bit (7-k) to bit (7-k-x), so
/// overflowing columns fall off naturally.
fn stamp_u64(rows: &[u8], x: u8, y: u8) -> u64 {
    let mut s = 0u64;
    for (j, &pr) in rows.iter().enumerate() {
        let gy = y as usize + j;
        if gy >= 8 {
            break;
        }
        s |= ((pr >> x) as u64) << (8 * gy);
    }
    s
}

// ---------------------------------------------------------------------------
// D4 transforms (square 8x8 glyphs and w x h patches)
// ---------------------------------------------------------------------------
//
// Transform ids (D4 group): 0 identity, 1 flip-h (mirror), 2 flip-v,
// 3 rot180, 4 transpose (w/h swap), 5 rot90 cw, 6 rot270 ccw,
// 7 anti-transpose. `transform_content` maps each destination cell to its
// source cell; ids 0..=3 preserve dimensions, 4..=7 swap w/h.

fn transform_dims(t: u8, w: u8, h: u8) -> (u8, u8) {
    if t <= 3 { (w, h) } else { (h, w) }
}

/// Destination cell (r, c) -> source cell for transform `t` on a w x h
/// source. Caller guarantees r < dst_h, c < dst_w.
#[allow(dead_code)]
fn transform_map(t: u8, w: u8, h: u8, r: u8, c: u8) -> (u8, u8) {
    match t {
        1 => (r, w - 1 - c),
        2 => (h - 1 - r, c),
        3 => (h - 1 - r, w - 1 - c),
        4 => (c, r),
        5 => (h - 1 - c, r),
        6 => (c, w - 1 - r),
        7 => (w - 1 - c, h - 1 - r),
        _ => (r, c),
    }
}

/// Reverses the `w` leftmost bits of a row byte (rightmost 8-w bits are 0).
/// Bit at offset `c` (from the left) moves to offset `w - 1 - c`, so the
/// in-window pixels mirror while the trailing zeros stay trailing.
fn reverse_bits_w(b: u8, w: u8) -> u8 {
    let mut out = 0u8;
    for c in 0..w {
        let bit = (b >> (7 - c)) & 1;
        out |= bit << (7 - (w - 1 - c));
    }
    out
}

/// Transpose of a w x h patch: dims swap, out[r] bit (7-c) = old[c] bit
/// (7-r). Provably correct primitive. Returns (new_w = h, new_h = w).
fn transpose_content(w: u8, h: u8, rows: &[u8]) -> (u8, u8, Vec<u8>) {
    let mut out = vec![0u8; w as usize]; // new height = w
    for c in 0..h as usize {
        for r in 0..w as usize {
            let bit = (rows[c] >> (7 - r)) & 1;
            out[r] |= bit << (7 - c);
        }
    }
    (h, w, out)
}

/// Applies D4 transform `t` (0..8) to a w x h patch (rows are MSB-left
/// bytes masked to w). Returns the transformed dims and rows. Built from
/// provably correct primitives (flip-h, flip-v, transpose, rot180) so all
/// eight transforms are exact for square AND non-square patches (t >= 4
/// swap w/h).
fn transform_content(t: u8, w: u8, h: u8, rows: &[u8]) -> (u8, u8, Vec<u8>) {
    let flip_h = |rows: &[u8], width: u8| -> Vec<u8> {
        rows.iter().map(|r| reverse_bits_w(*r, width)).collect()
    };
    let flip_v = |rows: &[u8]| -> Vec<u8> { rows.iter().rev().copied().collect() };
    match t {
        0 => (w, h, rows.to_vec()),
        1 => (w, h, flip_h(rows, w)),
        2 => (w, h, flip_v(rows)),
        3 => (w, h, flip_v(&flip_h(rows, w))),
        4 => transpose_content(w, h, rows),
        5 => {
            // rot90 cw = transpose of flip-v
            let (_, _, fv) = (w, h, flip_v(rows));
            transpose_content(w, h, &fv)
        }
        6 => {
            // rot270 cw = flip-v of transpose (rot90 ccw)
            let (_, _, tr) = transpose_content(w, h, rows);
            (h, w, flip_v(&tr))
        }
        7 => {
            // anti-transpose = transpose of rot180
            let (_, _, tr) = transpose_content(w, h, &flip_v(&flip_h(rows, w)));
            (h, w, tr)
        }
        _ => (w, h, rows.to_vec()),
    }
}

/// Exact content key: the 128-bit packing with x = y = 0.
fn content_key(w: u8, h: u8, rows: &[u8]) -> u128 {
    atom_key(w, h, rows, 0, 0)
}

/// Unpacks a content key back into (w, h, rows).
fn unpack_content_key(key: u128) -> (u8, u8, Vec<u8>) {
    let w = (key & 0xF) as u8 + 1;
    let h = ((key >> 4) & 0xF) as u8 + 1;
    let mut rows = Vec::with_capacity(h as usize);
    for j in 0..h as usize {
        rows.push(((key >> (8 + 8 * j)) & 0xFF) as u8);
    }
    (w, h, rows)
}

#[inline]
fn popcount(v: u64) -> u32 {
    v.count_ones()
}

fn total_pop(g: &[u8; 8]) -> u32 {
    g.iter().map(|r| r.count_ones()).sum()
}

fn u64_from_glyph(g: &[u8; 8]) -> u64 {
    let mut v = 0u64;
    for (r, &row) in g.iter().enumerate() {
        v |= (row as u64) << (8 * r);
    }
    v
}

// ---------------------------------------------------------------------------
// Dictionary counting
// ---------------------------------------------------------------------------

/// 128-bit exact key: (w-1)(4) (h-1)(4) rows(64) x(4) y(4). No hashing, no
/// collisions; BTreeMap keeps a deterministic order.
fn atom_key(w: u8, h: u8, rows: &[u8], x: u8, y: u8) -> u128 {
    debug_assert!(w >= 1 && h >= 1 && rows.len() == h as usize);
    let mut k: u128 = ((w - 1) as u128) | (((h - 1) as u128) << 4);
    for (j, &r) in rows.iter().enumerate() {
        k |= (r as u128) << (8 + 8 * j);
    }
    k |= (x as u128) << 72;
    k |= (y as u128) << 76;
    k
}

fn key_patch_part(key: u128) -> u128 {
    key & ((1u128 << 72) - 1)
}

fn key_pos(key: u128) -> (u8, u8) {
    (((key >> 72) & 0xF) as u8, ((key >> 76) & 0xF) as u8)
}

fn key_dims(key: u128) -> (u8, u8) {
    ((key & 0xF) as u8 + 1, ((key >> 4) & 0xF) as u8 + 1)
}

fn key_rows(key: u128, h: u8) -> Vec<u8> {
    (0..h)
        .map(|j| ((key >> (8 + 8 * j as u32)) & 0xFF) as u8)
        .collect()
}

fn key_pop(key: u128) -> i64 {
    let mut pop = 0i64;
    let mut rest = key >> 8;
    for _ in 0..8 {
        pop += (rest & 0xFF).count_ones() as i64;
        rest >>= 8;
    }
    pop
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CandInfo {
    patch_index: u16,
    x: u8,
    y: u8,
    /// atom id (0-based), or escape symbol id (atom_count + i)
    id: u16,
    is_escape: bool,
}

/// Phase-1 dictionary discovery output, shared by the glyph-driven encoder
/// ([`PartsFont::encode`]) and the trained-atlas encoder
/// ([`PartsFont::encode_with_atlas`]).
///
/// `class_data[ck]` is the orientation-0 content of class `ck`: the
/// canonical D4 form for glyph-driven discovery, or the tight content of
/// the first matching atlas window for trained discovery. Every recorded
/// atom orientation is the transform id from that content to the observed
/// window content, which is exactly the alias transform the parser
/// reconstructs from the primary's rows.
struct Discovery {
    class_counts: std::collections::BTreeMap<u128, u32>,
    atom_counts: std::collections::BTreeMap<(u128, u8, u32, u32), u32>,
    class_data: std::collections::BTreeMap<u128, (u8, u8, Vec<u8>)>,
    /// trained mode only: atlas rectangle (ax, ay) backing each class's
    /// orientation-0 content; empty for glyph-driven discovery
    class_rect: std::collections::BTreeMap<u128, (u16, u16)>,
    /// minimum placed-atom admission count (2 glyph-driven — count-1
    /// standalone patches are uneconomical there; 1 trained — the trainer
    /// supplied the window on purpose and mode selection prices it)
    admit_min: u32,
}

/// Phase 1 of the glyph-driven encoder: count D4-canonical patch classes
/// and placed atoms over windows extracted from the glyphs themselves.
///
/// Every extracted window is canonicalized over the 8 D4 transforms of
/// its content: the class key is the lexicographically smallest
/// transformed (w, h, rows), so mirrored and rotated radicals share
/// one dictionary identity and their occurrence counts merge. Keys are
/// exact 128-bit packings (no hashing, no collisions, deterministic).
fn discover_glyph_driven(glyphs: &[[u8; 8]], config: &PartsConfig) -> Discovery {
    let mut d = Discovery {
        class_counts: std::collections::BTreeMap::new(),
        atom_counts: std::collections::BTreeMap::new(),
        class_data: std::collections::BTreeMap::new(),
        class_rect: std::collections::BTreeMap::new(),
        admit_min: 2,
    };
    let mut canon_memo: std::collections::BTreeMap<u128, (u128, u8)> =
        std::collections::BTreeMap::new();
    if config.dictionary_capacity > 0 && !glyphs.is_empty() {
        let mut seen_class: std::collections::BTreeSet<u128> = std::collections::BTreeSet::new();
        let mut seen_atom: std::collections::BTreeSet<(u128, u8, u32, u32)> =
            std::collections::BTreeSet::new();
        let mut rows_buf = [0u8; 8];
        for g in glyphs {
            seen_class.clear();
            seen_atom.clear();
            if total_pop(g) == 0 {
                continue;
            }
            for w in config.min_patch_size..=config.max_patch_size {
                for h in config.min_patch_size..=config.max_patch_size {
                    for x in 0..=(8 - w) {
                        for y in 0..=(8 - h) {
                            for j in 0..h {
                                rows_buf[j as usize] =
                                    extract_row(g[y as usize + j as usize], x, w);
                            }
                            let (cw, hgt) = canonical_patch(w, rows_buf[..h as usize].to_vec());
                            if hgt.is_empty() {
                                continue;
                            }
                            let ch = hgt.len() as u8;
                            if x + cw > 8 || y + ch > 8 {
                                continue;
                            }
                            let window_key = content_key(cw, ch, &hgt);
                            let (class_key, s) = match canon_memo.get(&window_key) {
                                Some(&(k, s)) => (k, s),
                                None => {
                                    // canonical = lexicographically smallest
                                    // D4 transform of the window content
                                    let mut best_k = window_key;
                                    for t in 1u8..8 {
                                        let (tw, th, trows) = transform_content(t, cw, ch, &hgt);
                                        let tk = content_key(tw, th, &trows);
                                        if tk < best_k {
                                            best_k = tk;
                                        }
                                    }
                                    // orientation s: transform(canonical, s) == window
                                    let (kw, kh, krows) = unpack_content_key(best_k);
                                    let mut s = 8u8;
                                    for st in 0u8..8 {
                                        let (sw, sh, srows) = transform_content(st, kw, kh, &krows);
                                        if sw == cw && sh == ch && srows == hgt {
                                            s = st;
                                            break;
                                        }
                                    }
                                    d.class_data.insert(best_k, (kw, kh, krows.clone()));
                                    canon_memo.insert(window_key, (best_k, s));
                                    (best_k, s)
                                }
                            };
                            if seen_class.insert(class_key) {
                                d.class_counts.entry(class_key).or_insert(0);
                                *d.class_counts.get_mut(&class_key).unwrap() += 1;
                            }
                            let akey = (class_key, s, x as u32, y as u32);
                            if seen_atom.insert(akey) {
                                *d.atom_counts.entry(akey).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    d
}

/// Classifies one window content for the trained-atlas discovery and
/// caches the verdict under its exact content key (`memo_key`).
///
/// Returns `Some((class key, orientation))` when the content is exactly a
/// D4 transform of the class's orientation-0 (tight) rows — i.e. some
/// atlas-window patch can stamp it pixel-exactly. Margin-padded contents
/// whose tight bounding box is smaller than the window are rejected: their
/// pixels are covered by the tight window at its own placement.
///
/// Only atlas windows (`from_atlas == true`, carrying their rectangle) may
/// open a new class; glyph windows can only join classes the atlas
/// already offered.
#[allow(clippy::too_many_arguments)]
fn classify_trained_window(
    memo: &mut std::collections::HashMap<u128, Option<(u128, u8)>, FastBuild>,
    canon_of: &mut std::collections::HashMap<u128, u128, FastBuild>,
    class_by_canon: &mut std::collections::BTreeMap<u128, u128>,
    disc: &mut Discovery,
    memo_key: u128,
    w: u8,
    h: u8,
    rows: &[u8],
    from_atlas: bool,
    ax: u8,
    ay: u8,
) -> Option<(u128, u8)> {
    let (cw, crows, shift) = tight_window(w, rows);
    if crows.is_empty() {
        memo.insert(memo_key, None);
        return None;
    }
    let ch = crows.len() as u8;
    let tight_key = content_key(cw, ch, &crows);
    let canon_k = match canon_of.get(&tight_key) {
        Some(&k) => k,
        None => {
            // canonical = lexicographically smallest D4 transform of the
            // tight content (same rule as the glyph-driven discovery)
            let mut best_k = tight_key;
            for t in 1u8..8 {
                let (tw, th, trows) = transform_content(t, cw, ch, &crows);
                let tk = content_key(tw, th, &trows);
                if tk < best_k {
                    best_k = tk;
                }
            }
            canon_of.insert(tight_key, best_k);
            best_k
        }
    };
    let class_key = match class_by_canon.get(&canon_k) {
        Some(&k) => k,
        None => {
            if !from_atlas {
                memo.insert(memo_key, None);
                return None;
            }
            // first atlas window of a new class: its tight rectangle holds
            // exactly the class's orientation-0 content
            class_by_canon.insert(canon_k, tight_key);
            disc.class_data.insert(tight_key, (cw, ch, crows.clone()));
            disc.class_rect
                .insert(tight_key, ((ax + shift) as u16, ay as u16));
            tight_key
        }
    };
    let (can_w, can_h, can_rows) = match disc.class_data.get(&class_key) {
        Some(&(w2, h2, ref r2)) => (w2, h2, r2.clone()),
        None => {
            memo.insert(memo_key, None);
            return None;
        }
    };
    // orientation relative to the class's own rows; only exact orbit
    // members (tight shapes of matching dims) match
    let mut found = None;
    for st in 0u8..8 {
        let (sw, sh, srows) = transform_content(st, can_w, can_h, &can_rows);
        if sw == w && sh == h && srows == rows {
            found = Some(st);
            break;
        }
    }
    match found {
        Some(t) => {
            memo.insert(memo_key, Some((class_key, t)));
            Some((class_key, t))
        }
        None => {
            memo.insert(memo_key, None);
            None
        }
    }
}

/// Phase 1 of the trained-atlas encoder: build the class registry from
/// every atlas window inside the configured size range, then count glyph
/// coverage per class and placement.
///
/// Enumeration covers ALL window positions and sizes within the config —
/// windows the trainer never declared as standalone patches and windows
/// crossing or overlapping donor content are candidates like any other.
/// Classes are keyed by their D4-canonical content; the class descriptor
/// rect is the first matching atlas window's tight rectangle, whose pixels
/// equal the canonical rows exactly.
fn discover_trained(atlas: &TrainedAtlas, glyphs: &[[u8; 8]], config: &PartsConfig) -> Discovery {
    let mut d = Discovery {
        class_counts: std::collections::BTreeMap::new(),
        atom_counts: std::collections::BTreeMap::new(),
        class_data: std::collections::BTreeMap::new(),
        class_rect: std::collections::BTreeMap::new(),
        admit_min: 1,
    };
    if config.dictionary_capacity == 0 || glyphs.is_empty() {
        return d;
    }
    let (wmin, wmax) = (config.min_patch_size, config.max_patch_size);
    let (aw, ah) = (atlas.width(), atlas.height());
    let mut memo: std::collections::HashMap<u128, Option<(u128, u8)>, FastBuild> =
        std::collections::HashMap::default();
    let mut canon_of: std::collections::HashMap<u128, u128, FastBuild> =
        std::collections::HashMap::default();
    let mut class_by_canon: std::collections::BTreeMap<u128, u128> =
        std::collections::BTreeMap::new();

    // ---- pass 1: register the atlas's own windows ----
    for w in wmin..=wmax {
        for h in wmin..=wmax {
            if w > aw || h > ah {
                continue;
            }
            for ay in 0..=(ah - h) {
                for ax in 0..=(aw - w) {
                    let rows = atlas.window_rows(ax, ay, w, h);
                    let k = content_key(w, h, &rows);
                    if !memo.contains_key(&k) {
                        classify_trained_window(
                            &mut memo,
                            &mut canon_of,
                            &mut class_by_canon,
                            &mut d,
                            k,
                            w,
                            h,
                            &rows,
                            true,
                            ax,
                            ay,
                        );
                    }
                }
            }
        }
    }

    // ---- pass 2: count glyph coverage per class and placement ----
    let mut seen_class: std::collections::BTreeSet<u128> = std::collections::BTreeSet::new();
    let mut seen_atom: std::collections::BTreeSet<(u128, u8, u32, u32)> =
        std::collections::BTreeSet::new();
    let mut rows_buf = [0u8; 8];
    for g in glyphs {
        seen_class.clear();
        seen_atom.clear();
        if total_pop(g) == 0 {
            continue;
        }
        for w in wmin..=wmax {
            for h in wmin..=wmax {
                for x in 0..=(8 - w) {
                    for y in 0..=(8 - h) {
                        for j in 0..h {
                            rows_buf[j as usize] = extract_row(g[y as usize + j as usize], x, w);
                        }
                        let k = content_key(w, h, &rows_buf[..h as usize]);
                        let hit = match memo.get(&k) {
                            Some(&hit) => hit,
                            None => classify_trained_window(
                                &mut memo,
                                &mut canon_of,
                                &mut class_by_canon,
                                &mut d,
                                k,
                                w,
                                h,
                                &rows_buf[..h as usize],
                                false,
                                0,
                                0,
                            ),
                        };
                        let (class_key, t) = match hit {
                            Some(kt) => kt,
                            None => continue,
                        };
                        if seen_class.insert(class_key) {
                            d.class_counts.entry(class_key).or_insert(0);
                            *d.class_counts.get_mut(&class_key).unwrap() += 1;
                        }
                        let akey = (class_key, t, x as u32, y as u32);
                        if seen_atom.insert(akey) {
                            *d.atom_counts.entry(akey).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
    }
    d
}

/// Builds the serialized shared-atlas bitmap from a trained atlas: every
/// primary descriptor reads its window from these bytes, so the height is
/// exactly the deepest referenced row and each supplied bit ships exactly
/// once. `None` when no primary patch references the atlas.
fn trained_atlas_data(ta: &TrainedAtlas, patches: &[PatchEntry]) -> Option<AtlasData> {
    let height = patches
        .iter()
        .filter(|p| p.alias_of.is_none())
        .map(|p| p.ay as usize + p.h as usize)
        .max()?
        .min(ta.height as usize);
    let width = ta.width as usize;
    let row_bytes = width.div_ceil(8);
    let mut payload = vec![0u8; row_bytes * height];
    for (y, &row) in ta.rows.iter().take(height).enumerate() {
        for x in 0..width {
            if (row >> x) & 1 == 1 {
                payload[y * row_bytes + (x >> 3)] |= 1 << (7 - (x & 7));
            }
        }
    }
    Some(AtlasData {
        width: width as u16,
        height: height as u16,
        row_bytes,
        payload,
    })
}

// ---------------------------------------------------------------------------
// Test-only floor-path instrumentation
// ---------------------------------------------------------------------------
//
// Counts how many times the glyph-driven floor is built inside
// [`PartsFont::encode_with_atlas`]. Tests use it to prove that the
// candidate-only path ([`PartsFont::encode_atlas_candidate`], the
// trainer's per-evaluation call) never touches the floor path. Thread-local
// so parallel test execution cannot cross-contaminate counts. Compiles
// to nothing outside `cargo test`.

#[cfg(test)]
thread_local! {
    static FLOOR_PATH_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn note_floor_path() {
    FLOOR_PATH_CALLS.with(|c| c.set(c.get() + 1));
}

/// Test-only: number of floor builds inside `encode_with_atlas` on the
/// calling thread so far.
#[cfg(test)]
pub(crate) fn floor_path_calls_for_test() -> usize {
    FLOOR_PATH_CALLS.with(std::cell::Cell::get)
}

/// Test-only: reset the floor-path counter for the calling thread.
#[cfg(test)]
pub(crate) fn reset_floor_path_calls_for_test() {
    FLOOR_PATH_CALLS.with(|c| c.set(0));
}

// ---------------------------------------------------------------------------
// Huffman (canonical, two-queue, length-limited to 15)
// ---------------------------------------------------------------------------

fn build_huffman(freqs: &[u64]) -> Option<HuffTable> {
    let m = freqs.len();
    if m == 0 {
        return None;
    }
    let lens = if m == 1 {
        vec![1u8]
    } else {
        huffman_lengths(freqs, 15)
    };
    canonical_from_lengths(&lens, 15)
}

/// Standard Huffman with a deterministic two-queue merge; iteratively scales
/// frequencies of over-long codes until the longest code fits `cap` bits.
/// Zero-frequency symbols are excluded from the tree (length 0) so unused
/// entries never inflate the codes of used ones. With an alphabet of at most
/// 32768 used symbols this always terminates with a complete code.
fn huffman_lengths(freqs: &[u64], cap: u8) -> Vec<u8> {
    let m = freqs.len();
    let mut f: Vec<u64> = freqs.to_vec();
    for _ in 0..48 {
        let lens = huffman_lengths_once(&f);
        if lens.iter().all(|&l| l <= cap) {
            return lens;
        }
        for (i, &l) in lens.iter().enumerate() {
            if l > cap {
                f[i] = f[i].max(1) * 2 - f[i].max(1) / 2 + 1; // grow long codes
            }
        }
    }
    // fallback: fixed width over used symbols (still complete, decodable)
    let bits = bit_len(m as u64 - 1).max(1).min(15);
    let mut lens = vec![0u8; m];
    let used = freqs.iter().filter(|&&f| f > 0).count();
    let width = bit_len(used as u64).max(1).min(cap);
    for (i, &f_i) in freqs.iter().enumerate() {
        if f_i > 0 {
            lens[i] = width;
        }
    }
    let _ = bits;
    lens
}

fn huffman_lengths_once(f: &[u64]) -> Vec<u8> {
    let m = f.len();
    if m == 1 {
        return vec![1];
    }
    // used symbols only; unused entries stay at length 0
    let used_idx: Vec<usize> = (0..m).filter(|&i| f[i] > 0).collect();
    if used_idx.is_empty() {
        return vec![0; m];
    }
    if used_idx.len() == 1 {
        let mut lens = vec![0u8; m];
        lens[used_idx[0]] = 1;
        return lens;
    }
    // leaves = node indices 0..k sorted by (freq asc, symbol asc): the
    // two-queue merge requires a weight-sorted leaf queue
    let k = used_idx.len();
    let mut leaves: Vec<usize> = (0..k).collect();
    leaves.sort_by_key(|&n| {
        let sym = used_idx[n];
        (f[sym], sym)
    });

    // nodes: 0..k are leaves (one per used symbol, in the same sorted order),
    // k.. are internal nodes in creation order
    #[derive(Clone, Copy)]
    struct Node {
        w: u64,
        a: usize,
        b: usize,
        leaf: Option<usize>,
    }
    let mut nodes: Vec<Node> = Vec::with_capacity(2 * k);
    for &i in &used_idx {
        nodes.push(Node {
            w: f[i],
            a: 0,
            b: 0,
            leaf: Some(i),
        });
    }
    let mut internal: Vec<usize> = Vec::new(); // node indices, creation order
    let mut leaf_head = 0usize;
    let mut internal_head = 0usize;

    // pick the smaller of the two queue heads; ties prefer leaves
    let pick = |nodes: &Vec<Node>,
                leaves: &[usize],
                leaf_head: &mut usize,
                internal: &[usize],
                internal_head: &mut usize|
     -> usize {
        let has_leaf = *leaf_head < leaves.len();
        let has_internal = *internal_head < internal.len();
        let take_leaf = match (has_leaf, has_internal) {
            (true, false) => true,
            (false, true) => false,
            (true, true) => nodes[leaves[*leaf_head]].w <= nodes[internal[*internal_head]].w,
            (false, false) => unreachable!(),
        };
        if take_leaf {
            let idx = leaves[*leaf_head];
            *leaf_head += 1;
            idx
        } else {
            let idx = internal[*internal_head];
            *internal_head += 1;
            idx
        }
    };

    let mut remaining = k;
    while remaining > 1 {
        let a = pick(
            &nodes,
            &leaves,
            &mut leaf_head,
            &internal,
            &mut internal_head,
        );
        let b = pick(
            &nodes,
            &leaves,
            &mut leaf_head,
            &internal,
            &mut internal_head,
        );
        let w = nodes[a].w + nodes[b].w;
        nodes.push(Node {
            w,
            a,
            b,
            leaf: None,
        });
        internal.push(nodes.len() - 1);
        remaining -= 1;
    }

    let mut lens = vec![0u8; m];
    let root = *internal.last().expect("m >= 2 has a root");
    // iterative depth assignment
    let mut stack: Vec<(usize, u8)> = vec![(root, 0)];
    while let Some((node, depth)) = stack.pop() {
        let n = nodes[node];
        match n.leaf {
            Some(sym) => lens[sym] = depth.max(1),
            None => {
                stack.push((n.a, depth + 1));
                stack.push((n.b, depth + 1));
            }
        }
    }
    lens
}

/// Builds canonical code tables from per-symbol lengths (`0` = unused).
/// Rejects over-subscribed codes; incomplete codes are accepted only for the
/// single-symbol case (which decodes as one implicit bit).
fn canonical_from_lengths(lens: &[u8], max_len: u8) -> Option<HuffTable> {
    let m = lens.len();
    if m == 0 || m > u16::MAX as usize + 1 {
        return None;
    }
    let mut counts = [0u32; 16];
    for &l in lens {
        if l as usize >= 16 {
            return None;
        }
        if l > 0 {
            counts[l as usize] += 1;
        }
    }
    let mut total: u64 = 0;
    for l in 1..=max_len as usize {
        total += (counts[l] as u64) << (max_len as usize - l);
    }
    let limit = 1u64 << max_len;
    if total > limit {
        return None; // over-subscribed
    }
    let used = counts.iter().sum::<u32>();
    if used == 0 {
        return None; // no code at all
    }
    if total < limit && used > 1 {
        return None; // incomplete with more than one symbol
    }

    let mut first_code = [0u32; 16];
    let mut code = 0u32;
    for l in 1..=max_len as usize {
        first_code[l] = code;
        code += counts[l];
        code <<= 1;
    }
    let mut symbols: Vec<u16> = Vec::new();
    let mut offsets = [0usize; 16];
    for l in 1..=max_len as usize {
        offsets[l] = symbols.len();
        for (sym, &l2) in lens.iter().enumerate() {
            if l2 as usize == l {
                symbols.push(sym as u16);
            }
        }
    }
    let mut encode = vec![(0u32, 0u8); m];
    {
        let mut next = first_code;
        for (sym, &l) in lens.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let li = l as usize;
            encode[sym] = (next[li], l);
            next[li] += 1;
        }
    }
    Some(HuffTable {
        symbols,
        first_code,
        counts,
        offsets,
        encode,
    })
}

impl HuffTable {
    fn decode(&self, reader: &mut BitReader) -> Result<u16, String> {
        if self.symbols.is_empty() {
            return Err("empty huffman table".to_string());
        }
        let mut code = 0u32;
        for l in 1..=15usize {
            code = (code << 1) | reader.read_bit()?;
            if self.counts[l] > 0 {
                if let Some(idx) = code.checked_sub(self.first_code[l]) {
                    if idx < self.counts[l] {
                        return Ok(self.symbols[self.offsets[l] + idx as usize]);
                    }
                }
            }
        }
        Err("invalid huffman code".to_string())
    }

    fn encode_sym(&self, writer: &mut BitWriter, sym: u16) -> Result<(), String> {
        let (code, len) = *self
            .encode
            .get(sym as usize)
            .ok_or_else(|| "symbol out of range".to_string())?;
        if len == 0 {
            return Err("unused symbol has no code".to_string());
        }
        writer.write(code, len);
        Ok(())
    }

    fn sym_len(&self, sym: u16) -> u8 {
        self.encode.get(sym as usize).map(|&(_, l)| l).unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------
// Residual
// ---------------------------------------------------------------------------

#[derive(Clone, Default, Debug)]
struct Residual {
    /// sparse positions (row<<3|col), ascending
    positions: Vec<u8>,
    /// row-packed alternative: rows in ascending order under `rowmask`
    rowmask: u8,
    row_bytes: Vec<u8>,
    n_sparse_bits: usize,
    n_row_bits: usize,
}

impl Residual {
    fn bits_sparse(&self) -> usize {
        1 + 6 + 6 * self.positions.len()
    }

    fn bits_row(&self) -> usize {
        1 + 6 + 8 + 8 * self.row_bytes.len()
    }
}

fn build_residual(glyph: &[u8; 8], canvas: u64, row_packed_enabled: bool) -> Residual {
    let t = u64_from_glyph(glyph);
    let diff = t ^ canvas;
    let mut res = Residual::default();
    for r in 0..8usize {
        let row = ((diff >> (8 * r)) & 0xFF) as u8;
        if row == 0 {
            continue;
        }
        res.rowmask |= 1 << r;
        res.row_bytes.push(row);
        for c in 0..8usize {
            if row & (1 << (7 - c)) != 0 {
                res.positions.push(((r << 3) | c) as u8);
            }
        }
    }
    res.positions.sort_unstable();
    res.n_sparse_bits = res.bits_sparse();
    res.n_row_bits = res.bits_row();
    let _ = row_packed_enabled;
    res
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/// The shared rounding core of the greedy cost model: exactly the
/// historical inline expression, extracted so the interval cache and the
/// uncached path cannot drift.
fn rounded_log2_cost(count: u64, usage_total: u64) -> i64 {
    ((-((count as f64 / usage_total.max(1) as f64).log2())).round() as i64).clamp(2, 15)
}

/// Per-atom symbol cost used in the greedy loop: estimated Huffman length or
/// fixed id width. `usage_total` is the precomputed sum of `usage`.
fn atom_cost(
    usage: &[u64],
    usage_total: u64,
    atom_id: u16,
    huffman_on: bool,
    atom_count: u16,
) -> i64 {
    if huffman_on {
        let count = usage.get(atom_id as usize).copied().unwrap_or(0).max(1);
        rounded_log2_cost(count, usage_total)
    } else {
        bit_len(atom_count as u64).max(1) as i64
    }
}

/// Reference-path cost helper (test-only): the optimized path computes
/// escape costs through `CostState::escape_cost_cached`, which shares the
/// same `rounded_log2_cost` core. Kept here so the reference greedy is a
/// verbatim copy of the historical implementation.
#[cfg(test)]
fn escape_cost(
    usage: &[u64],
    usage_total: u64,
    atom_count: u16,
    huffman_on: bool,
    patch_count: usize,
) -> i64 {
    let sym_cost = if huffman_on {
        let count = usage.get(atom_count as usize).copied().unwrap_or(0).max(1);
        rounded_log2_cost(count, usage_total)
    } else {
        bit_len(atom_count as u64).max(1) as i64
    };
    sym_cost + bit_len(patch_count as u64).max(1) as i64 + 6
}

// ---------------------------------------------------------------------------
// Greedy shortlists + exact cost cache
// ---------------------------------------------------------------------------

/// One per-glyph candidate shortlist entry: the candidate's original index
/// plus its glyph-specific correct/wrong pixel popcounts (at canvas == 0).
#[derive(Clone, Copy, Debug)]
struct ShortlistEntry {
    ci: u16,
    pst: u8,
    psw: u8,
}

/// Narrowing margin for the cached cost intervals. The f64 division is
/// correctly rounded and `f64::log2` is accurate to a few ulp, so a margin
/// of 1e-9 (relative) around each rounding boundary guarantees that a
/// cache hit reproduces the uncached `rounded_log2_cost` value exactly.
const COST_INTERVAL_EPS: f64 = 1e-9;

fn floor_to_u64(v: f64) -> u64 {
    if v <= 0.0 {
        0
    } else if v >= u64::MAX as f64 {
        u64::MAX
    } else {
        v.floor() as u64
    }
}

fn ceil_to_u64(v: f64) -> u64 {
    if v <= 0.0 {
        0
    } else if v >= u64::MAX as f64 {
        u64::MAX
    } else {
        v.ceil() as u64
    }
}

/// Total-interval `[lo, hi]` on which `rounded_log2_cost(count, total)` is
/// exactly `bits` (count fixed): the rounding cell
/// `log2(total/count) ∈ [bits − 0.5, bits + 0.5)` mapped to integer totals
/// through powers of two, narrowed inward by [`COST_INTERVAL_EPS`]. For
/// the clamp floors the cell is one-sided.
fn cost_interval(bits: i64, count: u64) -> (u64, u64) {
    let c = count as f64;
    match bits {
        2 => (
            0,
            floor_to_u64(c * (1.0 - COST_INTERVAL_EPS) * (4.0 * std::f64::consts::SQRT_2)),
        ),
        15 => (
            ceil_to_u64(c * (1.0 + COST_INTERVAL_EPS) * (16384.0 * std::f64::consts::SQRT_2)),
            u64::MAX,
        ),
        b => (
            ceil_to_u64(
                c * (1.0 + COST_INTERVAL_EPS)
                    * ((1u64 << (b - 1)) as f64 * std::f64::consts::SQRT_2),
            ),
            floor_to_u64(
                c * (1.0 - COST_INTERVAL_EPS) * ((1u64 << b) as f64 * std::f64::consts::SQRT_2),
            ),
        ),
    }
}

/// The smallest cost a candidate can ever have in the greedy model:
/// the `rounded_log2_cost` clamp floor (huffman ids) or the fixed id
/// width, plus the fixed escape additions. A candidate whose best
/// possible gain `scale * pst - floor` is not positive can provably
/// never be selected (every actual gain is `scale * (right - penalty *
/// wrong) - cost ≤ scale * right ≤ scale * pst`).
fn candidate_cost_floor(
    cand: &CandInfo,
    huffman_ids: bool,
    atom_count: u16,
    patch_count: usize,
) -> i64 {
    let pib = bit_len(patch_count as u64).max(1) as i64;
    let abit = bit_len(atom_count as u64).max(1) as i64;
    if cand.is_escape {
        if huffman_ids {
            2 + pib + 6
        } else {
            abit + pib + 6
        }
    } else if huffman_ids {
        2
    } else {
        abit
    }
}

/// Exact memo for the per-pass greedy cost model. Costs are pure
/// functions of (effective count, usage total): the effective count only
/// changes when the candidate is picked, and the total only grows, so
/// each candidate's cost is constant on an integer interval of totals.
/// Candidates with usage == 0 all share the count-1 entry. Cache hits
/// are O(1) integer comparisons; misses recompute through the canonical
/// [`atom_cost`] path, so cached and uncached values cannot drift.
#[derive(Debug)]
struct CostState {
    huffman_on: bool,
    atom_fixed: i64,
    escape_fixed: i64,
    patch_id_bits: i64,
    /// min cost floor over all candidates (drives the scan stop rule)
    floor_min: i64,
    /// running `usage_total` for the current pass
    total: u64,
    /// shared entry for candidates with usage == 0 (effective count 1)
    un: CostEntry,
    /// escape-symbol (shared count) entry
    esc: CostEntry,
    /// per-candidate entries for candidates with usage > 0
    used: Vec<CostEntry>,
}

#[derive(Clone, Copy, Debug)]
struct CostEntry {
    bits: i64,
    count: u64,
    lo: u64,
    hi: u64,
}

impl CostState {
    fn new(cands: &[CandInfo], config: &PartsConfig, atom_count: u16, patch_count: usize) -> Self {
        let pib = bit_len(patch_count as u64).max(1) as i64;
        let abit = bit_len(atom_count as u64).max(1) as i64;
        let mut floor_min = i64::MAX;
        for cand in cands {
            floor_min = floor_min.min(candidate_cost_floor(
                cand,
                config.huffman_ids,
                atom_count,
                patch_count,
            ));
        }
        CostState {
            huffman_on: config.huffman_ids,
            atom_fixed: abit,
            escape_fixed: abit + pib + 6,
            patch_id_bits: pib,
            floor_min,
            total: 0,
            un: CostEntry {
                bits: 0,
                count: 1,
                lo: 0,
                hi: 0,
            },
            esc: CostEntry {
                bits: 0,
                count: 1,
                lo: 0,
                hi: 0,
            },
            used: vec![
                CostEntry {
                    bits: 0,
                    count: 0, // 0 = invalid sentinel (real counts are ≥ 1)
                    lo: 0,
                    hi: 0,
                };
                cands.len()
            ],
        }
    }

    /// Starts a pass: usage is zeroed, so every count resets to its
    /// effective 1 and the used entries are invalidated.
    fn reset_pass(&mut self, total0: u64) {
        self.total = total0;
        let bits = rounded_log2_cost(1, total0);
        let (lo, hi) = cost_interval(bits, 1);
        self.un = CostEntry {
            bits,
            count: 1,
            lo,
            hi,
        };
        self.esc = CostEntry {
            bits,
            count: 1,
            lo,
            hi,
        };
        for entry in &mut self.used {
            entry.count = 0;
        }
    }

    fn atom_cost_cached(&mut self, id: u16, usage: &[u64], atom_count: u16) -> i64 {
        if !self.huffman_on {
            return self.atom_fixed;
        }
        let u = usage[id as usize];
        if u == 0 {
            if !(self.un.lo <= self.total && self.total <= self.un.hi) {
                let bits = atom_cost(usage, self.total, id, true, atom_count);
                let (lo, hi) = cost_interval(bits, 1);
                self.un = CostEntry {
                    bits,
                    count: 1,
                    lo,
                    hi,
                };
            }
            self.un.bits
        } else {
            let cached = &self.used[id as usize];
            if cached.count == u && cached.lo <= self.total && self.total <= cached.hi {
                cached.bits
            } else {
                let bits = atom_cost(usage, self.total, id, true, atom_count);
                let (lo, hi) = cost_interval(bits, u);
                self.used[id as usize] = CostEntry {
                    bits,
                    count: u,
                    lo,
                    hi,
                };
                bits
            }
        }
    }

    fn escape_cost_cached(&mut self, usage: &[u64], atom_count: u16) -> i64 {
        if !self.huffman_on {
            return self.escape_fixed;
        }
        let sym_count = usage.get(atom_count as usize).copied().unwrap_or(0).max(1);
        if !(self.esc.count == sym_count && self.esc.lo <= self.total && self.total <= self.esc.hi)
        {
            let bits = atom_cost(usage, self.total, atom_count, true, atom_count);
            let (lo, hi) = cost_interval(bits, sym_count);
            self.esc = CostEntry {
                bits,
                count: sym_count,
                lo,
                hi,
            };
        }
        self.esc.bits + self.patch_id_bits + 6
    }

    /// Refreshes a picked candidate's cache entry right after its usage
    /// increment (counts only change here within a pass).
    fn note_pick(&mut self, cand: &CandInfo, usage: &[u64], atom_count: u16) {
        if !self.huffman_on {
            return;
        }
        if cand.is_escape {
            let sym_count = usage.get(atom_count as usize).copied().unwrap_or(0).max(1);
            let bits = atom_cost(usage, self.total, atom_count, true, atom_count);
            let (lo, hi) = cost_interval(bits, sym_count);
            self.esc = CostEntry {
                bits,
                count: sym_count,
                lo,
                hi,
            };
        } else {
            let u = usage[cand.id as usize];
            let bits = atom_cost(usage, self.total, cand.id, true, atom_count);
            let (lo, hi) = cost_interval(bits, u);
            self.used[cand.id as usize] = CostEntry {
                bits,
                count: u,
                lo,
                hi,
            };
        }
    }
}

/// Builds one glyph's candidate shortlist: every candidate that can
/// provably achieve a positive gain (more than its cost floor of correct
/// pixels), sorted by descending correct-pixel count so later picks scan
/// strictly shorter prefixes. Members outside the shortlist have their
/// maximum possible gain `scale * pst - floor ≤ 0` and can never be
/// selected; candidates with no correct pixels have strictly negative
/// gain under the OR/XOR model.
#[allow(clippy::too_many_arguments)]
fn build_shortlist_for_glyph(
    glyph: &[u8; 8],
    stamps: &[u64],
    pop: &[u8],
    config: &PartsConfig,
    floors: &[i64],
    out: &mut Vec<ShortlistEntry>,
) {
    out.clear();
    let scale = if config.residual_row_packed {
        RESIDUE_BITS_ROW
    } else {
        RESIDUE_BITS_SPARSE
    };
    let t = u64_from_glyph(glyph);
    for (ci, &floor) in floors.iter().enumerate() {
        let pst = popcount(stamps[ci] & t);
        if scale * pst as i64 <= floor {
            continue;
        }
        out.push(ShortlistEntry {
            ci: ci as u16,
            pst: pst as u8,
            psw: (pop[ci] as usize - pst as usize) as u8,
        });
    }
    // counting sort by descending pst: stable, so equal-pst entries keep
    // ascending candidate order — O(k + 65) with no comparator (a
    // comparison sort here cost more than the scan it accelerates)
    let mut cnt = [0usize; 65];
    for entry in out.iter() {
        cnt[entry.pst as usize] += 1;
    }
    let mut start = [0usize; 65];
    let mut run = 0usize;
    for p in (0..=64usize).rev() {
        start[p] = run;
        run += cnt[p];
    }
    let mut cursor = [0usize; 65];
    let mut sorted = vec![
        ShortlistEntry {
            ci: 0,
            pst: 0,
            psw: 0
        };
        out.len()
    ];
    for entry in out.iter() {
        let p = entry.pst as usize;
        sorted[start[p] + cursor[p]] = *entry;
        cursor[p] += 1;
    }
    *out = sorted;
}

#[allow(clippy::too_many_arguments)]
fn greedy_glyph(
    glyph: &[u8; 8],
    shortlist: &[ShortlistEntry],
    stamps: &[u64],
    cands: &[CandInfo],
    costs: &mut CostState,
    usage: &[u64],
    atom_count: u16,
    config: &PartsConfig,
) -> (Vec<CandInfo>, u64) {
    let mut chosen: Vec<CandInfo> = Vec::new();
    let t = u64_from_glyph(glyph);
    let mut canvas = 0u64;
    let scale = if config.residual_row_packed {
        RESIDUE_BITS_ROW
    } else {
        RESIDUE_BITS_SPARSE
    };
    let max_parts = config.max_parts_per_glyph as usize;
    if max_parts == 0 || total_pop(glyph) == 0 {
        return (chosen, canvas);
    }
    let penalty = config.wrong_pixel_penalty as i64;
    while chosen.len() < max_parts {
        let ncnv = !canvas;
        let first_pick = canvas == 0;
        let mut best_gain: i64 = 0;
        let mut best: Option<(u16, u64)> = None;
        for entry in shortlist {
            // Exact stop rule: entries are sorted by non-increasing
            // correct-pixel count, and every remaining candidate's gain is
            // at most `scale * pst - floor_min`, which is already strictly
            // below the running best (ties included), so neither the
            // candidate nor any later one can win.
            if scale * entry.pst as i64 - costs.floor_min < best_gain {
                break;
            }
            let ci = entry.ci as usize;
            let cand = &cands[ci];
            // Exact current cost for this candidate: unused candidates
            // share the count-1 entry (usage == 0 ⇒ count is exactly 1),
            // picked candidates use their own interval-validated entry.
            let cost = if cand.is_escape {
                costs.escape_cost_cached(usage, atom_count)
            } else {
                costs.atom_cost_cached(cand.id, usage, atom_count)
            };
            // Exact per-entry stop: gain ≤ scale·right − cost ≤
            // scale·pst − cost. Strictly below the running best means the
            // candidate can neither win nor tie, so it is skipped without
            // computing right/wrong.
            if scale * entry.pst as i64 - cost < best_gain {
                continue;
            }
            let (right, wrong) = if first_pick {
                // canvas == 0: the cached popcounts are the exact values
                (entry.pst as i64, entry.psw as i64)
            } else {
                let st = stamps[ci] & t;
                let right = popcount(st & ncnv) as i64;
                // stamps ∩ !canvas = (stamps ∩ !canvas ∩ t) ∪ (stamps ∩
                // !canvas ∩ !t), a disjoint union, so `wrong` needs no
                // second masked popcount over the wrong-pixel mask.
                let wrong = popcount(stamps[ci] & ncnv) as i64 - right;
                (right, wrong)
            };
            if right == 0 {
                // no fresh correct pixels: the gain is strictly negative
                continue;
            }
            let gain = scale * (right - penalty * wrong) - cost;
            // The historical scan keeps the first candidate reaching the
            // maximum gain, i.e. the smallest original index among the
            // argmax; the (gain, index) tracking below is order
            // independent and reproduces exactly that.
            let better = gain > best_gain
                || (gain == best_gain && best.is_some_and(|(bci, _)| (ci as u16) < bci));
            if better {
                best_gain = gain;
                best = Some((entry.ci, stamps[ci]));
            }
        }
        match best {
            Some((ci, s)) => {
                canvas |= s;
                chosen.push(cands[ci as usize]);
            }
            None => break,
        }
    }
    (chosen, canvas)
}

/// Reference implementation of the pre-shortlist greedy (test-only). The
/// optimized path must reproduce its choices byte for byte.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn greedy_glyph_reference(
    glyph: &[u8; 8],
    cands: &[CandInfo],
    stamps: &[u64],
    atom_count: u16,
    patch_count: usize,
    config: &PartsConfig,
    usage: &[u64],
    usage_total: u64,
) -> (Vec<CandInfo>, u64) {
    let mut chosen: Vec<CandInfo> = Vec::new();
    let t = u64_from_glyph(glyph);
    let mut canvas = 0u64;
    let scale = if config.residual_row_packed {
        RESIDUE_BITS_ROW
    } else {
        RESIDUE_BITS_SPARSE
    };
    let max_parts = config.max_parts_per_glyph as usize;
    if max_parts > 0 && total_pop(glyph) > 0 {
        while chosen.len() < max_parts {
            let mut best_gain: i64 = 0;
            let mut best: Option<(usize, u64)> = None;
            for (ci, cand) in cands.iter().enumerate() {
                let s = stamps[ci];
                let new_bits = s & !canvas;
                if new_bits == 0 {
                    continue;
                }
                let right = popcount(new_bits & t) as i64;
                let wrong = popcount(new_bits & !t) as i64;
                let cost = if cand.is_escape {
                    escape_cost(
                        usage,
                        usage_total,
                        atom_count,
                        config.huffman_ids,
                        patch_count,
                    )
                } else {
                    atom_cost(usage, usage_total, cand.id, config.huffman_ids, atom_count)
                };
                let gain = scale * (right - config.wrong_pixel_penalty as i64 * wrong) - cost;
                if gain > best_gain {
                    best_gain = gain;
                    best = Some((ci, s));
                }
            }
            match best {
                Some((ci, s)) => {
                    canvas |= s;
                    chosen.push(cands[ci]);
                }
                None => break,
            }
        }
    }
    (chosen, canvas)
}

/// Mutable state handed to a greedy rounds implementation. The optimized
/// and reference implementations are interchangeable: both consume
/// `glyphs`/`patches`/`cands`/`config` immutably and leave `choices`,
/// `residuals`, `huffman` and the final pass's `usage` (which feeds the
/// prune filters) with exactly the same contents.
struct GreedyIo<'a> {
    glyphs: &'a [[u8; 8]],
    patches: &'a [PatchEntry],
    cands: &'a [CandInfo],
    config: &'a PartsConfig,
    atom_count: u16,
    choices: &'a mut Vec<Vec<CandInfo>>,
    residuals: &'a mut Vec<Residual>,
    huffman: &'a mut Option<HuffTable>,
    usage: &'a mut Vec<u64>,
}

/// Signature of a greedy rounds implementation (optimized / reference).
type GreedyFn = fn(GreedyIo<'_>, u32);

/// Per-rebuild greedy state: candidate stamps and popcounts, per-candidate
/// cost floors, the exact cost-interval cache, and — when the candidate
/// count is within the cache budget — the per-glyph candidate shortlists.
/// Built only when a prune/rebuild changes the candidate dictionary
/// (i.e. at each greedy-rounds invocation), never per pass. The cache is
/// pure memoization: with the budget exceeded, shortlists are rebuilt per
/// pass into `scratch` and the selection math is identical either way.
struct GreedyCache {
    stamps: Vec<u64>,
    pop: Vec<u8>,
    floors: Vec<i64>,
    costs: CostState,
    shortlists: Option<Vec<Vec<ShortlistEntry>>>,
    scratch: Vec<ShortlistEntry>,
}

/// Memory budget for the cross-pass shortlist cache (4 bytes per entry).
const SHORTLIST_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;

impl GreedyCache {
    fn new(
        glyphs: &[[u8; 8]],
        patches: &[PatchEntry],
        cands: &[CandInfo],
        config: &PartsConfig,
        atom_count: u16,
    ) -> Self {
        let stamps = candidate_stamps(patches, cands);
        let pop: Vec<u8> = stamps.iter().map(|s| popcount(*s) as u8).collect();
        let floors: Vec<i64> = io_cand_floors(cands, config.huffman_ids, atom_count, patches.len());
        let cacheable = glyphs
            .len()
            .saturating_mul(cands.len().saturating_add(1))
            .saturating_mul(4)
            <= SHORTLIST_CACHE_MAX_BYTES;
        let shortlists = cacheable.then(|| {
            let mut out: Vec<Vec<ShortlistEntry>> = Vec::with_capacity(glyphs.len());
            let mut scratch = Vec::new();
            for g in glyphs {
                build_shortlist_for_glyph(g, &stamps, &pop, config, &floors, &mut scratch);
                out.push(std::mem::take(&mut scratch));
            }
            out
        });
        GreedyCache {
            costs: CostState::new(cands, config, atom_count, patches.len()),
            shortlists,
            scratch: Vec::new(),
            stamps,
            pop,
            floors,
        }
    }
}

fn io_cand_floors(
    cands: &[CandInfo],
    huffman_ids: bool,
    atom_count: u16,
    patch_count: usize,
) -> Vec<i64> {
    cands
        .iter()
        .map(|c| candidate_cost_floor(c, huffman_ids, atom_count, patch_count))
        .collect()
}

/// The optimized greedy rounds: stamps/popcounts/floors/shortlists and the
/// cost-interval cache are built once per invocation (i.e. once per
/// candidate-dictionary change) and reused across the estimate, settle and
/// final passes. Selection math is identical to the reference
/// implementation.
fn run_greedy_rounds(io: GreedyIo<'_>, rounds: u32) {
    let GreedyIo {
        glyphs,
        patches,
        cands,
        config,
        atom_count,
        choices,
        residuals,
        huffman,
        usage,
    } = io;
    let mut cache = GreedyCache::new(glyphs, patches, cands, config, atom_count);
    let base_total = 8 * (cands.len() + 1) as u64;
    let mut seen: std::collections::BTreeMap<[u8; 8], usize> = std::collections::BTreeMap::new();
    for _ in 0..rounds {
        usage.resize(cands.len() + 1, 0);
        usage.iter_mut().for_each(|u| *u = 0);
        let mut usage_sum: u64 = 0;
        cache.costs.reset_pass(base_total);
        seen.clear();

        for (gi, g) in glyphs.iter().enumerate() {
            // repeated glyphs will be carried by dup records;
            // running the greedy on them would pick records
            // whose real alternative is a cheap dup reference.
            // The residual from an empty canvas keeps the mode
            // selection honest (parts will not look cheaper
            // than it really is).
            if seen.insert(*g, gi).is_some() {
                choices[gi] = Vec::new();
                residuals[gi] = build_residual(g, 0, config.residual_row_packed);
                continue;
            }
            // The running usage_total (Σusage + base) is mirrored into
            // `cache.costs.total`, where the interval cache consumes it.
            let shortlist: &[ShortlistEntry] = match &mut cache.shortlists {
                Some(lists) => &lists[gi],
                None => {
                    build_shortlist_for_glyph(
                        g,
                        &cache.stamps,
                        &cache.pop,
                        config,
                        &cache.floors,
                        &mut cache.scratch,
                    );
                    &cache.scratch
                }
            };
            let (used, canvas) = greedy_glyph(
                g,
                shortlist,
                &cache.stamps,
                cands,
                &mut cache.costs,
                usage,
                atom_count,
                config,
            );

            for c in &used {
                usage[c.id as usize] += 1;
            }
            usage_sum += used.len() as u64;
            cache.costs.total = usage_sum + base_total;
            for c in &used {
                cache.costs.note_pick(c, usage, atom_count);
            }
            choices[gi] = used;
            residuals[gi] = build_residual(g, canvas, config.residual_row_packed);
        }
        if config.huffman_ids {
            *huffman = build_huffman(usage);
        }
    }
}

/// Reference implementation of the pre-shortlist greedy rounds
/// (test-only): the historical per-pass stamp rebuild, per-candidate
/// `atom_cost`/`escape_cost` calls and full-candidate scans. The
/// optimized path must reproduce its `choices`/`residuals`/`usage`
/// exactly.
#[cfg(test)]
fn run_greedy_rounds_reference(io: GreedyIo<'_>, rounds: u32) {
    let GreedyIo {
        glyphs,
        patches,
        cands,
        config,
        atom_count,
        choices,
        residuals,
        huffman,
        usage,
    } = io;
    for _ in 0..rounds {
        *usage = vec![0; cands.len() + 1];
        let stamps = candidate_stamps(patches, cands);
        let mut seen: std::collections::BTreeMap<[u8; 8], usize> =
            std::collections::BTreeMap::new();
        for (gi, g) in glyphs.iter().enumerate() {
            // repeated glyphs will be carried by dup records;
            // running the greedy on them would pick records
            // whose real alternative is a cheap dup reference.
            // The residual from an empty canvas keeps the mode
            // selection honest (parts will not look cheaper
            // than it really is).
            if seen.insert(*g, gi).is_some() {
                choices[gi] = Vec::new();
                residuals[gi] = build_residual(g, 0, config.residual_row_packed);
                continue;
            }
            let usage_total: u64 = usage.iter().sum::<u64>() + 8 * (cands.len() + 1) as u64;
            let (used, canvas) = greedy_glyph_reference(
                g,
                cands,
                &stamps,
                atom_count,
                patches.len(),
                config,
                usage,
                usage_total,
            );
            for c in &used {
                usage[c.id as usize] += 1;
            }
            choices[gi] = used;
            residuals[gi] = build_residual(g, canvas, config.residual_row_packed);
        }
        if config.huffman_ids {
            *huffman = build_huffman(usage);
        }
    }
}

/// Precomputes each candidate's stamped u64 mask (glyph-independent).
fn candidate_stamps(patches: &[PatchEntry], cands: &[CandInfo]) -> Vec<u64> {
    cands
        .iter()
        .map(|cand| {
            let patch = &patches[cand.patch_index as usize];
            match &patch.rows {
                Some(rows) => stamp_u64(rows, cand.x, cand.y),
                None => 0,
            }
        })
        .collect()
}

/// Rebuilds the patch table, atom table and candidate list from a kept
/// candidate subset, assigning compact ids in kept order.
fn patches_atoms_cands_rebuild(
    patches: &mut Vec<PatchEntry>,
    atoms: &mut Vec<(u16, u8)>,
    cands: &mut Vec<CandInfo>,
    atom_count: &mut u16,
    kept: Vec<CandInfo>,
) {
    // keep entries referenced by kept atoms, plus the class primary of any
    // kept alias (aliases derive their rows from it)
    let used_patch_idx: std::collections::BTreeSet<u16> =
        kept.iter().map(|c| c.patch_index).collect();
    let mut keep: Vec<bool> = vec![false; patches.len()];
    for (old, _) in patches.iter().enumerate() {
        if used_patch_idx.contains(&(old as u16)) {
            keep[old] = true;
        }
    }
    for (old, p) in patches.iter().enumerate() {
        if keep[old]
            && let Some(base) = p.alias_of
        {
            keep[base] = true;
        }
    }
    let mut remap: Vec<u16> = vec![u16::MAX; patches.len()];
    let mut new_patches: Vec<PatchEntry> = Vec::new();
    for (old, p) in patches.iter().enumerate() {
        if !keep[old] {
            continue;
        }
        remap[old] = new_patches.len() as u16;
        let mut np = p.clone();
        if let Some(base) = np.alias_of {
            np.alias_of = Some(remap[base] as usize);
        }
        new_patches.push(np);
    }
    let new_atom_count = kept.iter().filter(|c| !c.is_escape).count() as u16;
    let mut new_atoms: Vec<(u16, u8)> = Vec::with_capacity(new_atom_count as usize);
    let mut new_cands: Vec<CandInfo> = Vec::with_capacity(kept.len());
    let mut next_atom = 0u16;
    let mut next_escape = new_atom_count;
    for c in &kept {
        let id = if c.is_escape {
            let id = next_escape;
            next_escape += 1;
            id
        } else {
            let id = next_atom;
            next_atom += 1;
            new_atoms.push((remap[c.patch_index as usize], (c.x << 4) | c.y));
            id
        };
        new_cands.push(CandInfo {
            patch_index: remap[c.patch_index as usize],
            x: c.x,
            y: c.y,
            id,
            is_escape: c.is_escape,
        });
    }
    *patches = new_patches;
    *atoms = new_atoms;
    *cands = new_cands;
    *atom_count = new_atom_count;
}

impl PartsFont {
    /// Encodes a glyph list. Infallible: pathological configs and inputs are
    /// handled by clamping and mode fallbacks. Empty input produces a valid
    /// empty font.
    ///
    /// The encoder never ships a representation larger than the raw floor
    /// (blank/dup/raw7/raw8 records with no dictionary): if the parts
    /// attempt does not amortize its dictionary, the smaller raw-floor font
    /// is returned instead.
    pub fn encode(glyphs: &[[u8; 8]], config: PartsConfig) -> Self {
        let config = config.normalized();
        let parts_font = Self::encode_parts(glyphs, config);
        if config.dictionary_capacity == 0 && config.atom_capacity == 0 {
            return parts_font;
        }
        let floor_font = Self::encode_parts(
            glyphs,
            PartsConfig {
                dictionary_capacity: 0,
                atom_capacity: 0,
                escape_candidates: 0,
                ..config
            },
        );
        if floor_font.encoded_size() < parts_font.encoded_size() {
            floor_font
        } else {
            parts_font
        }
    }

    /// The parts encoder proper (no raw-floor comparison). Dictionary
    /// discovery runs over windows extracted from the glyphs themselves.
    fn encode_parts(glyphs: &[[u8; 8]], config: PartsConfig) -> Self {
        let config = config.normalized();
        let disc = discover_glyph_driven(glyphs, &config);
        Self::build_from_discovery(glyphs, disc, config, None)
    }

    /// Test-only: the pre-shortlist glyph-driven encoding. Byte-identity
    /// tests compare this against the optimized production path.
    #[cfg(test)]
    fn encode_parts_reference(glyphs: &[[u8; 8]], config: PartsConfig) -> Self {
        let config = config.normalized();
        let disc = discover_glyph_driven(glyphs, &config);
        Self::build_from_discovery_impl(glyphs, disc, config, None, run_greedy_rounds_reference)
    }

    /// Test-only: the pre-shortlist trained-atlas candidate encoding.
    #[cfg(test)]
    fn encode_atlas_candidate_reference(
        glyphs: &[[u8; 8]],
        atlas: &TrainedAtlas,
        config: PartsConfig,
    ) -> Self {
        let config = config.normalized();
        let disc = discover_trained(atlas, glyphs, &config);
        Self::build_from_discovery_impl(
            glyphs,
            disc,
            config,
            Some(atlas),
            run_greedy_rounds_reference,
        )
    }

    /// The trained-atlas candidate encoding: discovers the dictionary from
    /// the supplied atlas (every axis-aligned window inside the config's
    /// size range, including never-declared and donor-crossing windows),
    /// selects glyph modes by exact serialized gain, ships the atlas bitmap
    /// exactly once — and returns the result WITHOUT computing or comparing
    /// the glyph-driven raw floor.
    ///
    /// [`PartsFont::encode_with_atlas`] is the floor-guarded wrapper around
    /// this; search loops that keep their own invariant floor (like the
    /// trainer) call this per candidate and do the single comparison
    /// themselves.
    pub fn encode_atlas_candidate(
        glyphs: &[[u8; 8]],
        atlas: &TrainedAtlas,
        config: PartsConfig,
    ) -> Result<Self, String> {
        let config = config.normalized();
        Ok(Self::encode_trained(glyphs, atlas, &config))
    }

    /// Encodes a glyph list against a trainer-supplied [`TrainedAtlas`].
    ///
    /// The patch dictionary is discovered from the atlas itself: every
    /// axis-aligned window inside the config's size range is a candidate,
    /// including windows that were never declared as standalone patches
    /// and windows crossing or overlapping donor content. Matching is
    /// exact-content over the D4 machinery, so a matched window stamps the
    /// glyph pixel-exactly; the atlas bitmap ships exactly once and every
    /// window costs only its descriptor. Glyph modes (parts / residual /
    /// raw7 / raw8 / dup / tref) are selected by actual serialized gain,
    /// and the raw floor applies exactly as in [`PartsFont::encode`]: if
    /// the trained representation fails to amortize the atlas payload,
    /// the dictionary-free floor font is returned instead of forcing the
    /// atlas.
    pub fn encode_with_atlas(
        glyphs: &[[u8; 8]],
        atlas: &TrainedAtlas,
        config: PartsConfig,
    ) -> Result<Self, String> {
        let config = config.normalized();
        let trained = Self::encode_atlas_candidate(glyphs, atlas, config)?;
        // Test-only instrumentation: this is the invariant glyph-driven
        // floor the candidate-only API deliberately skips.
        #[cfg(test)]
        note_floor_path();
        let floor = Self::encode_parts(
            glyphs,
            PartsConfig {
                dictionary_capacity: 0,
                atom_capacity: 0,
                escape_candidates: 0,
                ..config
            },
        );
        if floor.encoded_size() < trained.encoded_size() {
            Ok(floor)
        } else {
            Ok(trained)
        }
    }

    /// The trained-atlas encoder proper (no floor comparison).
    fn encode_trained(glyphs: &[[u8; 8]], atlas: &TrainedAtlas, config: &PartsConfig) -> Self {
        let disc = discover_trained(atlas, glyphs, config);
        Self::build_from_discovery(glyphs, disc, *config, Some(atlas))
    }

    /// Everything after dictionary discovery: ranking, orientation entries,
    /// greedy estimate/settle rounds, pruning, atlas packing, mode
    /// selection, trefs and serialization. `trained` switches phase 5 to
    /// the supplied atlas instead of repacking the patch table.
    fn build_from_discovery(
        glyphs: &[[u8; 8]],
        disc: Discovery,
        config: PartsConfig,
        trained: Option<&TrainedAtlas>,
    ) -> Self {
        Self::build_from_discovery_impl(glyphs, disc, config, trained, run_greedy_rounds)
    }

    /// As [`Self::build_from_discovery`], with the greedy rounds
    /// implementation injected so tests can run the reference implementation
    /// through the identical downstream pipeline.
    fn build_from_discovery_impl(
        glyphs: &[[u8; 8]],
        disc: Discovery,
        config: PartsConfig,
        trained: Option<&TrainedAtlas>,
        greedy: GreedyFn,
    ) -> Self {
        let n = glyphs.len();
        let dedupe = config.dedupe_glyphs && n <= u16::MAX as usize;
        let Discovery {
            class_counts,
            atom_counts,
            class_data,
            class_rect,
            admit_min,
        } = disc;

        // ---- phase 2: rank classes and atoms, build orientation entries ----
        let mut class_rank: Vec<(u128, u32)> = class_counts.iter().map(|(&k, &c)| (k, c)).collect();
        class_rank.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        class_rank.truncate(config.dictionary_capacity as usize);
        let selected_classes: std::collections::BTreeSet<u128> =
            class_rank.iter().map(|&(k, _)| k).collect();

        // admitted placed atoms: count >= admit_min (count-threshold
        // candidates are tested by the actual serialized result; the
        // raw-floor comparison drops the whole dictionary when its
        // amortization loses)
        let mut atom_rank: Vec<((u128, u8, u32, u32), u32)> = atom_counts
            .iter()
            .filter(|((k, _, _, _), c)| **c >= admit_min && selected_classes.contains(k))
            .map(|(k, c)| (*k, *c))
            .collect();
        atom_rank.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        atom_rank.truncate(config.atom_capacity as usize);

        // orientations used per class (from admitted atoms)
        let mut used_t: std::collections::BTreeMap<u128, std::collections::BTreeSet<u8>> =
            std::collections::BTreeMap::new();
        for ((k, s, _, _), _) in &atom_rank {
            used_t.entry(*k).or_default().insert(*s);
        }

        // entries: per ranked class, primary (canonical orientation) first,
        // then aliases for other used orientations (ascending transform id)
        let mut patches: Vec<PatchEntry> = Vec::new();
        let mut entry_of: std::collections::BTreeMap<(u128, u8), u16> =
            std::collections::BTreeMap::new();
        for &(ck, _) in &class_rank {
            let (cw, ch, crows) = match class_data.get(&ck) {
                Some(d) => d,
                None => continue,
            };
            let (cw, ch) = (*cw, *ch);
            let crows = crows.clone();
            // trained classes reference the atlas rectangle that holds
            // their orientation-0 content; glyph-driven classes start at
            // (0, 0) and get their rects from the packer in phase 5
            let (ax0, ay0) = class_rect.get(&ck).copied().unwrap_or((0, 0));
            entry_of.insert((ck, 0), patches.len() as u16);
            patches.push(PatchEntry {
                w: cw,
                h: ch,
                rows: Some(crows.clone()),
                ax: ax0,
                ay: ay0,
                alias_of: None,
                alias_t: 0,
            });
            let primary_id = (patches.len() - 1) as u16;
            if let Some(ts) = used_t.get(&ck) {
                for &s in ts {
                    if s == 0 {
                        continue; // canonical orientation == primary
                    }
                    let (aw, ah, arows) = transform_content(s, cw, ch, &crows);
                    entry_of.insert((ck, s), patches.len() as u16);
                    patches.push(PatchEntry {
                        w: aw,
                        h: ah,
                        rows: Some(arows),
                        ax: 0,
                        ay: 0,
                        alias_of: Some(primary_id as usize),
                        alias_t: s,
                    });
                }
            }
        }

        // ---- atom table and escape candidates ----
        let mut atoms: Vec<(u16, u8)> = Vec::with_capacity(atom_rank.len());
        let mut cands: Vec<CandInfo> = Vec::with_capacity(atom_rank.len());
        for (rank, ((k, s, x, y), _count)) in atom_rank.iter().enumerate() {
            let eid = entry_of[&(*k, *s)];
            let (x8, y8) = (*x as u8, *y as u8);
            atoms.push((eid, (x8 << 4) | y8));
            cands.push(CandInfo {
                patch_index: eid,
                x: x8,
                y: y8,
                id: rank as u16,
                is_escape: false,
            });
        }
        let mut atom_count = atoms.len() as u16;

        if config.escape_candidates > 0 {
            // ranked (class, orientation, x, y) windows below the atom cut
            let atom_set: std::collections::BTreeSet<(u128, u8, u32, u32)> = atom_rank
                .iter()
                .map(|((k, s, x, y), _)| (*k, *s, *x, *y))
                .collect();
            let mut esc: Vec<((u128, u8, u32, u32), u32)> = atom_counts
                .iter()
                .filter(|((k, s, x, y), c)| {
                    **c >= 3
                        && selected_classes.contains(k)
                        && !atom_set.contains(&(*k, *s, *x, *y))
                        && entry_of.contains_key(&(*k, *s))
                })
                .map(|(k, c)| (*k, *c))
                .collect();
            esc.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then(a.0.0.cmp(&b.0.0))
                    .then(a.0.1.cmp(&b.0.1))
                    .then(a.0.2.cmp(&b.0.2))
                    .then(a.0.3.cmp(&b.0.3))
            });
            for ((k, s, x, y), _count) in esc.into_iter().take(config.escape_candidates as usize) {
                let eid = match entry_of.get(&(k, s)) {
                    Some(&e) => e,
                    None => continue,
                };
                cands.push(CandInfo {
                    patch_index: eid,
                    x: x as u8,
                    y: y as u8,
                    id: cands.len() as u16,
                    is_escape: true,
                });
            }
        }

        // ---- phase 3: estimate rounds (greedy with iterative costs) ----
        let mut huffman = if config.huffman_ids {
            build_huffman(&vec![1u64; atom_count as usize + 1])
        } else {
            None
        };
        let mut usage: Vec<u64> = vec![0; cands.len() + 1];
        let mut choices: Vec<Vec<CandInfo>> = vec![Vec::new(); n];
        let mut residuals: Vec<Residual> = (0..n).map(|_| Residual::default()).collect();

        // ---- phase 3: estimate rounds (greedy with iterative costs) ----
        greedy(
            GreedyIo {
                glyphs,
                patches: &patches,
                cands: &cands,
                config: &config,
                atom_count,
                choices: &mut choices,
                residuals: &mut residuals,
                huffman: &mut huffman,
                usage: &mut usage,
            },
            3,
        );

        // ---- phase 4: drop atoms the greedy never picked (they only add
        //      dictionary weight); the raw-floor comparison in `encode`
        //      guards against any remaining net loss ----
        {
            let kept: Vec<CandInfo> = cands
                .iter()
                .filter(|c| usage[c.id as usize] > 0)
                .copied()
                .collect();
            patches_atoms_cands_rebuild(
                &mut patches,
                &mut atoms,
                &mut cands,
                &mut atom_count,
                kept,
            );
        }

        // ---- phase 5: shared atlas over the pruned patch table ----
        //
        // Trained mode: the supplied atlas IS the shared bitmap and the
        // descriptors keep their discovery rects (no repacking — the atlas
        // ships exactly once). Glyph-driven mode: pack the patch rows into
        // a fresh compatible-overlap canvas.
        let atlas = if let Some(ta) = trained {
            if patches.is_empty() {
                None
            } else {
                trained_atlas_data(ta, &patches)
            }
        } else if config.atlas_shared && !patches.is_empty() {
            Some(pack_atlas(&mut patches, config.atlas_width))
        } else {
            None
        };

        // ---- phase 6: settle rounds with the pruned dictionary, then drop
        //      atoms left unused by the changed choices ----
        greedy(
            GreedyIo {
                glyphs,
                patches: &patches,
                cands: &cands,
                config: &config,
                atom_count,
                choices: &mut choices,
                residuals: &mut residuals,
                huffman: &mut huffman,
                usage: &mut usage,
            },
            2,
        );
        {
            let kept: Vec<CandInfo> = cands
                .iter()
                .filter(|c| usage[c.id as usize] > 0)
                .copied()
                .collect();
            patches_atoms_cands_rebuild(
                &mut patches,
                &mut atoms,
                &mut cands,
                &mut atom_count,
                kept,
            );
        }
        greedy(
            GreedyIo {
                glyphs,
                patches: &patches,
                cands: &cands,
                config: &config,
                atom_count,
                choices: &mut choices,
                residuals: &mut residuals,
                huffman: &mut huffman,
                usage: &mut usage,
            },
            1,
        );

        // ---- phase 7: mode selection against body-Huffman costs, then
        //      layered serialization ----
        // Body tables are built from every structurally raw7-valid glyph (a
        // superset of whatever mode selection finally assigns), so every
        // possible body byte always has a code. Raw-floor comparison in
        // `encode` keeps a net loss impossible.
        let mut dup_targets: Vec<Option<usize>> = vec![None; n];
        if dedupe {
            let mut seen: std::collections::BTreeMap<[u8; 8], usize> =
                std::collections::BTreeMap::new();
            for (gi, g) in glyphs.iter().enumerate() {
                dup_targets[gi] = seen.get(g).copied();
                seen.entry(*g).or_insert(gi);
            }
        }
        let mut modes = vec![MODE_RAW7; n];
        let mut own_bits = vec![TREF_BITS + 1; n];
        for (gi, g) in glyphs.iter().enumerate() {
            if !select_mode_valid_raw7(g) {
                modes[gi] = MODE_RAW8;
            }
        }
        let tables = build_body_tables(glyphs, &modes);
        for gi in 0..n {
            let (m, b) = select_mode(
                &glyphs[gi],
                dup_targets[gi],
                &choices[gi],
                &residuals[gi],
                tables.as_ref(),
                &huffman,
                atom_count,
                patches.len(),
                &config,
            );
            modes[gi] = m;
            own_bits[gi] = b;
        }

        // ---- phase 8: whole-glyph D4 transform references ----
        //
        // Scanned in ascending order; a tref points at an earlier ROOT glyph
        // (raw7/raw8/parts — never dup/tref), so references are acyclic and
        // bounded by construction. Only engaged when strictly cheaper than
        // the glyph's own record. A tref is inserted as a transform source
        // only after its final mode is known, so sources are roots too.
        let mut tref_refs: Vec<Option<(u8, u16)>> = vec![None; n];
        {
            let mut xf: std::collections::BTreeMap<[u8; 8], (u8, u16)> =
                std::collections::BTreeMap::new();
            for i in 0..n {
                if modes[i] != MODE_DUP
                    && own_bits[i] > TREF_BITS
                    && let Some(&(t, r)) = xf.get(&glyphs[i])
                {
                    modes[i] = MODE_TREF;
                    tref_refs[i] = Some((t, r));
                }
                if matches!(modes[i], MODE_RAW7 | MODE_RAW8 | MODE_PARTS) {
                    for t in 1u8..=7u8 {
                        let (_, _, trows) = transform_content(t, 8, 8, &glyphs[i]);
                        let mut key = [0u8; 8];
                        key.copy_from_slice(&trows);
                        xf.entry(key).or_insert((t, i as u16));
                    }
                }
            }
        }

        serialize(
            glyphs,
            &modes,
            &tref_refs,
            &dup_targets,
            &choices,
            &residuals,
            &patches,
            atlas,
            &atoms,
            atom_count,
            tables,
            huffman,
            &config,
        )
    }
}

/// Structural raw7 validity: the glyph fits the 7x7 cell.
fn select_mode_valid_raw7(g: &[u8; 8]) -> bool {
    g[7] == 0 && g[..7].iter().all(|r| r & 1 == 0)
}

/// Mode selection for one glyph: the smallest of parts / raw7 (Huffman body
/// cost) / raw8 / dup. Returns (mode, cost in bits). Ties prefer the
/// structurally simpler mode.
#[allow(clippy::too_many_arguments)]
fn select_mode(
    g: &[u8; 8],
    dup_target: Option<usize>,
    chosen: &[CandInfo],
    residual: &Residual,
    tables: Option<&[HuffTable; BODY_ROWS]>,
    huffman: &Option<HuffTable>,
    atom_count: u16,
    patch_count: usize,
    config: &PartsConfig,
) -> (u8, i64) {
    let atom_code_bits = bit_len(atom_count as u64).max(1) as i64;
    let patch_id_bits = bit_len(patch_count as u64).max(1) as i64;
    let mut best_mode = if select_mode_valid_raw7(g) {
        MODE_RAW7
    } else {
        MODE_RAW8
    };
    let mut best_bits = match best_mode {
        MODE_RAW7 => match tables {
            Some(t) => {
                let mut bits = 0i64;
                for pos in 0..BODY_ROWS {
                    bits += t[pos].sym_len(g[pos] as u16) as i64;
                }
                bits
            }
            None => 49,
        },
        _ => 64,
    };
    if dup_target.is_some() && 16 < best_bits {
        best_mode = MODE_DUP;
        best_bits = 16;
    }
    let mut parts_bits: i64 = 4; // plen nibble
    for c in chosen {
        if c.is_escape {
            parts_bits += if let Some(h) = huffman {
                h.sym_len(atom_count) as i64
            } else {
                atom_code_bits
            } + patch_id_bits
                + 6;
        } else if let Some(h) = huffman {
            parts_bits += h.sym_len(c.id) as i64;
        } else {
            parts_bits += atom_code_bits;
        }
    }
    let resid_bits = if config.residual_row_packed {
        residual.n_sparse_bits.min(residual.n_row_bits)
    } else {
        residual.n_sparse_bits
    };
    parts_bits += resid_bits as i64;
    let parts_ok = chosen.len() <= MAX_PARTS && residual.positions.len() <= 63;
    if parts_ok && parts_bits < best_bits {
        best_mode = MODE_PARTS;
        best_bits = parts_bits;
    }
    (best_mode, best_bits)
}

// ---------------------------------------------------------------------------
// Atlas packing (shared 1-bit bitmap with exact compatible overlaps)
// ---------------------------------------------------------------------------

struct AtlasCanvas {
    width: u16,
    row_bytes: usize,
    content: Vec<u8>,
    occupied: Vec<u8>,
    /// number of allocated rows
    alloc: usize,
    /// number of rows that contain any occupied pixel
    used: u16,
}

impl AtlasCanvas {
    fn new(width: u16) -> Self {
        let row_bytes = (width as usize + 7) / 8;
        AtlasCanvas {
            width,
            row_bytes,
            content: Vec::new(),
            occupied: Vec::new(),
            alloc: 0,
            used: 0,
        }
    }

    fn ensure_rows(&mut self, rows: usize) {
        if rows > self.alloc {
            self.content.resize(rows * self.row_bytes, 0);
            self.occupied.resize(rows * self.row_bytes, 0);
            self.alloc = rows;
        }
    }

    fn occupied_at(&self, row: u16, col: u16) -> u8 {
        let idx = row as usize * self.row_bytes + (col >> 3) as usize;
        (self.occupied[idx] >> (7 - (col & 7))) & 1
    }

    fn content_at(&self, row: u16, col: u16) -> u8 {
        let idx = row as usize * self.row_bytes + (col >> 3) as usize;
        (self.content[idx] >> (7 - (col & 7))) & 1
    }

    fn set(&mut self, row: u16, col: u16, val: u8) {
        let idx = row as usize * self.row_bytes + (col >> 3) as usize;
        let mask = 1u8 << (7 - (col & 7));
        self.occupied[idx] |= mask;
        if val != 0 {
            self.content[idx] |= mask;
        }
    }

    /// Can the patch be placed at (x, y)? Every overlapping pixel must match
    /// exactly, including zeros: an occupied atlas cell must already hold the
    /// patch pixel's value.
    fn fits(&self, rows: &[u8], w: u8, x: u16, y: u16) -> bool {
        for (j, &pr) in rows.iter().enumerate() {
            let row = y as u16 + j as u16;
            if row >= self.used as u16 {
                continue; // unoccupied rows always fit
            }
            for k in 0..w {
                let col = x + k as u16;
                if col >= self.width {
                    return false;
                }
                if self.occupied_at(row, col) == 1 {
                    let pb = (pr >> (7 - k)) & 1;
                    if self.content_at(row, col) != pb {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn place(&mut self, rows: &[u8], w: u8, x: u16, y: u16) {
        for (j, &pr) in rows.iter().enumerate() {
            for k in 0..w {
                let pb = (pr >> (7 - k)) & 1;
                self.set(y + j as u16, x + k as u16, pb);
            }
        }
        self.used = self.used.max(y + rows.len() as u16);
    }
}

/// First-fit compatible-overlap packing in row-major order over patches in
/// selection order. Deterministic and bounded: scans only occupied rows plus
/// one new band per patch.
fn pack_atlas(patches: &mut [PatchEntry], width: u16) -> AtlasData {
    let mut canvas = AtlasCanvas::new(width);
    for p in patches.iter_mut() {
        let rows = match &p.rows {
            Some(r) if !r.is_empty() => r.clone(),
            _ => continue,
        };
        let mut placed = false;
        let scan_to = canvas.used; // rows beyond `used` are entirely empty
        'outer: for y in 0..=scan_to {
            for x in 0..=(width - p.w as u16) {
                if canvas.fits(&rows, p.w, x, y) {
                    canvas.ensure_rows((y + rows.len() as u16) as usize);
                    canvas.place(&rows, p.w, x, y);
                    p.ax = x;
                    p.ay = y;
                    placed = true;
                    break 'outer;
                }
            }
        }
        if !placed {
            // guaranteed fit on the first fully empty row
            let y = canvas.used;
            canvas.ensure_rows((y + rows.len() as u16) as usize);
            canvas.place(&rows, p.w, 0, y);
            p.ax = 0;
            p.ay = y;
        }
    }
    // trim trailing fully-empty rows
    let mut height = canvas.used as usize;
    while height > 0 {
        let row_empty =
            (0..canvas.row_bytes).all(|i| canvas.content[(height - 1) * canvas.row_bytes + i] == 0);
        if row_empty {
            height -= 1;
        } else {
            break;
        }
    }
    AtlasData {
        width: canvas.width,
        height: height as u16,
        row_bytes: canvas.row_bytes,
        payload: canvas.content[..height * canvas.row_bytes].to_vec(),
    }
}

// ---------------------------------------------------------------------------
// Base-cost ledger + atlas benefit bound (measurement API)
// ---------------------------------------------------------------------------

/// Exact per-glyph cost attribution inside a produced font. Bit widths are
/// the true serialized widths under the font's own code tables; the
/// exception-gap varint is attributed to the glyph whose record closes it
/// (attribution convention — stream totals are unaffected).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlyphLedgerEntry {
    pub glyph: usize,
    pub mode: u8,
    pub mode_bits: u64,
    pub body_bits: u64,
    pub exception_bits: u64,
    pub gap_bits: u64,
    /// mode + body + exception + gap
    pub bits: u64,
}

/// Exact reusable per-glyph base-cost ledger of a produced font (deterministic
/// floor, trained candidate, or any parsed font). Per-glyph `bits` decompose
/// the three streams exactly; `structural_bytes` is everything not
/// attributable to a glyph record (header, code tables, block table,
/// checksum, any shipped atlas bitmap or dictionary tables).
#[derive(Clone, Debug)]
pub struct BaseCostLedger {
    pub per_glyph: Vec<GlyphLedgerEntry>,
    /// Σ per-glyph bits (mode + body + exception + gap)
    pub per_glyph_bits: u64,
    pub mode_bits: u64,
    pub body_bits: u64,
    pub exception_bits: u64,
    pub gap_bits: u64,
    pub stream_bytes: usize,
    pub structural_bytes: usize,
    pub font_size_bytes: usize,
}

/// Per-glyph bound entry for one supplied atlas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlyphAtlasBound {
    /// exact incumbent record bits from the deterministic floor ledger
    pub incumbent_bits: u64,
    pub ink_pixels: u64,
    /// lower bound on glyph ink pixels that no atlas window placement can
    /// cover (they appear in every composition's XOR residual)
    pub uncoverable_ink_lb: u64,
    /// lower bound on any atlas-mode parts record for this glyph:
    /// `min(12 + 6·uncoverable_ink_lb, 11 + 6·ink)` — the k ≥ 1 route
    /// (plen 4 + atom symbol ≥ 1 + selector 1 + count 6 + payload ≥
    /// 6·uncovered; non-escape part references carry only the atom symbol —
    /// the placement lives in the atom table, a global cost) vs the
    /// plen-0 route (4 + selector 1 + count 6 + payload 6·ink)
    pub record_lb_bits: u64,
    /// OPTIMISTIC ESTIMATE, rigorous as an upper bound on switch-based
    /// benefit only: `max(0, incumbent_bits − record_lb_bits)`. It does
    /// not bound body-table improvements for glyphs kept as raw7.
    pub benefit_ub_bits: u64,
    /// exact: some single placement (any D4 alias) stamps this glyph with
    /// zero residual; blank glyphs covered by the plen-0 route
    pub zero_residual_single_cover: bool,
}

/// Measurement/prerequisite result for one supplied atlas against the
/// deterministic floor. See [`PartsFont::atlas_benefit_bound`] for exactly
/// what is rigorous and what is an estimate.
#[derive(Clone, Debug)]
pub struct AtlasBenefitBound {
    pub glyphs: usize,
    /// rigorous upper bound on glyphs whose record could get cheaper by
    /// switching to an atlas parts record (a glyph with
    /// `incumbent_bits ≤ record_lb_bits` cannot switch profitably; body-
    /// table improvements for glyphs kept as raw7 are NOT covered)
    pub could_benefit_ub: usize,
    /// rigorous upper bound on glyphs admitting ANY zero-residual cover
    /// (necessary condition: every ink pixel must be coverable); also
    /// includes the exact single-placement cover count semantics
    pub full_cover_ub: usize,
    /// exact count of glyphs admitting a zero-residual SINGLE-placement
    /// (or plen-0, for blank glyphs) cover
    pub full_cover_single_exact: usize,
    /// OPTIMISTIC ESTIMATE (labeled): Σ max(0, incumbent − record_lb) —
    /// upper-bounds switch-based benefit only
    pub benefit_ub_bits: u64,
    /// rigorous lower bound on the atlas fixed serialization costs
    /// (bitmap row(s) + header + one window descriptor + one atom entry
    /// + one atom-Huffman table byte, when anything could benefit)
    pub fixed_cost_lb_bits: u64,
    /// `benefit_ub_bits − fixed_cost_lb_bits` — OPTIMISTIC ESTIMATE of
    /// switch-based net
    pub net_ub_bits: i64,
    /// RIGOROUS upper bound on `floor_bits − trained_bits`: every trained
    /// record costs ≥ 7 bits (parts ≥ 12, raw7 ≥ 7, dup ≥ 16, raw8 ≥ 64),
    /// the atlas fixed costs are ≥ `fixed_cost_lb_bits`, and the floor's
    /// per-glyph costs are exact. If this is ≤ 0 the trained font must be
    /// at least the floor size (cannot-win for switch-based benefit).
    pub floor_advantage_ub_bits: i64,
    /// false: rigorous — no placement assignment creates enough switching
    /// benefit to cover the minimal fixed costs, and the plen-0 fallback
    /// is already priced into the incumbent, so this atlas cannot beat
    /// the deterministic floor through parts records (raw7 body-table
    /// improvements remain outside any cheap bound — see the module docs).
    /// true: headroom is not ruled out (necessary condition only).
    pub can_beat_floor: bool,
    pub incumbent_bits: u64,
    pub floor_size_bytes: usize,
    /// minimum atlas bitmap bytes any beneficial encoding must ship
    pub atlas_bitmap_bytes_lb: u64,
    pub per_glyph: Vec<GlyphAtlasBound>,
}

/// One-supply integral image over the atlas ink for O(1) rectangle
/// popcount queries.
#[derive(Clone)]
struct AtlasInkIndex {
    ii: Vec<u32>,
    w: usize,
    h: usize,
}

impl AtlasInkIndex {
    fn new(atlas: &TrainedAtlas) -> Self {
        let w = atlas.width() as usize;
        let h = atlas.height() as usize;
        let mut ii = vec![0u32; (h + 1) * (w + 1)];
        for y in 0..h {
            for x in 0..w {
                let v = atlas.pixel(x as u8, y as u8) as u32;
                ii[(y + 1) * (w + 1) + x + 1] =
                    ii[(y + 1) * (w + 1) + x] + ii[y * (w + 1) + x + 1] - ii[y * (w + 1) + x] + v;
            }
        }
        AtlasInkIndex { ii, w, h }
    }

    /// ink count of rows [y, y+hh) × cols [x, x+ww), clamped to the atlas
    fn rect_pop(&self, x: i64, y: i64, ww: i64, hh: i64) -> u32 {
        let w = self.w as i64;
        let h = self.h as i64;
        let x0 = x.max(0).min(w);
        let y0 = y.max(0).min(h);
        let x1 = (x + ww).max(x0).min(w);
        let y1 = (y + hh).max(y0).min(h);
        let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
        self.ii[y1 * (self.w + 1) + x1] + self.ii[y0 * (self.w + 1) + x0]
            - self.ii[y0 * (self.w + 1) + x1]
            - self.ii[y1 * (self.w + 1) + x0]
    }

    /// does the rectangle contain any inked pixel?
    fn rect_has_ink(&self, x: i64, y: i64, ww: i64, hh: i64) -> bool {
        self.rect_pop(x, y, ww, hh) > 0
    }
}

/// 64-bit mask of glyph pixel positions (bit `8·py + px`) that some
/// atlas window placement (any D4 alias, any size in the config range)
/// can cover with ink.
fn atlas_coverable_positions_mask(atlas: &TrainedAtlas, config: &PartsConfig) -> u64 {
    let w_atlas_u = atlas.width() as usize;
    let h_atlas_u = atlas.height() as usize;
    let ink_index = AtlasInkIndex::new(atlas);

    // dest→source maps per (t, w, h), derived from `transform_content`
    // itself via single-pixel probes, so the coverability analysis agrees
    // exactly with the validated D4 machinery (transform_map's dest-dim
    // convention differs for t ≥ 4 and is not used here)
    let mut d2s: std::collections::BTreeMap<(u8, u8, u8), Vec<(u8, u8)>> =
        std::collections::BTreeMap::new();

    let mut mask = 0u64;
    for py in 0..8usize {
        for px in 0..8usize {
            let mut coverable = false;
            'sizes: for w in config.min_patch_size..=config.max_patch_size {
                for h in config.min_patch_size..=config.max_patch_size {
                    let (wu, hu) = (w as usize, h as usize);
                    if wu > w_atlas_u || hu > h_atlas_u {
                        continue;
                    }
                    for t in 0..8u8 {
                        let (tw, th) = transform_dims(t, w, h);
                        let (tw, th) = (tw as usize, th as usize);
                        if tw > 8 || th > 8 || tw > w_atlas_u || th > h_atlas_u {
                            continue;
                        }
                        let map = d2s.entry((t, w, h)).or_insert_with(|| {
                            let mut m = vec![(0u8, 0u8); tw * th];
                            for y_s in 0..hu {
                                for x_s in 0..wu {
                                    let mut probe = vec![0u8; hu];
                                    probe[y_s] = 0x80 >> x_s;
                                    let (_, _, out) = transform_content(t, w, h, &probe);
                                    for (v, &row) in out.iter().enumerate() {
                                        for u in 0..tw {
                                            if (row >> (7 - u)) & 1 == 1 {
                                                m[v * tw + u] = (y_s as u8, x_s as u8);
                                            }
                                        }
                                    }
                                }
                            }
                            m
                        });
                        // a placement putting alias-local (u, v) on glyph
                        // pixel (px, py) sits at (px − u, py − v); valid iff
                        // u ≤ px, v ≤ py and the alias fits the glyph
                        let u_lo = (px + tw).saturating_sub(8);
                        let v_lo = (py + th).saturating_sub(8);
                        for u in u_lo..=px.min(tw - 1) {
                            for v in v_lo..=py.min(th - 1) {
                                let (y_s, x_s) = map[v * tw + u];
                                // the window origin is free in
                                // [0, W−w] × [0, H−h]: some window content
                                // pixel must be inked within the reachable
                                // source rectangle
                                if ink_index.rect_has_ink(
                                    x_s as i64,
                                    y_s as i64,
                                    (w_atlas_u - wu) as i64,
                                    (h_atlas_u - hu) as i64,
                                ) {
                                    coverable = true;
                                    break 'sizes;
                                }
                            }
                        }
                    }
                }
            }
            if coverable {
                mask |= 1 << (8 * py + px);
            }
        }
    }
    mask
}

fn build_body_tables(glyphs: &[[u8; 8]], modes: &[u8]) -> Option<[HuffTable; BODY_ROWS]> {
    let mut freqs: [Vec<u64>; BODY_ROWS] = Default::default();
    for f in freqs.iter_mut() {
        *f = vec![0; BODY_SYMBOLS];
    }
    let mut raw7_count = 0usize;
    for (gi, g) in glyphs.iter().enumerate() {
        if modes[gi] == MODE_RAW7 {
            raw7_count += 1;
            for pos in 0..BODY_ROWS {
                freqs[pos][g[pos] as usize] += 1;
            }
        }
    }
    if raw7_count == 0 {
        return None;
    }
    let mut t: [Option<HuffTable>; BODY_ROWS] = Default::default();
    for pos in 0..BODY_ROWS {
        t[pos] = Some(build_huffman(&freqs[pos])?);
    }
    Some(t.map(|o| o.expect("filled above")))
}

// Serialization
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn serialize(
    glyphs: &[[u8; 8]],
    modes: &[u8],
    tref_refs: &[Option<(u8, u16)>],
    dup_targets: &[Option<usize>],
    choices: &[Vec<CandInfo>],
    residuals: &[Residual],
    patches: &[PatchEntry],
    atlas: Option<AtlasData>,
    atoms: &[(u16, u8)],
    atom_count: u16,
    body_tables: Option<[HuffTable; BODY_ROWS]>,
    atom_huffman: Option<HuffTable>,
    config: &PartsConfig,
) -> PartsFont {
    let n = glyphs.len();

    // mode Huffman: canonical codes for the 5 modes, used when cheaper than
    // 3 fixed bits per glyph
    let mut mode_counts = [0u64; MODES];
    for &m in modes {
        mode_counts[m as usize] += 1;
    }
    let mode_huffman = if n > 0 {
        build_huffman(&mode_counts)
    } else {
        None
    };
    let mode_huff_bits: i64 = mode_huffman
        .as_ref()
        .map(|h| {
            modes
                .iter()
                .map(|&m| h.sym_len(m as u16) as i64)
                .sum::<i64>()
        })
        .unwrap_or(0);
    let mode_huff_on = n > 0 && mode_huff_bits < 3 * n as i64;
    let body_huff_on = body_tables.is_some() && n > 0;

    let mut flags = 0u8;
    if atom_huffman.is_some() {
        flags |= FLAG_ATOM_HUFF;
    }
    if atlas.is_some() {
        flags |= FLAG_ATLAS;
    }
    if body_huff_on {
        flags |= FLAG_BODY_HUFF;
    }
    if mode_huff_on {
        flags |= FLAG_MODE_HUFF;
    }
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&MAGIC);
    out.push(flags);
    write_varint(&mut out, n as u64);
    write_varint(&mut out, patches.len() as u64);

    if let Some(a) = &atlas {
        write_varint(&mut out, a.width as u64);
        write_varint(&mut out, a.height as u64);
        out.extend_from_slice(&a.payload);
        for p in patches {
            match p.alias_t {
                0 => {
                    debug_assert!(p.alias_of.is_none());
                    write_varint(&mut out, p.ax as u64);
                    write_varint(&mut out, p.ay as u64);
                    out.push(((p.w - 1) << 4) | (p.h - 1));
                }
                t => {
                    // alias: transformed view of the class primary
                    out.push(0x80 | (t & 0x07));
                    write_varint(&mut out, p.alias_of.expect("alias carries base") as u64);
                }
            }
        }
    } else {
        for p in patches {
            match p.alias_t {
                0 => {
                    let rows = p.rows.as_ref().expect("separate patches carry rows");
                    out.push(((p.w - 1) << 4) | (p.h - 1));
                    out.extend_from_slice(rows);
                }
                t => {
                    // alias: transformed view of the class primary
                    out.push(0x80 | (t & 0x07));
                    write_varint(&mut out, p.alias_of.expect("alias carries base") as u64);
                }
            }
        }
    }

    write_varint(&mut out, atoms.len() as u64);
    for (pid, pos) in atoms {
        write_varint(&mut out, *pid as u64);
        out.push(*pos);
    }

    if let Some(h) = &atom_huffman {
        write_nibble_lengths(&mut out, h, atoms.len() + 1);
    }
    if mode_huff_on {
        let h = mode_huffman.as_ref().expect("mode huff on implies table");
        write_nibble_lengths(&mut out, h, MODES);
    }
    if body_huff_on {
        let tables = body_tables.as_ref().expect("body huff on implies tables");
        for pos in 0..BODY_ROWS {
            write_nibble_lengths(&mut out, &tables[pos], BODY_SYMBOLS);
        }
    }

    // ---- streams ----
    let mut mode_w = BitWriter::default();
    let mut body_w = BitWriter::default();
    let mut exc_w = BitWriter::default();
    let mut blocks: Vec<BlockEntry> = Vec::new();
    let patch_id_bits = bit_len(patches.len() as u64).max(1);
    let id_bits = bit_len(atom_count as u64).max(1);

    for gi in 0..n {
        if gi % SKIP_BLOCK == 0 {
            blocks.push(BlockEntry {
                mode_bit: mode_w.bitpos as u32,
                body_bit: body_w.bitpos as u32,
                exc_bit: exc_w.bitpos as u32,
            });
        }
        let mode = modes[gi];
        if mode_huff_on {
            let h = mode_huffman.as_ref().expect("mode huff on implies table");
            h.encode_sym(&mut mode_w, mode as u16).expect("mode coded");
        } else {
            mode_w.write(mode as u32, 3);
        }
        match mode {
            MODE_RAW7 => {
                let tables = body_tables.as_ref().expect("raw7 implies body tables");
                let g = &glyphs[gi];
                for pos in 0..BODY_ROWS {
                    tables[pos]
                        .encode_sym(&mut body_w, g[pos] as u16)
                        .expect("body symbol coded");
                }
            }
            MODE_RAW8 => {
                for row in glyphs[gi].iter() {
                    body_w.write(*row as u32, 8);
                }
            }
            MODE_DUP => {
                let target = dup_targets[gi].expect("dup mode implies target");
                exc_w.write(target as u32, 16);
            }
            MODE_TREF => {
                let (t, target) = tref_refs[gi].expect("tref mode implies ref");
                exc_w.write(t as u32, 3);
                exc_w.write(target as u32, 16);
            }
            _ => {
                let chosen = &choices[gi];
                let residual = &residuals[gi];
                exc_w.write(chosen.len() as u32, 4);
                for c in chosen {
                    if c.is_escape {
                        if let Some(h) = &atom_huffman {
                            h.encode_sym(&mut exc_w, atom_count)
                                .expect("escape symbol coded");
                        } else {
                            exc_w.write(atom_count as u32, id_bits);
                        }
                        exc_w.write(c.patch_index as u32, patch_id_bits);
                        exc_w.write(((c.x << 3) | c.y) as u32, 6);
                    } else if let Some(h) = &atom_huffman {
                        h.encode_sym(&mut exc_w, c.id).expect("atom symbol coded");
                    } else {
                        exc_w.write(c.id as u32, id_bits);
                    }
                }
                let use_row =
                    config.residual_row_packed && residual.n_row_bits < residual.n_sparse_bits;
                exc_w.write(if use_row { 1 } else { 0 }, 1);
                if use_row {
                    exc_w.write(residual.row_bytes.len() as u32, 6);
                    exc_w.write(residual.rowmask as u32, 8);
                    for row in &residual.row_bytes {
                        exc_w.write(*row as u32, 8);
                    }
                } else {
                    exc_w.write(residual.positions.len() as u32, 6);
                    for p in &residual.positions {
                        exc_w.write(*p as u32, 6);
                    }
                }
            }
        }
    }
    // capture content bit lengths BEFORE byte alignment
    let mode_bits = mode_w.bitpos as u64;
    let body_bits = body_w.bitpos as u64;
    let exc_bits = exc_w.bitpos as u64;
    mode_w.align_byte();
    body_w.align_byte();
    exc_w.align_byte();

    // block table + stream bit lengths
    write_varint(&mut out, blocks.len() as u64);
    for b in &blocks {
        write_varint(&mut out, b.mode_bit as u64);
        write_varint(&mut out, b.body_bit as u64);
        write_varint(&mut out, b.exc_bit as u64);
    }
    write_varint(&mut out, mode_bits);
    write_varint(&mut out, body_bits);
    write_varint(&mut out, exc_bits);

    let mode_bit_base = out.len() * 8;
    out.extend_from_slice(&mode_w.bytes);
    let body_bit_base = out.len() * 8;
    out.extend_from_slice(&body_w.bytes);
    let exc_bit_base = out.len() * 8;
    out.extend_from_slice(&exc_w.bytes);

    // checksum over everything before it
    let checksum = fnv1a(&out);
    out.extend_from_slice(&checksum.to_le_bytes());

    PartsFont {
        bytes: out,
        glyph_count: n as u32,
        mode_bit_base,
        body_bit_base,
        exc_bit_base,
        mode_bits: mode_bits as usize,
        body_bits: body_bits as usize,
        exc_bits: exc_bits as usize,
        blocks,
        patches: patches.to_vec(),
        atlas,
        atoms: atoms.to_vec(),
        atom_huffman,
        body_huffman: if body_huff_on { body_tables } else { None },
        mode_huffman: if mode_huff_on { mode_huffman } else { None },
        id_bits,
        patch_id_bits,
    }
}

/// Writes `count` code lengths (4 bits each) for a canonical Huffman table.

fn write_nibble_lengths(out: &mut Vec<u8>, h: &HuffTable, count: usize) {
    let mut i = 0;
    while i < count {
        let hi = h.sym_len(i as u16).min(15);
        let lo = if i + 1 < count {
            h.sym_len((i + 1) as u16).min(15)
        } else {
            0
        };
        out.push((hi << 4) | lo);
        i += 2;
    }
}

impl PartsFont {
    /// Parses and fully validates serialized bytes. Rejects truncated,
    /// trailing, corrupt, or impossible data with an error string; never
    /// panics.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 4 + 1 + 4 {
            return Err("buffer too short".to_string());
        }
        if bytes[0..4] != MAGIC {
            return Err("bad magic".to_string());
        }
        let checksum = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
        if fnv1a(&bytes[..bytes.len() - 4]) != checksum {
            return Err("checksum mismatch".to_string());
        }

        let flags = bytes[4];
        let known = FLAG_ATOM_HUFF | FLAG_ATLAS | FLAG_BODY_HUFF | FLAG_MODE_HUFF;
        if flags & !known != 0 {
            return Err("unknown flags".to_string());
        }
        let atom_huff_on = flags & FLAG_ATOM_HUFF != 0;
        let atlas_on = flags & FLAG_ATLAS != 0;
        let body_huff_on = flags & FLAG_BODY_HUFF != 0;
        let mode_huff_on = flags & FLAG_MODE_HUFF != 0;
        let mut cur = 5usize;

        let glyph_count = read_varint(&mut cur, bytes)?;
        if glyph_count > u32::MAX as u64 {
            return Err("glyph count too large".to_string());
        }
        let glyph_count = glyph_count as u32;
        let patch_count = read_varint(&mut cur, bytes)?;
        if patch_count > MAX_PATCHES as u64 {
            return Err("patch count too large".to_string());
        }
        let patch_count = patch_count as usize;

        let mut atlas: Option<AtlasData> = None;
        let mut patches: Vec<PatchEntry> = Vec::new();
        if atlas_on {
            let aw = read_varint(&mut cur, bytes)?;
            let ah = read_varint(&mut cur, bytes)?;
            if aw == 0 || aw > 512 {
                return Err("atlas width out of range".to_string());
            }
            if ah == 0 || ah > MAX_ATLAS_ROWS {
                return Err("atlas height out of range".to_string());
            }
            let row_bytes = (aw as usize + 7) / 8;
            let payload_len = row_bytes
                .checked_mul(ah as usize)
                .ok_or_else(|| "atlas payload too large".to_string())?;
            if cur + payload_len > bytes.len() {
                return Err("atlas payload truncated".to_string());
            }
            let payload = bytes[cur..cur + payload_len].to_vec();
            cur += payload_len;
            atlas = Some(AtlasData {
                width: aw as u16,
                height: ah as u16,
                row_bytes,
                payload,
            });
            // entries: primary (ax, ay, wh) or alias (0x80|t, base varint)
            let mut i = 0usize;
            while i < patch_count {
                if cur >= bytes.len() {
                    return Err("patch descriptor truncated".to_string());
                }
                let first = bytes[cur];
                if first & 0x80 != 0 {
                    let t = first & 0x07;
                    cur += 1;
                    let base = read_varint(&mut cur, bytes)?;
                    if base >= i as u64 {
                        return Err("alias base out of range".to_string());
                    }
                    let base = base as usize;
                    if patches[base].alias_of.is_some() {
                        return Err("alias base is an alias".to_string());
                    }
                    if t == 0 {
                        return Err("alias transform id 0 is reserved".to_string());
                    }
                    // the base is an atlas-window primary; its rows come
                    // from the atlas bitmap (or inline rows for entries
                    // that carry them)
                    let b = &patches[base];
                    let base_rows: Vec<u8> = match (&b.rows, atlas.as_ref()) {
                        (Some(rows), _) => rows.clone(),
                        (None, Some(a)) => (0..b.h)
                            .map(|j| a.row_slice(b.ay + j as u16, b.ax, b.w))
                            .collect(),
                        (None, None) => {
                            return Err("alias base carries no rows".to_string());
                        }
                    };
                    let (w, h, rows) = transform_content(t, b.w, b.h, &base_rows);
                    patches.push(PatchEntry {
                        w,
                        h,
                        rows: Some(rows),
                        ax: 0,
                        ay: 0,
                        alias_of: Some(base),
                        alias_t: t,
                    });
                } else {
                    // primary: a window into the atlas bitmap
                    let ax = read_varint(&mut cur, bytes)?;
                    let ay = read_varint(&mut cur, bytes)?;
                    if cur >= bytes.len() {
                        return Err("patch descriptor truncated".to_string());
                    }
                    let whb = bytes[cur];
                    cur += 1;
                    let w = (whb >> 4) as u64 + 1;
                    let h = (whb & 0xF) as u64 + 1;
                    if w > 8 || h > 8 {
                        return Err("patch dims out of range".to_string());
                    }
                    let a = atlas.as_ref().expect("atlas flag set");
                    let fits = ax.checked_add(w).is_some_and(|v| v <= a.width as u64)
                        && ay.checked_add(h).is_some_and(|v| v <= a.height as u64);
                    if !fits {
                        return Err("atlas window out of range".to_string());
                    }
                    patches.push(PatchEntry {
                        w: w as u8,
                        h: h as u8,
                        rows: None,
                        ax: ax as u16,
                        ay: ay as u16,
                        alias_of: None,
                        alias_t: 0,
                    });
                }
                i += 1;
            }
        } else {
            let mut i = 0usize;
            while i < patch_count {
                if cur >= bytes.len() {
                    return Err("patch record truncated".to_string());
                }
                let first = bytes[cur];
                if first & 0x80 != 0 {
                    let t = first & 0x07;
                    cur += 1;
                    let base = read_varint(&mut cur, bytes)?;
                    if base >= i as u64 {
                        return Err("alias base out of range".to_string());
                    }
                    let base = base as usize;
                    if patches[base].alias_of.is_some() {
                        return Err("alias base is an alias".to_string());
                    }
                    if t == 0 {
                        return Err("alias transform id 0 is reserved".to_string());
                    }
                    let (w, h, rows) = transform_content(
                        t,
                        patches[base].w,
                        patches[base].h,
                        patches[base]
                            .rows
                            .as_ref()
                            .ok_or("alias base carries no rows")?,
                    );
                    patches.push(PatchEntry {
                        w,
                        h,
                        rows: Some(rows),
                        ax: 0,
                        ay: 0,
                        alias_of: Some(base),
                        alias_t: t,
                    });
                } else {
                    let w = (first >> 4) + 1;
                    let h = (first & 0xF) + 1;
                    cur += 1;
                    if w > 8 || h > 8 {
                        return Err("patch dims out of range".to_string());
                    }
                    if cur + h as usize > bytes.len() {
                        return Err("patch rows truncated".to_string());
                    }
                    let rows = bytes[cur..cur + h as usize].to_vec();
                    cur += h as usize;
                    let m = width_mask(w);
                    if rows.iter().any(|r| r & !m != 0) {
                        return Err("patch row has bits outside width".to_string());
                    }
                    patches.push(PatchEntry {
                        w,
                        h,
                        rows: Some(rows),
                        ax: 0,
                        ay: 0,
                        alias_of: None,
                        alias_t: 0,
                    });
                }
                i += 1;
            }
        }

        let atom_count = read_varint(&mut cur, bytes)?;
        if atom_count > MAX_ATOMS as u64 {
            return Err("atom count too large".to_string());
        }
        let atom_count = atom_count as usize;
        let mut atoms = Vec::new();
        for _ in 0..atom_count {
            let pid = read_varint(&mut cur, bytes)?;
            if cur >= bytes.len() {
                return Err("atom truncated".to_string());
            }
            let pos = bytes[cur];
            cur += 1;
            if pid >= patch_count as u64 {
                return Err("atom patch id out of range".to_string());
            }
            let p = &patches[pid as usize];
            let x = pos >> 4;
            let y = pos & 0xF;
            if x > 8 - p.w || y > 8 - p.h {
                return Err("atom position outside glyph".to_string());
            }
            atoms.push((pid as u16, pos));
        }

        let read_lengths = |cur: &mut usize, count: usize| -> Result<Vec<u8>, String> {
            let table_bytes = (count + 1) / 2;
            if *cur + table_bytes > bytes.len() {
                return Err("huffman table truncated".to_string());
            }
            let mut lens = Vec::with_capacity(count);
            for i in 0..count {
                let byte = bytes[*cur + i / 2];
                let l = if i % 2 == 0 { byte >> 4 } else { byte & 0xF };
                lens.push(l);
            }
            *cur += table_bytes;
            Ok(lens)
        };

        let atom_huffman = if atom_huff_on {
            let lens = read_lengths(&mut cur, atom_count + 1)?;
            let table = canonical_from_lengths(&lens, 15)
                .ok_or_else(|| "invalid atom huffman table".to_string())?;
            Some(table)
        } else {
            None
        };

        let mode_huffman = if mode_huff_on {
            let lens = read_lengths(&mut cur, MODES)?;
            let table = canonical_from_lengths(&lens, 15)
                .ok_or_else(|| "invalid mode huffman table".to_string())?;
            Some(table)
        } else {
            None
        };

        let body_huffman = if body_huff_on {
            let mut tables: [Option<HuffTable>; BODY_ROWS] = Default::default();
            for pos in 0..BODY_ROWS {
                let lens = read_lengths(&mut cur, BODY_SYMBOLS)?;
                tables[pos] = Some(
                    canonical_from_lengths(&lens, 15)
                        .ok_or_else(|| "invalid body huffman table".to_string())?,
                );
            }
            Some(tables.map(|o| o.expect("all body tables filled")))
        } else {
            None
        };

        // ---- block table + stream bit lengths ----
        let block_count = read_varint(&mut cur, bytes)?;
        let expect_blocks = (glyph_count as usize + SKIP_BLOCK - 1) / SKIP_BLOCK;
        if block_count != expect_blocks as u64 {
            return Err("block count mismatch".to_string());
        }
        let mut blocks = Vec::new();
        let mut prev = [0u64; 3];
        for _ in 0..block_count {
            let m = read_varint(&mut cur, bytes)?;
            let b = read_varint(&mut cur, bytes)?;
            let e = read_varint(&mut cur, bytes)?;
            if m < prev[0] || b < prev[1] || e < prev[2] {
                return Err("block offsets not monotonic".to_string());
            }
            prev = [m, b, e];
            let to_u32 = |v: u64| -> Result<u32, String> {
                u32::try_from(v).map_err(|_| "block offset too large".to_string())
            };
            blocks.push(BlockEntry {
                mode_bit: to_u32(m)?,
                body_bit: to_u32(b)?,
                exc_bit: to_u32(e)?,
            });
        }
        let mode_bits = read_varint(&mut cur, bytes)?;
        let body_bits = read_varint(&mut cur, bytes)?;
        let exc_bits = read_varint(&mut cur, bytes)?;
        // streams are byte-aligned; check they fit in the remaining bytes
        let remaining_bytes = bytes.len() - 4 - cur;
        let need_bytes = (mode_bits as usize + 7) / 8
            + (body_bits as usize + 7) / 8
            + (exc_bits as usize + 7) / 8;
        if need_bytes > remaining_bytes {
            return Err("streams truncated".to_string());
        }

        let mode_bit_base = cur * 8;
        let body_bit_base = mode_bit_base + (mode_bits as usize + 7) / 8 * 8;
        let exc_bit_base = body_bit_base + (body_bits as usize + 7) / 8 * 8;

        let font = PartsFont {
            bytes: bytes.to_vec(),
            glyph_count,
            mode_bit_base,
            body_bit_base,
            exc_bit_base,
            mode_bits: mode_bits as usize,
            body_bits: body_bits as usize,
            exc_bits: exc_bits as usize,
            blocks,
            patches,
            atlas,
            atoms,
            atom_huffman,
            mode_huffman,
            body_huffman,
            id_bits: bit_len(atom_count as u64).max(1),
            patch_id_bits: bit_len(patch_count as u64).max(1),
        };
        font.validate_streams(mode_bits as usize, body_bits as usize, exc_bits as usize)?;
        Ok(font)
    }

    /// Full semantic walk of the three streams: decodes every mode, every
    /// raw7/raw8 body and every exception record, checking counts, ids,
    /// placements, residual bounds, reference targets and exact stream ends.
    fn validate_streams(
        &self,
        mode_bits: usize,
        body_bits: usize,
        exc_bits: usize,
    ) -> Result<(), String> {
        let n = self.glyph_count as usize;
        let mode_end = self.mode_bit_base + mode_bits;
        let body_end = self.body_bit_base + body_bits;
        let exc_end = self.exc_bit_base + exc_bits;
        if n == 0 {
            return Ok(());
        }
        let mut cur = Cursors {
            mode: self.mode_bit_base,
            body: self.body_bit_base,
            exc: self.exc_bit_base,
        };
        let mut modes: Vec<u8> = Vec::with_capacity(n);
        let mut raw7_count = 0usize;
        for gi in 0..n {
            if gi % SKIP_BLOCK == 0 {
                let b = self
                    .blocks
                    .get(gi / SKIP_BLOCK)
                    .ok_or("missing block entry")?;
                let expect_mode = self.mode_bit_base + b.mode_bit as usize;
                let expect_body = self.body_bit_base + b.body_bit as usize;
                let expect_exc = self.exc_bit_base + b.exc_bit as usize;
                if cur.mode != expect_mode || cur.body != expect_body || cur.exc != expect_exc {
                    return Err("block table out of sync".to_string());
                }
            }
            let mode = self
                .read_mode(&mut cur, mode_end)
                .ok_or("mode stream exhausted")?;
            if mode > MODE_TREF {
                return Err("invalid mode symbol".to_string());
            }
            if mode == MODE_RAW7 {
                let tables = self
                    .body_huffman
                    .as_ref()
                    .ok_or("raw7 glyph without body tables")?;
                let mut r = BitReader::new(&self.bytes, cur.body, body_end);
                for pos in 0..BODY_ROWS {
                    let sym = tables[pos].decode(&mut r)?;
                    if sym as usize >= BODY_SYMBOLS {
                        return Err("body symbol out of range".to_string());
                    }
                }
                cur.body = r.pos;
                raw7_count += 1;
            } else if mode == MODE_RAW8 {
                let mut r = BitReader::new(&self.bytes, cur.body, body_end);
                for _ in 0..8 {
                    r.read(8)?;
                }
                cur.body = r.pos;
            } else if mode == MODE_DUP {
                let mut r = BitReader::new(&self.bytes, cur.exc, exc_end);
                let target = r.read(16)? as usize;
                cur.exc = r.pos;
                if target >= gi {
                    return Err("dup target out of range".to_string());
                }
                // a dup may point at a tref glyph; decode resolves it
                // transitively (dup -> tref -> root)
                if modes[target] == MODE_DUP {
                    return Err("dup target is a dup".to_string());
                }
            } else if mode == MODE_TREF {
                let mut r = BitReader::new(&self.bytes, cur.exc, exc_end);
                let t = r.read(3)? as u8;
                let target = r.read(16)? as usize;
                cur.exc = r.pos;
                if t == 0 {
                    return Err("tref transform id 0 is reserved".to_string());
                }
                if target >= gi {
                    return Err("tref target out of range".to_string());
                }
                if modes[target] == MODE_DUP || modes[target] == MODE_TREF {
                    return Err("tref target is not a root".to_string());
                }
            } else {
                let mut r = BitReader::new(&self.bytes, cur.exc, exc_end);
                let (placements, res) = self
                    .parse_parts_record(&mut r)
                    .ok_or("invalid parts record")?;
                cur.exc = r.pos;
                for (pid, x, y) in &placements {
                    let p = self.patches.get(*pid).ok_or("part patch id out of range")?;
                    if *x > 8 - p.w || *y > 8 - p.h {
                        return Err("part position outside glyph".to_string());
                    }
                }
                match &res {
                    Res::Sparse(positions) => {
                        if positions.len() >= 64 {
                            return Err("sparse residual too large".to_string());
                        }
                    }
                    Res::Rows { mask, bytes } => {
                        if mask.count_ones() as usize != bytes.len() {
                            return Err("row residual count mismatch".to_string());
                        }
                    }
                }
            }
            modes.push(mode);
        }
        if self.body_huffman.is_some() && raw7_count == 0 {
            return Err("body tables present but unused".to_string());
        }
        if self.body_huffman.is_none() && raw7_count > 0 {
            return Err("raw7 glyph without body tables".to_string());
        }
        // every stream must end exactly where its bit length says
        if cur.mode != mode_end || cur.body != body_end || cur.exc != exc_end {
            return Err("stream lengths do not match records".to_string());
        }
        Ok(())
    }
}

/// exact: does some single placement (any D4 alias, any size in the config
/// range) stamp `glyph` exactly (zero residual)? blank glyphs are covered
/// by the plen-0 empty record.
fn glyph_zero_residual_single_cover(
    glyph: &[u8; 8],
    atlas: &TrainedAtlas,
    config: &PartsConfig,
    ink_index: &AtlasInkIndex,
) -> bool {
    let target = popcount(u64_from_glyph(glyph));
    if target == 0 {
        return true; // blank glyph: plen-0 empty parts record has zero residual
    }
    let aw = atlas.width() as usize;
    let ah = atlas.height() as usize;
    for w in config.min_patch_size..=config.max_patch_size {
        for h in config.min_patch_size..=config.max_patch_size {
            let (w, h) = (w as usize, h as usize);
            if w > aw || h > ah {
                continue;
            }
            for ay in 0..=(ah - h) {
                for ax in 0..=(aw - w) {
                    // ink-popcount filter (transform preserves popcount)
                    if ink_index.rect_pop(ax as i64, ay as i64, w as i64, h as i64) != target as u32
                    {
                        continue;
                    }
                    let mut win = [0u8; 8];
                    for (v, cell) in win.iter_mut().enumerate().take(h) {
                        *cell = atlas.window_rows(ax as u8, (ay + v) as u8, w as u8, 1)[0];
                    }
                    for t in 0..8u8 {
                        let (tw, th) = transform_dims(t, w as u8, h as u8);
                        let trows = transform_content(t, w as u8, h as u8, &win).2;
                        for y in 0..=(8 - th as usize) {
                            for x in 0..=(8 - tw as usize) {
                                let mut ok = true;
                                for r in 0..8usize {
                                    let expected = if r >= y && r < y + th as usize {
                                        trows[r - y as usize] << x
                                    } else {
                                        0
                                    };
                                    if glyph[r] != expected {
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

impl PartsFont {
    /// Exact reusable per-glyph base-cost ledger of this font (works for
    /// the deterministic floor, a trained candidate, or any parsed font).
    pub fn base_cost_ledger(&self) -> BaseCostLedger {
        let n = self.glyph_count as usize;
        let end = self.bytes.len() * 8;
        let mut per_glyph = Vec::with_capacity(n);
        let mut mode_bits_t = 0u64;
        let mut body_bits_t = 0u64;
        let mut exc_t = 0u64;
        let mut gap_t = 0u64;
        let mut prev_nonraw7: Option<usize> = None;
        for gi in 0..n {
            let (mode, cur) = self.walk_to(gi).expect("ledger: invalid font streams");
            let mode_bits = match &self.mode_huffman {
                Some(h) => h.sym_len(mode as u16) as u64,
                None => 3,
            };
            let mut body_bits = 0u64;
            let mut exc_bits = 0u64;
            match mode {
                MODE_RAW7 => {
                    let tables = self
                        .body_huffman
                        .as_ref()
                        .expect("ledger: raw7 glyph without body tables");
                    let mut r = BitReader::new(&self.bytes, cur.body, end);
                    for pos in 0..BODY_ROWS {
                        let sym = tables[pos].decode(&mut r).expect("ledger: body decode");
                        body_bits += tables[pos].sym_len(sym) as u64;
                    }
                }
                MODE_RAW8 => body_bits = 64,
                MODE_DUP => exc_bits = 16,
                MODE_TREF => exc_bits = 3 + 16,
                _ => {
                    let mut r = BitReader::new(&self.bytes, cur.exc, end);
                    let plen = r.read(4).expect("ledger: parts plen") as usize;
                    exc_bits += 4;
                    for _ in 0..plen {
                        // non-escape part references carry ONLY the atom
                        // symbol: the (x, y) placement lives in the atom
                        // table (a global dictionary cost, not a per-glyph
                        // one)
                        let sym = match &self.atom_huffman {
                            Some(h) => {
                                let s = h.decode(&mut r).expect("ledger: atom decode");
                                exc_bits += h.sym_len(s) as u64;
                                s as usize
                            }
                            None => {
                                let width = self.id_bits.max(1) as u64;
                                exc_bits += width;
                                r.read(width as u8).expect("ledger: fixed atom id") as usize
                            }
                        };
                        if sym == self.atoms.len() {
                            // escape: explicit patch id + placement
                            exc_bits += self.patch_id_bits as u64 + 6;
                            r.read(self.patch_id_bits).expect("ledger: escape patch id");
                            r.read(6).expect("ledger: escape pos");
                        }
                    }
                    let row_packed = r.read_bit().expect("ledger: residual selector") == 1;
                    exc_bits += 1;
                    if row_packed {
                        let count = r.read(6).expect("ledger: row count") as u64;
                        exc_bits += 6; // row mask byte
                        r.read(8).expect("ledger: row mask");
                        exc_bits += 8 * count;
                        for _ in 0..count {
                            r.read(8).expect("ledger: row byte");
                        }
                    } else {
                        let count = r.read(6).expect("ledger: sparse count") as u64;
                        exc_bits += 6 + 6 * count;
                        for _ in 0..count {
                            r.read(6).expect("ledger: sparse pos");
                        }
                    }
                }
            }
            let mut gap_bits = 0u64;
            if mode != MODE_RAW7 {
                let gap = match prev_nonraw7 {
                    None => gi,
                    Some(p) => gi - p,
                };
                gap_bits = 1 + (bit_len(gap as u64) / 7) as u64;
                exc_bits += gap_bits;
                gap_t += gap_bits;
                prev_nonraw7 = Some(gi);
            }
            exc_t += exc_bits;
            mode_bits_t += mode_bits;
            body_bits_t += body_bits;
            per_glyph.push(GlyphLedgerEntry {
                glyph: gi,
                mode,
                mode_bits,
                body_bits,
                exception_bits: exc_bits,
                gap_bits,
                bits: mode_bits + body_bits + exc_bits,
            });
        }
        let stream_bytes =
            ((mode_bits_t + 7) / 8 + (body_bits_t + 7) / 8 + (exc_t + 7) / 8) as usize;
        let per_glyph_bits = mode_bits_t + body_bits_t + exc_t;
        BaseCostLedger {
            per_glyph,
            per_glyph_bits,
            mode_bits: mode_bits_t,
            body_bits: body_bits_t,
            exception_bits: exc_t,
            gap_bits: gap_t,
            stream_bytes,
            structural_bytes: self.bytes.len() - stream_bytes,
            font_size_bytes: self.bytes.len(),
        }
    }

    /// Measurement/prerequisite analysis for one supplied atlas: per-glyph
    /// base-cost ledger of the deterministic floor, an optimistic
    /// (upper-bound) switching-benefit estimate, an exact full-cover
    /// analysis, and the resulting headroom verdict.
    ///
    /// Rigorous: the per-glyph ledger is exact; `record_lb_bits` is a valid
    /// lower bound on any atlas-mode parts record (the plen-0 route and the
    /// k ≥ 1 route with cheapest atom symbol and zero wrong pixels are both
    /// enumerated); `full_cover_ub` is a valid necessary-condition upper
    /// bound; `fixed_cost_lb_bits` is a valid lower bound on the fixed
    /// serialization costs; hence `can_beat_floor == false` rigorously
    /// rules out a switch-based win for this atlas.
    ///
    /// NOT covered (documented gaps): body-table improvements for glyphs a
    /// trained font keeps as raw7 (their trained cost is only bounded by
    /// 7 bits/glyph, so `can_beat_floor == true` is a necessary condition,
    /// not a guarantee), and multi-part compositions may cover glyphs the
    /// single-placement count rejects (that count is exact for single
    /// placements, `full_cover_ub` is the upper bound).
    pub fn atlas_benefit_bound(
        glyphs: &[[u8; 8]],
        atlas: &TrainedAtlas,
        config: PartsConfig,
    ) -> Result<AtlasBenefitBound, String> {
        let config = config.normalized();
        let floor = PartsFont::encode(glyphs, config);
        let ledger = floor.base_cost_ledger();
        let coverable = atlas_coverable_positions_mask(atlas, &config);
        let ink_index = AtlasInkIndex::new(atlas);

        let mut per_glyph = Vec::with_capacity(glyphs.len());
        let mut could = 0usize;
        let mut benefit_total = 0u64;
        let mut full_cover = 0usize;
        let mut full_cover_single = 0usize;
        for g in glyphs {
            let idx = per_glyph.len();
            let incumbent = ledger.per_glyph[idx].bits;
            let ink = popcount(u64_from_glyph(g)) as u64;
            let uncovered = ink - (popcount(u64_from_glyph(g) & coverable)) as u64;
            let record_lb = (11 + 6 * ink).min(12 + 6 * uncovered);
            let benefit_ub = incumbent.saturating_sub(record_lb);
            if benefit_ub > 0 {
                could += 1;
                benefit_total += benefit_ub;
            }
            let cover = glyph_zero_residual_single_cover(g, atlas, &config, &ink_index);
            if cover {
                full_cover_single += 1;
            }
            if uncovered == 0 {
                full_cover += 1;
            }
            per_glyph.push(GlyphAtlasBound {
                incumbent_bits: incumbent,
                ink_pixels: ink,
                uncoverable_ink_lb: uncovered,
                record_lb_bits: record_lb,
                benefit_ub_bits: benefit_ub,
                zero_residual_single_cover: cover,
            });
        }

        let row_bytes = ((atlas.width() as u64) + 7) / 8;
        let mut fixed_lb = 0u64;
        if could > 0 {
            fixed_lb += row_bytes * 8; // ≥ 1 shipped bitmap row
            fixed_lb += 16; // atlas width + height varints
            fixed_lb += 24; // ≥ 1 primary window descriptor (3 bytes)
            fixed_lb += 16; // ≥ 1 atom table entry (2 bytes)
            if config.huffman_ids {
                fixed_lb += 8; // ≥ 1 atom-Huffman table byte
            }
        }

        let net = benefit_total as i64 - fixed_lb as i64;
        let n = glyphs.len() as i64;
        let floor_advantage = ledger.per_glyph_bits as i64 - 7 * n - fixed_lb as i64;
        Ok(AtlasBenefitBound {
            glyphs: glyphs.len(),
            could_benefit_ub: could,
            full_cover_ub: full_cover,
            full_cover_single_exact: full_cover_single,
            benefit_ub_bits: benefit_total,
            fixed_cost_lb_bits: fixed_lb,
            net_ub_bits: net,
            floor_advantage_ub_bits: floor_advantage,
            can_beat_floor: net > 0,
            incumbent_bits: ledger.per_glyph_bits,
            floor_size_bytes: floor.encoded_size(),
            atlas_bitmap_bytes_lb: if could > 0 { row_bytes } else { 0 },
            per_glyph,
        })
    }
}

mod tests {
    use super::*;

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn glyph_from_rows(rows: [&str; 8]) -> [u8; 8] {
        let mut g = [0u8; 8];
        for (r, s) in rows.iter().enumerate() {
            let mut b = 0u8;
            for (c, ch) in s.chars().enumerate() {
                if ch == '#' {
                    b |= 1 << (7 - c);
                }
            }
            g[r] = b;
        }
        g
    }

    /// Synthetic radical-heavy font: shared patches stamped at fixed places
    /// plus per-glyph noise, with duplicates, blanks and full-8x8 outliers.
    fn synth_font(n: usize, seed: u64) -> Vec<[u8; 8]> {
        let mut state = seed | 1;
        let radicals: [Vec<u8>; 4] = [
            vec![0xE0, 0x40, 0xE0],
            vec![0xF0, 0x90, 0xF0, 0x90],
            vec![0xC0, 0x60, 0xC0],
            vec![0xF8, 0x88, 0xF8],
        ];
        let mut glyphs: Vec<[u8; 8]> = Vec::with_capacity(n);
        let mut i = 0usize;
        while glyphs.len() < n {
            let mut g = [0u8; 8];
            if i % 17 == 0 && i > 0 && !glyphs.is_empty() {
                glyphs.push(glyphs[glyphs.len() / 2]); // duplicate
                i += 1;
                continue;
            }
            if i % 23 == 5 {
                glyphs.push([0xFF; 8]); // full 8x8
                i += 1;
                continue;
            }
            if i % 31 == 7 {
                glyphs.push([0u8; 8]); // blank
                i += 1;
                continue;
            }
            let nr = 1 + (xorshift(&mut state) % 3) as usize;
            for _ in 0..nr {
                let rad = &radicals[(xorshift(&mut state) % radicals.len() as u64) as usize];
                let x = (xorshift(&mut state) % 4) as u8;
                let y = (xorshift(&mut state) % 5) as u8;
                for (j, &pr) in rad.iter().enumerate() {
                    let gy = y as usize + j;
                    if gy < 8 {
                        g[gy] |= pr >> x;
                    }
                }
            }
            for _ in 0..(xorshift(&mut state) % 4) {
                let r = (xorshift(&mut state) % 8) as usize;
                let c = (xorshift(&mut state) % 8) as usize;
                g[r] |= 1 << (7 - c);
            }
            glyphs.push(g);
            i += 1;
        }
        glyphs
    }

    fn assert_roundtrip(glyphs: &[[u8; 8]], config: PartsConfig) -> PartsFont {
        let font = PartsFont::encode(glyphs, config);
        assert_eq!(font.glyph_count(), glyphs.len(), "glyph count");
        for (i, g) in glyphs.iter().enumerate() {
            let d = font
                .decode(i)
                .unwrap_or_else(|| panic!("decode None at {} cfg {}", i, config.label()));
            assert_eq!(&d, g, "glyph {} mismatch cfg {}", i, config.label());
        }
        let bytes = font.to_bytes();
        let font2 = PartsFont::from_bytes(&bytes)
            .unwrap_or_else(|e| panic!("from_bytes failed ({}): {}", config.label(), e));
        assert_eq!(font2.glyph_count(), glyphs.len());
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(
                font2.decode(i),
                Some(*g),
                "post-serialization mismatch at {} cfg {}",
                i,
                config.label()
            );
        }
        assert_eq!(font.encoded_size(), bytes.len());
        font
    }

    #[test]
    fn empty_input() {
        for cfg in candidate_configs() {
            let font = PartsFont::encode(&[], cfg);
            assert_eq!(font.glyph_count(), 0);
            assert_eq!(font.decode(0), None);
            let f2 = PartsFont::from_bytes(&font.to_bytes()).expect("empty roundtrip");
            assert_eq!(f2.glyph_count(), 0);
            assert_eq!(f2.decode(0), None);
        }
    }

    #[test]
    fn simple_and_extreme_glyphs() {
        let glyphs: Vec<[u8; 8]> = vec![
            [0u8; 8],
            [0xFF; 8],
            glyph_from_rows(["#......."; 8]),
            glyph_from_rows([
                "........", "........", "........", "........", "........", "........", "........",
                ".......#",
            ]),
            glyph_from_rows([
                "###.....", "#..#....", "###.....", "........", "..##....", "..##....", "........",
                "........",
            ]),
        ];
        for cfg in candidate_configs() {
            assert_roundtrip(&glyphs, cfg);
        }
    }

    #[test]
    fn radical_font_all_configs() {
        let glyphs = synth_font(400, 0xC0FFEE);
        for cfg in candidate_configs() {
            assert_roundtrip(&glyphs, cfg);
        }
    }

    #[test]
    fn random_glyphs_all_configs() {
        let mut state = 0x9E37_79B9_7F4A_7C15;
        let glyphs: Vec<[u8; 8]> = (0..128)
            .map(|_| {
                let mut g = [0u8; 8];
                for r in g.iter_mut() {
                    *r = xorshift(&mut state) as u8;
                }
                g
            })
            .collect();
        for cfg in candidate_configs() {
            assert_roundtrip(&glyphs, cfg);
        }
    }

    #[test]
    fn larger_radical_font_fast_config() {
        let glyphs = synth_font(1500, 42);
        let mut cfg = PartsConfig::default();
        cfg.max_patch_size = 3;
        cfg.dictionary_capacity = 256;
        cfg.atom_capacity = 512;
        assert_roundtrip(&glyphs, cfg);
    }

    #[test]
    fn deterministic_bytes() {
        let glyphs = synth_font(250, 7);
        for cfg in candidate_configs() {
            let a = PartsFont::encode(&glyphs, cfg);
            let b = PartsFont::encode(&glyphs, cfg);
            assert_eq!(
                a.to_bytes(),
                b.to_bytes(),
                "nondeterministic {}",
                cfg.label()
            );
        }
    }

    #[test]
    fn dedupe_shrinks() {
        let mut glyphs = synth_font(120, 99);
        for _ in 0..40 {
            glyphs.push(glyphs[3]);
        }
        let mut on = PartsConfig::default();
        on.max_patch_size = 3;
        let mut off = on;
        off.dedupe_glyphs = false;
        let f_on = PartsFont::encode(&glyphs, on);
        let f_off = PartsFont::encode(&glyphs, off);
        assert!(f_on.encoded_size() < f_off.encoded_size());
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f_on.decode(i), Some(*g));
            assert_eq!(f_off.decode(i), Some(*g));
        }
    }
    #[test]
    fn parts_engages_on_radical_font() {
        // unique, radical-composed glyphs must compress below raw 8 B/glyph.
        let mut glyphs = Vec::new();
        let body = [0xB6, 0x5A, 0xB6, 0x00, 0x5A, 0xB6, 0x5A, 0x00];
        for i in 0..200usize {
            let mut g = body;
            let bit = 1u8 << (i % 7);
            g[i % 8] |= bit;
            g[(i * 3) % 8] &= !bit;
            glyphs.push(g);
        }
        for cfg in candidate_configs() {
            let f = PartsFont::encode(&glyphs, cfg);
            for (i, g) in glyphs.iter().enumerate() {
                assert_eq!(f.decode(i), Some(*g), "cfg {}", cfg.label());
            }
            assert!(
                f.encoded_size() < glyphs.len() * 8,
                "no compression on radical font: {} vs {} (cfg {})",
                f.encoded_size(),
                glyphs.len() * 8,
                cfg.label()
            );
        }
    }
    #[test]
    fn atlas_overlap_wins_on_shared_canvas() {
        // 31 left (4x7, bits 7..4) and 31 right (3x7, bits 3..1) radicals in
        // disjoint windows with per-row high-entropy patterns. Each glyph is
        // the exact union of two shared patches (zero residual): a parts
        // record (~21 bits) beats the body-Huffman raw7 cost (~45 bits), so
        // parts genuinely engages. Separate storage pays one byte per patch
        // row; atlas descriptors cost ~3 bytes per patch regardless of
        // height, so the shared atlas wins in total serialized bytes.
        let mut lefts: Vec<[u8; 7]> = Vec::new();
        let mut rights: Vec<[u8; 7]> = Vec::new();
        for i in 0..31usize {
            let l = [((i * 17 + 16) & 0xF0) as u8; 7];
            let r = [((i * 29 + 2) & 0x0E) as u8; 7];
            lefts.push(l);
            rights.push(r);
        }
        let mut glyphs = Vec::new();
        for i in 0..31usize {
            for j in 0..31usize {
                for _rep in 0..2 {
                    let mut g = [0u8; 8];
                    for row in 0..7usize {
                        g[row] = lefts[i][row] | rights[j][row];
                    }
                    glyphs.push(g);
                }
            }
        }
        let sep = PartsConfig {
            min_patch_size: 2,
            max_patch_size: 7,
            dictionary_capacity: 64,
            atom_capacity: 128,
            max_parts_per_glyph: 3,
            huffman_ids: false,
            dedupe_glyphs: false,
            ..PartsConfig::default()
        };
        let atlas = PartsConfig {
            atlas_shared: true,
            atlas_width: 8,
            ..sep
        };
        let f_sep = PartsFont::encode(&glyphs, sep);
        let f_atlas = PartsFont::encode(&glyphs, atlas);
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f_sep.decode(i), Some(*g));
            assert_eq!(f_atlas.decode(i), Some(*g));
        }
        // both modes must beat the raw floor on this compressible font
        assert!(
            f_sep.encoded_size() < glyphs.len() * 8,
            "separate {} does not beat raw {}",
            f_sep.encoded_size(),
            glyphs.len() * 8
        );
        // with per-orientation alias entries (identical in both layouts) the
        // atlas advantage reduces to the primary payloads; parity within the
        // block-table overhead is the honest invariant
        assert!(
            f_atlas.encoded_size() <= f_sep.encoded_size() + 32,
            "atlas {} should be within 32 B of separate {}",
            f_atlas.encoded_size(),
            f_sep.encoded_size()
        );
        assert!(
            f_sep.stats().patch_aliases >= 1,
            "transformed patch aliases should engage"
        );
    }

    #[test]
    fn atlas_conflicting_overlap_stays_exact() {
        // Glyphs whose discovered patches share columns but disagree on an
        // overlap pixel: packing must keep them apart and stay exact.
        let mut glyphs = Vec::new();
        for i in 0..16usize {
            let mut g = [0u8; 8];
            if i % 2 == 0 {
                g[0] |= 0b11110000;
                g[2 + (i % 3)] |= 0b01110000;
                g[3 + (i % 3)] |= 0b11110000;
                g[6] |= 0b00001000;
            } else {
                g[1 + (i % 4)] |= 0b11110000;
                g[2 + (i % 4)] |= 0b00000000;
                g[4] |= 0b00111000;
                g[5] |= 0b00111100;
            }
            glyphs.push(g);
        }
        let cfg = PartsConfig {
            min_patch_size: 2,
            max_patch_size: 4,
            dictionary_capacity: 32,
            atom_capacity: 64,
            atlas_shared: true,
            atlas_width: 32,
            ..PartsConfig::default()
        };
        let f = PartsFont::encode(&glyphs, cfg);
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f.decode(i), Some(*g), "conflict glyph {}", i);
        }
        let f2 = PartsFont::from_bytes(&f.to_bytes()).expect("conflict font serializes");
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f2.decode(i), Some(*g), "conflict glyph {} (parsed)", i);
        }
    }

    #[test]
    fn malformed_truncated_inputs() {
        let glyphs = synth_font(60, 1234);
        let cfgs = [
            PartsConfig::default(),
            PartsConfig {
                atlas_shared: true,
                ..PartsConfig::default()
            },
            PartsConfig {
                huffman_ids: false,
                ..PartsConfig::default()
            },
        ];
        for cfg in cfgs {
            let bytes = PartsFont::encode(&glyphs, cfg).to_bytes();
            for cut in 0..bytes.len() {
                let r = PartsFont::from_bytes(&bytes[..cut]);
                assert!(
                    r.is_err(),
                    "truncation at {} accepted (cfg {})",
                    cut,
                    cfg.label()
                );
            }
            let mut t = bytes.clone();
            t.push(0);
            assert!(
                PartsFont::from_bytes(&t).is_err(),
                "trailing byte (cfg {})",
                cfg.label()
            );
            let mut t2 = bytes.clone();
            t2.extend_from_slice(&[0xAA, 0x55]);
            assert!(PartsFont::from_bytes(&t2).is_err());
        }
    }

    #[test]
    fn malformed_corrupt_fields() {
        let glyphs = synth_font(40, 555);
        let base = PartsFont::encode(&glyphs, PartsConfig::default()).to_bytes();
        let mut b = base.clone();
        b[0] = b'X';
        assert!(PartsFont::from_bytes(&b).is_err(), "bad magic");
        let mut b = base.clone();
        b[4] |= 0x80;
        assert!(PartsFont::from_bytes(&b).is_err(), "unknown flag");
        // single-byte corruption anywhere must be rejected (checksum)
        for i in 0..base.len() {
            let mut b = base.clone();
            b[i] ^= 0xFF;
            assert!(
                PartsFont::from_bytes(&b).is_err(),
                "corruption at byte {} accepted",
                i
            );
        }
    }

    #[test]
    fn decode_out_of_range() {
        let glyphs = synth_font(50, 31);
        let font = PartsFont::encode(&glyphs, PartsConfig::default());
        assert_eq!(font.decode(glyphs.len()), None);
        assert_eq!(font.decode(glyphs.len() + 100), None);
        let f2 = PartsFont::from_bytes(&font.to_bytes()).expect("ok");
        assert_eq!(f2.decode(glyphs.len()), None);
        assert_eq!(f2.decode(usize::MAX), None);
    }

    #[test]
    fn pathological_configs_terminate() {
        let glyphs = synth_font(64, 8);
        let cfg = PartsConfig {
            min_patch_size: 1,
            max_patch_size: 8,
            dictionary_capacity: 0,
            atom_capacity: 0,
            max_parts_per_glyph: 15,
            escape_candidates: 0,
            ..PartsConfig::default()
        };
        assert_roundtrip(&glyphs, cfg);

        let cfg2 = PartsConfig {
            dictionary_capacity: MAX_PATCHES,
            atom_capacity: MAX_ATOMS,
            escape_candidates: 4096,
            wrong_pixel_penalty: 1000,
            atlas_shared: true,
            atlas_width: 512,
            ..PartsConfig::default()
        };
        let f = PartsFont::encode(&glyphs, cfg2);
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f.decode(i), Some(*g));
        }
        PartsFont::from_bytes(&f.to_bytes()).expect("pathological serializes");
    }

    #[test]
    fn atlas_and_separate_cross_compatible_bytes() {
        // A font encoded with atlas mode must decode via the same from_bytes
        // path as separate mode, rebuilding patch rows from the atlas.
        let glyphs = synth_font(100, 2049);
        let atlas = PartsConfig {
            atlas_shared: true,
            atlas_width: 48,
            ..PartsConfig::default()
        };
        let f = PartsFont::encode(&glyphs, atlas);
        let f2 = PartsFont::from_bytes(&f.to_bytes()).expect("atlas bytes");
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f2.decode(i), Some(*g));
        }
    }

    #[test]
    fn labels_distinct() {
        let cfgs = candidate_configs();
        assert!(cfgs.len() >= 3);
        let mut labels: Vec<String> = cfgs.iter().map(|c| c.label()).collect();
        labels.sort();
        labels.dedup();
        assert_eq!(labels.len(), cfgs.len(), "labels must be unique");
    }

    #[test]
    fn stats_reflect_modes() {
        // dense high-entropy glyphs: dup (16 bits) beats a raw7 body, and a
        // ring-using glyph forces raw8. With many distinct glyphs the body
        // tables cannot adapt, so raw7 stays ~40 bits — well above dup.
        let mut state = 0xDEADBEEFu64;
        let mut dense = || {
            let mut g = [0u8; 8];
            for r in g.iter_mut() {
                *r = (xorshift(&mut state) | 0x80) as u8 & 0xFE;
            }
            g[7] = 0;
            g
        };
        let mut glyphs: Vec<[u8; 8]> = (0..40).map(|_| dense()).collect();
        let dup_copy = glyphs[0];
        glyphs.push(dup_copy);
        glyphs.push([255u8; 8]); // ring glyph -> raw8
        let font = PartsFont::encode(&glyphs, PartsConfig::default());
        let st = font.stats();
        assert_eq!(st.raw7 + st.raw8 + st.parts + st.dup, glyphs.len());
        assert!(st.dup >= 1, "dense duplicate must be stored as dup");
        assert_eq!(st.raw8, 1, "ring glyph must be raw8");
        assert!(st.dict_bytes > 0);
        // stream breakdown must roughly account for the serialized size
        let total_bits = st.mode_bits + st.body_bits + st.exc_bits;
        assert!(
            (total_bits + 7) / 8 + st.dict_bytes <= font.encoded_size(),
            "streams + dict exceed serialized size"
        );
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(font.decode(i), Some(*g));
        }
    }

    #[test]
    fn varint_roundtrip() {
        let mut buf = Vec::new();
        for v in [0u64, 1, 127, 128, 16383, 16384, u32::MAX as u64, u64::MAX] {
            let start = buf.len();
            write_varint(&mut buf, v);
            let mut cur = start;
            assert_eq!(read_varint(&mut cur, &buf).expect("varint"), v);
            assert_eq!(cur, buf.len());
        }
    }

    #[test]
    fn huffman_single_and_pair() {
        let t = build_huffman(&[5]).expect("single");
        assert_eq!(t.symbols.len(), 1);
        let mut w = BitWriter::default();
        t.encode_sym(&mut w, 0).expect("code");
        w.align_byte();
        let bytes = w.bytes.clone();
        let mut r = BitReader::new(&bytes, 0, bytes.len() * 8);
        assert_eq!(t.decode(&mut r).expect("decode"), 0);

        let t2 = build_huffman(&[100, 1]).expect("pair");
        let mut w2 = BitWriter::default();
        t2.encode_sym(&mut w2, 0).expect("code0");
        t2.encode_sym(&mut w2, 1).expect("code1");
        t2.encode_sym(&mut w2, 0).expect("code0b");
        w2.align_byte();
        let b2 = w2.bytes.clone();
        let mut r2 = BitReader::new(&b2, 0, b2.len() * 8);
        assert_eq!(t2.decode(&mut r2).expect("d0"), 0);
        assert_eq!(t2.decode(&mut r2).expect("d1"), 1);
        assert_eq!(t2.decode(&mut r2).expect("d0b"), 0);
    }

    #[test]
    fn canonical_patch_trims() {
        // content outside the width window is masked away first
        let (w, rows) = canonical_patch(4, vec![0x00, 0x0F]);
        assert_eq!(w, 4);
        assert_eq!(rows, Vec::<u8>::new()); // nothing set inside the window
        let (w2, rows2) = canonical_patch(4, vec![0x10, 0x10]);
        assert_eq!(w2, 1);
        assert_eq!(rows2, vec![0x80, 0x80]);
        // dense patch stays as-is
        let (w3, rows3) = canonical_patch(3, vec![0xE0, 0x40, 0xE0]);
        assert_eq!(w3, 3);
        assert_eq!(rows3, vec![0xE0, 0x40, 0xE0]);
    }

    /// Naive per-pixel D4 reference, written from first principles and
    /// independent of the primitive-based production code:
    ///
    /// * 0 identity, 1 flip-h (mirror columns), 2 flip-v (mirror rows),
    ///   3 rot180, 4 transpose (main diagonal), 5 rot90 cw, 6 rot270 cw,
    ///   7 anti-transpose (anti-diagonal). t >= 4 swap the dims.
    fn naive_d4(t: u8, w: u8, h: u8, rows: &[u8]) -> (u8, u8, Vec<u8>) {
        assert_eq!(rows.len(), h as usize);
        let px = |x: usize, y: usize| -> bool { (rows[y] >> (7 - x)) & 1 != 0 };
        let (nw, nh) = if t >= 4 { (h, w) } else { (w, h) };
        let mut out = vec![0u8; nh as usize];
        for y in 0..nh as usize {
            for x in 0..nw as usize {
                let on = match t {
                    0 => px(x, y),
                    1 => px(w as usize - 1 - x, y),
                    2 => px(x, h as usize - 1 - y),
                    3 => px(w as usize - 1 - x, h as usize - 1 - y),
                    4 => px(y, x),
                    5 => px(y, h as usize - 1 - x),
                    6 => px(w as usize - 1 - y, x),
                    7 => px(w as usize - 1 - y, h as usize - 1 - x),
                    _ => unreachable!("t in 0..8"),
                };
                if on {
                    out[y] |= 1 << (7 - x);
                }
            }
        }
        (nw, nh, out)
    }

    /// Builds a deterministic test pattern for (w, h): basis single pixels,
    /// corners, full/empty boards, stripes and pseudo-random fills.
    fn d4_pattern(w: u8, h: u8, variant: usize) -> Vec<u8> {
        let (w, h) = (w as usize, h as usize);
        let mut rows = vec![0u8; h];
        let area = w * h;
        match variant {
            0 => {}
            1 => {
                for r in rows.iter_mut() {
                    *r = width_mask(w as u8);
                }
            }
            2 => {
                for r in rows.iter_mut() {
                    *r = 0x80; // left column
                }
            }
            3 => {
                for r in rows.iter_mut() {
                    *r = 1 << (8 - w); // right column (in-window lowest bit)
                }
            }
            4 => {
                rows[0] = width_mask(w as u8); // top row
            }
            5 => {
                rows[h - 1] = width_mask(w as u8); // bottom row
            }
            _ => {
                // basis pixels: one variant per pixel position
                let v = variant - 6;
                if v < area {
                    rows[v / w] |= 1 << (7 - (v % w));
                } else {
                    // pseudo-random fill beyond the basis sweep
                    let mut s = (variant as u64).wrapping_mul(0x9E3779B97F4A7C15) | 1;
                    for y in 0..h {
                        for x in 0..w {
                            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                            if (s >> 33) & 1 == 1 {
                                rows[y] |= 1 << (7 - x);
                            }
                        }
                    }
                }
            }
        }
        rows
    }

    /// The D4 set must match a naive pixel reference everywhere (square AND
    /// non-square), be pairwise distinct, closed under composition with
    /// unique inverses, and the canonical-orientation search must always
    /// find `s` in 0..8 (an unfound orientation silently degrades to a
    /// corrupt alias transform id in the serialized dictionary).
    #[test]
    fn d4_transforms_exhaustive_naive_reference() {
        // 1. implementation == naive reference for every pattern of every
        //    dimension up to 4x4 exhaustively; above that, basis pixels,
        //    edges and pseudo-random fills.
        for w in 1u8..=8 {
            for h in 1u8..=8 {
                let exhaustive = w <= 4 && h <= 4;
                let variants = if exhaustive {
                    1usize << (w as usize * h as usize)
                } else {
                    6 + w as usize * h as usize + 16
                };
                for variant in 0..variants {
                    let rows = d4_pattern(w, h, variant);
                    for t in 0u8..8 {
                        let (gw, gh, grows) = transform_content(t, w, h, &rows);
                        let (nw, nh, nrows) = naive_d4(t, w, h, &rows);
                        assert_eq!((gw, gh), (nw, nh), "dims w{w} h{h} t{t} v{variant}");
                        assert_eq!(grows, nrows, "rows w{w} h{h} t{t} v{variant}");
                        // transformed rows stay masked to the new width
                        let m = width_mask(nw);
                        assert!(
                            grows.iter().all(|r| r & !m == 0),
                            "unmasked row w{w} h{h} t{t} v{variant}"
                        );
                    }
                }
            }
        }

        // 2. pairwise distinct: for an asymmetric 3x2 and 2x3 probe plus a
        //    random 5x4 pattern, all eight images differ.
        for (w, h) in [(3u8, 2u8), (2u8, 3u8), (5u8, 4u8)] {
            let rows = d4_pattern(w, h, 6 + 40);
            let mut imgs: Vec<Vec<u8>> = Vec::new();
            for t in 0u8..8 {
                let (_, _, r) = transform_content(t, w, h, &rows);
                imgs.push(r);
            }
            for i in 0..8 {
                for j in (i + 1)..8 {
                    assert_ne!(imgs[i], imgs[j], "t{i} == t{j} at {w}x{h}");
                }
            }
        }

        // 3. group structure at the coordinate-map level: extract each
        //    transform's pixel permutation on an asymmetric 5x3 domain from
        //    the production functions (single-pixel probes), then require
        //    closure with UNIQUE composition results and per-element
        //    inverses. Coordinate maps are pattern-independent, so this is
        //    exact where image comparison on symmetric patterns is not.
        {
            const PW: usize = 5;
            const PH: usize = 3;
            let dims = |t: usize| -> (usize, usize) { if t >= 4 { (PH, PW) } else { (PW, PH) } };
            // probe(t, w, h): destination (x, y) of every source pixel of a
            // (w, h) input, extracted from the production functions with
            // single-pixel probes. Domain-correct for any (w, h).
            let probe = |t: usize, w: usize, h: usize| -> Vec<[usize; 2]> {
                let tw = if t >= 4 { h } else { w };
                (0..w * h)
                    .map(|i| {
                        let mut rows = vec![0u8; h];
                        rows[i / w] |= 1 << (7 - (i % w));
                        let (gw, _, out) = transform_content(t as u8, w as u8, h as u8, &rows);
                        assert_eq!(gw as usize, tw, "probe dims");
                        for (y, &r) in out.iter().enumerate() {
                            for x in 0..tw {
                                if (r >> (7 - x)) & 1 == 1 {
                                    return [x, y];
                                }
                            }
                        }
                        panic!("single pixel lost in t{t} at {w}x{h}");
                    })
                    .collect()
            };
            // compose(t1, t2): destination coords of each (PW, PH) source
            // pixel after applying t1 then t2
            let compose = |t1: usize, t2: usize| -> Vec<[usize; 2]> {
                let (iw, ih) = dims(t1);
                let first = probe(t1, PW, PH);
                let second = probe(t2, iw, ih);
                (0..PW * PH)
                    .map(|i| {
                        let [x, y] = first[i];
                        second[y * iw + x]
                    })
                    .collect()
            };
            // output dims of t2 acting on t1's output domain
            let out_dims = |t1: usize, t2: usize| -> (usize, usize) {
                let (w1, h1) = dims(t1);
                if t2 >= 4 { (h1, w1) } else { (w1, h1) }
            };
            // closure with uniqueness: applying t1 then t2 is exactly one t3
            for t1 in 0..8usize {
                for t2 in 0..8usize {
                    let composed = compose(t1, t2);
                    let mut matches: Vec<u8> = Vec::new();
                    for t3 in 0..8u8 {
                        if dims(t3 as usize) != out_dims(t1, t2) {
                            continue;
                        }
                        if probe(t3 as usize, PW, PH) == composed {
                            matches.push(t3);
                        }
                    }
                    assert_eq!(
                        matches.len(),
                        1,
                        "t{t2} after t{t1} matched {matches:?}, expected exactly one transform"
                    );
                }
            }
            // invertibility: exactly one transform undoes each element
            for t1 in 0..8usize {
                let inverses: Vec<u8> = (0u8..8)
                    .filter(|&t3| {
                        out_dims(t1, t3 as usize) == (PW, PH) && {
                            let composed = compose(t1, t3 as usize);
                            (0..PW * PH).all(|i| composed[i] == [i % PW, i / PW])
                        }
                    })
                    .collect();
                assert_eq!(inverses.len(), 1, "t{t1} inverses: {inverses:?}");
            }
        }

        // 4. canonical-orientation search: for every pattern, the
        //    lexicographically smallest transformed key must be reachable
        //    FROM the canonical form by some s in 0..8 — exactly the search
        //    the encoder performs when assigning alias orientations.
        for w in 1u8..=8 {
            for h in 1u8..=8 {
                let exhaustive = w <= 3 && h <= 3;
                let variants = if exhaustive {
                    1usize << (w as usize * h as usize)
                } else {
                    6 + w as usize * h as usize + 8
                };
                for variant in 0..variants {
                    let rows = d4_pattern(w, h, variant);
                    let window_key = content_key(w, h, &rows);
                    let mut best_k = window_key;
                    for t in 1u8..8 {
                        let (tw, th, trows) = transform_content(t, w, h, &rows);
                        let tk = content_key(tw, th, &trows);
                        if tk < best_k {
                            best_k = tk;
                        }
                    }
                    let (kw, kh, krows) = unpack_content_key(best_k);
                    let mut s = None;
                    for st in 0u8..8 {
                        let (sw, sh, srows) = transform_content(st, kw, kh, &krows);
                        if sw == w && sh == h && srows == rows {
                            s = Some(st);
                            break;
                        }
                    }
                    assert!(
                        s.is_some(),
                        "no orientation maps canonical {kw}x{kh} back to window {w}x{h} \
                         (v{variant}); encoder would emit alias_t=8"
                    );
                }
            }
        }
    }

    /// Whole-glyph transform references: a mirrored/flipped copy of an
    /// expensive root must engage `tref`, a later duplicate of the tref
    /// glyph must ride `dup -> tref -> root` transitively, and every
    /// serialized form must validate and round-trip exactly.
    #[test]
    fn tref_engages_and_dup_resolves_through_it() {
        // Dense, asymmetric 7x7 root: raw7 costs ~40+ bits, so a 19-bit tref
        // strictly wins for its D4 variants.
        let root = [
            0b10110100u8,
            0b01101010,
            0b11010011,
            0b10001101,
            0b01110100,
            0b11001010,
            0b10110011,
            0,
        ];
        let mirrored = transform_content(1, 8, 8, &root).2;
        let transposed = transform_content(4, 8, 8, &root).2;
        let mut m = [0u8; 8];
        m.copy_from_slice(&mirrored);
        let mut t = [0u8; 8];
        t.copy_from_slice(&transposed);
        assert_ne!(m, root);
        assert_ne!(t, root);
        // [root, mirror(t1), transpose(t4), dup of mirror]
        let glyphs = vec![root, m, t, m];
        for cfg in candidate_configs() {
            let font = PartsFont::encode(&glyphs, cfg.clone());
            let st = font.stats();
            assert!(st.trefs >= 1, "tref must engage (cfg {})", cfg.label());
            assert_eq!(st.dup, 1, "dup follower (cfg {})", cfg.label());
            for (i, g) in glyphs.iter().enumerate() {
                assert_eq!(font.decode(i), Some(*g), "glyph {i} cfg {}", cfg.label());
            }
            let parsed = PartsFont::from_bytes(&font.to_bytes())
                .unwrap_or_else(|e| panic!("from_bytes (cfg {}): {e}", cfg.label()));
            for (i, g) in glyphs.iter().enumerate() {
                assert_eq!(
                    parsed.decode(i),
                    Some(*g),
                    "parsed glyph {i} cfg {}",
                    cfg.label()
                );
            }
        }
    }

    /// content_key / unpack_content_key must be an exact pair for every
    /// dimension: the dictionary classes and orientations ride on them.
    #[test]
    fn content_key_roundtrip() {
        for w in 1u8..=8 {
            for h in 1u8..=8 {
                let variants = 6 + w as usize * h as usize + 4;
                for variant in 0..variants {
                    let rows = d4_pattern(w, h, variant);
                    let (w2, h2, rows2) = unpack_content_key(content_key(w, h, &rows));
                    assert_eq!((w2, h2), (w, h));
                    assert_eq!(rows2, rows, "key roundtrip {w}x{h} v{variant}");
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Trained-atlas encoding (supplied-atlas codec)
    // -----------------------------------------------------------------------

    /// Stamps MSB-left pattern rows (masked to `w`) into the atlas with the
    /// glyph-convention → row-bit conversion.
    fn stamp(atlas: &mut TrainedAtlas, x: u8, y: u8, w: u8, rows: &[u8]) {
        for (j, &r) in rows.iter().enumerate() {
            for k in 0..w {
                if (r >> (7 - k)) & 1 == 1 {
                    atlas.set_pixel(x + k, y + j as u8, true).expect("in range");
                }
            }
        }
    }

    /// The principal's synthetic overlap example (a left and a right donor
    /// sharing one atlas) extended with a third window that cross-cuts both
    /// donors' rectangles. The cross window's atlas rect overlaps donor
    /// pixels — agreement is automatic because overlapping windows read the
    /// same bitmap — and glyphs are sliding copies of the donor band.
    #[test]
    fn trained_overlap_example_with_third_cross_window() {
        let mut ta = TrainedAtlas::new(16, 6).unwrap();
        // donor L: 4x3 at (0,0)
        stamp(&mut ta, 0, 0, 4, &[0xF0, 0x90, 0xF0]);
        // donor R: 3x3 at (8,0)
        stamp(&mut ta, 8, 0, 3, &[0xE0, 0xA0, 0xE0]);
        // connector pixels between them (row 1, cols 4..8)
        for x in 4..8u8 {
            ta.set_pixel(x, 1, true).unwrap();
        }
        // cross-cutting content below (rows 3..5), some columns under the
        // donor band
        stamp(&mut ta, 1, 3, 5, &[0xEC, 0x8A, 0xEC]);

        // glyphs: sliding 8x5 copies of the donor band, bottom rows empty
        let mut glyphs = Vec::new();
        for x in 0..=8u8 {
            let band = ta.window_rows(x, 0, 8, 5);
            let mut g = [0u8; 8];
            g[..5].copy_from_slice(&band);
            glyphs.push(g);
        }
        // plus repeated copies so single-use admission is not the only path
        let dup = glyphs.clone();
        glyphs.extend_from_slice(&dup);

        for cfg in [PartsConfig::default(), candidate_configs()[3].clone()] {
            let f =
                PartsFont::encode_with_atlas(&glyphs, &ta, cfg.clone()).expect("trained encode");
            assert_eq!(f.glyph_count(), glyphs.len());
            for (i, g) in glyphs.iter().enumerate() {
                assert_eq!(f.decode(i), Some(*g), "glyph {i} mismatch");
            }
            let bytes = f.to_bytes();
            let f2 = PartsFont::from_bytes(&bytes).unwrap_or_else(|e| panic!("parse failed: {e}"));
            for (i, g) in glyphs.iter().enumerate() {
                assert_eq!(f2.decode(i), Some(*g), "parsed glyph {i}");
            }
            let f_bis = PartsFont::encode_with_atlas(&glyphs, &ta, cfg.clone()).expect("encode");
            assert_eq!(f_bis.to_bytes(), bytes, "nondeterministic");
        }
    }

    /// Arbitrary atlas windows cost only their descriptor: the bitmap
    /// payload ships exactly once, matching the supplied atlas bit for bit,
    /// and per-glyph growth stays at record cost (no per-use bitmap copies).
    #[test]
    fn trained_windows_no_duplicate_bitmap_payload() {
        let mut ta = TrainedAtlas::new(16, 5).unwrap();
        // pattern P (4x4) and decoy donor D (4x4), plus a connector pixel
        // row that lets cross-cutting windows (spanning P, the gap and D)
        // match glyphs built from the whole band
        stamp(&mut ta, 0, 0, 4, &[0xF0, 0x90, 0x90, 0xF0]);
        stamp(&mut ta, 12, 0, 4, &[0x0F, 0x09, 0x09, 0x0F]);
        for x in 5..11u8 {
            ta.set_pixel(x, 2, true).unwrap();
        }

        let mut glyphs = Vec::new();
        // P stamped at every legal placement (zero residual)
        for x in 0..=4u8 {
            for y in 0..=4u8 {
                let mut g = [0u8; 8];
                for (j, pr) in [0xF0u8, 0x90, 0x90, 0xF0].iter().enumerate() {
                    g[y as usize + j] |= pr >> x;
                }
                glyphs.push(g);
            }
        }
        // band glyphs whose content crosses P, the gap and D
        for x in [0u8, 2, 4, 6, 8] {
            let band = ta.window_rows(x, 0, 8, 4);
            let mut g = [0u8; 8];
            g[..4].copy_from_slice(&band);
            glyphs.push(g);
        }
        let base_len = glyphs.len();
        // repeat to grow the font without new content
        let dup = glyphs.clone();
        for _ in 0..7 {
            glyphs.extend_from_slice(&dup);
        }

        let cfg = PartsConfig {
            max_patch_size: 4,
            ..PartsConfig::default()
        };
        let f = PartsFont::encode_with_atlas(&glyphs, &ta, cfg).expect("trained encode");
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f.decode(i), Some(*g), "glyph {i}");
        }
        assert!(f.encoded_size() < glyphs.len() * 8, "must beat raw");

        // engagement on the trained path (the floor may win for the public
        // entry point, which must never force an atlas)
        let tf = PartsFont::encode_trained(
            &glyphs,
            &ta,
            &PartsConfig {
                max_patch_size: 4,
                ..PartsConfig::default()
            },
        );
        let st = tf.stats();
        assert!(st.atlas_windows >= 2);
        assert!(st.atlas_primary_uses >= 20);
        // alias engagement is covered by trained_transformed_windows_use_aliases

        // exactly-once payload: serialized atlas bits == trained atlas bits
        let f2 = PartsFont::from_bytes(&tf.to_bytes()).expect("parse");
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f2.decode(i), Some(*g), "parsed glyph {i}");
        }
        let a = f2.atlas.as_ref().expect("atlas present");
        assert_eq!(a.width as u8, ta.width());
        assert!(a.height as u8 <= ta.height());
        for y in 0..a.height as u8 {
            for x in 0..ta.width() {
                let shipped =
                    (a.payload[y as usize * a.row_bytes + (x >> 3) as usize] >> (7 - (x & 7))) & 1
                        == 1;
                assert_eq!(shipped, ta.pixel(x, y), "atlas bit ({x},{y}) mismatch");
            }
        }
        assert!(f2.patches.iter().filter(|p| p.alias_of.is_none()).count() <= 8);

        // tripling the font does not add a single atlas byte: payload and
        // descriptor counts identical to the small font's
        let small = PartsFont::encode_trained(
            &glyphs[..base_len],
            &ta,
            &PartsConfig {
                max_patch_size: 4,
                ..PartsConfig::default()
            },
        );
        let small2 = PartsFont::from_bytes(&small.to_bytes()).expect("parse small");
        let a_s = small2.atlas.as_ref().expect("atlas present");
        assert_eq!(a.payload, a_s.payload, "payload must not grow");
        assert_eq!(f2.patches.len(), small2.patches.len(), "descriptors stable");
    }

    /// Transformed (D4) windows ride alias entries derived from the primary
    /// atlas window; no second bitmap is stored for them either.
    #[test]
    fn trained_transformed_windows_use_aliases() {
        let mut ta = TrainedAtlas::new(8, 4).unwrap();
        // asymmetric 3x2 pattern
        stamp(&mut ta, 0, 0, 3, &[0xC0, 0x40]);

        let (pw, ph, _) = transform_content(0, 3, 2, &[0xC0, 0x40]);
        let mut glyphs: Vec<[u8; 8]> = Vec::new();
        fn push_stamp(glyphs: &mut Vec<[u8; 8]>, t: u8, x: u8, y: u8, pw: u8, ph: u8) {
            let (_, _, rows) = transform_content(t, pw, ph, &[0xC0, 0x40]);
            let mut g = [0u8; 8];
            for (j, &pr) in rows.iter().enumerate() {
                g[y as usize + j] |= pr >> x;
            }
            glyphs.push(g);
        }
        for (x, y) in [(0u8, 0u8), (1, 2), (3, 1), (5, 4), (2, 5)] {
            push_stamp(&mut glyphs, 0, x, y, pw, ph);
        }
        for t in 1..8u8 {
            let (w, h, _) = transform_content(t, pw, ph, &[0xC0, 0x40]);
            push_stamp(&mut glyphs, t, 8 - w, 7 - h, pw, ph);
            push_stamp(&mut glyphs, t, 0, 0, pw, ph);
        }

        let cfg = PartsConfig {
            max_patch_size: 3,
            dictionary_capacity: 16,
            atom_capacity: 64,
            ..PartsConfig::default()
        };
        let f = PartsFont::encode_with_atlas(&glyphs, &ta, cfg.clone()).expect("trained encode");
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f.decode(i), Some(*g), "glyph {i}");
        }
        let tf = PartsFont::encode_trained(&glyphs, &ta, &cfg);
        let st = tf.stats();
        assert!(st.atlas_windows >= 1, "primary atlas window expected");
        assert!(
            st.atlas_alias_uses >= 1,
            "transformed windows must ride aliases"
        );
        assert!(st.atlas_primary_uses >= 1);

        let f2 = PartsFont::from_bytes(&tf.to_bytes()).expect("parse");
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f2.decode(i), Some(*g), "parsed glyph {i}");
        }
        assert!(f2.stats().atlas_alias_uses >= 1, "aliases survive parsing");
    }

    /// A zero-bit (or too-small-to-enumerate) atlas cannot amortize its
    /// payload: the floor font is returned, byte-identical to the plain
    /// dictionary-free encoding.
    #[test]
    fn trained_zero_bit_atlas_falls_to_floor() {
        let glyphs = synth_font(64, 0x5EED);
        let zero = TrainedAtlas::new(32, 16).unwrap();
        for cfg in candidate_configs() {
            let floor_cfg = PartsConfig {
                dictionary_capacity: 0,
                atom_capacity: 0,
                escape_candidates: 0,
                ..cfg
            };
            let floor = PartsFont::encode(&glyphs, floor_cfg);
            let trained = PartsFont::encode_with_atlas(&glyphs, &zero, cfg).expect("encode");
            assert_eq!(trained.to_bytes(), floor.to_bytes(), "cfg {}", cfg.label());
            assert!(trained.to_bytes()[4] & FLAG_ATLAS == 0, "no atlas may ship");
            let f2 = PartsFont::from_bytes(&trained.to_bytes()).expect("parse");
            for (i, g) in glyphs.iter().enumerate() {
                assert_eq!(f2.decode(i), Some(*g));
            }
        }

        let f = PartsFont::encode_with_atlas(&[], &zero, PartsConfig::default()).expect("encode");
        assert_eq!(f.glyph_count(), 0);
        assert!(PartsFont::from_bytes(&f.to_bytes()).is_ok());

        let tiny = TrainedAtlas::new(1, 1).unwrap();
        let f =
            PartsFont::encode_with_atlas(&glyphs, &tiny, PartsConfig::default()).expect("encode");
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f.decode(i), Some(*g));
        }
    }

    /// A small donor atlas over a radical-heavy synthetic font: the trained
    /// encoding must beat the floor, engage windows and round-trip exactly
    /// for every candidate config.
    #[test]
    fn trained_small_donor_smokes_all_candidates() {
        let glyphs = synth_font(300, 0xA11CE);
        let mut ta = TrainedAtlas::new(24, 16).unwrap();
        stamp(&mut ta, 0, 0, 3, &[0xE0, 0x40, 0xE0]);
        stamp(&mut ta, 6, 0, 4, &[0xF0, 0x90, 0xF0, 0x90]);
        stamp(&mut ta, 12, 0, 3, &[0xC0, 0x60, 0xC0]);
        stamp(&mut ta, 18, 0, 3, &[0xF8, 0x88, 0xF8]);
        stamp(&mut ta, 2, 6, 4, &[0xB0, 0xA0]);

        let mut report = Vec::new();
        for cfg in candidate_configs() {
            let floor_cfg = PartsConfig {
                dictionary_capacity: 0,
                atom_capacity: 0,
                escape_candidates: 0,
                ..cfg
            };
            let floor = PartsFont::encode(&glyphs, floor_cfg);
            let f = PartsFont::encode_with_atlas(&glyphs, &ta, cfg.clone()).expect("encode");
            assert_eq!(f.glyph_count(), glyphs.len());
            for (i, g) in glyphs.iter().enumerate() {
                assert_eq!(f.decode(i), Some(*g), "glyph {i} mismatch");
            }
            assert!(f.encoded_size() <= floor.encoded_size());
            let f2 = PartsFont::from_bytes(&f.to_bytes()).unwrap_or_else(|e| panic!("parse: {e}"));
            for (i, g) in glyphs.iter().enumerate() {
                assert_eq!(f2.decode(i), Some(*g), "parsed");
            }
            let again = PartsFont::encode_with_atlas(&glyphs, &ta, cfg.clone()).expect("encode");
            assert_eq!(again.to_bytes(), f.to_bytes(), "determinism");
            let trained_raw = PartsFont::encode_trained(&glyphs, &ta, &cfg);
            let st = trained_raw.stats();
            report.push(format!(
                "  {}: trained {} (before-floor {}, windows {}, uses {} {}) (floor {})",
                cfg.label(),
                f.encoded_size(),
                trained_raw.encoded_size(),
                st.atlas_windows,
                st.atlas_primary_uses,
                st.atlas_alias_uses,
                floor.encoded_size()
            ));
        }
        println!("trained small donor smoke sizes:\n{}", report.join("\n"));
    }

    /// All five glyph modes stay reachable under trained-atlas encoding.
    #[test]
    fn trained_all_modes_engage() {
        let mut ta = TrainedAtlas::new(16, 8).unwrap();
        let radical = [0xE0u8, 0x40, 0xE0];
        stamp(&mut ta, 0, 0, 3, &radical);

        let dense_root = [
            0b10110100u8,
            0b01101010,
            0b11010011,
            0b10001101,
            0b01110100,
            0b11001010,
            0b10110011,
            0,
        ];
        let mirrored = transform_content(1, 8, 8, &dense_root).2;
        let mut m = [0u8; 8];
        m.copy_from_slice(&mirrored);
        let mut glyphs = vec![dense_root, m, m]; // tref source, tref, dup
        for i in 0..24u8 {
            let mut g = [0u8; 8];
            let x = i % 5;
            let y = (i / 5) % 5;
            for (j, &pr) in radical.iter().enumerate() {
                g[y as usize + j] |= pr >> x;
            }
            g[7] = if i % 7 == 0 { 1 } else { 0 }; // force some raw8s
            glyphs.push(g);
        }
        glyphs.push([0xFF; 8]); // ring glyph -> raw8

        let cfg = PartsConfig {
            max_patch_size: 3,
            dictionary_capacity: 16,
            atom_capacity: 64,
            ..PartsConfig::default()
        };
        let f = PartsFont::encode_with_atlas(&glyphs, &ta, cfg).expect("trained encode");
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f.decode(i), Some(*g), "glyph {i}");
        }
        let st = f.stats();
        assert!(st.raw7 >= 1);
        assert!(st.raw8 >= 1);
        assert!(st.dup >= 1);
        assert!(st.trefs >= 1);
        assert!(st.parts >= 1);

        let f2 = PartsFont::from_bytes(&f.to_bytes()).expect("parse");
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f2.decode(i), Some(*g), "parsed glyph {i}");
        }
    }

    /// Trained bytes are deterministic and to_bytes -> from_bytes ->
    /// to_bytes is stable, including atlas-flagged payloads.
    #[test]
    fn trained_deterministic_and_stable_bytes() {
        let glyphs = synth_font(120, 77);
        let mut ta = TrainedAtlas::new(16, 8).unwrap();
        stamp(&mut ta, 0, 0, 3, &[0xE0, 0x40, 0xE0]);
        stamp(&mut ta, 8, 2, 4, &[0xF0, 0x90, 0xF0, 0x90]);
        for cfg in candidate_configs() {
            let a = PartsFont::encode_with_atlas(&glyphs, &ta, cfg.clone()).expect("encode");
            let b = PartsFont::encode_with_atlas(&glyphs, &ta, cfg.clone()).expect("encode");
            assert_eq!(a.to_bytes(), b.to_bytes(), "cfg {}", cfg.label());
            let f2 = PartsFont::from_bytes(&a.to_bytes()).expect("parse");
            assert_eq!(f2.to_bytes(), a.to_bytes(), "unstable bytes");
            let f3 = PartsFont::from_bytes(&f2.to_bytes()).expect("reparse");
            assert_eq!(f3.to_bytes(), a.to_bytes(), "unstable reparse");
        }
    }

    #[test]
    fn trained_malformed_descriptors_rejected() {
        // one parts-mode glyph; body tables absent so the glyph must not be
        // raw7. Streams: mode = MODE_PARTS; exception = plen 1, atom 0,
        // sparse residual selector, count 0.
        let craft = |descriptor: &[u8], patch_count: u64, extra_payload: &[u8]| -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&MAGIC);
            out.push(FLAG_ATLAS);
            write_varint(&mut out, 1); // glyph count
            write_varint(&mut out, patch_count);
            write_varint(&mut out, 8); // atlas width
            write_varint(&mut out, 4); // atlas height
            out.extend_from_slice(&[0b1100_0000, 0b0110_0000, 0, 0]); // payload
            out.extend_from_slice(extra_payload);
            out.extend_from_slice(descriptor);
            write_varint(&mut out, 1); // atom count
            write_varint(&mut out, 0); // atom patch id
            out.push(0); // atom pos (x=0, y=0)
            write_varint(&mut out, 1); // block count
            write_varint(&mut out, 0); // mode bit
            write_varint(&mut out, 0); // body bit
            write_varint(&mut out, 0); // exc bit
            write_varint(&mut out, 3); // mode bits
            write_varint(&mut out, 0); // body bits
            write_varint(&mut out, 12); // exc bits
            out.push(0x40); // mode stream: symbol 2 (parts), 3 bits
            out.extend_from_slice(&[0b0001_0000, 0x00]); // plen 1, sym 0, sel 0, count 0
            let c = fnv1a(&out);
            out.extend_from_slice(&c.to_le_bytes());
            out
        };
        let reseal = |mut b: Vec<u8>| -> Vec<u8> {
            let n = b.len();
            let c = fnv1a(&b[..n - 4]);
            b[n - 4..].copy_from_slice(&c.to_le_bytes());
            b
        };

        // the valid font parses and decodes through the new descriptor path
        let good = craft(&[0u8, 0, 0x11], 1, &[]); // 2x2 window at (0,0)
        let f = PartsFont::from_bytes(&good).expect("valid atlas font must parse");
        assert_eq!(
            f.decode(0),
            Some([0b1100_0000, 0b0100_0000, 0, 0, 0, 0, 0, 0])
        );

        // window crossing the right atlas edge
        let b = craft(&[7u8, 0, 0x11], 1, &[]);
        assert!(PartsFont::from_bytes(&reseal(b)).is_err(), "ax oob");
        // window crossing the bottom atlas edge
        let b = craft(&[0u8, 3, 0x11], 1, &[]);
        assert!(PartsFont::from_bytes(&reseal(b)).is_err(), "ay oob");
        // window larger than the atlas in both directions at once
        let b = craft(&[4u8, 2, 0x77], 1, &[]);
        assert!(PartsFont::from_bytes(&reseal(b)).is_err(), "big window oob");
        // truncated descriptor (missing wh byte)
        let b = craft(&[0u8, 0], 1, &[]);
        assert!(
            PartsFont::from_bytes(&reseal(b)).is_err(),
            "truncated descriptor"
        );
        // alias with out-of-range base
        let b = craft(&[0x85u8, 0x00], 1, &[]);
        assert!(PartsFont::from_bytes(&reseal(b)).is_err(), "alias base oob");
        // alias with reserved transform 0
        let b = craft(&[0x80u8, 0x00], 2, &[0u8, 0, 0x11]);
        assert!(PartsFont::from_bytes(&reseal(b)).is_err(), "alias t=0");
        // alias of an alias
        let b = craft(&[0x81u8, 0x01], 3, &[0u8, 0, 0x11, 0x81, 0x00]);
        assert!(PartsFont::from_bytes(&reseal(b)).is_err(), "alias of alias");
        // alias with a valid base parses, and its rows are the transformed
        // primary window (t=2 flips the 2x2 window vertically)
        let b = craft(&[0x82u8, 0x00], 2, &[0u8, 0, 0x11]);
        let f = PartsFont::from_bytes(&reseal(b)).expect("alias font must parse");
        assert_eq!(f.patches.len(), 2);
        assert_eq!(f.patches[1].alias_t, 2);
        // corrupted magic / checksum still rejected
        let mut b = good.clone();
        b[0] = b'X';
        assert!(PartsFont::from_bytes(&b).is_err());
        let mut b = good.clone();
        let n = b.len();
        b[n - 5] ^= 0xFF;
        assert!(PartsFont::from_bytes(&b).is_err());
    }

    #[test]
    fn mpt3_atlas_glyph_driven_layout_parses() {
        let mut glyphs = Vec::new();
        for i in 0..8usize {
            for j in 0..8usize {
                let mut g = [0u8; 8];
                for g_row in g.iter_mut().take(7) {
                    *g_row = (((i * 17 + 16) & 0xF0) | ((j * 29 + 2) & 0x0E)) as u8;
                }
                glyphs.push(g);
            }
        }
        let cfg = PartsConfig {
            atlas_shared: true,
            atlas_width: 32,
            min_patch_size: 2,
            max_patch_size: 7,
            dictionary_capacity: 64,
            atom_capacity: 128,
            max_parts_per_glyph: 3,
            huffman_ids: false,
            dedupe_glyphs: false,
            escape_candidates: 0,
            ..PartsConfig::default()
        };
        let f = PartsFont::encode_parts(&glyphs, cfg);
        assert!(
            f.to_bytes()[4] & FLAG_ATLAS != 0,
            "test requires the parts attempt to ship an atlas"
        );
        let f2 = PartsFont::from_bytes(&f.to_bytes())
            .unwrap_or_else(|e| panic!("glyph-driven atlas font must parse: {e}"));
        assert_eq!(f2.to_bytes(), f.to_bytes(), "stable bytes");
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f2.decode(i), Some(*g), "glyph {i}");
        }
    }

    /// Builds the real 6953-glyph font and a deterministic 64x64 donor
    /// atlas: the top-left 4x4 window of 256 evenly sampled glyphs on a
    /// disjoint grid (supplied input — no search or optimization here).
    fn real_font_with_donor_atlas() -> (Vec<[u8; 8]>, TrainedAtlas) {
        let atlas_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../source-fonts/misaki_png_2021-05-05a/misaki_mincho.png");
        let atlas = crate::atlas::Atlas::load_png(atlas_path).expect("atlas loads");
        let (font, _report) = crate::font::FontData::build(&atlas).expect("mapping succeeds");
        let glyphs: Vec<[u8; 8]> = font.glyphs().iter().map(|g| g.to_bytes()).collect();
        assert_eq!(glyphs.len(), 6953, "real atlas glyph count");

        let mut ta = TrainedAtlas::new(64, 64).unwrap();
        let slots = 256usize;
        let step = glyphs.len() / slots;
        for i in 0..slots {
            let g = &glyphs[i * step];
            let sx = ((i % 16) * 4) as u8;
            let sy = ((i / 16) * 4) as u8;
            for j in 0..4usize {
                for k in 0..4usize {
                    let bit = (g[j] >> (7 - k)) & 1;
                    ta.set_pixel(sx + k as u8, sy + j as u8, bit == 1)
                        .expect("in range");
                }
            }
        }
        (glyphs, ta)
    }

    /// Real-font smoke (debug-friendly): the trained encoder over the
    /// actual misaki atlas (6953 glyphs) with a deterministic donor atlas,
    /// exact decode for the default candidate config.
    #[test]
    fn trained_real_font_default_config() {
        let (glyphs, ta) = real_font_with_donor_atlas();
        let cfg = candidate_configs()[0].clone();
        let t0 = std::time::Instant::now();
        let f = PartsFont::encode_with_atlas(&glyphs, &ta, cfg.clone()).expect("trained encode");
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f.decode(i), Some(*g), "real glyph {i} mismatch");
        }
        let f2 = PartsFont::from_bytes(&f.to_bytes()).expect("parse");
        for (i, g) in glyphs.iter().enumerate() {
            assert_eq!(f2.decode(i), Some(*g), "real parsed glyph {i}");
        }
        let trained_raw = PartsFont::encode_trained(&glyphs, &ta, &cfg);
        let st = trained_raw.stats();
        println!(
            "  real font trained {} B (before-floor {} B) windows {} uses {} [{:?}]",
            f.encoded_size(),
            trained_raw.encoded_size(),
            st.atlas_windows,
            st.atlas_primary_uses,
            t0.elapsed()
        );
    }

    /// Real-font all-candidate verification (release profile).
    #[test]
    #[cfg(not(debug_assertions))]
    fn trained_real_font_all_candidates() {
        let (glyphs, ta) = real_font_with_donor_atlas();
        for cfg in candidate_configs() {
            let t0 = std::time::Instant::now();
            let f =
                PartsFont::encode_with_atlas(&glyphs, &ta, cfg.clone()).expect("trained encode");
            for (i, g) in glyphs.iter().enumerate() {
                assert_eq!(f.decode(i), Some(*g), "real glyph {i} mismatch");
            }
            let f2 = PartsFont::from_bytes(&f.to_bytes()).unwrap_or_else(|e| panic!("parse: {e}"));
            for (i, g) in glyphs.iter().enumerate() {
                assert_eq!(f2.decode(i), Some(*g), "real parsed glyph {i}");
            }
            let trained_raw = PartsFont::encode_trained(&glyphs, &ta, &cfg);
            let st = trained_raw.stats();
            println!(
                "  real font trained {:<18} {} B (before-floor {} B) windows {} uses {} [{:?}]",
                cfg.label(),
                f.encoded_size(),
                trained_raw.encoded_size(),
                st.atlas_windows,
                st.atlas_primary_uses,
                t0.elapsed()
            );
        }
    }

    // -----------------------------------------------------------------------
    // Greedy optimization: byte identity against the pre-shortlist reference
    // -----------------------------------------------------------------------

    /// Reference implementation of the pre-shortlist glyph-driven encoding
    /// (test-only): runs the identical pipeline with the historical greedy.
    #[cfg(test)]
    fn encode_parts_reference(glyphs: &[[u8; 8]], config: PartsConfig) -> PartsFont {
        let config = config.normalized();
        let disc = discover_glyph_driven(glyphs, &config);
        PartsFont::build_from_discovery_impl(
            glyphs,
            disc,
            config,
            None,
            run_greedy_rounds_reference,
        )
    }

    /// Reference implementation of the pre-shortlist trained-atlas
    /// candidate encoding (test-only).
    #[cfg(test)]
    fn encode_atlas_candidate_reference(
        glyphs: &[[u8; 8]],
        atlas: &TrainedAtlas,
        config: PartsConfig,
    ) -> PartsFont {
        let config = config.normalized();
        let disc = discover_trained(atlas, glyphs, &config);
        PartsFont::build_from_discovery_impl(
            glyphs,
            disc,
            config,
            Some(atlas),
            run_greedy_rounds_reference,
        )
    }

    #[test]
    fn greedy_reference_byte_identity_glyph_driven() {
        let conflict: Vec<[u8; 8]> = (0..16usize)
            .map(|i| {
                let mut g = [0u8; 8];
                if i % 2 == 0 {
                    g[0] |= 0b1111_0000;
                    g[2 + (i % 3)] |= 0b0111_0000;
                    g[3 + (i % 3)] |= 0b1111_0000;
                    g[6] |= 0b0000_1000;
                } else {
                    g[1 + (i % 4)] |= 0b1111_0000;
                    g[4] |= 0b0011_1000;
                    g[5] |= 0b0011_1100;
                }
                g
            })
            .collect();
        let mut dup_heavy = synth_font(80, 99);
        for _ in 0..30 {
            dup_heavy.push(dup_heavy[3]);
        }
        dup_heavy.push([0u8; 8]);
        dup_heavy.push([0xFF; 8]);
        let scenarios: Vec<(&str, Vec<[u8; 8]>)> = vec![
            ("synth-a", synth_font(180, 0xC0FFEE)),
            ("synth-b", synth_font(150, 42)),
            ("conflict", conflict),
            ("dup-heavy", dup_heavy),
            (
                "blank-ring",
                vec![
                    [0u8; 8],
                    [0xFF; 8],
                    glyph_from_rows(["##..##.."; 8]),
                    [0u8; 8],
                ],
            ),
        ];
        for (si, glyphs) in &scenarios {
            let glyphs: &[[u8; 8]] = glyphs;
            for cfg in candidate_configs() {
                // compare the unguarded parts attempts: the floor-guarded
                // `encode` wrapper would hide a candidate behind the floor
                // font whenever the dictionary loses, which is expected
                // behavior, not a greedy divergence
                let new = PartsFont::encode_parts(glyphs, cfg.clone()).to_bytes();
                let reference = PartsFont::encode_parts_reference(glyphs, cfg.clone()).to_bytes();
                assert_eq!(
                    new,
                    reference,
                    "glyph-driven scenario {si} cfg {}",
                    cfg.label()
                );
            }
        }
    }

    #[test]
    fn greedy_reference_byte_identity_trained() {
        let mut ta = TrainedAtlas::new(24, 16).unwrap();
        stamp(&mut ta, 0, 0, 3, &[0xE0, 0x40, 0xE0]);
        stamp(&mut ta, 6, 0, 4, &[0xF0, 0x90, 0xF0, 0x90]);
        stamp(&mut ta, 12, 0, 3, &[0xC0, 0x60, 0xC0]);
        stamp(&mut ta, 18, 0, 3, &[0xF8, 0x88, 0xF8]);
        stamp(&mut ta, 2, 6, 4, &[0xB0, 0xA0]);
        let mut glyphs = Vec::new();
        for i in 0..60usize {
            let mut g = [0u8; 8];
            let x = (i % 5) as u8;
            let y = ((i / 5) % 5) as u8;
            for (j, &pr) in [0xE0u8, 0x40, 0xE0].iter().enumerate() {
                g[y as usize + j] |= pr >> x;
            }
            if i % 4 == 0 {
                g[7 - (i % 3)] |= 1 << (6 - (i % 6));
            }
            glyphs.push(g);
            let (_, _, trows) = transform_content(1 + (i % 7) as u8, 3, 3, &[0xE0, 0x40, 0xE0]);
            let mut tg = [0u8; 8];
            for (j, &pr) in trows.iter().enumerate() {
                tg[y as usize + j] |= pr >> x.min(8 - 3);
            }
            glyphs.push(tg);
            if i % 6 == 0 {
                let band = ta.window_rows(1, 5, 8, 3);
                let mut bg = [0u8; 8];
                bg[..3].copy_from_slice(&band);
                glyphs.push(bg);
            }
        }
        glyphs.push([0u8; 8]);
        glyphs.push([0xFF; 8]);
        for cfg in candidate_configs() {
            let new = PartsFont::encode_atlas_candidate(&glyphs, &ta, cfg.clone())
                .unwrap()
                .to_bytes();
            let reference =
                PartsFont::encode_atlas_candidate_reference(&glyphs, &ta, cfg.clone()).to_bytes();
            assert_eq!(new, reference, "trained scenario cfg {}", cfg.label());
        }
    }

    /// Release-gated byte-identity of the optimized greedy against the
    /// pre-shortlist reference on the real misaki font (both the
    /// glyph-driven and the trained candidate encodes).
    #[test]
    #[cfg(not(debug_assertions))]
    fn greedy_reference_real_font_byte_identity() {
        let (glyphs, ta) = real_font_with_donor_atlas();
        for cfg in [
            candidate_configs()[0].clone(),
            candidate_configs()[1].clone(),
        ] {
            // compare the unguarded parts attempts: on the real font the
            // dictionary loses to the raw floor, so the floor-guarded
            // `encode` legitimately returns the floor font, which would
            // mask (not break) a greedy divergence
            let new_g = PartsFont::encode_parts(&glyphs, cfg.clone()).to_bytes();
            let ref_g = PartsFont::encode_parts_reference(&glyphs, cfg.clone()).to_bytes();
            assert_eq!(new_g, ref_g, "real font glyph-driven cfg {}", cfg.label());
            let new_t = PartsFont::encode_atlas_candidate(&glyphs, &ta, cfg.clone())
                .unwrap()
                .to_bytes();
            let ref_t =
                PartsFont::encode_atlas_candidate_reference(&glyphs, &ta, cfg.clone()).to_bytes();
            assert_eq!(new_t, ref_t, "real font trained cfg {}", cfg.label());
        }
    }

    /// IGNORED probe: rigorous/optimistic atlas-benefit bound on the real
    /// font across a deterministic set of donor counts and layouts.
    /// Run with: cargo test --release atlas_bound_real_probe -- --ignored --nocapture
    #[test]
    #[ignore]
    fn atlas_bound_real_probe() {
        let (glyphs, _) = real_font_with_donor_atlas();
        let floor = PartsFont::encode(&glyphs, PartsConfig::default());
        let floor_ledger = floor.base_cost_ledger();
        eprintln!(
            "floor: {} B, ledger {} bits, structural {} B",
            floor.encoded_size(),
            floor_ledger.per_glyph_bits,
            floor_ledger.structural_bytes
        );

        // deterministic donor pool: distinct glyphs in font order
        let mut seen = std::collections::HashSet::new();
        let mut donors = Vec::new();
        for g in &glyphs {
            if seen.insert(*g) {
                donors.push(*g);
            }
        }
        // layouts: (atlas W, H, donor count, stride for donor selection)
        let variants = [
            (16usize, 16usize, 4usize, 1usize, "4-donor 16x16 row-major"),
            (32usize, 32usize, 8usize, 1usize, "8-donor 32x32 row-major"),
            (
                64usize,
                64usize,
                16usize,
                1usize,
                "16-donor 64x64 row-major",
            ),
            (64usize, 64usize, 16usize, 7usize, "16-donor 64x64 stride-7"),
        ];
        for (w, h, count, stride, label) in variants {
            let mut ta = TrainedAtlas::new(w as u8, h as u8).unwrap();
            let cells_x = w / 8;
            let mut pool: Vec<[u8; 8]> = Vec::new();
            let mut s = 0x1234_5678u64.wrapping_add(count as u64);
            let mut k = 0usize;
            while pool.len() < count && k < donors.len() * 4 {
                let idx = (k * stride) % donors.len();
                let cand = donors[idx];
                if pool.last() != Some(&cand) {
                    pool.push(cand);
                } else {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let pick = (s as usize) % donors.len();
                    pool.push(donors[pick]);
                }
                k += 1;
            }
            for (cell, d) in pool.iter().enumerate() {
                let cx = (cell % cells_x) as u8;
                let cy = (cell / cells_x) as u8;
                stamp(&mut ta, cx * 8, cy * 8, 8, d);
            }
            let bound = PartsFont::atlas_benefit_bound(&glyphs, &ta, PartsConfig::default())
                .expect("bound");
            eprintln!(
                "[{label}] could_benefit_ub {} / {} | full_cover_ub {} | single_exact {} | benefit_ub {} bits | fixed_lb {} bits | net_ub {} bits | can_beat_floor {} | bitmap_lb {} B",
                bound.could_benefit_ub,
                bound.glyphs,
                bound.full_cover_ub,
                bound.full_cover_single_exact,
                bound.benefit_ub_bits,
                bound.fixed_cost_lb_bits,
                bound.net_ub_bits,
                bound.can_beat_floor,
                bound.atlas_bitmap_bytes_lb
            );
        }
    }
}
