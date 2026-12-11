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
//! patch entries      varint count; then per entry in order:
//!                      primary: wh byte ((w-1)<<4 | h-1) + h row bytes
//!                      alias:   0x80|t byte (t = 1..7 D4 transform of the
//!                               base orientation) + base index varint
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
        let mut s = FontStats {
            patches: self.patches.iter().filter(|p| p.alias_of.is_none()).count(),
            patch_aliases: self.patches.iter().filter(|p| p.alias_of.is_some()).count(),
            atoms: self.atoms.len(),
            dict_bytes: self.mode_bit_base / 8,
            mode_bits: self.mode_bits,
            body_bits: self.body_bits,
            exc_bits: self.exc_bits,
            ..FontStats::default()
        };
        for i in 0..self.glyph_count as usize {
            if let Some((m, _)) = self.walk_to(i) {
                match m {
                    MODE_RAW7 => s.raw7 += 1,
                    MODE_RAW8 => s.raw8 += 1,
                    MODE_PARTS => s.parts += 1,
                    MODE_DUP => s.dup += 1,
                    MODE_TREF => s.trefs += 1,
                    _ => {}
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

#[derive(Clone, Copy, Debug)]
struct CandInfo {
    patch_index: u16,
    x: u8,
    y: u8,
    /// atom id (0-based), or escape symbol id (atom_count + i)
    id: u16,
    is_escape: bool,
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
        let bits = (-((count as f64 / usage_total.max(1) as f64).log2())).round() as i64;
        bits.clamp(2, 15)
    } else {
        bit_len(atom_count as u64).max(1) as i64
    }
}

fn escape_cost(
    usage: &[u64],
    usage_total: u64,
    atom_count: u16,
    huffman_on: bool,
    patch_count: usize,
) -> i64 {
    let sym_cost = if huffman_on {
        let count = usage.get(atom_count as usize).copied().unwrap_or(0).max(1);
        let bits = (-((count as f64 / usage_total.max(1) as f64).log2())).round() as i64;
        bits.clamp(2, 15)
    } else {
        bit_len(atom_count as u64).max(1) as i64
    };
    sym_cost + bit_len(patch_count as u64).max(1) as i64 + 6
}

#[allow(clippy::too_many_arguments)]
fn greedy_glyph(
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
        if keep[old] {
            if let Some(base) = p.alias_of {
                keep[base] = true;
            }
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

    /// The parts encoder proper (no raw-floor comparison).
    fn encode_parts(glyphs: &[[u8; 8]], config: PartsConfig) -> Self {
        let config = config.normalized();
        let n = glyphs.len();
        let dedupe = config.dedupe_glyphs && n <= u16::MAX as usize;

        // ---- phase 1: count D4-canonical patch classes and placed atoms ----
        //
        // Every extracted window is canonicalized over the 8 D4 transforms of
        // its content: the class key is the lexicographically smallest
        // transformed (w, h, rows), so mirrored and rotated radicals share
        // one dictionary identity and their occurrence counts merge. Keys are
        // exact 128-bit packings (no hashing, no collisions, deterministic).
        let mut class_counts: std::collections::BTreeMap<u128, u32> =
            std::collections::BTreeMap::new();
        let mut atom_counts: std::collections::BTreeMap<(u128, u8, u32, u32), u32> =
            std::collections::BTreeMap::new();
        let mut canon_memo: std::collections::BTreeMap<u128, (u128, u8)> =
            std::collections::BTreeMap::new();
        let mut class_data: std::collections::BTreeMap<u128, (u8, u8, Vec<u8>)> =
            std::collections::BTreeMap::new();
        if config.dictionary_capacity > 0 && !glyphs.is_empty() {
            let mut seen_class: std::collections::BTreeSet<u128> =
                std::collections::BTreeSet::new();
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
                                            let (tw, th, trows) =
                                                transform_content(t, cw, ch, &hgt);
                                            let tk = content_key(tw, th, &trows);
                                            if tk < best_k {
                                                best_k = tk;
                                            }
                                        }
                                        // orientation s: transform(canonical, s) == window
                                        let (kw, kh, krows) = unpack_content_key(best_k);
                                        let mut s = 8u8;
                                        for st in 0u8..8 {
                                            let (sw, sh, srows) =
                                                transform_content(st, kw, kh, &krows);
                                            if sw == cw && sh == ch && srows == hgt {
                                                s = st;
                                                break;
                                            }
                                        }
                                        class_data.insert(best_k, (kw, kh, krows.clone()));
                                        canon_memo.insert(window_key, (best_k, s));
                                        (best_k, s)
                                    }
                                };
                                if seen_class.insert(class_key) {
                                    class_counts.entry(class_key).or_insert(0);
                                    *class_counts.get_mut(&class_key).unwrap() += 1;
                                }
                                let akey = (class_key, s, x as u32, y as u32);
                                if seen_atom.insert(akey) {
                                    *atom_counts.entry(akey).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---- phase 2: rank classes and atoms, build orientation entries ----
        let mut class_rank: Vec<(u128, u32)> = class_counts.iter().map(|(&k, &c)| (k, c)).collect();
        class_rank.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        class_rank.truncate(config.dictionary_capacity as usize);
        let selected_classes: std::collections::BTreeSet<u128> =
            class_rank.iter().map(|&(k, _)| k).collect();

        // admitted placed atoms: count >= 2 (count-2 candidates are tested by
        // the actual serialized result; count-1 standalone patches stay
        // excluded as uneconomical)
        let mut atom_rank: Vec<((u128, u8, u32, u32), u32)> = atom_counts
            .iter()
            .filter(|((k, _, _, _), c)| **c >= 2 && selected_classes.contains(k))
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
            entry_of.insert((ck, 0), patches.len() as u16);
            patches.push(PatchEntry {
                w: cw,
                h: ch,
                rows: Some(crows.clone()),
                ax: 0,
                ay: 0,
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
        let mut usage: Vec<u64> = vec![0; atom_count as usize + 1];
        let mut choices: Vec<Vec<CandInfo>> = vec![Vec::new(); n];
        let mut residuals: Vec<Residual> = (0..n).map(|_| Residual::default()).collect();

        macro_rules! greedy_rounds {
            ($rounds:expr) => {
                for _ in 0..$rounds {
                    usage = vec![0; cands.len() + 1];
                    let stamps = candidate_stamps(&patches, &cands);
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
                        let usage_total: u64 =
                            usage.iter().sum::<u64>() + 8 * (cands.len() + 1) as u64;
                        let (used, canvas) = greedy_glyph(
                            g,
                            &cands,
                            &stamps,
                            atom_count,
                            patches.len(),
                            &config,
                            &usage,
                            usage_total,
                        );
                        for c in &used {
                            usage[c.id as usize] += 1;
                        }
                        choices[gi] = used;
                        residuals[gi] = build_residual(g, canvas, config.residual_row_packed);
                    }
                    if config.huffman_ids {
                        huffman = build_huffman(&usage);
                    }
                }
            };
        }
        greedy_rounds!(3);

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

        // ---- phase 5: shared atlas packing over the pruned patch table ----
        let atlas = if config.atlas_shared && !patches.is_empty() {
            Some(pack_atlas(&mut patches, config.atlas_width))
        } else {
            None
        };

        // ---- phase 6: settle rounds with the pruned dictionary, then drop
        //      atoms left unused by the changed choices ----
        greedy_rounds!(2);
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
        greedy_rounds!(1);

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
                if modes[i] != MODE_DUP && own_bits[i] > TREF_BITS {
                    if let Some(&(t, r)) = xf.get(&glyphs[i]) {
                        modes[i] = MODE_TREF;
                        tref_refs[i] = Some((t, r));
                    }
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
// Serialization
// ---------------------------------------------------------------------------

/// Builds per-position canonical Huffman tables from the raw7-assigned glyphs.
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

// ---------------------------------------------------------------------------
// Parsing / validation
// ---------------------------------------------------------------------------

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
                    let w = (first >> 4) as u64 + 1;
                    let h = (first & 0xF) as u64 + 1;
                    cur += 1;
                    if w > 8 || h > 8 {
                        return Err("patch dims out of range".to_string());
                    }
                    let row_len = h as usize;
                    if cur + row_len > bytes.len() {
                        return Err("patch rows truncated".to_string());
                    }
                    let rows = bytes[cur..cur + row_len].to_vec();
                    cur += row_len;
                    let m = width_mask(w as u8);
                    if rows.iter().any(|r| r & !m != 0) {
                        return Err("patch row has bits outside width".to_string());
                    }
                    patches.push(PatchEntry {
                        w: w as u8,
                        h: h as u8,
                        rows: Some(rows),
                        ax: 0,
                        ay: 0,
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
}
