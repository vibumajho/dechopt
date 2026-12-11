//! The representation registry: a trait plus concrete encodings.
//!
//! Every representation owns a deterministic disk encoding (`encode`),
//! a checked loader (`open`) that keeps the data compressed in memory, exact
//! single-glyph decode, and its encoded byte length (`blob.len()`).
//!
//! Adding a fifth (sixth, ...) representation — e.g. a parts-based font —
//! means implementing [`GlyphFormat`] (and returning a [`GlyphSource`] from
//! `open`) and pushing it onto the list returned by [`all_formats`]; nothing
//! else in the experiment needs rewriting. Format ids 0..=4 are taken by the
//! built-ins here; ids 5..=255 are free for extensions such as `parts`.

pub mod dedup;
pub mod huffman;
pub mod packed7;
pub mod parts_codec;
pub mod predictive;
pub mod raw;
pub mod rowdict;
pub mod trained;

use std::fmt;

use crate::font::FontData;
use crate::glyph::Glyph;
use crate::index::UnicodeIndex;

/// Common blob framing, shared by all glyph-stream formats.
///
/// Layout (all integers little-endian):
/// `magic "E1GF"` (4) | format id (1) | version = 1 (1) |
/// payload length u32 | payload (N) | FNV-1a32(payload) (4)
pub mod blob {
    use super::FormatError;

    pub const MAGIC: [u8; 4] = *b"E1GF";
    pub const VERSION: u8 = 1;
    pub const HEADER: usize = 10;
    pub const CHECKSUM: usize = 4;

    pub fn write(id: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER + payload.len() + CHECKSUM);
        out.extend_from_slice(&MAGIC);
        out.push(id);
        out.push(VERSION);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        let sum = crate::checksum::fnv1a32(payload);
        out.extend_from_slice(&sum.to_le_bytes());
        out
    }

    /// Validate framing and return the payload slice.
    pub fn read(bytes: &[u8], expected_id: u8) -> Result<&[u8], FormatError> {
        if bytes.len() < HEADER + CHECKSUM {
            return Err(FormatError::Truncated);
        }
        if bytes[0..4] != MAGIC {
            return Err(FormatError::BadMagic);
        }
        if bytes[4] != expected_id {
            return Err(FormatError::IdMismatch {
                got: bytes[4],
                expected: expected_id,
            });
        }
        if bytes[5] != VERSION {
            return Err(FormatError::BadVersion);
        }
        let payload_len = u32::from_le_bytes(bytes[6..10].try_into().expect("header len")) as usize;
        if bytes.len() != HEADER + payload_len + CHECKSUM {
            return Err(FormatError::LengthMismatch);
        }
        let payload = &bytes[HEADER..HEADER + payload_len];
        let sum = u32::from_le_bytes(
            bytes[bytes.len() - CHECKSUM..]
                .try_into()
                .expect("checksum len"),
        );
        if crate::checksum::fnv1a32(payload) != sum {
            return Err(FormatError::BadChecksum);
        }
        Ok(payload)
    }
}

/// Errors from encoding or decoding a representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FormatError {
    BadMagic,
    BadVersion,
    IdMismatch {
        got: u8,
        expected: u8,
    },
    Truncated,
    LengthMismatch,
    BadChecksum,
    /// Structurally invalid payload (bad table, bad block offsets, ...).
    Malformed(&'static str),
    /// The embedded codec rejected its own bytes (dynamic detail).
    Parts(String),
    /// Huffman tree could not satisfy the depth limit for this data.
    CodeTooDeep,
    /// Rank requested past the end of the glyph table.
    RankOutOfRange,
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FormatError::BadMagic => write!(f, "bad blob magic"),
            FormatError::BadVersion => write!(f, "unsupported blob version"),
            FormatError::IdMismatch { got, expected } => {
                write!(f, "blob id {got} does not match format id {expected}")
            }
            FormatError::Truncated => write!(f, "blob truncated"),
            FormatError::LengthMismatch => write!(f, "blob length mismatch"),
            FormatError::BadChecksum => write!(f, "blob checksum mismatch"),
            FormatError::Malformed(why) => write!(f, "malformed blob: {why}"),
            FormatError::Parts(why) => write!(f, "parts font rejected: {why}"),
            FormatError::CodeTooDeep => write!(f, "huffman code depth limit exceeded"),
            FormatError::RankOutOfRange => write!(f, "rank out of range"),
        }
    }
}

impl std::error::Error for FormatError {}

/// A decoded, still-compressed font representation.
///
/// Glyph bytes are decompressed exactly one glyph at a time, on demand; the
/// encoded stream stays as-is in memory.
pub trait GlyphSource {
    fn glyph_count(&self) -> usize;
    /// Exact decode of one glyph by dense rank (0-based).
    fn glyph(&self, rank: usize) -> Result<Glyph, FormatError>;
    /// The shared Unicode index this source was opened with.
    fn index(&self) -> &UnicodeIndex;
    /// Number of sparse exception/model entries, when the format keeps such
    /// a table (`None` for formats without one). Introspection for reports.
    fn exception_count(&self) -> Option<usize> {
        None
    }
    /// Unicode lookup + exact decode with explicit decode errors:
    /// `Ok(None)` = codepoint has no glyph (missing), `Err` = the accepted
    /// blob failed to decode that glyph (a bug or corruption that passed
    /// validation). Benchmarks and new callers should prefer this over
    /// [`GlyphSource::glyph_by_unicode`].
    fn decode_by_unicode(&self, cp: char) -> Result<Option<Glyph>, FormatError> {
        // index.rank returns Option (membership), not a decode failure, so
        // only the glyph decode below is fallible here.
        let Some(rank) = self.index().rank(cp) else {
            return Ok(None);
        };
        if rank >= self.glyph_count() {
            return Ok(None);
        }
        Ok(Some(self.glyph(rank)?))
    }
    /// Compat wrapper over [`GlyphSource::decode_by_unicode`] that swallows
    /// decode errors into `None`, making them indistinguishable from missing
    /// codepoints. Kept for existing callers; prefer `decode_by_unicode`.
    fn glyph_by_unicode(&self, cp: char) -> Option<Glyph> {
        self.decode_by_unicode(cp).ok().flatten()
    }
}

/// One glyph representation (format or variant).
pub trait GlyphFormat: Sync {
    /// Stable small-integer id stored in the blob header.
    fn id(&self) -> u8;
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    /// Deterministic disk encoding. Calling this twice must produce
    /// byte-identical output.
    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError>;
    /// Checked load. The blob is validated (framing, tables, checksum) and
    /// kept compressed in memory.
    fn open<'a>(
        &self,
        blob: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError>;
    /// Convenience: encode determinism self-check (used by the CLI and tests).
    fn encode_twice_is_identical(&self, font: &FontData) -> Result<bool, FormatError> {
        let a = self.encode(font)?;
        let b = self.encode(font)?;
        Ok(a == b)
    }
}

/// Built-in format ids.
pub mod ids {
    pub const RAW: u8 = 0;
    pub const DEDUP: u8 = 1;
    pub const HUF_ROWPOS: u8 = 2;
    pub const HUF_PREVROW: u8 = 3;
    pub const ROWDICT: u8 = 4;
    pub const PACKED7: u8 = 5;
    pub const HUF_ROW16: u8 = 6;
    pub const HUF_ROW64: u8 = 7;
    pub const PARTS_FIRST: u8 = 12;
    pub const HUF7_ROW16: u8 = 17;
    pub const HUF7_ROW64: u8 = 18;
    pub const HUF7_SHARED: u8 = 19;
    pub const HUF7_BAND: u8 = 20;
    pub const HUF7_BAND_TRANSPOSE: u8 = 21;
    pub const TRAINED: u8 = 22;
    /// First id available to further extensions; 8..=11 predictive,
    /// 12..=16 parts, 17..=20 7-bit-body Huffman, 21 its transpose
    /// experiment, 22 the trained-atlas codec.
    pub const EXTENSION_BASE: u8 = 23;
}

/// The registry: every representation this experiment compares, in id order.
/// Built-ins first, then the predictive adapters (8..=11), then the parts
/// adapters (12..=16).
pub fn all_formats() -> Vec<Box<dyn GlyphFormat>> {
    let mut all: Vec<Box<dyn GlyphFormat>> = vec![
        Box::new(raw::Raw),
        Box::new(dedup::Dedup),
        Box::new(huffman::RowHuffman::ROW8),
        Box::new(huffman::RowHuffman::ROW16),
        Box::new(huffman::RowHuffman::ROW64),
        Box::new(huffman::PrevRowHuffman),
        Box::new(rowdict::RowDict),
        Box::new(packed7::Packed7),
    ];
    all.extend(predictive::formats());
    all.extend(parts_codec::formats());
    // 7-bit-body Huffman refinement, after parts in id order.
    all.push(Box::new(huffman::Huf7Row16));
    all.push(Box::new(huffman::Huf7Row64));
    all.push(Box::new(huffman::Huf7Shared64));
    all.push(Box::new(huffman::Huf7Band64));
    all.push(Box::new(huffman::Huf7Band64Transpose));
    // Trained-atlas codec, after the transpose experiment in id order.
    all.extend(trained::formats());
    all
}
