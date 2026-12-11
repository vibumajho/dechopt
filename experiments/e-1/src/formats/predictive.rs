//! (d4) Static-context predictive range coding.
//!
//! Four [`GlyphFormat`] wrappers around [`crate::range`], one per candidate
//! configuration.  Encoding converts the shared [`FontData`] glyphs to their
//! canonical 8 row bytes, asks [`RangeFont`] to train its static model and
//! arithmetic-code them, then frames the complete `RNG1` payload with the
//! common [`blob`] layout.
//!
//! Opening validates the common framing, parses the range payload with all of
//! its structural checks, verifies that its glyph count matches the shared
//! Unicode index, and keeps the arithmetic-coded block bytes compressed in
//! memory.  Each single-glyph decode starts at the containing block boundary;
//! no earlier block and no whole-font scan is involved.

use crate::font::FontData;
use crate::formats::{FormatError, GlyphFormat, GlyphSource, blob};
use crate::glyph::Glyph;
use crate::index::UnicodeIndex;
use crate::range::{RangeConfig, RangeFont, candidate_configs};

/// Stable registry ids for the four predictive-range configurations, in
/// [`formats`] order.
pub const IDS: [u8; 4] = [8, 9, 10, 11];

/// Static names for the four configurations.  These match the corresponding
/// [`RangeConfig::label`] values, but are necessarily static strings because
/// [`GlyphFormat::name`] returns `&'static str`.
pub const NAMES: [&str; 4] = [
    "position-b64-p12-a2",
    "edge-b32-p10-a4",
    "neighborhood-b64-p12-a2",
    "wide-b128-p14-a8",
];

const DESCRIPTIONS: [&str; 4] = [
    "static position-only binary arithmetic coding, 64-glyph blocks",
    "static edge-context binary arithmetic coding, 32-glyph blocks",
    "static 2D-neighbourhood binary arithmetic coding, 64-glyph blocks",
    "static wide 2D-neighbourhood binary arithmetic coding, 128-glyph blocks",
];

/// One predictive-range representation, parameterized by a [`RangeConfig`].
#[derive(Clone, Copy, Debug)]
pub struct PredictiveRange {
    id: u8,
    name: &'static str,
    description: &'static str,
    config: RangeConfig,
}

impl PredictiveRange {
    /// Build a representation with an explicit registry id, names, and range
    /// configuration.  [`formats`] uses the four canonical combinations.
    pub const fn new(
        id: u8,
        name: &'static str,
        description: &'static str,
        config: RangeConfig,
    ) -> Self {
        Self {
            id,
            name,
            description,
            config,
        }
    }

    /// The range configuration this representation encodes with.
    pub fn config(&self) -> RangeConfig {
        self.config
    }
}

/// The four canonical variants, in id order.
fn variants() -> Vec<PredictiveRange> {
    let configs = candidate_configs();
    debug_assert_eq!(configs.len(), IDS.len());
    IDS.iter()
        .copied()
        .zip(NAMES)
        .zip(DESCRIPTIONS)
        .zip(configs)
        .map(|(((id, name), description), config)| {
            PredictiveRange::new(id, name, description, config)
        })
        .collect()
}

/// All predictive-range formats, in ascending id order (`8..=11`).
pub fn formats() -> Vec<Box<dyn GlyphFormat>> {
    variants()
        .into_iter()
        .map(|format| Box::new(format) as Box<dyn GlyphFormat>)
        .collect()
}

impl GlyphFormat for PredictiveRange {
    fn id(&self) -> u8 {
        self.id
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn description(&self) -> &'static str {
        self.description
    }

    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        let glyphs: Vec<[u8; 8]> = font.glyphs().iter().map(|glyph| glyph.rows()).collect();
        let range_font = RangeFont::encode(&glyphs, self.config);
        if range_font.len() != font.glyph_count() {
            // RangeFont has a finite u32-offset capacity; never emit a blob
            // whose glyph count silently disagrees with the shared index.
            return Err(FormatError::Malformed(
                "too many glyphs for predictive range coding",
            ));
        }
        Ok(blob::write(self.id, &range_font.to_bytes()))
    }

    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        let payload = blob::read(blob_bytes, self.id)?;
        let range_font = RangeFont::from_bytes(payload)
            .map_err(|_| FormatError::Malformed("invalid predictive range payload"))?;
        if range_font.len() != index.len() {
            return Err(FormatError::Malformed(
                "predictive range glyph count does not match the Unicode index",
            ));
        }
        Ok(Box::new(PredictiveSource { range_font, index }))
    }
}

/// A still-compressed predictive-range font plus the shared index.
struct PredictiveSource<'a> {
    range_font: RangeFont,
    index: &'a UnicodeIndex,
}

impl<'a> GlyphSource for PredictiveSource<'a> {
    fn glyph_count(&self) -> usize {
        self.range_font.len()
    }

    fn glyph(&self, rank: usize) -> Result<Glyph, FormatError> {
        if rank >= self.range_font.len() {
            return Err(FormatError::RankOutOfRange);
        }
        self.range_font
            .decode(rank)
            .map(Glyph::from_rows)
            .ok_or(FormatError::Malformed(
                "predictive range glyph decode failed",
            ))
    }

    fn index(&self) -> &UnicodeIndex {
        self.index
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::blob;
    use crate::range::candidate_configs;

    fn sample_font() -> (FontData, UnicodeIndex) {
        let glyphs = [
            Glyph::from_rows([0x00, 0x7E, 0x40, 0x40, 0x40, 0x7E, 0x00, 0x00]),
            Glyph::from_rows([0xFF; 8]),
            Glyph::blank(),
        ];
        FontData::synthetic(&['L', 'M', 'N'], &glyphs)
    }

    /// 140 varied glyphs: more than one block for all four candidates
    /// (32/64/64/128 glyph blocks), including blank and dense patterns.
    fn varied_font() -> (FontData, UnicodeIndex) {
        let count = 140usize;
        let mut glyphs = Vec::with_capacity(count);
        for index in 0..count {
            let mut rows = [0u8; 8];
            for (row, byte) in rows.iter_mut().enumerate() {
                *byte = (index as u8)
                    .wrapping_mul(37)
                    .wrapping_add((row as u8).wrapping_mul(29))
                    ^ (index as u8).rotate_left(row as u32 & 7);
            }
            if index % 11 == 0 {
                rows = [0u8; 8];
            }
            if index % 13 == 0 {
                rows = [0xFFu8; 8];
            }
            glyphs.push(Glyph::from_rows(rows));
        }
        let scalars: Vec<char> = (0..count)
            .map(|index| char::from_u32(0x3040 + index as u32 * 3).expect("valid scalar"))
            .collect();
        FontData::synthetic(&scalars, &glyphs)
    }

    #[test]
    fn registry_ids_names_and_configs() {
        let variants = super::variants();
        assert_eq!(variants.len(), 4);
        let candidates = candidate_configs();
        assert_eq!(candidates.len(), 4);
        let expected = [
            (8u8, "position-b64-p12-a2"),
            (9, "edge-b32-p10-a4"),
            (10, "neighborhood-b64-p12-a2"),
            (11, "wide-b128-p14-a8"),
        ];
        for (index, (variant, &(id, name))) in variants.iter().zip(expected.iter()).enumerate() {
            assert_eq!(variant.id(), id);
            assert_eq!(variant.name(), name);
            assert_eq!(variant.config(), candidates[index]);
            assert_eq!(variant.name(), variant.config().label());
            assert!(!variant.description().is_empty());
        }

        let formats = super::formats();
        assert_eq!(formats.len(), 4);
        assert_eq!(
            formats.iter().map(|format| format.id()).collect::<Vec<_>>(),
            vec![8, 9, 10, 11]
        );
        for (format, &(id, name)) in formats.iter().zip(expected.iter()) {
            assert_eq!(format.id(), id);
            assert_eq!(format.name(), name);
        }
    }

    #[test]
    fn tiny_font_roundtrip_through_common_framing() {
        let (font, index) = sample_font();
        for format in super::formats() {
            let blob_bytes = format.encode(&font).unwrap();
            assert_eq!(&blob_bytes[0..4], &blob::MAGIC);
            assert_eq!(blob_bytes[4], format.id());

            // The framed payload is exactly the complete RNG1 representation.
            let payload = blob::read(&blob_bytes, format.id()).unwrap();
            assert_eq!(&payload[0..4], b"RNG1");
            let range_font = RangeFont::from_bytes(payload).unwrap();
            assert_eq!(range_font.len(), font.glyph_count());

            let src = format.open(&blob_bytes, &index).unwrap();
            assert_eq!(src.glyph_count(), font.glyph_count());
            assert_eq!(src.index(), &index);
            for (rank, want) in font.glyphs().iter().enumerate() {
                assert_eq!(
                    src.glyph(rank).unwrap(),
                    *want,
                    "{} rank {}",
                    format.name(),
                    rank
                );
            }
            assert_eq!(
                src.glyph(font.glyph_count()),
                Err(FormatError::RankOutOfRange)
            );
        }
    }

    #[test]
    fn multi_block_font_roundtrip() {
        let (font, index) = varied_font();
        for format in super::formats() {
            let blob_bytes = format.encode(&font).unwrap();
            let src = format.open(&blob_bytes, &index).unwrap();
            assert_eq!(src.glyph_count(), font.glyph_count());
            for (rank, want) in font.glyphs().iter().enumerate() {
                assert_eq!(
                    src.glyph(rank).unwrap(),
                    *want,
                    "{} rank {rank}",
                    format.name()
                );
            }
        }
    }

    #[test]
    fn unicode_lookup_and_missing() {
        let (font, index) = sample_font();
        for format in super::formats() {
            let blob_bytes = format.encode(&font).unwrap();
            let src = format.open(&blob_bytes, &index).unwrap();
            for (rank, &scalar) in font.scalars().iter().enumerate() {
                assert_eq!(src.glyph_by_unicode(scalar), Some(font.glyphs()[rank]));
            }
            assert_eq!(src.glyph_by_unicode('Z'), None);
            assert_eq!(src.glyph_by_unicode('\u{10FFFF}'), None);
        }
    }

    #[test]
    fn glyph_count_mismatch_is_rejected() {
        let (font, _) = sample_font();
        // Same-shaped index with the wrong number of ranks.
        let wrong_index = UnicodeIndex::from_sorted(&['A', 'B']).unwrap();
        for format in super::formats() {
            let blob_bytes = format.encode(&font).unwrap();
            assert!(matches!(
                format.open(&blob_bytes, &wrong_index),
                Err(FormatError::Malformed(_))
            ));
        }
    }

    #[test]
    fn deterministic_encoding() {
        let (font, _) = sample_font();
        for format in super::formats() {
            assert!(format.encode_twice_is_identical(&font).unwrap());
        }
        let (font, _) = varied_font();
        for format in super::formats() {
            assert!(format.encode_twice_is_identical(&font).unwrap());
        }
    }

    #[test]
    fn truncated_blobs_rejected() {
        let (font, index) = sample_font();
        for format in super::formats() {
            let blob_bytes = format.encode(&font).unwrap();
            for prefix_len in 0..blob_bytes.len() {
                assert!(
                    format.open(&blob_bytes[..prefix_len], &index).is_err(),
                    "{} accepted truncated prefix {}/{}",
                    format.name(),
                    prefix_len,
                    blob_bytes.len()
                );
            }
        }
    }

    #[test]
    fn corrupt_payloads_rejected() {
        let (font, index) = sample_font();
        for format in super::formats() {
            let blob_bytes = format.encode(&font).unwrap();

            // Checksum corruption: framing must reject it.
            let mut bad_checksum = blob_bytes.clone();
            let last = bad_checksum.len() - 1;
            bad_checksum[last] ^= 0xFF;
            assert!(matches!(
                format.open(&bad_checksum, &index),
                Err(FormatError::BadChecksum)
            ));

            // Payload corruption with a repaired checksum: RangeFont's own
            // checked parser must reject it, surfaced as FormatError.
            let mut bad_payload = blob_bytes.clone();
            bad_payload[blob::HEADER] ^= 0xFF; // RNG1 magic byte
            repair_checksum(&mut bad_payload);
            assert!(matches!(
                format.open(&bad_payload, &index),
                Err(FormatError::Malformed(_))
            ));
        }
    }

    #[test]
    fn wrong_id_and_trailing_bytes_rejected() {
        let (font, index) = sample_font();
        let formats = super::formats();
        let first = &formats[0];
        let second = &formats[1];
        let blob_bytes = first.encode(&font).unwrap();
        assert!(matches!(
            second.open(&blob_bytes, &index),
            Err(FormatError::IdMismatch { .. })
        ));

        let mut extended = blob_bytes;
        extended.push(0);
        assert!(matches!(
            first.open(&extended, &index),
            Err(FormatError::LengthMismatch)
        ));
    }

    #[test]
    fn empty_font_roundtrip() {
        let (font, index) = FontData::synthetic(&[], &[]);
        for format in super::formats() {
            let blob_bytes = format.encode(&font).unwrap();
            let src = format.open(&blob_bytes, &index).unwrap();
            assert_eq!(src.glyph_count(), 0);
            assert_eq!(src.glyph(0), Err(FormatError::RankOutOfRange));
            assert_eq!(src.glyph_by_unicode('a'), None);
        }
    }

    fn repair_checksum(bytes: &mut [u8]) {
        let payload_len = u32::from_le_bytes(bytes[6..10].try_into().expect("header")) as usize;
        let payload = &bytes[blob::HEADER..blob::HEADER + payload_len];
        let sum = crate::checksum::fnv1a32(payload);
        let n = bytes.len();
        bytes[n - blob::CHECKSUM..].copy_from_slice(&sum.to_le_bytes());
    }
}
