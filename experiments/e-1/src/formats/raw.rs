//! (a) The uncompressed direct-memory baseline.
//!
//! Every rank stores its glyph as 8 plain bytes, exactly as an embedded
//! device would hold a direct-memory bitmap. Size = 8 bytes per glyph plus a
//! tiny header; decode is a single 8-byte load; this is the floor every other
//! representation is measured against.

use crate::font::FontData;
use crate::formats::{FormatError, GlyphFormat, GlyphSource, blob, ids};
use crate::glyph::Glyph;
use crate::index::UnicodeIndex;

/// Uncompressed 8-bytes-per-glyph baseline.
pub struct Raw;

/// Payload: u32 rank count, then count x 8 raw glyph bytes.
struct RawSource<'a> {
    bytes: &'a [u8],
    count: usize,
    index: &'a UnicodeIndex,
}

impl GlyphFormat for Raw {
    fn id(&self) -> u8 {
        ids::RAW
    }

    fn name(&self) -> &'static str {
        "raw"
    }

    fn description(&self) -> &'static str {
        "uncompressed direct glyph bytes (8 B/glyph baseline)"
    }

    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        let count = font.glyph_count() as u32;
        let mut payload = Vec::with_capacity(4 + font.raw_glyph_bytes());
        payload.extend_from_slice(&count.to_le_bytes());
        for g in font.glyphs() {
            payload.extend_from_slice(&g.to_bytes());
        }
        Ok(blob::write(ids::RAW, &payload))
    }

    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        let payload = blob::read(blob_bytes, ids::RAW)?;
        if payload.len() < 4 {
            return Err(FormatError::Truncated);
        }
        let count = u32::from_le_bytes(payload[..4].try_into().expect("len")) as usize;
        if count != index.len() {
            return Err(FormatError::Malformed(
                "glyph count does not match unicode index",
            ));
        }
        let glyphs = &payload[4..];
        if glyphs.len() != count * Glyph::RAW_BYTES {
            return Err(FormatError::LengthMismatch);
        }
        Ok(Box::new(RawSource {
            bytes: glyphs,
            count,
            index,
        }))
    }
}

impl<'a> GlyphSource for RawSource<'a> {
    fn glyph_count(&self) -> usize {
        self.count
    }

    fn glyph(&self, rank: usize) -> Result<Glyph, FormatError> {
        if rank >= self.count {
            return Err(FormatError::RankOutOfRange);
        }
        let off = rank * Glyph::RAW_BYTES;
        Ok(Glyph::from_bytes(&self.bytes[off..off + Glyph::RAW_BYTES])
            .expect("slice length checked"))
    }

    fn index(&self) -> &UnicodeIndex {
        self.index
    }
}

#[cfg(test)]
mod tests {
    use crate::font::FontData;
    use crate::formats::{FormatError, GlyphFormat};
    use crate::glyph::Glyph;
    use crate::index::UnicodeIndex;

    fn sample() -> (FontData, UnicodeIndex) {
        let glyphs = [
            Glyph::from_rows([0x00, 0x7E, 0x40, 0x40, 0x40, 0x7E, 0x00, 0x00]),
            Glyph::from_rows([0xFF; 8]),
            Glyph::blank(),
        ];
        FontData::synthetic(&['L', 'M', 'N'], &glyphs)
    }

    #[test]
    fn roundtrip_and_size() {
        let (font, index) = sample();
        let fmt = super::Raw;
        let blob_bytes = fmt.encode(&font).unwrap();
        // 3 glyphs x 8 B + 4 B count + 10 B header + 4 B checksum.
        assert_eq!(blob_bytes.len(), 3 * 8 + 18);
        let src = fmt.open(&blob_bytes, &index).unwrap();
        assert_eq!(src.glyph_count(), 3);
        for (r, want) in font.glyphs().iter().enumerate() {
            assert_eq!(src.glyph(r).unwrap(), *want);
        }
        assert_eq!(src.glyph(3), Err(FormatError::RankOutOfRange));
        assert_eq!(src.glyph_by_unicode('M'), Some(font.glyphs()[1]));
        assert_eq!(src.glyph_by_unicode('Z'), None);
    }

    #[test]
    fn deterministic() {
        let (font, _) = sample();
        assert!(super::Raw.encode_twice_is_identical(&font).unwrap());
    }

    #[test]
    fn malformed_inputs_rejected() {
        let (font, index) = sample();
        let blob_bytes = super::Raw.encode(&font).unwrap();
        for n in 0..blob_bytes.len() {
            assert!(super::Raw.open(&blob_bytes[..n], &index).is_err(), "n={n}");
        }
        let mut corrupt = blob_bytes.clone();
        let mid = corrupt.len() / 2;
        corrupt[mid] ^= 0x55;
        assert!(super::Raw.open(&corrupt, &index).is_err());
        // Wrong format id in header.
        let mut wrong_id = blob_bytes.clone();
        wrong_id[4] = 99;
        assert!(matches!(
            super::Raw.open(&wrong_id, &index),
            Err(FormatError::IdMismatch { .. })
        ));
    }

    #[test]
    fn mismatched_index_rejected() {
        let (font, index) = sample();
        let blob_bytes = super::Raw.encode(&font).unwrap();
        let (small, small_index) = FontData::synthetic(&font.scalars()[..1], &font.glyphs()[..1]);
        assert_ne!(small.glyph_count(), font.glyph_count());
        assert!(matches!(
            super::Raw.open(&blob_bytes, &small_index),
            Err(FormatError::Malformed(_))
        ));
        assert!(super::Raw.open(&blob_bytes, &index).is_ok());
    }

    #[test]
    fn empty_font() {
        let (font, index) = FontData::synthetic(&[], &[]);
        let blob_bytes = super::Raw.encode(&font).unwrap();
        let src = super::Raw.open(&blob_bytes, &index).unwrap();
        assert_eq!(src.glyph_count(), 0);
        assert_eq!(src.glyph(0), Err(FormatError::RankOutOfRange));
        assert_eq!(src.glyph_by_unicode('a'), None);
    }
}
