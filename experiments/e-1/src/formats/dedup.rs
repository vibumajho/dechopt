//! (b) Exact whole-glyph deduplication.
//!
//! The atlas repeats identical bitmaps across characters (blank-row kanji
//! pieces, identical kana segments, identical box shapes). This format keeps
//! one copy of each distinct 8x8 glyph — stored ascending by bit value for
//! determinism — and a u16 glyph id per rank.
//!
//! Size = 8 bytes per *unique* glyph + 2 bytes per rank + headers. Decode is
//! a u16-indexed table load; lookup is index -> rank -> id -> table load.

use crate::font::FontData;
use crate::formats::{FormatError, GlyphFormat, GlyphSource, blob, ids};
use crate::glyph::Glyph;
use crate::index::UnicodeIndex;

/// Whole-glyph deduplication.
pub struct Dedup;

/// Payload: u32 rank count | u16 unique count | unique x 8 B (ascending) |
/// rank count x u16 glyph ids.
struct DedupSource<'a> {
    glyphs_bytes: &'a [u8],
    ids_bytes: &'a [u8],
    rank_count: usize,
    unique_count: usize,
    index: &'a UnicodeIndex,
}

impl DedupSource<'_> {
    fn glyph_at_id(&self, id: usize) -> Glyph {
        let off = id * Glyph::RAW_BYTES;
        Glyph::from_bytes(&self.glyphs_bytes[off..off + Glyph::RAW_BYTES])
            .expect("validated on open")
    }
}

impl GlyphFormat for Dedup {
    fn id(&self) -> u8 {
        ids::DEDUP
    }

    fn name(&self) -> &'static str {
        "dedup"
    }

    fn description(&self) -> &'static str {
        "exact whole-glyph deduplication (glyph table + u16 ids)"
    }

    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        let rank_count = font.glyph_count() as u32;
        // Sort distinct glyph bitmaps ascending; map rank -> unique id.
        let mut table: Vec<Glyph> = font.glyphs().to_vec();
        table.sort_unstable();
        table.dedup();

        let mut payload = Vec::with_capacity(6 + table.len() * 8 + font.glyph_count() * 2);
        payload.extend_from_slice(&rank_count.to_le_bytes());
        payload.extend_from_slice(&(table.len() as u16).to_le_bytes());
        for g in &table {
            payload.extend_from_slice(&g.to_bytes());
        }
        for g in font.glyphs() {
            let id = table
                .binary_search(g)
                .expect("glyph came from the same font") as u16;
            payload.extend_from_slice(&id.to_le_bytes());
        }
        if table.len() > u16::MAX as usize {
            return Err(FormatError::Malformed("too many unique glyphs"));
        }
        Ok(blob::write(ids::DEDUP, &payload))
    }

    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        let payload = blob::read(blob_bytes, ids::DEDUP)?;
        if payload.len() < 6 {
            return Err(FormatError::Truncated);
        }
        let rank_count = u32::from_le_bytes(payload[..4].try_into().expect("len")) as usize;
        if rank_count != index.len() {
            return Err(FormatError::Malformed(
                "glyph count does not match unicode index",
            ));
        }
        let unique_count = u16::from_le_bytes(payload[4..6].try_into().expect("len")) as usize;
        let glyphs_len = unique_count
            .checked_mul(Glyph::RAW_BYTES)
            .ok_or(FormatError::Malformed("unique glyph table overflows"))?;
        let ids_len = rank_count
            .checked_mul(2)
            .ok_or(FormatError::Malformed("rank id table overflows"))?;
        let glyphs_bytes = payload
            .get(6..6 + glyphs_len)
            .ok_or(FormatError::Truncated)?;
        let ids_bytes = payload
            .get(6 + glyphs_len..6 + glyphs_len + ids_len)
            .ok_or(FormatError::Truncated)?;
        // Validate every id now so decode paths cannot fail later, and the
        // glyph table must be strictly ascending (deterministic, no dupes).
        // Ordering compares `Glyph` values, the same total order the encoder
        // sorted with (not the raw little-endian u64 view).
        let mut prev: Option<Glyph> = None;
        for chunk in glyphs_bytes.chunks_exact(Glyph::RAW_BYTES) {
            let g = Glyph::from_bytes(chunk).expect("slice length checked");
            if prev.is_some_and(|p| g <= p) {
                return Err(FormatError::Malformed("glyph table not strictly ascending"));
            }
            prev = Some(g);
        }
        for id_bytes in ids_bytes.chunks_exact(2) {
            let id = u16::from_le_bytes(id_bytes.try_into().expect("len")) as usize;
            if id >= unique_count {
                return Err(FormatError::Malformed("glyph id out of table range"));
            }
        }
        Ok(Box::new(DedupSource {
            glyphs_bytes,
            ids_bytes,
            rank_count,
            unique_count,
            index,
        }))
    }
}

impl<'a> GlyphSource for DedupSource<'a> {
    fn glyph_count(&self) -> usize {
        self.rank_count
    }

    fn glyph(&self, rank: usize) -> Result<Glyph, FormatError> {
        if rank >= self.rank_count {
            return Err(FormatError::RankOutOfRange);
        }
        let off = rank * 2;
        let id = u16::from_le_bytes(self.ids_bytes[off..off + 2].try_into().expect("len"));
        debug_assert!((id as usize) < self.unique_count);
        Ok(self.glyph_at_id(id as usize))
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

    /// A font where ranks 0 and 2 share the same bitmap.
    fn sample() -> (FontData, UnicodeIndex) {
        let g1 = Glyph::from_rows([0x7E; 8]);
        let glyphs = [g1, Glyph::from_rows([0x81, 0x42, 0, 0, 0, 0, 0, 0]), g1];
        FontData::synthetic(&['x', 'y', 'z'], &glyphs)
    }

    #[test]
    fn roundtrip_with_shared_glyphs() {
        let (font, index) = sample();
        let blob_bytes = super::Dedup.encode(&font).unwrap();
        // Header(10)+count(4)+unique(2)+2 unique x 8 + 3 ids x 2 + checksum(4).
        assert_eq!(blob_bytes.len(), 10 + 4 + 2 + 16 + 6 + 4);
        let src = super::Dedup.open(&blob_bytes, &index).unwrap();
        for (r, want) in font.glyphs().iter().enumerate() {
            assert_eq!(src.glyph(r).unwrap(), *want);
        }
        assert_eq!(src.glyph(3), Err(FormatError::RankOutOfRange));
        assert_eq!(src.glyph_by_unicode('x'), Some(font.glyphs()[0]));
        assert_eq!(src.glyph_by_unicode('y'), Some(font.glyphs()[1]));
        assert_eq!(src.glyph_by_unicode('z'), Some(font.glyphs()[0]));
        assert_eq!(src.glyph_by_unicode('w'), None);
    }

    #[test]
    fn deterministic() {
        let (font, _) = sample();
        assert!(super::Dedup.encode_twice_is_identical(&font).unwrap());
    }

    #[test]
    fn truncation_and_corruption() {
        let (font, index) = sample();
        let blob_bytes = super::Dedup.encode(&font).unwrap();
        for n in 0..blob_bytes.len() {
            assert!(
                super::Dedup.open(&blob_bytes[..n], &index).is_err(),
                "n={n}"
            );
        }
        // Flip a bit inside the glyph table (past framing, before ids).
        let mut corrupt = blob_bytes.clone();
        corrupt[16] ^= 0x01;
        assert!(super::Dedup.open(&corrupt, &index).is_err());
    }

    #[test]
    fn out_of_range_ids_rejected() {
        let (font, index) = sample();
        let blob_bytes = super::Dedup.encode(&font).unwrap();
        // The id table starts at 10+4+2+16=32. Set id 0 to an impossible 0x07.
        let mut bad = blob_bytes.clone();
        bad[32] = 0x07;
        // Repair the checksum so the structural validation is what rejects it.
        let sum = crate::checksum::fnv1a32(&bad[10..bad.len() - 4]).to_le_bytes();
        let n = bad.len();
        bad[n - 4..].copy_from_slice(&sum);
        assert!(matches!(
            super::Dedup.open(&bad, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn mismatched_index_rejected() {
        let (font, index) = sample();
        let blob_bytes = super::Dedup.encode(&font).unwrap();
        let (small, small_index) = FontData::synthetic(&font.scalars()[..2], &font.glyphs()[..2]);
        assert_ne!(small.glyph_count(), font.glyph_count());
        assert!(matches!(
            super::Dedup.open(&blob_bytes, &small_index),
            Err(FormatError::Malformed(_))
        ));
        assert!(super::Dedup.open(&blob_bytes, &index).is_ok());
    }

    #[test]
    fn empty_font() {
        let (font, index) = FontData::synthetic(&[], &[]);
        let blob_bytes = super::Dedup.encode(&font).unwrap();
        let src = super::Dedup.open(&blob_bytes, &index).unwrap();
        assert_eq!(src.glyph_count(), 0);
        assert_eq!(src.glyph(0), Err(FormatError::RankOutOfRange));
    }

    #[test]
    fn single_glyph() {
        let (font, index) = FontData::synthetic(&['あ'], &[Glyph::from_rows([0xFF; 8])]);
        let blob_bytes = super::Dedup.encode(&font).unwrap();
        let src = super::Dedup.open(&blob_bytes, &index).unwrap();
        assert_eq!(src.glyph(0).unwrap(), Glyph::from_rows([0xFF; 8]));
        assert_eq!(
            src.glyph_by_unicode('あ').unwrap(),
            Glyph::from_rows([0xFF; 8])
        );
        assert_eq!(src.glyph_by_unicode('い'), None);
    }
}
