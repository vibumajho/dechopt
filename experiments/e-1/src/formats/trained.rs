//! Wrapper that exposes the deterministically trained shared-atlas font
//! behind the common [`GlyphFormat`] interface.
//!
//! Encoding runs [`crate::train::train`] with the fixed default
//! configuration (seed 42, 128 proxy generations over 4 islands × 16
//! individuals × 8 proposals each, 8 donors, 64x64 atlas, default worker
//! count) over candidate-config slot 2 (the atlas-shared wide
//! dictionary). `train` already guarantees the outcome is never larger than
//! the no-atlas floor — it *is* the floor font when no trained atlas
//! candidate strictly improved on it — so this format is bounded by the
//! floor by construction. The winning MPT3 bytes are framed with the common
//! blob framing (id 22) exactly like every other representation.
//!
//! Decoding is delegation: common framing → checked
//! [`PartsFont::from_bytes`] → a source that owns the font (still bit-packed
//! in memory) and borrows the shared Unicode index. Same seed ⇒ same bytes.

use crate::font::FontData;
use crate::formats::{FormatError, GlyphFormat, GlyphSource, blob, ids};
use crate::index::UnicodeIndex;
use crate::parts::{PartsConfig, PartsFont};
use crate::train::{self, TrainConfig};

/// The trained codec uses candidate-config slot 2 (atlas-shared wide
/// dictionary), matching the parts-atlas variant's requirements.
pub const TRAINED_CONFIG_SLOT: usize = 2;

/// Deterministically trained shared-atlas parts codec.
pub struct TrainedParts;

impl GlyphFormat for TrainedParts {
    fn id(&self) -> u8 {
        ids::TRAINED
    }

    fn name(&self) -> &'static str {
        "trained-parts"
    }

    fn description(&self) -> &'static str {
        "deterministically trained shared atlas (default config, seed 42) over the atlas-shared wide dictionary"
    }

    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        let mut configs: Vec<PartsConfig> = crate::parts::candidate_configs();
        debug_assert!(TRAINED_CONFIG_SLOT < configs.len());
        let config = configs.swap_remove(TRAINED_CONFIG_SLOT);
        let glyphs: Vec<[u8; 8]> = font.glyphs().iter().map(|g| g.to_bytes()).collect();
        let outcome =
            train::train(&glyphs, TrainConfig::default(), config).map_err(FormatError::Parts)?;
        if outcome.font.glyph_count() != font.glyph_count() {
            return Err(FormatError::Malformed("trained glyph count mismatch"));
        }
        // The trained MPT3 bytes, framed with the common blob framing.
        Ok(blob::write(ids::TRAINED, &outcome.font.to_bytes()))
    }

    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        let payload = blob::read(blob_bytes, ids::TRAINED)?;
        let parts_font = PartsFont::from_bytes(payload).map_err(FormatError::Parts)?;
        if parts_font.glyph_count() != index.len() {
            return Err(FormatError::Malformed(
                "trained glyph count does not match unicode index",
            ));
        }
        Ok(Box::new(crate::formats::parts_codec::PartsSource::new(
            parts_font, index,
        )))
    }
}

/// The trained adapter, as pushed onto the registry.
pub fn formats() -> Vec<Box<dyn GlyphFormat>> {
    vec![Box::new(TrainedParts)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glyph::Glyph;

    /// A small but multi-block font (two 32-glyph skip blocks) with row
    /// repetition, duplicates, and blank glyphs.
    fn sample_font() -> (FontData, UnicodeIndex) {
        let mut glyphs = Vec::new();
        for i in 0..64usize {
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
            glyphs.push(Glyph::from_rows(rows));
        }
        glyphs[9] = glyphs[1];
        glyphs[40] = Glyph::blank();
        let scalars: Vec<char> = (0u32..glyphs.len() as u32)
            .map(|i| char::from_u32(0x4E00 + i * 3).expect("scalar"))
            .collect();
        FontData::synthetic(&scalars, &glyphs)
    }

    #[test]
    fn id_and_registry_slot() {
        assert_eq!(TrainedParts.id(), 22);
        assert_eq!(
            crate::formats::ids::EXTENSION_BASE,
            23,
            "trained occupies id 22"
        );
        // The config slot the wrapper uses is the atlas-shared candidate.
        let configs = crate::parts::candidate_configs();
        assert!(configs[TRAINED_CONFIG_SLOT].atlas_shared);
    }

    #[test]
    fn common_framing_wraps_mpt3() {
        let (font, _) = sample_font();
        let blob_bytes = TrainedParts.encode(&font).unwrap();
        assert_eq!(&blob_bytes[0..4], b"E1GF");
        assert_eq!(blob_bytes[4], 22);
        let payload = blob::read(&blob_bytes, 22).expect("framing valid");
        assert_eq!(&payload[0..4], b"MPT3");
        assert!(PartsFont::from_bytes(payload).is_ok());
    }

    #[test]
    fn multi_block_exact_roundtrip() {
        let (font, index) = sample_font();
        let blob_bytes = TrainedParts.encode(&font).unwrap();
        let src = TrainedParts.open(&blob_bytes, &index).unwrap();
        assert_eq!(src.glyph_count(), font.glyph_count());
        for (r, want) in font.glyphs().iter().enumerate() {
            assert_eq!(src.glyph(r).unwrap(), *want, "rank {r}");
        }
        assert_eq!(
            src.glyph(font.glyph_count()),
            Err(FormatError::RankOutOfRange)
        );
    }

    #[test]
    fn unicode_lookup_and_missing() {
        let (font, index) = sample_font();
        let blob_bytes = TrainedParts.encode(&font).unwrap();
        let src = TrainedParts.open(&blob_bytes, &index).unwrap();
        // Result-returning lookup: present scalars decode exactly, missing
        // codepoints are Ok(None).
        for (r, &cp) in font.scalars().iter().enumerate() {
            assert_eq!(
                src.decode_by_unicode(cp).unwrap(),
                Some(font.glyphs()[r]),
                "scalar {cp:?}"
            );
        }
        assert_eq!(src.decode_by_unicode('A').unwrap(), None);
        assert_eq!(src.decode_by_unicode('\u{10FFFF}').unwrap(), None);
    }

    #[test]
    fn deterministic_same_seed() {
        let (font, _) = sample_font();
        assert_eq!(
            TrainedParts.encode(&font).unwrap(),
            TrainedParts.encode(&font).unwrap(),
            "same seed and glyphs must produce identical bytes"
        );
    }

    #[test]
    fn truncation_rejected() {
        let (font, index) = sample_font();
        let blob_bytes = TrainedParts.encode(&font).unwrap();
        for n in 0..blob_bytes.len() {
            assert!(
                TrainedParts.open(&blob_bytes[..n], &index).is_err(),
                "truncated at {n} must fail"
            );
        }
    }

    #[test]
    fn corruption_rejected() {
        let (font, index) = sample_font();
        let mut blob_bytes = TrainedParts.encode(&font).unwrap();
        let mid = blob_bytes.len() / 2;
        blob_bytes[mid] ^= 0x5A;
        assert!(TrainedParts.open(&blob_bytes, &index).is_err());
    }

    #[test]
    fn count_mismatch_rejected() {
        let (font, index) = sample_font();
        let blob_bytes = TrainedParts.encode(&font).unwrap();
        let half = font.glyph_count() / 2;
        let scalars: Vec<char> = scalars()[..half].to_vec();
        let (_, small_index) = FontData::synthetic(&scalars, &font.glyphs()[..half]);
        assert!(matches!(
            TrainedParts.open(&blob_bytes, &small_index),
            Err(FormatError::Malformed(_))
        ));
        assert!(TrainedParts.open(&blob_bytes, &index).is_ok());
    }

    fn scalars() -> Vec<char> {
        (0u32..64)
            .map(|i| char::from_u32(0x4E00 + i * 3).expect("scalar"))
            .collect()
    }

    #[test]
    fn empty_and_single_glyph() {
        let (empty, empty_index) = FontData::synthetic(&[], &[]);
        let blob_bytes = TrainedParts.encode(&empty).unwrap();
        let src = TrainedParts.open(&blob_bytes, &empty_index).unwrap();
        assert_eq!(src.glyph_count(), 0);
        assert_eq!(src.glyph(0), Err(FormatError::RankOutOfRange));
        assert_eq!(src.decode_by_unicode('あ').unwrap(), None);

        let (single, single_index) = FontData::synthetic(&['あ'], &[Glyph::from_rows([0x7E; 8])]);
        let blob_bytes = TrainedParts.encode(&single).unwrap();
        let src = TrainedParts.open(&blob_bytes, &single_index).unwrap();
        assert_eq!(src.glyph(0).unwrap(), Glyph::from_rows([0x7E; 8]));
        assert_eq!(
            src.decode_by_unicode('あ').unwrap().map(|g| g.bits()),
            Some(0x7E7E7E7E7E7E7E7E)
        );
    }

    #[test]
    fn never_worse_than_floor() {
        // train() guarantees the outcome is never larger than the
        // no-atlas floor for the same config: the framed trained blob's
        // payload must be <= the framed floor encoding's payload.
        let (font, _) = sample_font();
        let trained_blob = TrainedParts.encode(&font).unwrap();
        let mut configs: Vec<PartsConfig> = crate::parts::candidate_configs();
        let config = configs.swap_remove(TRAINED_CONFIG_SLOT);
        let glyphs: Vec<[u8; 8]> = font.glyphs().iter().map(|g| g.to_bytes()).collect();
        let floor = PartsFont::encode(&glyphs, config);
        let trained_payload = blob::read(&trained_blob, 22).unwrap().len();
        assert!(
            trained_payload <= floor.encoded_size(),
            "trained {} B must not exceed floor {} B",
            trained_payload,
            floor.encoded_size()
        );
    }
}
