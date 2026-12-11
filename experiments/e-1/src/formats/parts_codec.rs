//! Wrapper that exposes the parts-based font behind the common
//! [`GlyphFormat`] interface.
//!
//! The parts codec (`crate::parts`) builds a glyph from a shared patch
//! dictionary: each glyph references placed patches plus a residual, and
//! the whole font serializes as MPT3 bytes with its own checksum. This
//! wrapper wraps those complete MPT3 bytes in the common blob framing so
//! every representation travels through the same loader path, and adapts
//! `[u8; 8]` glyph rows to [`Glyph`].
//!
//! Identity: [`crate::parts::candidate_configs`] returns five fixed configs
//! in a deterministic order. Each slot has a static spec here with a stable
//! id (12..=16), name, and description; the spec-to-config mapping is
//! field-tested against the actual configs in `spec_matches_config`, so a
/// config change upstream fails loudly instead of silently mislabeling.
use crate::font::FontData;
use crate::formats::{FormatError, GlyphFormat, GlyphSource, blob};
use crate::glyph::Glyph;
use crate::index::UnicodeIndex;
use crate::parts::{PartsConfig, PartsFont};

/// Static identity of one candidate-config slot.
struct PartsSpec {
    id: u8,
    name: &'static str,
    description: &'static str,
}

/// The five specs, in exactly `candidate_configs()` order.
const PARTS_SPECS: [PartsSpec; 5] = [
    PartsSpec {
        id: 12,
        name: "parts-small",
        description: "patch dictionary 2..3 px, huffman ids, separate patches",
    },
    PartsSpec {
        id: 13,
        name: "parts-wide",
        description: "patch dictionary 2..5 px, row-packed residual, escapes",
    },
    PartsSpec {
        id: 14,
        name: "parts-atlas",
        description: "shared patch atlas (width 128) over the wide dictionary",
    },
    PartsSpec {
        id: 15,
        name: "parts-atlas-max",
        description: "aggressive patch atlas, patches up to 7x7, width 256",
    },
    PartsSpec {
        id: 16,
        name: "parts-minimal",
        description: "minimal fast dictionary, fixed-width ids",
    },
];

/// Field-level identity between a spec slot and its config: the wrapper's
/// static names stay truthful against the actual candidate configs.
fn spec_matches_config(slot: usize, config: &PartsConfig) -> bool {
    match slot {
        0 => {
            config.min_patch_size == 2
                && config.max_patch_size == 3
                && config.dictionary_capacity == 256
                && config.atom_capacity == 512
                && config.max_parts_per_glyph == 6
                && config.huffman_ids
                && !config.atlas_shared
                && !config.residual_row_packed
                && config.escape_candidates == 0
        }
        1 => {
            config.min_patch_size == 2
                && config.max_patch_size == 5
                && config.dictionary_capacity == 512
                && config.atom_capacity == 2048
                && config.max_parts_per_glyph == 10
                && config.residual_row_packed
                && config.escape_candidates == 128
                && !config.atlas_shared
        }
        2 => {
            config.min_patch_size == 2
                && config.max_patch_size == 5
                && config.dictionary_capacity == 512
                && config.atom_capacity == 2048
                && config.max_parts_per_glyph == 10
                && config.residual_row_packed
                && config.escape_candidates == 128
                && config.atlas_shared
                && config.atlas_width == 128
        }
        3 => {
            config.min_patch_size == 3
                && config.max_patch_size == 7
                && config.dictionary_capacity == 1024
                && config.atom_capacity == 4096
                && config.max_parts_per_glyph == 12
                && config.wrong_pixel_penalty == 2
                && config.atlas_shared
                && config.atlas_width == 256
                && config.escape_candidates == 256
        }
        4 => {
            config.dictionary_capacity == 128
                && config.atom_capacity == 256
                && config.max_parts_per_glyph == 5
                && !config.huffman_ids
                && !config.atlas_shared
                && !config.residual_row_packed
        }
        _ => false,
    }
}

/// Adapter for one candidate-config slot.
pub struct PartsGlyphFormat {
    slot: usize,
    spec: &'static PartsSpec,
}

impl PartsGlyphFormat {
    /// Adapter for candidate-config slot `slot` (0..=4). Panics for slots
    /// outside the candidate list — construction is registry-driven and the
    /// candidate list is a compile-time-shaped constant.
    fn new(slot: usize) -> Self {
        assert!(slot < PARTS_SPECS.len(), "parts slot out of range");
        PartsGlyphFormat {
            slot,
            spec: &PARTS_SPECS[slot],
        }
    }
}

impl GlyphFormat for PartsGlyphFormat {
    fn id(&self) -> u8 {
        self.spec.id
    }

    fn name(&self) -> &'static str {
        self.spec.name
    }

    fn description(&self) -> &'static str {
        self.spec.description
    }

    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        let mut configs = crate::parts::candidate_configs();
        debug_assert!(self.slot < configs.len());
        let config = configs.swap_remove(self.slot);
        let glyphs: Vec<[u8; 8]> = font.glyphs().iter().map(|g| g.to_bytes()).collect();
        let parts_font = PartsFont::encode(&glyphs, config);
        if parts_font.glyph_count() != font.glyph_count() {
            return Err(FormatError::Malformed("parts glyph count mismatch"));
        }
        // Wrap the complete MPT3 bytes (with their own checksum) in the
        // common blob framing.
        Ok(blob::write(self.spec.id, &parts_font.to_bytes()))
    }

    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        let payload = blob::read(blob_bytes, self.spec.id)?;
        let parts_font = PartsFont::from_bytes(payload).map_err(FormatError::Parts)?;
        if parts_font.glyph_count() != index.len() {
            return Err(FormatError::Malformed(
                "parts glyph count does not match index",
            ));
        }
        Ok(Box::new(PartsSource::new(parts_font, index)))
    }
}

/// Owns the decoded (still bit-packed in memory) parts font and borrows the
/// shared Unicode index. Shared by the parts and trained wrappers.
pub(crate) struct PartsSource<'a> {
    font: PartsFont,
    index: &'a UnicodeIndex,
}

impl<'a> PartsSource<'a> {
    pub(crate) fn new(font: PartsFont, index: &'a UnicodeIndex) -> Self {
        PartsSource { font, index }
    }
}

impl<'a> GlyphSource for PartsSource<'a> {
    fn glyph_count(&self) -> usize {
        self.font.glyph_count()
    }

    fn glyph(&self, rank: usize) -> Result<Glyph, FormatError> {
        if rank >= self.font.glyph_count() {
            return Err(FormatError::RankOutOfRange);
        }
        match self.font.decode(rank) {
            Some(rows) => Ok(Glyph::from_rows(rows)),
            None => Err(FormatError::Malformed(
                "parts decode failed for in-range rank",
            )),
        }
    }

    fn index(&self) -> &UnicodeIndex {
        self.index
    }
}

/// The five parts adapters, in candidate-config (== id) order.
pub fn formats() -> Vec<Box<dyn GlyphFormat>> {
    (0..PARTS_SPECS.len())
        .map(PartsGlyphFormat::new)
        .map(|f| Box::new(f) as Box<dyn GlyphFormat>)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small but multi-block font (2 skip blocks of 32) with repetition,
    /// shared rows, and blank glyphs so dictionary sharing is exercised.
    fn sample_font() -> (FontData, UnicodeIndex) {
        let mut glyphs = Vec::new();
        for i in 0..64usize {
            let mut rows = [0u8; 8];
            if i % 8 == 7 {
                // blank glyphs
            } else {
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
        glyphs[9] = glyphs[1]; // exact duplicate glyph
        glyphs[40] = Glyph::blank();
        let scalars: Vec<char> = (0u32..glyphs.len() as u32)
            .map(|i| char::from_u32(0x4E00 + i * 3).expect("scalar"))
            .collect();
        FontData::synthetic(&scalars, &glyphs)
    }

    fn all_parts_formats() -> Vec<Box<dyn GlyphFormat>> {
        formats()
    }

    #[test]
    fn ids_and_config_mapping() {
        let configs = crate::parts::candidate_configs();
        assert_eq!(configs.len(), PARTS_SPECS.len());
        let fmts = all_parts_formats();
        for (slot, f) in fmts.iter().enumerate() {
            assert_eq!(f.id(), 12 + slot as u8, "slot {slot} id");
            assert!(spec_matches_config(slot, &configs[slot]), "slot {slot}");
        }
        // Names are unique, nonempty, and static.
        let mut names: Vec<&'static str> = PARTS_SPECS.iter().map(|s| s.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), PARTS_SPECS.len());
        // Ids are unique.
        let mut ids: Vec<u8> = fmts.iter().map(|f| f.id()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 5);
    }

    #[test]
    fn multi_block_exact_roundtrip_all_five() {
        let (font, index) = sample_font();
        assert!(
            font.glyph_count() >= 64,
            "at least two 32-glyph skip blocks"
        );
        for f in all_parts_formats() {
            let blob_bytes = f.encode(&font).expect(f.name());
            let src = f.open(&blob_bytes, &index).expect(f.name());
            assert_eq!(src.glyph_count(), font.glyph_count(), "{}", f.name());
            for (r, want) in font.glyphs().iter().enumerate() {
                assert_eq!(src.glyph(r).unwrap(), *want, "{} rank {r}", f.name());
            }
            assert_eq!(
                src.glyph(font.glyph_count()),
                Err(FormatError::RankOutOfRange),
                "{}",
                f.name()
            );
        }
    }

    #[test]
    fn unicode_lookup_and_missing() {
        let (font, index) = sample_font();
        for f in all_parts_formats() {
            let blob_bytes = f.encode(&font).unwrap();
            let src = f.open(&blob_bytes, &index).unwrap();
            for (r, &cp) in font.scalars().iter().enumerate() {
                assert_eq!(
                    src.glyph_by_unicode(cp).unwrap(),
                    font.glyphs()[r],
                    "{} scalar {cp:?}",
                    f.name()
                );
            }
            assert_eq!(src.glyph_by_unicode('A'), None);
            assert_eq!(src.glyph_by_unicode('\u{10FFFF}'), None);
        }
    }

    #[test]
    fn common_framing_wraps_mpt3() {
        let (font, index) = sample_font();
        let f = &all_parts_formats()[0];
        let blob_bytes = f.encode(&font).unwrap();
        // Common framing outside, MPT3 magic inside the payload.
        assert_eq!(&blob_bytes[0..4], b"E1GF");
        assert_eq!(blob_bytes[4], 12);
        let payload = blob::read(&blob_bytes, 12).expect("framing valid");
        assert_eq!(&payload[0..4], b"MPT3");
        // The payload is independently self-checked by from_bytes.
        assert!(PartsFont::from_bytes(payload).is_ok());
        let _ = index;
    }

    #[test]
    fn deterministic() {
        let (font, _) = sample_font();
        for f in all_parts_formats() {
            assert!(
                f.encode_twice_is_identical(&font).unwrap(),
                "{} must be deterministic",
                f.name()
            );
        }
    }

    #[test]
    fn truncation_rejected() {
        let (font, index) = sample_font();
        for f in all_parts_formats() {
            let blob_bytes = f.encode(&font).unwrap();
            for n in 0..blob_bytes.len() {
                assert!(
                    f.open(&blob_bytes[..n], &index).is_err(),
                    "{} truncated at {n} must fail",
                    f.name()
                );
            }
        }
    }

    #[test]
    fn corruption_rejected() {
        let (font, index) = sample_font();
        for f in all_parts_formats() {
            let mut blob_bytes = f.encode(&font).unwrap();
            let mid = blob_bytes.len() / 2;
            blob_bytes[mid] ^= 0x5A;
            assert!(
                f.open(&blob_bytes, &index).is_err(),
                "{} must reject a payload bit flip",
                f.name()
            );
        }
    }

    #[test]
    fn count_mismatch_rejected() {
        // A valid parts blob whose glyph count disagrees with the index it is
        // opened against must be rejected.
        let (font, index) = sample_font();
        let f = &all_parts_formats()[0];
        let blob_bytes = f.encode(&font).unwrap();
        let half = font.glyph_count() / 2;
        let halved: Vec<char> = font.scalars().iter().take(half).copied().collect();
        let (_, small_index) = FontData::synthetic(&halved, &font.glyphs()[..half]);
        assert_ne!(half, font.glyph_count());
        assert!(matches!(
            f.open(&blob_bytes, &small_index),
            Err(FormatError::Malformed(_))
        ));
        // The matching index still opens the same blob fine.
        assert!(f.open(&blob_bytes, &index).is_ok());
    }

    #[test]
    fn empty_font() {
        let (font, index) = FontData::synthetic(&[], &[]);
        for f in all_parts_formats() {
            let blob_bytes = f.encode(&font).unwrap();
            let src = f.open(&blob_bytes, &index).unwrap();
            assert_eq!(src.glyph_count(), 0, "{}", f.name());
            assert_eq!(src.glyph(0), Err(FormatError::RankOutOfRange));
            assert_eq!(src.glyph_by_unicode('あ'), None, "{}", f.name());
        }
    }

    #[test]
    fn wrong_id_rejected() {
        let (font, index) = sample_font();
        let blob_bytes = all_parts_formats()[0].encode(&font).unwrap();
        assert!(matches!(
            all_parts_formats()[1].open(&blob_bytes, &index),
            Err(FormatError::IdMismatch { .. })
        ));
    }
}
