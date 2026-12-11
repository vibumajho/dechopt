//! (d2) Row-dictionary coding: a different family from Huffman.
//!
//! Collect the distinct 8-pixel row bytes actually used by the whole font
//! (the source atlas is a 7x7 font, so rows repeat heavily), sort them
//! ascending for determinism, and code each row as a fixed-width dictionary
//! index of `ceil(log2(dict))` bits (<= 8). A glyph is 8 dictionary indices.
//!
//! Seek structure matches the Huffman formats: fixed glyph blocks with stored
//! absolute bit offsets, so glyph `r` decodes at most `block_size - 1`
//! intervening glyphs. Unlike Huffman, no per-context frequency tables exist;
//! the entire model is the dictionary itself.

use crate::bitio::{BitReader, BitWriter};
use crate::font::FontData;
use crate::formats::{FormatError, GlyphFormat, GlyphSource, blob, ids};
use crate::glyph::Glyph;
use crate::index::UnicodeIndex;

/// Glyphs per seek block.
const BLOCK_SHIFT: u8 = 3;
/// Sentinel meaning "no glyph content at all" (empty font edge case).
const NO_DICT: u8 = 0;

/// Fixed-width row-dictionary coding.
pub struct RowDict;

/// Payload: u32 rank count | u8 dict_count | u8 code_width |
/// dict_count x u8 (ascending row values) | u16 block_count |
/// block_count x u32 bit offsets | bitstream (8 codes per glyph).
struct RowDictSource<'a> {
    dict: Vec<u8>,
    code_width: u32,
    block_offsets: Vec<u32>,
    stream: &'a [u8],
    rank_count: usize,
    index: &'a UnicodeIndex,
}

impl RowDictSource<'_> {
    fn decode_glyph(&self, r: &mut BitReader<'_>) -> Result<Glyph, FormatError> {
        let mut rows = [0u8; 8];
        for row in rows.iter_mut() {
            let idx = r
                .read(self.code_width)
                .map_err(|_| FormatError::Malformed("bitstream ended mid-glyph"))?
                as usize;
            let value = *self
                .dict
                .get(idx)
                .ok_or(FormatError::Malformed("dictionary index out of range"))?;
            *row = value;
        }
        Ok(Glyph::from_rows(rows))
    }
}

impl GlyphFormat for RowDict {
    fn id(&self) -> u8 {
        ids::ROWDICT
    }

    fn name(&self) -> &'static str {
        "rowdict6"
    }

    fn description(&self) -> &'static str {
        "shared row-value dictionary, fixed-width indices, 8-glyph seek blocks"
    }

    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        let rank_count = font.glyph_count();
        let mut dict: Vec<u8> = font
            .glyphs()
            .iter()
            .flat_map(|g| g.rows())
            .collect::<Vec<u8>>();
        dict.sort_unstable();
        dict.dedup();
        if dict.len() == 256 {
            // dict_count is a u8; with all 256 row values present the format
            // degenerates to raw rows, so refuse explicitly instead.
            return Err(FormatError::Malformed(
                "row dictionary saturated (all 256 row values present)",
            ));
        }
        // Fixed width: 0 for a single entry, else ceil(log2(len)).
        let code_width = match dict.len() {
            0 => 0u32,
            1 => 0u32,
            n => (n as u32).next_power_of_two().trailing_zeros(),
        };
        debug_assert!(code_width <= 8);

        let block_count = rank_count.div_ceil(1usize << BLOCK_SHIFT);
        let mut w = BitWriter::new();
        let mut offsets = Vec::with_capacity(block_count);
        for (rank, g) in font.glyphs().iter().enumerate() {
            if rank % (1usize << BLOCK_SHIFT) == 0 {
                offsets.push(w.bit_len() as u32);
            }
            for row in g.rows() {
                let idx = dict
                    .binary_search(&row)
                    .expect("row came from the same font");
                debug_assert!((idx as u32) < (1u32 << code_width) || dict.len() == 1);
                w.write(idx as u32, code_width);
            }
        }
        let stream = w.into_bytes();

        let mut payload = Vec::new();
        payload.extend_from_slice(&(rank_count as u32).to_le_bytes());
        payload.push(if dict.is_empty() {
            NO_DICT
        } else {
            dict.len() as u8
        });
        payload.push(code_width as u8);
        payload.extend_from_slice(&(block_count as u16).to_le_bytes());
        payload.extend_from_slice(&dict);
        for off in &offsets {
            payload.extend_from_slice(&off.to_le_bytes());
        }
        payload.extend_from_slice(&stream);
        Ok(blob::write(ids::ROWDICT, &payload))
    }

    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        let payload = blob::read(blob_bytes, ids::ROWDICT)?;
        if payload.len() < 8 {
            return Err(FormatError::Truncated);
        }
        let rank_count = u32::from_le_bytes(payload[..4].try_into().expect("len")) as usize;
        let dict_count = payload[4] as usize;
        let code_width = payload[5] as u32;
        let block_count = u16::from_le_bytes(payload[6..8].try_into().expect("len")) as usize;
        let mut pos = 8usize;
        if dict_count > 256 {
            return Err(FormatError::Malformed("row dictionary too large"));
        }
        if code_width > 8 {
            return Err(FormatError::Malformed("code width > 8"));
        }
        // Width must be exactly what dict_count requires (checked, not
        // trusted): ceil(log2(dict_count)), or 0 for counts 0 and 1.
        let expected_width = match dict_count {
            0 | 1 => 0u32,
            n => (n as u32).next_power_of_two().trailing_zeros(),
        };
        if code_width != expected_width {
            return Err(FormatError::Malformed(
                "code width does not match dictionary",
            ));
        }
        if rank_count > 0 && dict_count == 0 {
            return Err(FormatError::Malformed("empty dictionary with glyphs"));
        }
        let expected_blocks = rank_count.div_ceil(1usize << BLOCK_SHIFT);
        if block_count != expected_blocks {
            return Err(FormatError::Malformed(
                "block count does not match rank count",
            ));
        }
        if payload.len() < pos + dict_count {
            return Err(FormatError::Truncated);
        }
        let dict = payload[pos..pos + dict_count].to_vec();
        pos += dict_count;
        for pair in dict.windows(2) {
            if pair[0] >= pair[1] {
                return Err(FormatError::Malformed("dictionary not strictly ascending"));
            }
        }
        if payload.len() < pos + block_count * 4 {
            return Err(FormatError::Truncated);
        }
        let mut block_offsets = Vec::with_capacity(block_count);
        for i in 0..block_count {
            block_offsets.push(u32::from_le_bytes(
                payload[pos + i * 4..pos + i * 4 + 4]
                    .try_into()
                    .expect("len"),
            ));
        }
        pos += block_count * 4;
        let stream = &payload[pos..];
        let stream_bits = stream.len() as u64 * 8;
        let mut prev_off: Option<u32> = None;
        for &off in &block_offsets {
            if prev_off.is_some_and(|p| off <= p) {
                return Err(FormatError::Malformed(
                    "block offsets not strictly increasing",
                ));
            }
            if off as u64 > stream_bits {
                return Err(FormatError::Malformed("block offset past end of stream"));
            }
            prev_off = Some(off);
        }
        if block_count > 0 && block_offsets[0] != 0 {
            return Err(FormatError::Malformed(
                "first block does not start at bit 0",
            ));
        }
        Ok(Box::new(RowDictSource {
            dict,
            code_width,
            block_offsets,
            stream,
            rank_count,
            index,
        }))
    }
}

impl<'a> GlyphSource for RowDictSource<'a> {
    fn glyph_count(&self) -> usize {
        self.rank_count
    }

    fn glyph(&self, rank: usize) -> Result<Glyph, FormatError> {
        if rank >= self.rank_count {
            return Err(FormatError::RankOutOfRange);
        }
        let block = rank >> BLOCK_SHIFT;
        let off = *self
            .block_offsets
            .get(block)
            .ok_or(FormatError::Malformed("block index out of range"))?;
        let mut r = BitReader::new(self.stream);
        r.seek(off as u64)
            .map_err(|_| FormatError::Malformed("bad block offset"))?;
        for _ in 0..(rank - (block << BLOCK_SHIFT)) {
            self.decode_glyph(&mut r)?;
        }
        self.decode_glyph(&mut r)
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

    fn sample_font() -> (FontData, UnicodeIndex) {
        // Rows drawn from a small alphabet so the dictionary stays small,
        // plus a glyph using a row value seen only once.
        let glyphs = vec![
            Glyph::from_rows([0x00, 0x7E, 0x40, 0x40, 0x40, 0x7E, 0x00, 0x00]),
            Glyph::from_rows([0x7E, 0x41, 0x41, 0x41, 0x41, 0x41, 0x7E, 0x00]),
            Glyph::from_rows([0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00]),
            Glyph::from_rows([0x18, 0x3C, 0x7E, 0x18, 0x18, 0x18, 0x18, 0x00]),
            Glyph::from_rows([0x00; 8]),
        ];
        let scalars: Vec<char> = ['あ', 'い', 'う', 'え', 'お'].to_vec();
        FontData::synthetic(&scalars, &glyphs)
    }

    #[test]
    fn roundtrip_all_ranks() {
        let (font, index) = sample_font();
        let blob_bytes = super::RowDict.encode(&font).unwrap();
        let src = super::RowDict.open(&blob_bytes, &index).unwrap();
        assert_eq!(src.glyph_count(), 5);
        for (r, want) in font.glyphs().iter().enumerate() {
            assert_eq!(src.glyph(r).unwrap(), *want);
        }
        assert_eq!(src.glyph(5), Err(FormatError::RankOutOfRange));
        assert_eq!(src.glyph_by_unicode('う').unwrap(), font.glyphs()[2]);
        assert_eq!(src.glyph_by_unicode('か'), None);
    }

    #[test]
    fn deterministic() {
        let (font, _) = sample_font();
        assert!(super::RowDict.encode_twice_is_identical(&font).unwrap());
    }

    #[test]
    fn truncation_and_corruption() {
        let (font, index) = sample_font();
        let blob_bytes = super::RowDict.encode(&font).unwrap();
        for n in 0..blob_bytes.len() {
            assert!(
                super::RowDict.open(&blob_bytes[..n], &index).is_err(),
                "n={n}"
            );
        }
        let mut corrupt = blob_bytes.clone();
        let mid = corrupt.len() - 2;
        corrupt[mid] ^= 0x33;
        assert!(super::RowDict.open(&corrupt, &index).is_err());
    }

    #[test]
    fn lying_code_width_rejected() {
        let (font, index) = sample_font();
        let mut blob_bytes = super::RowDict.encode(&font).unwrap();
        // code_width byte at header(10)+5. Change to a mismatching value.
        blob_bytes[10 + 5] = 7;
        repair_checksum(&mut blob_bytes);
        assert!(matches!(
            super::RowDict.open(&blob_bytes, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn unsorted_dict_rejected() {
        let (font, index) = sample_font();
        let mut blob_bytes = super::RowDict.encode(&font).unwrap();
        // Dictionary starts at header(10)+8; swap two entries so order breaks.
        blob_bytes[10 + 8] ^= blob_bytes[10 + 9];
        blob_bytes[10 + 9] ^= blob_bytes[10 + 8];
        blob_bytes[10 + 8] ^= blob_bytes[10 + 9];
        repair_checksum(&mut blob_bytes);
        assert!(matches!(
            super::RowDict.open(&blob_bytes, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn empty_font() {
        let (font, index) = FontData::synthetic(&[], &[]);
        let blob_bytes = super::RowDict.encode(&font).unwrap();
        let src = super::RowDict.open(&blob_bytes, &index).unwrap();
        assert_eq!(src.glyph_count(), 0);
        assert_eq!(src.glyph(0), Err(FormatError::RankOutOfRange));
    }

    #[test]
    fn single_glyph_single_row_value() {
        // Every row identical: dictionary has one entry, code width 0.
        let (font, index) = FontData::synthetic(&['一'], &[Glyph::from_rows([0xFF; 8])]);
        let blob_bytes = super::RowDict.encode(&font).unwrap();
        let src = super::RowDict.open(&blob_bytes, &index).unwrap();
        assert_eq!(src.glyph(0).unwrap(), Glyph::from_rows([0xFF; 8]));
    }

    #[test]
    fn rowdict_full_dictionary() {
        // The dictionary field is a u8, so 255 distinct rows still work with
        // 8-bit codes; 256 distinct rows are rejected explicitly (the format
        // would degenerate to raw rows).
        let glyphs255 = (0u8..=254u8)
            .map(|v| Glyph::from_rows([v; 8]))
            .collect::<Vec<_>>();
        let scalars: Vec<char> = (0u32..255)
            .map(|i| char::from_u32(0x4E00 + i).unwrap())
            .collect();
        let (font, index) = FontData::synthetic(&scalars, &glyphs255);
        let blob_bytes = super::RowDict.encode(&font).unwrap();
        let src = super::RowDict.open(&blob_bytes, &index).unwrap();
        for r in [0, 1, 128, 254] {
            assert_eq!(src.glyph(r).unwrap(), font.glyphs()[r]);
        }
        assert_eq!(blob_bytes[10 + 4], 255, "dict_count byte");

        let glyphs256 = (0u8..=255u8)
            .map(|v| Glyph::from_rows([v; 8]))
            .collect::<Vec<_>>();
        let scalars: Vec<char> = (0u32..256)
            .map(|i| char::from_u32(0x4E00 + i).unwrap())
            .collect();
        let (font256, _) = FontData::synthetic(&scalars, &glyphs256);
        assert!(matches!(
            super::RowDict.encode(&font256),
            Err(FormatError::Malformed(_))
        ));
    }

    fn repair_checksum(blob_bytes: &mut [u8]) {
        let sum = crate::checksum::fnv1a32(&blob_bytes[10..blob_bytes.len() - 4]);
        let n = blob_bytes.len();
        blob_bytes[n - 4..].copy_from_slice(&sum.to_le_bytes());
    }
}
