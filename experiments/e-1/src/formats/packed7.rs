//! (d3) Packed 7x7 body with a sparse outer-ring exception list.
//!
//! Primary evidence from the raw artifact of this atlas: only 31 of 6,952
//! glyphs use row 8 or column 8. Every glyph's top-left 7x7 body is stored
//! as exactly 49 packed bits (y-major, x-minor: stream bit `y*7 + x` =
//! pixel (x, y), lowest bit first), and the 15 outer-ring bits (row 8 =
//! 8 bits, column 8 of rows 1..7 = 7 bits) go into a deterministic,
//! strictly rank-ascending sparse table — no per-glyph flag, because at 31
//! entries a flag bit per glyph (6,952 bits ≈ 870 B) would dwarf the
//! 124-byte table.
//!
//! Fixed 49-bit bodies need no block table at all: glyph `rank` starts at
//! bit `rank * 49`, so decoding is a single checked seek to the target
//! body (seven 7-bit row reads), then a binary search of the exception
//! table (O(log E)) for the outer bits. No intervening glyphs are ever
//! touched. All 64 source pixels are preserved exactly; glyphs without an
//! exception decode with outer bits 0. The stream stays compressed in
//! memory.

use crate::bitio::BitReader;
use crate::font::FontData;
use crate::formats::{FormatError, GlyphFormat, GlyphSource, blob, ids};
use crate::glyph::Glyph;
use crate::index::UnicodeIndex;

/// Body bits per glyph: 7x7 pixels.
const BODY_BITS: u64 = 49;

/// One exception: a rank whose glyph needs outer-ring bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Exception {
    rank: u16,
    /// Low byte: row 8 (x=0 leftmost). Bits 8..15: column 8, bit (8+i) =
    /// pixel (x=7, y=i) for i in 0..7.
    outer: u16,
}

fn outer_of(g: Glyph) -> u16 {
    let mut col = 0u16;
    for y in 0..7 {
        if g.pixel(7, y) {
            col |= 1 << y;
        }
    }
    (col << 8) | g.row(7) as u16
}

/// 49-bit packed body with sparse outer-ring exceptions.
///
/// Bodies sit at bit position `rank * 49` in the stream, so decoding seeks
/// straight to the target glyph — no block table, no skipped glyphs.
pub struct Packed7;

/// Payload: u32 rank count | u32 exception count |
/// exceptions x (u16 rank, u16 outer) | bitstream (exactly 49 bits per
/// glyph, body bits at absolute position `rank * 49`).
struct Packed7Source<'a> {
    exceptions: Vec<Exception>,
    stream: &'a [u8],
    rank_count: usize,
    index: &'a UnicodeIndex,
}

impl Packed7Source<'_> {
    /// Read one glyph's 49 body bits from the current position as seven
    /// 7-bit row chunks (y-major, x-minor: stream bit `y*7 + x` = pixel
    /// (x, y), lowest bit first).
    fn read_body(&self, r: &mut BitReader<'_>) -> Result<[u8; 8], FormatError> {
        let mut rows = [0u8; 8];
        for row in rows.iter_mut().take(7) {
            let v = r
                .read(7)
                .map_err(|_| FormatError::Malformed("bitstream ended mid-body"))?;
            let mut bits = 0u8;
            for x in 0..7usize {
                if (v >> x) & 1 == 1 {
                    bits |= 0x80 >> x;
                }
            }
            *row = bits;
        }
        Ok(rows)
    }

    /// Binary search the exception table (strictly ascending ranks).
    fn outer_for(&self, rank: u16) -> u16 {
        self.exceptions
            .binary_search_by_key(&rank, |e| e.rank)
            .map(|idx| self.exceptions[idx].outer)
            .unwrap_or(0)
    }

    fn decode_glyph(&self, r: &mut BitReader<'_>, rank: u16) -> Result<Glyph, FormatError> {
        let mut rows = self.read_body(r)?;
        let outer = self.outer_for(rank);
        for y in 0..7usize {
            if (outer >> (8 + y)) & 1 == 1 {
                rows[y] |= 0x01; // pixel (x=7, y)
            }
        }
        rows[7] = outer as u8; // row 8, x=0 in bit 7
        Ok(Glyph::from_rows(rows))
    }
}

impl GlyphFormat for Packed7 {
    fn id(&self) -> u8 {
        ids::PACKED7
    }

    fn name(&self) -> &'static str {
        "packed7"
    }

    fn description(&self) -> &'static str {
        "49-bit packed 7x7 body with direct rank seek + sparse outer-ring exception table"
    }

    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        let rank_count = font.glyph_count();
        let mut exceptions: Vec<Exception> = Vec::new();
        let mut w = crate::bitio::BitWriter::new();

        for (rank, g) in font.glyphs().iter().enumerate() {
            // Body: y-major, x-minor, seven 7-bit row chunks — exactly 49
            // bits at stream position `rank * 49`.
            for y in 0..7usize {
                let mut v = 0u32;
                for x in 0..7usize {
                    if g.pixel(x, y) {
                        v |= 1 << x;
                    }
                }
                w.write(v, 7);
            }
            // Outer ring goes to the exception table only when nonzero;
            // ranks are visited ascending, so the table is born sorted.
            let outer = outer_of(*g);
            if outer != 0 {
                exceptions.push(Exception {
                    rank: rank as u16,
                    outer,
                });
            }
        }
        if exceptions.len() > u32::MAX as usize {
            return Err(FormatError::Malformed("too many exceptions"));
        }
        let stream = w.into_bytes();

        let mut payload = Vec::new();
        payload.extend_from_slice(&(rank_count as u32).to_le_bytes());
        payload.extend_from_slice(&(exceptions.len() as u32).to_le_bytes());
        for e in &exceptions {
            payload.extend_from_slice(&e.rank.to_le_bytes());
            payload.extend_from_slice(&e.outer.to_le_bytes());
        }
        payload.extend_from_slice(&stream);
        Ok(blob::write(ids::PACKED7, &payload))
    }

    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        let payload = blob::read(blob_bytes, ids::PACKED7)?;
        if payload.len() < 8 {
            return Err(FormatError::Truncated);
        }
        let rank_count = u32::from_le_bytes(payload[..4].try_into().expect("len")) as usize;
        // Exception ranks are u16: anything larger cannot be represented.
        if rank_count > u16::MAX as usize {
            return Err(FormatError::Malformed(
                "rank count exceeds u16 exception ranks",
            ));
        }
        if rank_count != index.len() {
            return Err(FormatError::Malformed(
                "glyph count does not match unicode index",
            ));
        }
        let exception_count = u32::from_le_bytes(payload[4..8].try_into().expect("len")) as usize;
        let mut pos = 8usize;

        // Exception table: exact length, ranks strictly ascending and in
        // range, outer bits nonzero (a zero entry is a fake and rejected).
        let exc_len = exception_count
            .checked_mul(4)
            .ok_or(FormatError::Malformed("exception table overflows"))?;
        let exc_bytes = payload
            .get(pos..pos + exc_len)
            .ok_or(FormatError::Truncated)?;
        let mut exceptions = Vec::with_capacity(exception_count);
        let mut prev_rank: Option<u16> = None;
        for pair in exc_bytes.chunks_exact(4) {
            let rank = u16::from_le_bytes(pair[..2].try_into().expect("len"));
            let outer = u16::from_le_bytes(pair[2..].try_into().expect("len"));
            if rank as usize >= rank_count {
                return Err(FormatError::Malformed("exception rank out of range"));
            }
            if prev_rank.is_some_and(|p| rank <= p) {
                return Err(FormatError::Malformed(
                    "exception ranks not strictly ascending",
                ));
            }
            if outer == 0 {
                return Err(FormatError::Malformed("exception with zero outer bits"));
            }
            prev_rank = Some(rank);
            exceptions.push(Exception { rank, outer });
        }
        pos += exc_len;

        // The stream is exactly ceil(rank_count * 49 / 8) bytes — no more.
        // This also makes every direct seek `rank * 49` land inside it: the
        // last glyph ends exactly at stream_bits.
        let stream = &payload[pos..];
        let stream_bits = rank_count as u64 * BODY_BITS;
        let expected_stream_len = stream_bits.div_ceil(8) as usize;
        if stream.len() != expected_stream_len {
            return Err(FormatError::Malformed("bitstream length mismatch"));
        }

        Ok(Box::new(Packed7Source {
            exceptions,
            stream,
            rank_count,
            index,
        }))
    }
}

impl<'a> GlyphSource for Packed7Source<'a> {
    fn glyph_count(&self) -> usize {
        self.rank_count
    }

    fn exception_count(&self) -> Option<usize> {
        Some(self.exceptions.len())
    }

    fn glyph(&self, rank: usize) -> Result<Glyph, FormatError> {
        if rank >= self.rank_count {
            return Err(FormatError::RankOutOfRange);
        }
        // Direct seek: body bits start at exactly `rank * 49`. Checked
        // arithmetic in u64 — rank_count * 49 cannot overflow even at the
        // u32 maximum, and the exact-length check on open already proved
        // stream_bits == the true stream size.
        let bit_pos = (rank as u64) * BODY_BITS;
        let mut r = BitReader::new(self.stream);
        r.seek(bit_pos)
            .map_err(|_| FormatError::Malformed("glyph body out of stream bounds"))?;
        self.decode_glyph(&mut r, rank as u16)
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

    fn font_of(glyphs: &[Glyph]) -> (FontData, UnicodeIndex) {
        let scalars: Vec<char> = (0u32..glyphs.len() as u32)
            .map(|i| char::from_u32(0x3040 + i * 7).expect("scalar"))
            .collect();
        FontData::synthetic(&scalars, glyphs)
    }

    /// Glyph with a single set pixel.
    fn pixel(x: usize, y: usize) -> Glyph {
        Glyph(1u64 << (63 - (y * 8 + x)))
    }

    #[test]
    fn all_zero_and_body_only() {
        let glyphs = [
            Glyph::blank(),
            // Body-only: every row has bit 0 (x=7) clear, so the outer ring
            // is genuinely empty.
            Glyph::from_rows([0x7E, 0x40, 0x40, 0x40, 0x40, 0x40, 0x7E, 0x00]),
        ];
        let (font, index) = font_of(&glyphs);
        let blob_bytes = super::Packed7.encode(&font).unwrap();
        let src = super::Packed7.open(&blob_bytes, &index).unwrap();
        for (r, want) in glyphs.iter().enumerate() {
            assert_eq!(src.glyph(r).unwrap(), *want);
        }
        // The body-only glyph must not have entered the exception table.
        assert_eq!(
            src.exception_count(),
            Some(0),
            "body-only font has no exceptions"
        );
    }

    #[test]
    fn every_outer_ring_bit() {
        // Row 8: x = 0..8; column 8: y = 0..7. Each as its own glyph.
        let mut glyphs = Vec::new();
        for x in 0..8usize {
            glyphs.push(pixel(x, 7));
        }
        for y in 0..7usize {
            glyphs.push(pixel(7, y));
        }
        let (font, index) = font_of(&glyphs);
        let blob_bytes = super::Packed7.encode(&font).unwrap();
        let src = super::Packed7.open(&blob_bytes, &index).unwrap();
        assert_eq!(
            src.exception_count(),
            Some(15),
            "each outer bit is one exception"
        );
        for (r, want) in glyphs.iter().enumerate() {
            assert_eq!(src.glyph(r).unwrap(), *want, "rank {r}");
        }
    }

    #[test]
    fn full_ff_glyph() {
        let glyphs = [Glyph::from_rows([0xFF; 8]), Glyph::blank()];
        let (font, index) = font_of(&glyphs);
        let blob_bytes = super::Packed7.encode(&font).unwrap();
        let src = super::Packed7.open(&blob_bytes, &index).unwrap();
        assert_eq!(src.glyph(0).unwrap(), Glyph::from_rows([0xFF; 8]));
        assert_eq!(src.glyph(1).unwrap(), Glyph::blank());
    }

    #[test]
    fn direct_seek_on_unaligned_ranks() {
        // Exception-bearing glyphs at unaligned ranks 1, 5, 17 and the last
        // rank; every rank queried — direct seeks must land each body
        // exactly, no block boundaries involved.
        let mut glyphs = vec![Glyph::blank(); 40];
        glyphs[1] = pixel(0, 7);
        glyphs[5] = pixel(7, 3);
        glyphs[17] = pixel(3, 7);
        glyphs[39] = Glyph::from_rows([0xFF; 8]);
        let (font, index) = font_of(&glyphs);
        let blob_bytes = super::Packed7.encode(&font).unwrap();
        let src = super::Packed7.open(&blob_bytes, &index).unwrap();
        for (r, want) in glyphs.iter().enumerate() {
            assert_eq!(src.glyph(r).unwrap(), *want, "rank {r}");
        }
    }

    #[test]
    fn last_glyph_at_exact_stream_end() {
        // 7 glyphs = 343 body bits = 42.875 bytes -> padded stream; the last
        // glyph's body must end exactly at the stream edge.
        let mut glyphs = vec![Glyph::blank(); 7];
        glyphs[6] = Glyph::from_rows([0xFF; 8]);
        let (font, index) = font_of(&glyphs);
        let blob_bytes = super::Packed7.encode(&font).unwrap();
        let src = super::Packed7.open(&blob_bytes, &index).unwrap();
        assert_eq!(src.glyph(6).unwrap(), Glyph::from_rows([0xFF; 8]));
        // One past the end stays out of range.
        assert_eq!(src.glyph(7), Err(FormatError::RankOutOfRange));
        // Stream is ceil(7*49/8) = 43 bytes; the full-0xFF glyph contributes
        // one exception entry (4 B).
        assert_eq!(
            blob_bytes.len(),
            14 + 8 + 4 + 43,
            "blob = framing(14) + header(8) + exceptions(1x4) + stream(43)"
        );
    }

    #[test]
    fn lying_rank_count_rejected() {
        // rank_count one higher than reality demands a longer stream; the
        // exact-length check must reject it.
        let mut glyphs = vec![Glyph::blank(); 9];
        glyphs[2] = pixel(7, 5);
        let (font, index) = font_of(&glyphs);
        let mut blob_bytes = super::Packed7.encode(&font).unwrap();
        blob_bytes[10] += 1; // payload[0..4] = rank_count (LE low byte)
        repair_checksum(&mut blob_bytes);
        assert!(matches!(
            super::Packed7.open(&blob_bytes, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn unicode_lookup_and_missing() {
        let mut glyphs = vec![Glyph::blank(); 9];
        glyphs[8] = pixel(7, 0); // exception-bearing glyph at a block edge
        let (font, index) = font_of(&glyphs);
        let blob_bytes = super::Packed7.encode(&font).unwrap();
        let src = super::Packed7.open(&blob_bytes, &index).unwrap();
        for (r, &cp) in font.scalars().iter().enumerate() {
            assert_eq!(src.glyph_by_unicode(cp).unwrap(), glyphs[r]);
        }
        assert_eq!(src.glyph_by_unicode('A'), None);
        assert_eq!(src.glyph_by_unicode('\u{10FFFF}'), None);
    }

    #[test]
    fn deterministic() {
        let mut glyphs = vec![Glyph::blank(); 20];
        glyphs[3] = pixel(7, 7);
        glyphs[11] = pixel(0, 7);
        glyphs[12] = Glyph::from_rows([0xFF; 8]);
        let (font, _) = font_of(&glyphs);
        assert!(super::Packed7.encode_twice_is_identical(&font).unwrap());
    }

    #[test]
    fn truncation_rejected() {
        let mut glyphs = vec![Glyph::blank(); 9];
        glyphs[2] = pixel(7, 5);
        let (font, index) = font_of(&glyphs);
        let blob_bytes = super::Packed7.encode(&font).unwrap();
        for n in 0..blob_bytes.len() {
            assert!(
                super::Packed7.open(&blob_bytes[..n], &index).is_err(),
                "truncated at {n} must fail"
            );
        }
    }

    #[test]
    fn checksum_corruption_rejected() {
        let mut glyphs = vec![Glyph::blank(); 9];
        glyphs[4] = Glyph::from_rows([0xFF; 8]);
        let (font, index) = font_of(&glyphs);
        let mut blob_bytes = super::Packed7.encode(&font).unwrap();
        let mid = blob_bytes.len() * 3 / 4;
        blob_bytes[mid] ^= 0xA5;
        assert!(super::Packed7.open(&blob_bytes, &index).is_err());
    }

    fn repair_checksum(blob_bytes: &mut [u8]) {
        let sum = crate::checksum::fnv1a32(&blob_bytes[10..blob_bytes.len() - 4]);
        let n = blob_bytes.len();
        blob_bytes[n - 4..].copy_from_slice(&sum.to_le_bytes());
    }

    /// A 9-glyph font with two exceptions (ranks 2 and 5), for structural
    /// corruption tests. Payload layout: header 8 B (rank count 0..4,
    /// exception count 4..8), exceptions 2x4 = 8 B (payload 8..16), stream
    /// 16.. — blob offsets are payload + 10.
    fn sample_blob() -> (Vec<u8>, UnicodeIndex) {
        let mut glyphs = vec![Glyph::blank(); 9];
        glyphs[2] = pixel(7, 5);
        glyphs[5] = pixel(0, 7);
        let (font, index) = font_of(&glyphs);
        let blob_bytes = super::Packed7.encode(&font).unwrap();
        (blob_bytes, index)
    }

    #[test]
    fn out_of_order_exceptions_rejected() {
        let (mut blob_bytes, index) = sample_blob();
        // Entry 0 rank lives at payload offset 8 = blob offset 18. Set it
        // to 6 so the table reads 6, 5 — descending.
        blob_bytes[18] = 6;
        repair_checksum(&mut blob_bytes);
        assert!(matches!(
            super::Packed7.open(&blob_bytes, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn duplicate_exception_ranks_rejected() {
        let (mut blob_bytes, index) = sample_blob();
        // Both entries rank 5 -> not strictly ascending.
        blob_bytes[18] = 5;
        repair_checksum(&mut blob_bytes);
        assert!(matches!(
            super::Packed7.open(&blob_bytes, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn out_of_range_exception_rank_rejected() {
        let (mut blob_bytes, index) = sample_blob();
        blob_bytes[18] = 9; // rank_count == 9
        repair_checksum(&mut blob_bytes);
        assert!(matches!(
            super::Packed7.open(&blob_bytes, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn zero_outer_exception_rejected() {
        let (mut blob_bytes, index) = sample_blob();
        // Entry 0 outer lives at payload offsets 10..12 = blob offsets
        // 20..22; zero it.
        blob_bytes[20] = 0;
        blob_bytes[21] = 0;
        repair_checksum(&mut blob_bytes);
        assert!(matches!(
            super::Packed7.open(&blob_bytes, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn extra_stream_byte_rejected() {
        let (mut blob_bytes, index) = sample_blob();
        // Insert one zero byte at the end of the payload, fix the declared
        // payload length so framing passes, and repair the checksum: the
        // exact stream-length check must be what rejects this.
        let payload_end = blob_bytes.len() - 4;
        blob_bytes.insert(payload_end, 0);
        let payload_len = (blob_bytes.len() - 14) as u32;
        blob_bytes[6..10].copy_from_slice(&payload_len.to_le_bytes());
        repair_checksum(&mut blob_bytes);
        assert!(matches!(
            super::Packed7.open(&blob_bytes, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn wrong_id_rejected() {
        let (blob_bytes, index) = sample_blob();
        assert!(matches!(
            crate::formats::rowdict::RowDict.open(&blob_bytes, &index),
            Err(FormatError::IdMismatch { .. })
        ));
    }

    #[test]
    fn mismatched_index_and_u16_rank_cap_rejected() {
        // Rebuild the 9-glyph sample font locally so the test can encode
        // fresh blobs (sample_blob only returns bytes + index).
        let mut glyphs = vec![Glyph::blank(); 9];
        glyphs[2] = pixel(7, 5);
        glyphs[5] = pixel(0, 7);
        let scalars: Vec<char> = (0u32..glyphs.len() as u32)
            .map(|i| char::from_u32(0x3040 + i * 7).expect("scalar"))
            .collect();
        let (font, index) = FontData::synthetic(&scalars, &glyphs);

        // Opening against an index of a different length must be rejected;
        // the matching index opens fine.
        let half = index.len() / 2;
        let scalars: Vec<char> = scalars[..half].to_vec();
        let (_, small_index) = FontData::synthetic(&scalars, &glyphs[..half]);
        assert_ne!(index.len(), half);
        let blob_bytes = super::Packed7.encode(&font).unwrap();
        assert!(super::Packed7.open(&blob_bytes, &index).is_ok());
        assert!(matches!(
            super::Packed7.open(&blob_bytes, &small_index),
            Err(FormatError::Malformed(_))
        ));

        // rank_count above u16::MAX is rejected outright by a crafted
        // header (exception ranks are u16 and would alias).
        let mut crafted = super::Packed7.encode(&font).unwrap();
        crafted[10] = 0x00;
        crafted[11] = 0x00;
        crafted[12] = 0x01;
        crafted[13] = 0x01; // rank_count = 0x00010000 = 65,536
        repair_checksum(&mut crafted);
        assert!(matches!(
            super::Packed7.open(&crafted, &index),
            Err(FormatError::Malformed(_))
        ));
        // Sanity: the unpatched size field holds 9.
        let blob_bytes = super::Packed7.encode(&font).unwrap();
        assert_eq!(
            u16::from_le_bytes(blob_bytes[10..12].try_into().unwrap()),
            9
        );
    }

    #[test]
    fn empty_font() {
        let (font, index) = FontData::synthetic(&[], &[]);
        let blob_bytes = super::Packed7.encode(&font).unwrap();
        let src = super::Packed7.open(&blob_bytes, &index).unwrap();
        assert_eq!(src.glyph_count(), 0);
        assert_eq!(src.glyph(0), Err(FormatError::RankOutOfRange));
        assert_eq!(src.glyph_by_unicode('あ'), None);
    }

    #[test]
    fn real_font_roundtrip_with_expected_exception_count() {
        // Practical full-font check: the packed7 blob must reproduce every
        // glyph exactly, including assigned blank whitespace glyphs.
        let atlas_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../source-fonts/misaki_png_2021-05-05a/misaki_mincho.png");
        let atlas = crate::atlas::Atlas::load_png(atlas_path).expect("atlas loads");
        let (font, _report) = FontData::build(&atlas).expect("mapping succeeds");
        let blob_bytes = super::Packed7.encode(&font).unwrap();
        let src = super::Packed7.open(&blob_bytes, font.index()).unwrap();
        assert_eq!(src.glyph_count(), font.glyph_count());
        for (r, want) in font.glyphs().iter().enumerate() {
            assert_eq!(src.glyph(r).unwrap(), *want, "rank {r}");
        }
        // Assigned blank whitespace: U+3000 stays blank through the format.
        assert_eq!(src.glyph_by_unicode('　'), Some(Glyph::blank()));
        // Record the exception count so a silent model change fails loudly.
        assert_eq!(
            src.exception_count(),
            Some(31),
            "expected the measured 31 outer-ring glyphs of misaki_mincho"
        );
        // Exact expected blob size, derived — not stale: framing(14) +
        // header(8) + exceptions(31x4 = 124) + stream(ceil(6953*49/8)).
        let expected_blob = 14
            + 8
            + 31 * 4
            + font.glyph_count() * 49 / 8
            + (usize::from(font.glyph_count() * 49 % 8 != 0));
        assert_eq!(
            blob_bytes.len(),
            expected_blob,
            "packed7 blob must contain exactly framing + header + exceptions + bodies"
        );
    }
}
