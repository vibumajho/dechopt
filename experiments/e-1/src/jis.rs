//! JIS X 0208 (ku, ten) cell addressing and the mapping to Unicode scalars.
//!
//! The atlas is arranged vertically by ku (row) and horizontally by ten
//! (column), both numbered 1..=94 — the JIS X 0208-1990 arrangement plus the
//! supplementary row 13 ("+13区", the NEC-selected supplementary set, see
//! below). A blank atlas cell is an *undefined* glyph: the cell exists in the
//! grid but is not part of the font and must not be mapped.
//!
//! Every nonblank cell maps to exactly one Unicode scalar via the canonical
//! Shift-JIS (Windows-31J / WHATWG Shift_JIS) byte pair for its (ku, ten).
//! `encoding_rs`'s `SHIFT_JIS` implements the WHATWG encoding, whose index
//! covers all 94 ku including ku 13: the Shift-JIS lead byte for ku 13/14 is
//! 0x87, and the WHATWG index maps 0x8740-0x879C to the NEC-selected
//! supplementary characters (U+2460 ① … U+337B ㍻ …), i.e. exactly the "+13区"
//! content of this font. No hand-written ku-13 table is needed.

use encoding_rs::SHIFT_JIS;

/// Cells per ku (and per ten axis): 1..=94.
pub const KU_MAX: u8 = 94;
pub const TEN_MAX: u8 = 94;

/// A validated (ku, ten) address, both 1-based and <= 94.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cell {
    pub ku: u8,
    pub ten: u8,
}

impl Cell {
    /// Returns `None` unless both `1 <= ku, ten <= 94`.
    pub fn new(ku: u8, ten: u8) -> Option<Self> {
        if (1..=KU_MAX).contains(&ku) && (1..=TEN_MAX).contains(&ten) {
            Some(Cell { ku, ten })
        } else {
            None
        }
    }

    /// 0-based linear position in the deterministic scan order
    /// (ku-major, ten-minor). This is the atlas glyph order.
    pub fn linear(&self) -> usize {
        (self.ku as usize - 1) * TEN_MAX as usize + (self.ten as usize - 1)
    }

    /// Inverse of [`Cell::linear`].
    pub fn from_linear(i: usize) -> Self {
        debug_assert!(i < KU_MAX as usize * TEN_MAX as usize);
        Cell {
            ku: (i / TEN_MAX as usize) as u8 + 1,
            ten: (i % TEN_MAX as usize) as u8 + 1,
        }
    }
}

/// The canonical Shift-JIS byte pair for a (ku, ten) JIS X 0208 cell.
///
/// Standard row/point to Shift-JIS formula (see e.g. JIS X 0208 Annex /
/// Lunde, CJKV Information Processing): odd ku place their 94 points in trail
/// range 0x40..0x9E (skipping 0x7F), even ku in 0x9F..0xFC; lead bytes run
/// 0x81.. up to 0x9F for ku 61/62 and continue at 0xE0 for ku 63/62 onward.
pub const fn jis_to_shift_jis(cell: Cell) -> [u8; 2] {
    let ku = cell.ku;
    let ten = cell.ten as u32;
    // Lead byte: rows pair up (1,2)->0x81, (3,4)->0x82, ...; ku >= 63 jumps
    // over the halfwidth-katakana lead range 0xA1..0xDF to 0xE0...
    let half = ((ku + 1) / 2) as u32; // ku 1,2 -> 1; 63,64 -> 32; 93,94 -> 47
    let lead = if ku >= 63 { half + 0xC0 } else { half + 0x80 };
    // Trail byte per the parity rule above.
    let trail = if ku % 2 == 1 {
        if ten <= 0x3F {
            ten + 0x3F
        } else {
            ten + 0x40 // skip 0x7F
        }
    } else {
        ten + 0x9E
    };
    [lead as u8, trail as u8]
}

/// Decode a (ku, ten) cell to its Unicode scalar.
///
/// Returns `None` when the Shift-JIS pair is unmappable (undefined in the
/// WHATWG Shift_JIS index). Note some cells decode to the same scalar (e.g.
/// ku 1-6 and ku 5-87..94 are all '・'); duplicate *cells* are resolved at the
/// index level, not here.
pub fn scalar_for_cell(cell: Cell) -> Option<char> {
    let [lead, trail] = jis_to_shift_jis(cell);
    let pair = [lead, trail];
    let (decoded, had_errors) = SHIFT_JIS.decode_without_bom_handling(&pair);
    if had_errors {
        return None;
    }
    let mut chars = decoded.chars();
    let c = chars.next()?;
    if chars.next().is_some() {
        // A single 2-byte Shift-JIS pair decodes to at most one character;
        // treat anything else as unmappable.
        return None;
    }
    Some(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(ku: u8, ten: u8) -> Option<char> {
        scalar_for_cell(Cell::new(ku, ten).expect("valid cell"))
    }

    #[test]
    fn shift_jis_pairs_match_reference_table() {
        // Reference points taken from a JIS X 0208 <-> Shift-JIS conversion
        // table (ash.jp/code/unitbl21.htm, derived from Unicode's jis0208.txt):
        // 01-01 = U+3000 = SJIS 0x8140, 03-01 = 0x8240, 05-01 = 0x8340,
        // 06-01 = 0x839F, 13-01 = 0x8740 (NEC), 63-01 = 0xE040.
        assert_eq!(jis_to_shift_jis(Cell::new(1, 1).unwrap()), [0x81, 0x40]);
        assert_eq!(jis_to_shift_jis(Cell::new(1, 63).unwrap()), [0x81, 0x7E]);
        assert_eq!(jis_to_shift_jis(Cell::new(1, 64).unwrap()), [0x81, 0x80]);
        assert_eq!(jis_to_shift_jis(Cell::new(3, 1).unwrap()), [0x82, 0x40]);
        assert_eq!(jis_to_shift_jis(Cell::new(5, 1).unwrap()), [0x83, 0x40]);
        assert_eq!(jis_to_shift_jis(Cell::new(6, 1).unwrap()), [0x83, 0x9F]);
        assert_eq!(jis_to_shift_jis(Cell::new(6, 94).unwrap()), [0x83, 0xFC]);
        assert_eq!(jis_to_shift_jis(Cell::new(13, 1).unwrap()), [0x87, 0x40]);
        assert_eq!(jis_to_shift_jis(Cell::new(62, 1).unwrap()), [0x9F, 0x9F]);
        assert_eq!(jis_to_shift_jis(Cell::new(63, 1).unwrap()), [0xE0, 0x40]);
        assert_eq!(jis_to_shift_jis(Cell::new(94, 94).unwrap()), [0xEF, 0xFC]);
    }

    #[test]
    fn scalar_spot_checks() {
        // JIS X 0208 rows 1-8 punctuation/kana, row 3 fullwidth Latin,
        // row 4 hiragana, and the row-13 NEC-selected supplementary set.
        assert_eq!(s(1, 2), Some('、')); // U+3001
        assert_eq!(s(1, 6), Some('・')); // U+30FB
        assert_eq!(s(3, 33), Some('Ａ')); // U+FF21, SJIS 0x8260
        assert_eq!(s(4, 2), Some('あ')); // U+3042
        assert_eq!(s(5, 1), Some('ァ')); // U+30A1, row 5 starts with small kana
        assert_eq!(s(5, 2), Some('ア')); // U+30A2
        assert_eq!(s(13, 1), Some('①')); // U+2460
        assert_eq!(s(13, 20), Some('⑳')); // U+2473
        assert_eq!(s(13, 21), Some('Ⅰ')); // U+2160
        assert_eq!(s(13, 66), Some('№')); // U+2116
        assert_eq!(s(13, 74), Some('㈱')); // U+3231
        assert_eq!(s(13, 80), Some('≒')); // U+2252
        // Kanji region sanity: 16-01 is 亜 (U+4E9C).
        assert_eq!(s(16, 1), Some('亜'));
    }

    #[test]
    fn unmappable_cells_return_none() {
        // 13-93/13-94 (SJIS 0x879D/0x879E) have no WHATWG Shift_JIS mapping.
        assert_eq!(s(13, 93), None);
        assert_eq!(s(13, 94), None);
        // NEC placeholder holes inside the supplementary row (0x874F..).
        assert_eq!(s(13, 31), None);
    }

    #[test]
    fn cell_linear_roundtrip() {
        for i in 0..KU_MAX as usize * TEN_MAX as usize {
            let c = Cell::from_linear(i);
            assert_eq!(c.linear(), i);
            assert!(Cell::new(c.ku, c.ten).is_some());
        }
        assert!(Cell::new(0, 1).is_none());
        assert!(Cell::new(95, 1).is_none());
        assert!(Cell::new(1, 95).is_none());
    }
}
