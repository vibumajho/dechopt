//! Common 8x8 glyph model shared by every representation in this experiment.
//!
//! A [`Glyph`] packs 8 rows of 8 pixels into a single `u64`. Row 0 is the top
//! row. Within each row the most significant bit is the leftmost pixel (x=0),
//! so a glyph is bit index `(7 - y) * 8 + (7 - x)`.
//!
//! The source atlas is nominally a 7x7 font, but every glyph stores all 8x8
//! source pixels faithfully; nothing is cropped, and nonblank content in the
//! 8th row/column is preserved exactly as it appears in the atlas.

/// One 8x8 1-bit glyph, row-major in a single `u64`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Glyph(pub u64);

impl Glyph {
    pub const WIDTH: u32 = 8;
    pub const HEIGHT: u32 = 8;
    /// Pixels per glyph when stored raw (one byte per row).
    pub const RAW_BYTES: usize = 8;

    /// The all-zero glyph (no ink anywhere).
    pub const fn blank() -> Self {
        Glyph(0)
    }

    /// Build a glyph from 8 row bytes; `rows[0]` is the top row, bit 7 of each
    /// byte is the leftmost pixel.
    pub const fn from_rows(rows: [u8; Self::HEIGHT as usize]) -> Self {
        let mut v = 0u64;
        let mut y = 0;
        while y < Self::HEIGHT as usize {
            v |= (rows[y] as u64) << ((Self::HEIGHT as usize - 1 - y) * 8);
            y += 1;
        }
        Glyph(v)
    }

    /// The 8 row bytes, top row first.
    pub const fn rows(self) -> [u8; Self::HEIGHT as usize] {
        let mut out = [0u8; Self::HEIGHT as usize];
        let mut y = 0;
        while y < Self::HEIGHT as usize {
            out[y] = self.row(y);
            y += 1;
        }
        out
    }

    /// One row byte; bit 7 is the leftmost pixel.
    pub const fn row(self, y: usize) -> u8 {
        (self.0 >> ((Self::HEIGHT as usize - 1 - y) * 8)) as u8
    }

    /// Single pixel test. `x` grows to the right, `y` grows downward.
    pub const fn pixel(self, x: usize, y: usize) -> bool {
        self.0 >> (63 - (y * 8 + x)) & 1 == 1
    }

    /// True when no pixel is set.
    pub const fn is_blank(self) -> bool {
        self.0 == 0
    }

    /// Raw 8-byte form (one byte per row, top row first).
    pub const fn to_bytes(self) -> [u8; Self::RAW_BYTES] {
        self.rows()
    }

    /// Rebuild from the raw 8-byte form. The slice length must be exactly
    /// [`Self::RAW_BYTES`]; returns `None` otherwise.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::RAW_BYTES {
            return None;
        }
        let mut rows = [0u8; Self::HEIGHT as usize];
        rows.copy_from_slice(bytes);
        Some(Self::from_rows(rows))
    }

    /// The raw `u64` bits (used for checksums and comparisons).
    pub const fn bits(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_roundtrip() {
        let g = Glyph::from_rows([0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01]);
        assert_eq!(g.rows(), [0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01]);
        // The diagonal touches each row's leftmost pixel of its own position.
        assert!(g.pixel(0, 0));
        assert!(g.pixel(7, 7));
        assert!(!g.pixel(0, 7));
        assert_eq!(g.bits(), 0x8040_2010_0804_0201);
    }

    #[test]
    fn pixel_and_blank() {
        assert!(Glyph::blank().is_blank());
        let mut g = Glyph::blank();
        assert!(g.is_blank());
        g = Glyph::from_rows([0; 8]);
        assert!(g.is_blank());
        // Set pixel (3, 2): bit index 63 - (2*8+3) = 44.
        g = Glyph(1u64 << 44);
        assert!(g.pixel(3, 2));
        assert!(!g.pixel(2, 3));
    }

    #[test]
    fn byte_forms() {
        let g = Glyph::from_rows([0xAA, 0x55, 0xAA, 0x55, 0xAA, 0x55, 0xAA, 0x55]);
        let b = g.to_bytes();
        assert_eq!(b.len(), Glyph::RAW_BYTES);
        assert_eq!(Glyph::from_bytes(&b), Some(g));
        assert_eq!(Glyph::from_bytes(&b[..7]), None);
        assert_eq!(Glyph::from_bytes(&[]), None);
    }

    #[test]
    fn ordering_is_bitwise() {
        // Ord derives on u64; dedup formats rely on this being total & stable.
        let a = Glyph(1);
        let b = Glyph(2);
        assert!(a < b);
    }
}
