//! Loading and validating the misaki PNG atlas into per-cell glyphs.
//!
//! The atlas is exactly 752x752 pixels: a 94x94 grid of 8x8 cells, vertical
//! axis = JIS ku, horizontal axis = JIS ten. A blank cell has no ink; whether
//! a blank cell is *unassigned* (absent from the font) or an *assigned blank
//! glyph* (e.g. the ideographic space at JIS 1-1, U+3000) is a mapping policy
//! decided by [`crate::font::FontData`], not by the atlas itself: the atlas
//! exposes every cell and lets the mapping layer apply the inclusion rule.

use std::fmt;
use std::path::Path;

use crate::glyph::Glyph;
use crate::jis::{Cell, KU_MAX};

/// Number of cells along each axis.
pub const CELLS: usize = KU_MAX as usize;
/// Atlas pixel width/height (94 * 8).
pub const ATLAS_PIXELS: usize = CELLS * 8;

/// Errors while loading or validating an atlas.
#[derive(Debug)]
pub enum AtlasError {
    Io(std::io::Error),
    Image(image::ImageError),
    /// The image is not the exact 752x752 atlas geometry.
    Dimensions {
        width: u32,
        height: u32,
        expected: u32,
    },
    /// Pixels that are neither fully dark nor fully light (anti-aliasing).
    AmbiguousPixels(usize),
    /// Luminance buffer length does not match the declared dimensions.
    PixelLength {
        got: usize,
        expected: usize,
    },
}

impl fmt::Display for AtlasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AtlasError::Io(e) => write!(f, "io error: {e}"),
            AtlasError::Image(e) => write!(f, "image decode error: {e}"),
            AtlasError::Dimensions {
                width,
                height,
                expected,
            } => write!(
                f,
                "atlas must be {expected}x{expected}, got {width}x{height}"
            ),
            AtlasError::AmbiguousPixels(n) => {
                write!(f, "{n} pixels are neither black nor white")
            }
            AtlasError::PixelLength { got, expected } => {
                write!(f, "pixel buffer is {got} bytes, expected {expected}")
            }
        }
    }
}

impl std::error::Error for AtlasError {}

/// The whole atlas: 94x94 cells, each an 8x8 [`Glyph`], in JIS scan order.
#[derive(Debug, Clone)]
pub struct Atlas {
    /// Row-major over (ku, ten); index = `(ku-1)*94 + (ten-1)`.
    cells: Vec<Glyph>,
}

impl Atlas {
    /// Load a PNG atlas from disk.
    pub fn load_png(path: impl AsRef<Path>) -> Result<Self, AtlasError> {
        let img = image::ImageReader::open(path)
            .map_err(AtlasError::Io)?
            .with_guessed_format()
            .map_err(AtlasError::Io)?
            .decode()
            .map_err(AtlasError::Image)?;
        let luma = img.to_luma8();
        Atlas::from_luma8(luma.width(), luma.height(), &luma)
    }

    /// Build the atlas from raw 8-bit luminance data.
    ///
    /// Ink is anything below half brightness; the source atlas is pure 1-bit
    /// black/white, so any intermediate value is rejected as ambiguous rather
    /// than silently thresholded.
    pub fn from_luma8(width: u32, height: u32, pixels: &[u8]) -> Result<Self, AtlasError> {
        let expected = ATLAS_PIXELS as u32;
        if width != expected || height != expected {
            return Err(AtlasError::Dimensions {
                width,
                height,
                expected,
            });
        }
        if pixels.len() != width as usize * height as usize {
            return Err(AtlasError::PixelLength {
                got: pixels.len(),
                expected: width as usize * height as usize,
            });
        }
        let mut ambiguous = 0usize;
        for &p in pixels {
            if p != 0 && p != 255 {
                ambiguous += 1;
            }
        }
        if ambiguous != 0 {
            return Err(AtlasError::AmbiguousPixels(ambiguous));
        }

        let mut cells = vec![Glyph::blank(); CELLS * CELLS];
        for idx in 0..CELLS * CELLS {
            let cell = Cell::from_linear(idx);
            let base_y = (cell.ku as usize - 1) * 8;
            let base_x = (cell.ten as usize - 1) * 8;
            let mut rows = [0u8; 8];
            for (y, row) in rows.iter_mut().enumerate() {
                let mut bits = 0u8;
                for x in 0..8 {
                    // Dark pixel = ink (the atlas is black-on-white).
                    if pixels[(base_y + y) * width as usize + base_x + x] == 0 {
                        bits |= 0x80 >> x;
                    }
                }
                *row = bits;
            }
            cells[idx] = Glyph::from_rows(rows);
        }
        Ok(Atlas { cells })
    }

    /// Glyph stored at a cell (blank when undefined).
    pub fn cell(&self, cell: Cell) -> Glyph {
        self.cells[cell.linear()]
    }

    /// Iterate all 8836 cells in deterministic scan order: ku ascending,
    /// then ten ascending. Blank cells are included; the caller decides
    /// which blank cells participate in the font.
    pub fn all_cells(&self) -> impl Iterator<Item = (Cell, Glyph)> + '_ {
        self.cells
            .iter()
            .enumerate()
            .map(|(i, &g)| (Cell::from_linear(i), g))
    }

    /// Iterate nonblank cells in the same deterministic scan order.
    pub fn nonblank_cells(&self) -> impl Iterator<Item = (Cell, Glyph)> + '_ {
        self.all_cells().filter(|(_, g)| !g.is_blank())
    }

    /// Number of nonblank (inked) cells.
    pub fn nonblank_count(&self) -> usize {
        self.cells.iter().filter(|g| !g.is_blank()).count()
    }

    /// Total glyph bytes the atlas occupies unpacked (94*94*8 = 70,688).
    pub const fn unpacked_bytes() -> usize {
        CELLS * CELLS * Glyph::RAW_BYTES
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atlas_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../source-fonts/misaki_png_2021-05-05a/misaki_mincho.png")
    }

    #[test]
    fn loads_and_validates_real_atlas() {
        let atlas = Atlas::load_png(atlas_path()).expect("atlas loads");
        assert_eq!(atlas.cells.len(), CELLS * CELLS);
        assert_eq!(atlas.all_cells().count(), CELLS * CELLS);
        let nonblank = atlas.nonblank_count();
        // The mincho atlas inks most of JIS X 0208 + row 13; the font
        // ships roughly 7.1k glyphs. A loose structural bracket catches
        // gross bit/geometry errors without hard-coding a marketing number.
        assert!(
            (6000..=8000).contains(&nonblank),
            "unexpected nonblank cell count: {nonblank}"
        );
        assert_eq!(atlas.nonblank_cells().count(), nonblank);
        assert_eq!(Atlas::unpacked_bytes(), 94 * 94 * 8);
    }

    #[test]
    fn row13_holes_are_blank_and_scan_order_is_ku_major() {
        let atlas = Atlas::load_png(atlas_path()).expect("atlas loads");
        // Row 13 holes (13-31, 13-55..62, 13-93..94) are blank in the
        // source atlas: they are the NEC supplementary placeholders.
        for ten in [31u8, 55, 56, 57, 58, 59, 60, 61, 62, 93, 94] {
            let cell = Cell::new(13, ten).unwrap();
            assert!(
                atlas.cell(cell).is_blank(),
                "cell 13-{ten} unexpectedly nonblank"
            );
        }
        // Scan order: the first nonblank cell in iteration order must come
        // from ku 1 before any cell of ku 2. Note cell 1-1 (U+3000) is blank,
        // so the first *nonblank* cell is somewhere after it.
        let first = atlas.nonblank_cells().next().expect("some nonblank");
        assert!(first.0.ku <= 2, "first nonblank cell not in early ku");
    }

    #[test]
    fn rejects_wrong_dimensions() {
        let err = Atlas::from_luma8(100, 100, &[255u8; 100 * 100]).unwrap_err();
        assert!(matches!(
            err,
            AtlasError::Dimensions {
                width: 100,
                height: 100,
                ..
            }
        ));
    }

    #[test]
    fn rejects_ambiguous_pixels() {
        let mut px = vec![255u8; ATLAS_PIXELS * ATLAS_PIXELS];
        px[0] = 128;
        let err = Atlas::from_luma8(ATLAS_PIXELS as u32, ATLAS_PIXELS as u32, &px).unwrap_err();
        assert!(matches!(err, AtlasError::AmbiguousPixels(1)));
    }

    /// Rejects a pixel-length mismatch.
    #[test]
    fn rejects_pixel_len_mismatch() {
        let err = Atlas::from_luma8(ATLAS_PIXELS as u32, ATLAS_PIXELS as u32, &[]).unwrap_err();
        assert!(matches!(err, AtlasError::PixelLength { got: 0, .. }));
    }

    #[test]
    fn rejects_garbage_file() {
        let dir = std::env::temp_dir().join(format!("e1-atlas-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("garbage.png");
        std::fs::write(&path, b"not a png at all").unwrap();
        let err = Atlas::load_png(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
        assert!(matches!(err, AtlasError::Image(_)));
    }

    #[test]
    fn ink_threshold_is_dark_pixel() {
        // A synthetic atlas with one dark pixel in cell (1,1).
        let mut px = vec![255u8; ATLAS_PIXELS * ATLAS_PIXELS];
        px[0] = 0; // top-left of cell ku=1, ten=1
        let atlas = Atlas::from_luma8(ATLAS_PIXELS as u32, ATLAS_PIXELS as u32, &px).unwrap();
        let g = atlas.cell(Cell::new(1, 1).unwrap());
        assert!(g.pixel(0, 0));
        assert!(!g.pixel(1, 0));
        assert_eq!(atlas.nonblank_count(), 1);
    }
}
