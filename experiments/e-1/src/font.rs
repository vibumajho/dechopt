//! The common in-memory font model fed to every representation, plus the
//! atlas -> Unicode mapping with explicit duplicate and unmappable handling.

use std::fmt;

use crate::atlas::Atlas;
use crate::glyph::Glyph;
use crate::index::UnicodeIndex;
use crate::jis::{Cell, KU_MAX, TEN_MAX, scalar_for_cell};

/// One defined atlas cell and the rank it occupies in the shared index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellEntry {
    pub cell: Cell,
    pub rank: u16,
}

/// A cell whose scalar was already claimed by an earlier cell in scan order.
///
/// The winner (first cell in scan order) owns the scalar and its glyph is
/// the one stored at the rank. `glyph_matches_winner` records whether the
/// duplicate cell's own bitmap is identical to the winner's: divergent
/// duplicates mean the atlas draws the same character two ways, and the
/// divergent bitmap is *not* kept in this Unicode-only experiment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DuplicateCell {
    /// The later cell; it exists in the atlas but does not add a new glyph.
    pub cell: Cell,
    /// The first cell (scan order) that owns this scalar.
    pub winner: Cell,
    pub scalar: char,
    /// True when the duplicate cell's bitmap differs from the winner's.
    pub glyph_differs: bool,
}

/// A nonblank atlas cell whose Shift-JIS pair has no Unicode mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnmappableCell {
    pub cell: Cell,
}

/// Result of the atlas -> (cells, scalars) mapping pass.
///
/// Cell terminology is deliberate: *nonblank* counts cells with ink,
/// *included* counts cells that participate in the font. Blank cells are
/// unassigned (excluded) unless they map to a Unicode whitespace scalar —
/// e.g. the ideographic space U+3000 at JIS 1-1 is an assigned blank glyph
/// and must be included — so the two counts are not the same thing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MappingReport {
    /// Cells with at least one inked pixel.
    pub nonblank_cells: usize,
    /// Blank cells included as assigned blank glyphs (Unicode whitespace).
    pub blank_whitespace_cells: usize,
    /// Blank cells excluded: their scalar maps, but is not whitespace.
    pub blank_unassigned_cells: usize,
    /// Blank cells excluded: their Shift-JIS pair has no Unicode mapping.
    pub blank_unmapped_cells: usize,
    /// Distinct Unicode scalars (== glyph ranks).
    pub distinct: usize,
    pub duplicates: Vec<DuplicateCell>,
    pub unmappable: Vec<UnmappableCell>,
}

impl MappingReport {
    /// Total cells participating in the font.
    pub fn included_cells(&self) -> usize {
        self.nonblank_cells + self.blank_whitespace_cells
    }

    /// Duplicates whose bitmap differs from the winner's.
    pub fn divergent_duplicates(&self) -> impl Iterator<Item = &DuplicateCell> + '_ {
        self.duplicates.iter().filter(|d| d.glyph_differs)
    }

    pub fn is_clean(&self) -> bool {
        self.unmappable.is_empty()
    }
}

impl fmt::Display for MappingReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "mapping: {} nonblank + {} assigned blank whitespace = {} included cells \
             ({} unassigned blanks excluded) -> {} distinct scalars, {} duplicates \
             ({} with divergent bitmaps), {} unmappable",
            self.nonblank_cells,
            self.blank_whitespace_cells,
            self.included_cells(),
            self.blank_unassigned_cells + self.blank_unmapped_cells,
            self.distinct,
            self.duplicates.len(),
            self.divergent_duplicates().count(),
            self.unmappable.len()
        )?;
        for d in &self.duplicates {
            writeln!(
                f,
                "  duplicate: cell {}-{} maps to {:?} owned by {}-{} ({})",
                d.cell.ku,
                d.cell.ten,
                d.scalar,
                d.winner.ku,
                d.winner.ten,
                if d.glyph_differs {
                    "GLYPH DIFFERS, winner kept"
                } else {
                    "glyphs identical"
                }
            )?;
        }
        for u in &self.unmappable {
            writeln!(f, "  unmappable: cell {}-{}", u.cell.ku, u.cell.ten)?;
        }
        Ok(())
    }
}

/// Errors that abort font construction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FontBuildError {
    /// Nonblank cells that map to no Unicode scalar; never silently dropped.
    Unmappable(Vec<UnmappableCell>),
}

impl fmt::Display for FontBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FontBuildError::Unmappable(cells) => {
                write!(f, "{} unmappable cells:", cells.len())?;
                for c in cells {
                    write!(f, " {}-{}", c.cell.ku, c.cell.ten)?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for FontBuildError {}

/// The shared in-memory font: glyphs aligned with the ascending-scalar ranks
/// of its [`UnicodeIndex`], plus the cell-level view.
#[derive(Clone, Debug)]
pub struct FontData {
    /// Sorted ascending, unique. `scalars[i]` has rank `i`.
    scalars: Vec<char>,
    /// Glyph per rank (duplicates of identical bitmaps retained at this
    /// level; formats may deduplicate internally).
    glyphs: Vec<Glyph>,
    /// Every included cell (deterministic scan order) with its rank:
    /// nonblank cells plus assigned blank whitespace cells.
    cells: Vec<CellEntry>,
    index: UnicodeIndex,
}

impl FontData {
    /// Inclusion rule: a cell participates in the font when it has ink, or
    /// when it is blank but assigned to a Unicode whitespace scalar (e.g.
    /// U+3000 at JIS 1-1). All other blank cells are unassigned and stay out.
    fn cell_includes(glyph: Glyph, scalar: char) -> bool {
        !glyph.is_blank() || scalar.is_whitespace()
    }

    /// Build from the atlas: map every cell to its Unicode scalar, include
    /// nonblank cells plus assigned blank whitespace glyphs, resolve
    /// duplicate scalars deterministically (first cell in scan order wins,
    /// with divergent bitmaps reported), and refuse unmappable nonblank
    /// cells with an explicit error.
    pub fn build(atlas: &Atlas) -> Result<(Self, MappingReport), FontBuildError> {
        let mut report = MappingReport::default();
        let mut first_owner: std::collections::BTreeMap<char, (Cell, Glyph)> =
            std::collections::BTreeMap::new();

        for (cell, glyph) in atlas.all_cells() {
            let scalar = match scalar_for_cell(cell) {
                Some(c) => c,
                None => {
                    if !glyph.is_blank() {
                        // Nonblank and unnameable: never silently dropped.
                        report.unmappable.push(UnmappableCell { cell });
                    } else {
                        report.blank_unmapped_cells += 1;
                    }
                    continue;
                }
            };
            if !Self::cell_includes(glyph, scalar) {
                // Blank with a valid, non-whitespace scalar: unassigned.
                report.blank_unassigned_cells += 1;
                continue;
            }
            if glyph.is_blank() {
                report.blank_whitespace_cells += 1;
            }
            match first_owner.get(&scalar) {
                Some(&(winner, winner_glyph)) => {
                    report.duplicates.push(DuplicateCell {
                        cell,
                        winner,
                        scalar,
                        glyph_differs: glyph != winner_glyph,
                    });
                }
                None => {
                    first_owner.insert(scalar, (cell, glyph));
                }
            }
        }
        if !report.unmappable.is_empty() {
            return Err(FontBuildError::Unmappable(report.unmappable.clone()));
        }
        report.nonblank_cells = atlas.nonblank_count();
        // Every cell lands in exactly one bucket.
        debug_assert_eq!(
            report.included_cells() + report.blank_unassigned_cells + report.blank_unmapped_cells,
            atlas.all_cells().count()
        );
        report.distinct = first_owner.len();

        let scalars: Vec<char> = first_owner.keys().copied().collect();
        let glyphs: Vec<Glyph> = first_owner.values().map(|&(_, g)| g).collect();
        let index = UnicodeIndex::from_sorted(&scalars).expect("sorted by BTreeMap");
        let mut cells = Vec::new();

        // Second pass to record each included cell's rank in deterministic
        // scan order (the atlas cell order IS the font's glyph order).
        for (cell, glyph) in atlas.all_cells() {
            let Some(scalar) = scalar_for_cell(cell) else {
                continue; // unmapped blank, excluded
            };
            if !Self::cell_includes(glyph, scalar) {
                continue;
            }
            let rank = index.rank(scalar).expect("included scalar was inserted") as u16;
            cells.push(CellEntry { cell, rank });
        }
        debug_assert_eq!(cells.len(), report.included_cells());

        Ok((
            FontData {
                scalars,
                glyphs,
                cells,
                index,
            },
            report,
        ))
    }

    /// Build a synthetic font (tests and edge cases). Scalars must be
    /// strictly ascending; glyphs run parallel to them.
    pub fn synthetic(scalars: &[char], glyphs: &[Glyph]) -> (Self, UnicodeIndex) {
        assert_eq!(scalars.len(), glyphs.len());
        let index = UnicodeIndex::from_sorted(scalars).expect("sorted scalars");
        (
            FontData {
                scalars: scalars.to_vec(),
                glyphs: glyphs.to_vec(),
                cells: Vec::new(),
                index: index.clone(),
            },
            index,
        )
    }

    pub fn glyph_count(&self) -> usize {
        self.glyphs.len()
    }

    pub fn scalars(&self) -> &[char] {
        &self.scalars
    }

    pub fn glyphs(&self) -> &[Glyph] {
        &self.glyphs
    }

    pub fn cells(&self) -> &[CellEntry] {
        &self.cells
    }

    pub fn index(&self) -> &UnicodeIndex {
        &self.index
    }

    /// Size of the raw uncompressed glyph payload (8 bytes per rank).
    pub fn raw_glyph_bytes(&self) -> usize {
        self.glyphs.len() * Glyph::RAW_BYTES
    }
}

/// All atlas cells, for structural checks.
pub const CELL_COUNT: usize = KU_MAX as usize * TEN_MAX as usize;

#[cfg(test)]
mod tests {
    use super::*;

    fn atlas_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../source-fonts/misaki_png_2021-05-05a/misaki_mincho.png")
    }

    #[test]
    fn builds_from_real_atlas_with_duplicates_resolved() {
        let atlas = Atlas::load_png(atlas_path()).expect("atlas loads");
        let (font, report) = FontData::build(&atlas).expect("mapping succeeds");
        assert!(
            report.is_clean(),
            "real atlas must have no unmappable cells"
        );
        // Terminology must not be conflated: nonblank is an atlas property,
        // included is the mapping result.
        assert_eq!(report.nonblank_cells, atlas.nonblank_count());
        assert_eq!(
            report.included_cells(),
            report.nonblank_cells + report.blank_whitespace_cells
        );
        assert_eq!(font.glyph_count(), report.distinct);
        assert_eq!(font.index().len(), font.glyph_count());
        assert_eq!(font.cells().len(), report.included_cells());
        assert_eq!(font.raw_glyph_bytes(), font.glyph_count() * 8);
        // Every atlas cell lands in exactly one bucket (all 8836 counted).
        assert_eq!(
            report.included_cells() + report.blank_unassigned_cells + report.blank_unmapped_cells,
            atlas.all_cells().count()
        );
        // Measured on misaki_mincho.png: exactly one assigned blank
        // whitespace cell exists (JIS 1-1, U+3000 ideographic space).
        assert_eq!(report.blank_whitespace_cells, 1);
        // JIS X 0208 re-added the old 13-ku symbols to row 2, so the real
        // atlas contains them twice: row-2 cells win (earlier scan order),
        // row-13 copies are resolved as duplicates.
        assert!(
            !report.duplicates.is_empty(),
            "expected known duplicate scalars (e.g. 2-66 vs 13-80 ≒)"
        );
        // Every duplicate names a winner earlier in scan order, and row 13
        // supplies all nine of them; the divergence flag must match the
        // actual bitmaps.
        for d in &report.duplicates {
            assert!(d.winner.linear() < d.cell.linear());
            assert_eq!(d.cell.ku, 13);
            assert_eq!(
                atlas.cell(d.cell) != atlas.cell(d.winner),
                d.glyph_differs,
                "divergence flag wrong for cell {}-{}",
                d.cell.ku,
                d.cell.ten
            );
        }
    }

    #[test]
    fn assigned_blank_whitespace_is_included_and_unassigned_blanks_stay_out() {
        let atlas = Atlas::load_png(atlas_path()).expect("atlas loads");
        let (font, report) = FontData::build(&atlas).expect("mapping succeeds");
        // U+3000 (JIS 1-1) is blank but assigned: it must have a rank, its
        // glyph must be blank, and its cell must be in the cell list.
        let rank = font
            .index()
            .rank('　')
            .expect("U+3000 must be included as an assigned blank glyph");
        assert_eq!(font.glyphs()[rank], Glyph::blank());
        let entry = font
            .cells()
            .iter()
            .find(|e| e.cell.ku == 1 && e.cell.ten == 1)
            .expect("cell 1-1 must participate");
        assert_eq!(entry.rank as usize, rank);
        // Whichever whitespace blanks exist, they are exactly the blank
        // cells with whitespace scalars.
        for (cell, glyph) in atlas.all_cells() {
            let scalar = crate::jis::scalar_for_cell(cell);
            let want_included = !glyph.is_blank() || scalar.is_some_and(|c| c.is_whitespace());
            let present = font.cells().iter().any(|e| e.cell == cell);
            assert_eq!(
                present, want_included,
                "cell {}-{} inclusion",
                cell.ku, cell.ten
            );
        }
        // Unassigned blanks stay out entirely (cell level; their scalars may
        // legitimately exist via other, nonblank cells).
        let hole = Cell::new(13, 31).unwrap(); // NEC placeholder, unmapped
        assert!(!font.cells().iter().any(|e| e.cell == hole));
        let hole2 = Cell::new(13, 55).unwrap();
        assert!(!font.cells().iter().any(|e| e.cell == hole2));
        let _ = report;
    }

    #[test]
    fn known_scalars_resolve_to_ranks() {
        let atlas = Atlas::load_png(atlas_path()).expect("atlas loads");
        let (font, _) = FontData::build(&atlas).expect("mapping succeeds");
        let idx = font.index();
        for (cp, ku, ten) in [
            ('あ', 4u8, 2u8),
            ('ア', 5, 2),
            ('亜', 16, 1),
            ('①', 13, 1),
            ('Ⅹ', 13, 30),
            ('№', 13, 66),
            ('℡', 13, 68),
            ('㊤', 13, 69),
            ('㈱', 13, 74),
            ('≒', 13, 80),
        ] {
            let rank = idx.rank(cp).unwrap_or_else(|| panic!("{cp:?} missing"));
            let entry = font
                .cells()
                .iter()
                .find(|e| e.cell.ku == ku && e.cell.ten == ten)
                .unwrap_or_else(|| panic!("cell {ku}-{ten} should be defined"));
            assert_eq!(entry.rank as usize, rank, "cell {ku}-{ten} rank");
        }
        // Undefined glyphs must be absent from the index.
        // U+3000 is now deliberately included (assigned blank whitespace);
        // its blank-glyph roundtrip is asserted in the dedicated regression
        // test below.
        assert!(idx.rank('　').is_some());
        // Verified nonblank supplementary cells (NEC row 13) are present.
        // U+301D 〝 is owned by 13-64 and U+2461 ② by 13-02 (measured, both
        // nonblank in misaki_mincho.png).
        assert!(idx.rank('\u{301D}').is_some());
        assert!(idx.rank('②').is_some());
        assert!(idx.rank('・').is_some()); // owned by 1-6
    }

    #[test]
    fn glyphs_at_ranks_match_atlas_cells() {
        let atlas = Atlas::load_png(atlas_path()).expect("atlas loads");
        let (font, report) = FontData::build(&atlas).expect("mapping succeeds");
        // The adaptive index composition of the real atlas, pinned so a
        // silent representation change fails loudly. Measured: the index
        // serializes to 3,417 B (v1: 3,663 B) over 96 pages — 8 sparse
        // low-byte pages (106 lows total) and 88 dense bitmap pages.
        assert_eq!(font.index().page_count(), 96);
        assert_eq!(font.index().page_kind_counts(), (8, 88));
        assert_eq!(font.index().to_bytes().len(), 3417);
        // Duplicate cells resolve to the winner's glyph, which may legitimately
        // differ from the duplicate cell's own bitmap — compare only owners.
        let duplicate_cells: std::collections::HashSet<u16> = report
            .duplicates
            .iter()
            .map(|d| d.cell.linear() as u16)
            .collect();
        for entry in font.cells() {
            if duplicate_cells.contains(&(entry.cell.linear() as u16)) {
                continue;
            }
            let atlas_glyph = atlas.cell(entry.cell);
            assert_eq!(
                font.glyphs()[entry.rank as usize],
                atlas_glyph,
                "rank {} (cell {}-{}) glyph mismatch",
                entry.rank,
                entry.cell.ku,
                entry.cell.ten
            );
        }
        // Every duplicate's scalar resolves to the same rank as its winner's
        // scalar (rank is per scalar, not per cell).
        for d in &report.duplicates {
            let rank = font
                .index()
                .rank(d.scalar)
                .expect("duplicate scalar present");
            let entry = font
                .cells()
                .iter()
                .find(|e| e.cell == d.cell)
                .expect("duplicate cell recorded");
            assert_eq!(entry.rank as usize, rank);
        }
        // The ideographic space participates as an assigned blank glyph.
        let space_rank = font.index().rank('　').expect("U+3000 included");
        assert_eq!(font.glyphs()[space_rank], Glyph::blank());
    }

    /// Regression for the review fix: assigned blank whitespace glyphs must
    /// roundtrip through the representations with blank bits, while
    /// unassigned blank cells stay absent.
    #[test]
    fn blank_whitespace_glyphs_roundtrip_through_raw_and_huffman() {
        use crate::formats::GlyphFormat;

        let atlas = Atlas::load_png(atlas_path()).expect("atlas loads");
        let (font, report) = FontData::build(&atlas).expect("mapping succeeds");
        assert_eq!(report.blank_whitespace_cells, 1, "measured on this atlas");

        let cases: Vec<(&dyn GlyphFormat, Vec<u8>)> = vec![
            (
                &crate::formats::raw::Raw as &dyn GlyphFormat,
                crate::formats::raw::Raw.encode(&font).expect("raw encode"),
            ),
            (
                &crate::formats::huffman::RowHuffman::ROW8 as &dyn GlyphFormat,
                crate::formats::huffman::RowHuffman::ROW8
                    .encode(&font)
                    .expect("huffman encode"),
            ),
        ];
        for (fmt, blob_bytes) in cases {
            let src = fmt.open(&blob_bytes, font.index()).expect("blob opens");
            // U+3000: lookup succeeds and yields exactly a blank glyph.
            let g = src
                .glyph_by_unicode('　')
                .expect("U+3000 must resolve to a glyph");
            assert_eq!(
                g,
                Glyph::blank(),
                "{}: U+3000 glyph must be blank",
                fmt.name()
            );
            // And by rank, it decodes to blank bits too.
            let rank = font.index().rank('　').unwrap();
            assert_eq!(src.glyph(rank).unwrap(), Glyph::blank());
            // The glyph count includes the assigned blank rank.
            assert_eq!(src.glyph_count(), font.glyph_count());
        }
    }

    #[test]
    fn unassigned_blank_cells_absent_from_every_included_cell_list() {
        let atlas = Atlas::load_png(atlas_path()).expect("atlas loads");
        let (font, report) = FontData::build(&atlas).expect("mapping succeeds");
        // Included blank cells are exactly the whitespace-assigned ones; all
        // other blanks (unmapped placeholders, unassigned supplementary
        // kanji positions) are absent from font.cells().
        for (cell, glyph) in atlas.all_cells() {
            if !glyph.is_blank() {
                continue;
            }
            let whitespace = crate::jis::scalar_for_cell(cell).is_some_and(|c| c.is_whitespace());
            let present = font.cells().iter().any(|e| e.cell == cell);
            assert_eq!(present, whitespace, "blank cell {}-{}", cell.ku, cell.ten);
        }
        // The report's blank buckets must account for all blank cells.
        let total_blanks = atlas.all_cells().count() - atlas.nonblank_count();
        assert_eq!(
            report.blank_whitespace_cells
                + report.blank_unassigned_cells
                + report.blank_unmapped_cells,
            total_blanks
        );
        // An excluded blank cell's scalar must either be absent from the
        // index entirely, or owned by a nonblank cell (never only by blank
        // space): the font must not gain glyphs from unassigned positions.
        let mut scalar_has_nonblank_owner: std::collections::HashMap<char, bool> =
            std::collections::HashMap::new();
        for entry in font.cells() {
            let scalar = font.scalars()[entry.rank as usize];
            let nonblank = !atlas.cell(entry.cell).is_blank();
            scalar_has_nonblank_owner
                .entry(scalar)
                .and_modify(|has| *has |= nonblank)
                .or_insert(nonblank);
        }
        for (cell, glyph) in atlas.all_cells() {
            if !glyph.is_blank() {
                continue;
            }
            let Some(scalar) = crate::jis::scalar_for_cell(cell) else {
                continue;
            };
            if scalar.is_whitespace() {
                continue; // included by policy
            }
            let owner_nonblank = scalar_has_nonblank_owner
                .get(&scalar)
                .copied()
                .unwrap_or(false);
            let rank = font.index().rank(scalar);
            assert!(
                rank.is_none() || owner_nonblank,
                "scalar {scalar:?} of blank cell {}-{} must not appear only via blanks",
                cell.ku,
                cell.ten
            );
        }
    }

    #[test]
    fn synthetic_font_roundtrip() {
        let glyphs = [Glyph::from_rows([0x18; 8]), Glyph::blank()];
        let (font, idx) = FontData::synthetic(&['a', 'b'], &glyphs);
        assert_eq!(font.glyph_count(), 2);
        assert_eq!(idx.rank('b'), Some(1));
        assert_eq!(font.glyphs()[0], glyphs[0]);
    }

    #[test]
    fn synthetic_rejects_unsorted() {
        let res =
            std::panic::catch_unwind(|| FontData::synthetic(&['b', 'a'], &[Glyph::blank(); 2]));
        assert!(
            res.is_err(),
            "unsorted synthetic scalars must panic in tests"
        );
    }
}
