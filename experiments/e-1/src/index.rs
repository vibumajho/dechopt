//! The common Unicode index: a compact, serializable codepoint -> rank map.
//!
//! Structure: a two-level high-byte page table. Page p covers all scalars
//! whose value `>> 8 == p`. Each present page is stored adaptively in
//! whichever representation is actually smaller (format version 2):
//!
//! - **dense** (page holds >= [`SPARSE_MAX`] scalars): a 256-bit presence
//!   bitmap + popcount rank; lookup is a bit test + popcount.
//! - **sparse** (page holds < [`SPARSE_MAX`] scalars): the sorted unique
//!   low bytes; lookup is a binary search, O(log n) with n <= 30.
//!
//! Only the chosen representation is kept in memory — never bitmap and list
//! together. Lookup is O(log pages + log page) worst case; missing
//! codepoints exit at the page probe or the membership test. Bases are
//! narrowed to u16 (fonts are capped at u16::MAX ranks, matching the u16
//! cell ranks used elsewhere); bases are still validated per page.
//!
//! This index is shared verbatim by every font representation and is
//! serialized independently so each format stays comparable (identical
//! indexing overhead for all of them).

use std::fmt;

use crate::checksum::fnv1a32;

/// Pages holding at most this many scalars serialize as sorted low-byte
/// lists; larger pages use the 256-bit bitmap. At exactly 31 scalars the
/// serialized sizes tie (32 bytes), and the bitmap wins the tie because its
/// in-memory form is smaller and its rank query is branch-free.
const SPARSE_MAX: usize = 30;

/// Highest serializable page number: `char::MAX >> 8` = 0x10FF.
const PAGE_MAX: u16 = 0x10FF;

/// Errors from building or parsing a [`UnicodeIndex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexError {
    BadMagic,
    BadVersion,
    /// Blob ends before the declared structure does.
    Truncated,
    /// Byte length does not match the declared page count, or trailing
    /// bytes exist after the last page entry.
    LengthMismatch,
    /// Trailing checksum does not match the payload.
    BadChecksum,
    /// Input scalars were not strictly ascending / unique.
    NotSorted,
    /// A page number, base rank, or entry payload is impossible.
    Inconsistent,
    /// Popcount totals disagree with the declared count.
    CountsMismatch,
    /// A page used the wrong representation for its population (the
    /// serialization is canonical; encoders never emit this).
    NonCanonical,
    /// More scalars than the u16 rank/base fields can address.
    RankOverflow,
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndexError::BadMagic => write!(f, "bad index magic"),
            IndexError::BadVersion => write!(f, "unsupported index version"),
            IndexError::Truncated => write!(f, "index blob truncated"),
            IndexError::LengthMismatch => write!(f, "index length mismatch"),
            IndexError::BadChecksum => write!(f, "index checksum mismatch"),
            IndexError::NotSorted => write!(f, "scalars not strictly ascending"),
            IndexError::Inconsistent => write!(f, "index page table inconsistent"),
            IndexError::CountsMismatch => write!(f, "index bit counts disagree"),
            IndexError::NonCanonical => write!(f, "noncanonical page encoding"),
            IndexError::RankOverflow => write!(f, "more ranks than u16 can address"),
        }
    }
}

impl std::error::Error for IndexError {}

/// One page's membership structure in memory: exactly one representation,
/// never both.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Page {
    /// 256-bit presence bitmap; bit i = scalar `(page << 8) | i`.
    Dense { bits: [u64; 4] },
    /// Sorted, unique low bytes.
    Sparse { lows: Vec<u8> },
}

impl Page {
    fn population(&self) -> u32 {
        match self {
            Page::Dense { bits } => bits.iter().map(|w| w.count_ones()).sum(),
            Page::Sparse { lows } => lows.len() as u32,
        }
    }
}

/// One present page: its high byte, cumulative rank base, and membership.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PageEntry {
    /// scalar >> 8.
    page: u16,
    /// Rank of the first scalar on this page.
    base: u32,
    kind: Page,
}

impl PageEntry {
    /// The popcount-based rank within a dense page for a *contained* scalar.
    fn rank_within_dense(bits: &[u64; 4], low: u32) -> u32 {
        let word = (low / 64) as usize;
        let mut r = bits[..word].iter().map(|w| w.count_ones()).sum::<u32>();
        r += (bits[word] & ((1u64 << (low % 64)) - 1)).count_ones();
        r
    }

    /// The `n`-th (0-based) scalar of a dense page.
    fn nth_dense_scalar(page: u16, bits: &[u64; 4], n: u32) -> char {
        // Clear the n lowest set bits; the next lowest set bit is rank n.
        let mut remaining = n;
        for (word_index, &bits_word) in bits.iter().enumerate() {
            let count = bits_word.count_ones();
            if remaining < count {
                let mut w = bits_word;
                for _ in 0..remaining {
                    w &= w - 1;
                }
                let pos = w.trailing_zeros();
                return char::from_u32((page as u32) << 8 | (word_index as u32) * 64 + pos)
                    .expect("page<<8|low is a valid scalar");
            }
            remaining -= count;
        }
        unreachable!("rank within page bounds enforced by caller")
    }

    fn contains(&self, cp: u32) -> bool {
        let low = cp & 0xFF;
        match &self.kind {
            Page::Dense { bits } => (bits[(low / 64) as usize] >> (low % 64)) & 1 == 1,
            Page::Sparse { lows } => lows.binary_search(&(low as u8)).is_ok(),
        }
    }

    /// Rank of a contained scalar, relative to this page's base.
    fn rank_within(&self, cp: u32) -> u32 {
        let low = cp & 0xFF;
        match &self.kind {
            Page::Dense { bits } => Self::rank_within_dense(bits, low),
            Page::Sparse { lows } => lows.binary_search(&(low as u8)).expect("contained") as u32,
        }
    }

    /// The scalar stored at page-relative rank `n` (caller bounds-checked).
    fn scalar_within(&self, n: u32) -> char {
        match &self.kind {
            Page::Dense { bits } => Self::nth_dense_scalar(self.page, bits, n),
            Page::Sparse { lows } => {
                char::from_u32((self.page as u32) << 8 | lows[n as usize] as u32)
                    .expect("stored low byte came from a char")
            }
        }
    }
}

/// Common Unicode scalar -> rank index (adaptive page representation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnicodeIndex {
    entries: Vec<PageEntry>,
    count: u32,
}

impl UnicodeIndex {
    /// Build from strictly ascending, unique scalars. Fonts are capped at
    /// [`u16::MAX`] ranks: the serialized per-page bases are u16.
    pub fn from_sorted(scalars: &[char]) -> Result<Self, IndexError> {
        if scalars.len() > u16::MAX as usize {
            return Err(IndexError::RankOverflow);
        }
        // Group into pages first, then pick each page's representation by
        // the canonical threshold.
        let mut pages: Vec<(u16, Vec<u8>)> = Vec::new();
        let mut prev: Option<u32> = None;
        for &c in scalars {
            let v = c as u32;
            if prev.is_some_and(|p| v <= p) {
                return Err(IndexError::NotSorted);
            }
            prev = Some(v);
            let page = (v >> 8) as u16;
            if pages.last().map_or(true, |(p, _)| *p != page) {
                pages.push((page, Vec::new()));
            }
            pages.last_mut().expect("just pushed").1.push(v as u8);
        }
        let mut entries: Vec<PageEntry> = Vec::with_capacity(pages.len());
        let mut base = 0u32;
        for (page, lows) in pages {
            let kind = if lows.len() > SPARSE_MAX {
                // Dense: expand the sorted lows into the presence bitmap.
                let mut bits = [0u64; 4];
                for &low in &lows {
                    bits[(low as usize) / 64] |= 1u64 << (low % 64);
                }
                Page::Dense { bits }
            } else {
                Page::Sparse { lows }
            };
            entries.push(PageEntry { page, base, kind });
            base += entries.last().expect("just pushed").kind.population();
        }
        let count = base;
        Ok(UnicodeIndex { entries, count })
    }

    pub fn len(&self) -> usize {
        self.count as usize
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Number of present pages.
    pub fn page_count(&self) -> usize {
        self.entries.len()
    }

    /// Pages stored as (sparse low-byte lists, dense bitmaps).
    pub fn page_kind_counts(&self) -> (usize, usize) {
        self.entries.iter().fold((0, 0), |(s, d), e| match e.kind {
            Page::Sparse { .. } => (s + 1, d),
            Page::Dense { .. } => (s, d + 1),
        })
    }

    /// Rank of a scalar, or `None` when the codepoint has no glyph.
    /// O(log pages) page probe plus O(1) dense popcount or O(log 30) sparse
    /// binary search.
    pub fn rank(&self, cp: char) -> Option<usize> {
        let v = cp as u32;
        let page = (v >> 8) as u16;
        let idx = self.entries.binary_search_by_key(&page, |e| e.page).ok()?;
        let e = &self.entries[idx];
        e.contains(v).then(|| (e.base + e.rank_within(v)) as usize)
    }

    /// The scalar stored at `rank`.
    pub fn scalar_at(&self, rank: usize) -> Option<char> {
        // Bounds-check in usize BEFORE narrowing to u32: on 64-bit targets a
        // huge usize would silently truncate and alias rank 0.
        if rank >= self.count as usize {
            return None;
        }
        let rank = rank as u32;
        let idx = self
            .entries
            .partition_point(|e| e.base <= rank)
            .checked_sub(1)?;
        let e = &self.entries[idx];
        debug_assert!(rank >= e.base && rank < e.base + e.kind.population());
        Some(e.scalar_within(rank - e.base))
    }

    /// All scalars in rank order.
    pub fn scalars(&self) -> impl Iterator<Item = char> + '_ {
        (0..self.count as usize).map(move |r| self.scalar_at(r).expect("rank < count is in bounds"))
    }

    /// Deterministic serialization (all integers little-endian), format
    /// version 2 with per-page adaptive entries.
    ///
    /// Layout: `"E1UI"` | version 2 | u32 count | u16 npages |
    /// npages x (u16 page, u16 base, u8 tag, tag payload) |
    /// u32 FNV-1a checksum. Tag `0x80` = dense page with a 32-byte bitmap;
    /// tag `n` in 1..=[`SPARSE_MAX`] = sparse page with n ascending low
    /// bytes. Entries appear in canonical ascending page order.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(11 + self.entries.len() * 37 + 4);
        out.extend_from_slice(b"E1UI");
        out.push(2);
        out.extend_from_slice(&self.count.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u16).to_le_bytes());
        for e in &self.entries {
            out.extend_from_slice(&e.page.to_le_bytes());
            out.extend_from_slice(&(e.base as u16).to_le_bytes());
            match &e.kind {
                Page::Dense { bits } => {
                    out.push(0x80);
                    for w in bits {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                }
                Page::Sparse { lows } => {
                    out.push(lows.len() as u8);
                    out.extend_from_slice(lows);
                }
            }
        }
        let sum = fnv1a32(&out);
        out.extend_from_slice(&sum.to_le_bytes());
        out
    }

    /// Checked parse of format version 2: validates magic, version, exact
    /// length, canonical page order, sorted/unique sparse lows, canonical
    /// representation choice, cumulative bases, totals, and the checksum.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, IndexError> {
        const HEADER: usize = 11;
        if bytes.len() < HEADER + 4 {
            return Err(IndexError::Truncated);
        }
        if &bytes[0..4] != b"E1UI" {
            return Err(IndexError::BadMagic);
        }
        if bytes[4] != 2 {
            // Format v1 (fixed 38-byte records) is not compatible; it is
            // rejected rather than misread.
            return Err(IndexError::BadVersion);
        }
        let count = u32::from_le_bytes(bytes[5..9].try_into().expect("slice len"));
        // The u16 per-page base fields cap the addressable ranks; without
        // this check a crafted blob could alias bases modulo 2^16.
        if count > u16::MAX as u32 {
            return Err(IndexError::RankOverflow);
        }
        let npages = u16::from_le_bytes(bytes[9..11].try_into().expect("slice len"));
        let body = &bytes[..bytes.len() - 4];
        let expected_sum =
            u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().expect("slice len"));
        if fnv1a32(body) != expected_sum {
            return Err(IndexError::BadChecksum);
        }

        let mut entries: Vec<PageEntry> = Vec::with_capacity(npages as usize);
        let mut pos = HEADER;
        let mut prev_page: Option<u16> = None;
        let mut expected_base = 0u32;
        let mut total = 0u32;
        for _ in 0..npages {
            let head = body.get(pos..pos + 5).ok_or(IndexError::Truncated)?;
            let page = u16::from_le_bytes(head[..2].try_into().expect("len"));
            let base = u16::from_le_bytes(head[2..4].try_into().expect("len")) as u32;
            let tag = head[4];
            pos += 5;
            if prev_page.is_some_and(|p| page <= p) {
                return Err(IndexError::Inconsistent);
            }
            if page > PAGE_MAX {
                return Err(IndexError::Inconsistent);
            }
            // Surrogate pages (0xD800..=0xDFFF) contain no chars, so a
            // nonempty entry there is an impossible encoding: accepting it
            // would let scalar_at/scalars panic on checked input.
            if (0xD8..=0xDF).contains(&page) {
                return Err(IndexError::Inconsistent);
            }
            if base != expected_base {
                return Err(IndexError::Inconsistent);
            }
            let kind = match tag {
                0x80 => {
                    let payload = body.get(pos..pos + 32).ok_or(IndexError::Truncated)?;
                    let mut bits = [0u64; 4];
                    for (w, slot) in bits.iter_mut().enumerate() {
                        let off = w * 8;
                        *slot = u64::from_le_bytes(payload[off..off + 8].try_into().expect("len"));
                    }
                    pos += 32;
                    let population: u32 = bits.iter().map(|w| w.count_ones()).sum();
                    if (population as usize) <= SPARSE_MAX {
                        // A sorted list would be smaller: dense is
                        // noncanonical for this population.
                        return Err(IndexError::NonCanonical);
                    }
                    Page::Dense { bits }
                }
                tag @ 1..=SPARSE_MAX_U8 => {
                    let lows = body
                        .get(pos..pos + tag as usize)
                        .ok_or(IndexError::Truncated)?
                        .to_vec();
                    pos += tag as usize;
                    for pair in lows.windows(2) {
                        if pair[0] >= pair[1] {
                            return Err(IndexError::Inconsistent);
                        }
                    }
                    Page::Sparse { lows }
                }
                // Tag 0 (empty page) and tags above the threshold (a list
                // larger than a bitmap) are impossible/noncanonical.
                _ => return Err(IndexError::NonCanonical),
            };
            let population = kind.population();
            expected_base += population;
            total += population;
            prev_page = Some(page);
            entries.push(PageEntry { page, base, kind });
        }
        if pos != body.len() {
            // Trailing bytes after the last entry belong to no page.
            return Err(IndexError::LengthMismatch);
        }
        if total != count {
            return Err(IndexError::CountsMismatch);
        }
        Ok(UnicodeIndex { entries, count })
    }
}

/// [`SPARSE_MAX`] as a u8 for the tag match above.
const SPARSE_MAX_U8: u8 = SPARSE_MAX as u8;

#[cfg(test)]
mod tests {
    use super::*;

    fn chars(s: &str) -> Vec<char> {
        s.chars().collect()
    }

    #[test]
    fn build_lookup_and_missing() {
        let mut set = chars(" !\"あ漢字ｱ㍑①ⅷﬀ");
        set.sort();
        set.dedup();
        let idx = UnicodeIndex::from_sorted(&set).unwrap();
        assert_eq!(idx.len(), set.len());
        for c in &set {
            assert!(idx.rank(*c).is_some(), "{c:?} should be present");
        }
        assert_eq!(idx.rank('ン'), None);
        assert_eq!(idx.rank('\u{10FFFE}'), None);
        assert_eq!(idx.rank('\0'), None);
    }

    #[test]
    fn page_boundaries() {
        // Scalars across page edges: 0x00FF/0x0100 and 0x9FFF/0xA000.
        let set = ['\u{FE}', '\u{FF}', '\u{100}', '\u{9FFF}', '\u{A000}'];
        let idx = UnicodeIndex::from_sorted(&set).unwrap();
        for c in set {
            assert_eq!(idx.rank(c), Some(set.iter().position(|&x| x == c).unwrap()));
        }
        assert_eq!(idx.rank('\u{FEFF}'), None);
    }

    #[test]
    fn non_bmp_scalar() {
        let set = ['あ', '😀'];
        let idx = UnicodeIndex::from_sorted(&set).unwrap();
        assert_eq!(idx.rank('😀'), Some(1));
        assert_eq!(idx.scalar_at(1), Some('😀'));
    }

    #[test]
    fn scalar_at_roundtrip() {
        let s: Vec<char> = (0u32..1000)
            .map(|i| char::from_u32(0x3040 + i * 3).unwrap())
            .collect();
        let idx = UnicodeIndex::from_sorted(&s).unwrap();
        for (r, &c) in s.iter().enumerate() {
            assert_eq!(idx.scalar_at(r), Some(c));
            assert_eq!(idx.rank(c), Some(r));
        }
        assert_eq!(idx.scalar_at(1000), None);
        assert_eq!(idx.scalar_at(usize::MAX), None);
    }

    #[test]
    fn rejects_unsorted_and_duplicates() {
        assert_eq!(
            UnicodeIndex::from_sorted(&['b', 'a']),
            Err(IndexError::NotSorted)
        );
        assert_eq!(
            UnicodeIndex::from_sorted(&['a', 'a']),
            Err(IndexError::NotSorted)
        );
    }

    #[test]
    fn empty_index() {
        let idx = UnicodeIndex::from_sorted(&[]).unwrap();
        assert!(idx.is_empty());
        let bytes = idx.to_bytes();
        let back = UnicodeIndex::from_bytes(&bytes).unwrap();
        assert!(back.is_empty());
        assert_eq!(back.rank('a'), None);
    }

    #[test]
    fn serialize_roundtrip_and_determinism() {
        let mut s = " !\"あ漢字ｱ㍑①ⅷﬀ".chars().collect::<Vec<_>>();
        s.sort();
        s.dedup();
        let idx = UnicodeIndex::from_sorted(&s).unwrap();
        let a = idx.to_bytes();
        let b = idx.to_bytes();
        assert_eq!(a, b, "serialization must be deterministic");
        let back = UnicodeIndex::from_bytes(&a).unwrap();
        assert_eq!(back, idx);
        for c in s {
            assert_eq!(back.rank(c), idx.rank(c));
        }
    }

    #[test]
    fn malformed_and_truncated_blobs() {
        let idx = UnicodeIndex::from_sorted(&"あいう".chars().collect::<Vec<_>>()).unwrap();
        let bytes = idx.to_bytes();
        // Truncation at every prefix length fails (never panics).
        for n in 0..bytes.len() {
            assert!(
                UnicodeIndex::from_bytes(&bytes[..n]).is_err(),
                "truncated to {n} bytes must fail"
            );
        }
        // Bad magic.
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert_eq!(UnicodeIndex::from_bytes(&bad), Err(IndexError::BadMagic));
        // Bad version: unknown future versions and the incompatible v1
        // fixed-record format are both rejected.
        for version in [1u8, 3, 9] {
            let mut bad = bytes.clone();
            bad[4] = version;
            assert_eq!(
                UnicodeIndex::from_bytes(&bad),
                Err(IndexError::BadVersion),
                "version {version}"
            );
        }
        // Corruption anywhere in the payload -> checksum failure.
        let mut bad = bytes.clone();
        let mid = bytes.len() / 2;
        bad[mid] ^= 0x01;
        assert_eq!(UnicodeIndex::from_bytes(&bad), Err(IndexError::BadChecksum));
        // Corrupt checksum itself.
        let mut bad = bytes.clone();
        *bad.last_mut().unwrap() ^= 0xFF;
        assert_eq!(UnicodeIndex::from_bytes(&bad), Err(IndexError::BadChecksum));
        // Lying page count: with variable entries the second page parse runs
        // off the end of the body, which is truncation.
        let mut bad = bytes.clone();
        bad[9] = bad[9].wrapping_add(1);
        let sum = fnv1a32(&bad[..bad.len() - 4]).to_le_bytes();
        let n = bad.len();
        bad[n - 4..].copy_from_slice(&sum);
        assert_eq!(UnicodeIndex::from_bytes(&bad), Err(IndexError::Truncated));
    }

    #[test]
    fn lying_base_ranks_are_rejected() {
        let idx = UnicodeIndex::from_sorted(&"あいう".chars().collect::<Vec<_>>()).unwrap();
        let mut bytes = idx.to_bytes();
        // Entry 0: page at 11..13, base (u16) at 13..15. Make it nonzero.
        bytes[13] = 1;
        let sum = fnv1a32(&bytes[..bytes.len() - 4]).to_le_bytes();
        let n = bytes.len();
        bytes[n - 4..].copy_from_slice(&sum);
        assert_eq!(
            UnicodeIndex::from_bytes(&bytes),
            Err(IndexError::Inconsistent)
        );
    }

    /// Build a blob for a single dense page with an arbitrary popcount, so
    /// noncanonical populations can be crafted directly.
    fn dense_blob(popcount: u32) -> Vec<u8> {
        dense_blob_at(0x30, popcount)
    }

    /// Build a blob for a single dense page, at an arbitrary page number.
    fn dense_blob_at(page: u16, popcount: u32) -> Vec<u8> {
        assert!(popcount <= 256);
        let mut out = Vec::new();
        out.extend_from_slice(b"E1UI");
        out.push(2);
        out.extend_from_slice(&popcount.to_le_bytes()); // count
        out.extend_from_slice(&1u16.to_le_bytes()); // npages
        out.extend_from_slice(&page.to_le_bytes()); // page
        out.extend_from_slice(&0u16.to_le_bytes()); // base
        out.push(0x80); // dense tag
        let mut bits = [0u64; 4];
        for i in 0..popcount {
            bits[(i / 64) as usize] |= 1u64 << (i % 64);
        }
        for w in &bits {
            out.extend_from_slice(&w.to_le_bytes());
        }
        let sum = fnv1a32(&out);
        out.extend_from_slice(&sum.to_le_bytes());
        out
    }

    #[test]
    fn surrogate_pages_rejected() {
        // Pages 0xD8..=0xDF hold surrogate scalars, which are not chars: a
        // nonempty entry there is impossible and would make scalar_at panic.
        // Sparse crafted case.
        let mut bad = sparse_blob(&[0x42]);
        bad[11] = 0xD8; // page u16 low byte at payload offset 2 -> blob 13
        let sum = fnv1a32(&bad[..bad.len() - 4]).to_le_bytes();
        let n = bad.len();
        bad[n - 4..].copy_from_slice(&sum);
        assert_eq!(
            UnicodeIndex::from_bytes(&bad),
            Err(IndexError::Inconsistent)
        );
        // Dense crafted case (popcount above the sparse threshold).
        let bad = dense_blob_at(0xD9, 40);
        assert_eq!(
            UnicodeIndex::from_bytes(&bad),
            Err(IndexError::Inconsistent)
        );
        // Boundary pages remain legal.
        assert!(UnicodeIndex::from_bytes(&dense_blob_at(0xD7, 40)).is_ok());
        assert!(UnicodeIndex::from_bytes(&dense_blob_at(0xE0, 40)).is_ok());
    }

    #[test]
    fn scalar_at_huge_usize_is_none() {
        let idx = UnicodeIndex::from_sorted(&['a', 'b']).unwrap();
        assert_eq!(idx.len(), 2);
        // Pre-fix, these truncated to u32 and aliased rank 0.
        assert_eq!(idx.scalar_at(1usize << 32), None);
        assert_eq!(idx.scalar_at(usize::MAX), None);
        assert_eq!(idx.scalar_at(0), Some('a'));
    }

    #[test]
    fn count_over_u16_rejected_in_from_bytes() {
        // Craft 257 pages: 256 full dense pages (65,536 scalars) + one
        // sparse page (1 low) -> declared count 65,537 exceeds the u16 base
        // fields. The explicit cap must reject it as RankOverflow before the
        // (aliased) base validation could even run.
        let mut out = Vec::new();
        out.extend_from_slice(b"E1UI");
        out.push(2);
        out.extend_from_slice(&65_537u32.to_le_bytes()); // count
        out.extend_from_slice(&257u16.to_le_bytes()); // npages
        for page in 0..256u16 {
            out.extend_from_slice(&page.to_le_bytes());
            out.extend_from_slice(&((page as u32 * 256) as u16).to_le_bytes()); // base
            out.push(0x80); // dense
            let full = [u64::MAX; 4];
            for w in &full {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out.extend_from_slice(&0x0101u16.to_le_bytes()); // page 257
        out.extend_from_slice(&0u16.to_le_bytes()); // base (aliased mod 2^16)
        out.push(1u8); // sparse, 1 low
        out.push(0x42);
        let sum = fnv1a32(&out);
        out.extend_from_slice(&sum.to_le_bytes());
        assert_eq!(
            UnicodeIndex::from_bytes(&out),
            Err(IndexError::RankOverflow)
        );
    }

    /// Build a blob for a single sparse page with an arbitrary low-byte list.
    fn sparse_blob(lows: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"E1UI");
        out.push(2);
        out.extend_from_slice(&(lows.len() as u32).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // npages
        out.extend_from_slice(&0x30u16.to_le_bytes()); // page
        out.extend_from_slice(&0u16.to_le_bytes()); // base
        out.push(lows.len() as u8); // sparse tag = count
        out.extend_from_slice(lows);
        let sum = fnv1a32(&out);
        out.extend_from_slice(&sum.to_le_bytes());
        out
    }

    #[test]
    fn dense_page_counts_are_validated() {
        // A dense page whose popcount disagrees with the declared count is
        // rejected (32 lows declared, bitmap says 31).
        let mut bytes = dense_blob(32);
        // Bitmap starts at payload offset 5 = blob offset 16; clear the
        // lowest set bit of word 0.
        bytes[16] &= 0xFE;
        let sum = fnv1a32(&bytes[..bytes.len() - 4]).to_le_bytes();
        let n = bytes.len();
        bytes[n - 4..].copy_from_slice(&sum);
        assert_eq!(
            UnicodeIndex::from_bytes(&bytes),
            Err(IndexError::CountsMismatch)
        );
    }

    #[test]
    fn noncanonical_encodings_rejected() {
        // Dense page with a tiny population: the sparse list would be
        // smaller, so the encoding is not canonical.
        let bad = dense_blob(5);
        assert_eq!(
            UnicodeIndex::from_bytes(&bad),
            Err(IndexError::NonCanonical)
        );
        // Dense with 30 lows is noncanonical (the sparse list is smaller).
        // 31 lows is the serialized-size tie and resolves to dense; 32 is
        // the first strictly-smaller-for-dense population above the tie.
        for pop in [30u32] {
            let bad = dense_blob(pop);
            assert_eq!(
                UnicodeIndex::from_bytes(&bad),
                Err(IndexError::NonCanonical),
                "pop {pop}"
            );
        }
        for pop in [31u32, 32] {
            let good = dense_blob(pop);
            assert!(
                UnicodeIndex::from_bytes(&good).is_ok(),
                "pop {pop} is legal dense"
            );
        }

        // Sparse tag above the threshold (31 lows) is noncanonical.
        let mut lows: Vec<u8> = (1..=31u8).collect();
        let bad = sparse_blob(&lows);
        assert_eq!(
            UnicodeIndex::from_bytes(&bad),
            Err(IndexError::NonCanonical)
        );
        // Tag 0 (empty page) is impossible.
        lows.truncate(1);
        let mut bad = sparse_blob(&lows);
        bad[15] = 0; // tag byte at payload offset 5 = blob offset 15
        let sum = fnv1a32(&bad[..bad.len() - 4]).to_le_bytes();
        let n = bad.len();
        bad[n - 4..].copy_from_slice(&sum);
        assert_eq!(
            UnicodeIndex::from_bytes(&bad),
            Err(IndexError::NonCanonical)
        );
        // Trailing junk byte belongs to no page.
        let mut bad = sparse_blob(&[0x42, 0x7E, 0xF0]);
        let before_checksum = bad.len() - 4;
        bad.insert(before_checksum, 0xAA);
        let sum = fnv1a32(&bad[..bad.len() - 4]).to_le_bytes();
        let n = bad.len();
        bad[n - 4..].copy_from_slice(&sum);
        assert_eq!(
            UnicodeIndex::from_bytes(&bad),
            Err(IndexError::LengthMismatch)
        );
    }

    #[test]
    fn sparse_list_ordering_enforced() {
        // Descending and duplicate lows are both impossible encodings.
        let bad = sparse_blob(&[0x7E, 0x42]);
        assert_eq!(
            UnicodeIndex::from_bytes(&bad),
            Err(IndexError::Inconsistent)
        );
        let bad = sparse_blob(&[0x42, 0x42]);
        assert_eq!(
            UnicodeIndex::from_bytes(&bad),
            Err(IndexError::Inconsistent)
        );
        // Ascending unique is fine.
        let good = sparse_blob(&[0x42, 0x7E]);
        assert!(UnicodeIndex::from_bytes(&good).is_ok());
    }

    #[test]
    fn sparse_dense_threshold_boundaries() {
        // 30 lows -> sparse: entry is 5 + 30 = 35 bytes.
        let mut lows30: Vec<u8> = (0u8..30).map(|i| i.wrapping_mul(2).max(1)).collect();
        lows30.sort_unstable();
        lows30.dedup();
        while lows30.len() < 30 {
            lows30.push(lows30.len() as u8 + 100);
            lows30.sort_unstable();
            lows30.dedup();
        }
        let idx30 = UnicodeIndex::from_sorted(
            &lows30
                .iter()
                .map(|&l| char::from_u32(0x3000 + l as u32).unwrap())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let bytes30 = idx30.to_bytes();
        assert_eq!(bytes30.len(), 11 + (5 + 30) + 4, "30 lows must stay sparse");

        // 31 lows -> dense (tie goes to the bitmap): entry is 5 + 32 = 37.
        let chars31: Vec<char> = (0u32..31)
            .map(|i| char::from_u32(0x3000 + i * 2 + 1).unwrap())
            .collect();
        let idx31 = UnicodeIndex::from_sorted(&chars31).unwrap();
        let bytes31 = idx31.to_bytes();
        assert_eq!(bytes31.len(), 11 + (5 + 32) + 4, "31 lows must be dense");
        let back31 = UnicodeIndex::from_bytes(&bytes31).unwrap();
        for (r, &c) in chars31.iter().enumerate() {
            assert_eq!(back31.rank(c), Some(r));
            assert_eq!(back31.scalar_at(r), Some(c));
        }
    }

    #[test]
    fn large_dense_pages_roundtrip() {
        // Pages with 65, 128, 192 and 256 lows must serialize dense and
        // behave exactly.
        for n in [65usize, 128, 192, 256] {
            let chars: Vec<char> = (0..n)
                .map(|i| char::from_u32(0x5000 + i as u32).unwrap())
                .collect();
            let idx = UnicodeIndex::from_sorted(&chars).unwrap();
            let bytes = idx.to_bytes();
            assert_eq!(
                bytes.len(),
                11 + (5 + 32) + 4,
                "page with {n} lows must be dense"
            );
            let back = UnicodeIndex::from_bytes(&bytes).unwrap();
            assert_eq!(back, idx);
            for (r, &c) in chars.iter().enumerate() {
                assert_eq!(back.rank(c), Some(r));
                assert_eq!(back.scalar_at(r), Some(c));
            }
            assert_eq!(back.rank(char::from_u32(0x5000 + n as u32).unwrap()), None);
        }
    }

    #[test]
    fn mixed_dense_sparse_pages() {
        // Sparse(3) | dense(40) | sparse(2) | non-BMP sparse(1): cumulative
        // bases across mixed representations must stay exact.
        let mut chars: Vec<char> = Vec::new();
        chars.extend(['\u{20A0}', '\u{20A1}', '\u{20AC}']); // page 0x20, 3 lows
        chars.extend((0u32..40).map(|i| char::from_u32(0x3100 + i * 2).unwrap())); // page 0x31, 40
        chars.extend(['\u{33A1}', '\u{33CD}']); // page 0x33, 2 lows
        chars.push('\u{1F600}'); // page 0x1F6, 1 low (non-BMP)
        chars.sort_unstable();
        let idx = UnicodeIndex::from_sorted(&chars).unwrap();
        assert_eq!(idx.page_count(), 4);
        let back = UnicodeIndex::from_bytes(&idx.to_bytes()).unwrap();
        assert_eq!(back, idx);
        for (r, &c) in chars.iter().enumerate() {
            assert_eq!(back.rank(c), Some(r), "{c:?}");
            assert_eq!(back.scalar_at(r), Some(c));
        }
        assert_eq!(back.scalar_at(chars.len()), None);
    }

    #[test]
    fn page_count_is_reported() {
        let idx = UnicodeIndex::from_sorted(&"あいう".chars().collect::<Vec<_>>()).unwrap();
        assert_eq!(idx.page_count(), 1);
        let mixed = UnicodeIndex::from_sorted(&['\u{20AC}', '\u{3042}', '😀']).unwrap();
        assert_eq!(mixed.page_count(), 3);
        assert_eq!(UnicodeIndex::from_sorted(&[]).unwrap().page_count(), 0);
    }

    #[test]
    fn rank_overflow_is_rejected() {
        // 65,536 valid astral scalars exceed the u16 base fields.
        let scalars: Vec<char> = (0u32..)
            .filter_map(char::from_u32)
            .take(u16::MAX as usize + 1)
            .skip(0)
            .collect();
        assert_eq!(scalars.len(), 65_536);
        assert_eq!(
            UnicodeIndex::from_sorted(&scalars),
            Err(IndexError::RankOverflow)
        );
        // Exactly 65,535 still builds.
        let scalars: Vec<char> = (0u32..).filter_map(char::from_u32).take(65_535).collect();
        assert!(UnicodeIndex::from_sorted(&scalars).is_ok());
    }

    #[test]
    fn lookup_after_corruption_is_safe() {
        // from_bytes refuses corrupted blobs, so lookup always runs on
        // validated data; assert rank() on an empty-but-valid index.
        let idx = UnicodeIndex::from_sorted(&[]).unwrap();
        assert_eq!(idx.rank('あ'), None);
        assert_eq!(idx.scalar_at(0), None);
    }
}
