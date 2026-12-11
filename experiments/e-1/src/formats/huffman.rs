//! (c) Canonical Huffman entropy coding of glyph rows, in two context
//! variants:
//!
//! - [`RowHuffman`]: one Huffman table per row position (8 contexts),
//!   in 8-, 16-, and 64-glyph seek-block variants.
//! - [`PrevRowHuffman`] (variant d1): one Huffman table per *previous row
//!   value* (up to 256 contexts), 32-glyph seek blocks — different context
//!   modeling *and* different block size, a genuinely different variant.
//! - [`Huf7Row16`] / [`Huf7Row64`] (variant f): Huffman over only the seven
//!   7-bit body rows (7 contexts, 128-symbol alphabet) with packed7-style
//!   sparse exact outer-ring exceptions, 16/64-glyph seek blocks.
//!
//! Codes are canonical Huffman (RFC 1951 §3.2.2), depth-limited to 15 bits by
//! deterministic frequency rescaling. Each glyph stream is cut into fixed
//! blocks whose absolute bit offsets are stored, so decoding glyph `r` seeks
//! to its block and decodes at most `block_size - 1` intervening glyphs —
//! never the whole stream. The encoded stream stays compressed in memory;
//! only one glyph is ever expanded at a time.

use crate::bitio::{BitError, BitReader, BitWriter};
use crate::font::FontData;
use crate::formats::{FormatError, GlyphFormat, GlyphSource, blob, ids};
use crate::glyph::Glyph;
use crate::index::UnicodeIndex;

/// Maximum canonical code length.
const MAX_LEN: usize = 15;

/// Which context function selects the Huffman table for a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContextModel {
    /// Table per row position (0..8).
    RowPos,
    /// Table per previous row value (0..256); row 0 uses previous value 0.
    PrevRow,
}

/// One context's canonical Huffman table.
///
/// Memory layout: loaded/decoded tables carry only `symbols`, `counts` and
/// `single` (~100 B inline + the symbol list). The encoder-only canonical
/// code map lives behind `code_of` as a boxed `Option` that is `Some` only
/// for tables built by [`CodeTable::build`] and always `None` after
/// [`CodeTable::parse`], so a loaded font never pays the 2 KB per-table
/// encode-map cost. The old `first_code`/`first_index` arrays were write-only
/// (the decode walk recomputes `first` incrementally) and have been removed.
#[derive(Clone, Debug)]
struct CodeTable {
    /// Symbols ordered by (length, symbol) — the canonical order.
    symbols: Vec<u8>,
    counts: [u32; MAX_LEN + 1],
    /// (code, len) per symbol value; len 0 = unused. Encoder-only.
    code_of: Option<Box<CodeMap>>,
    /// Exactly one symbol in the table (no bits are read/written).
    single: Option<u8>,
}

/// Equality is decode-behavior equality: the encoder-only code map is
/// ignored, so a parsed table equals the builder-built table it came from.
impl PartialEq for CodeTable {
    fn eq(&self, other: &Self) -> bool {
        self.symbols == other.symbols && self.counts == other.counts && self.single == other.single
    }
}
impl Eq for CodeTable {}

/// Encoder-side canonical code map: (code, len) per symbol value.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CodeMap {
    entries: [(u32, u8); 256],
}

impl CodeMap {
    fn new_zeroed() -> Box<Self> {
        Box::new(CodeMap {
            entries: [(0u32, 0u8); 256],
        })
    }
}

impl CodeTable {
    /// Build from symbol frequencies, deterministic (heap ordered by
    /// (freq, min_symbol, node index)), depth-limited to [`MAX_LEN`] by
    /// rescaling frequencies until the tree fits.
    fn build(freqs: &[u32; 256]) -> Result<Self, FormatError> {
        let used = freqs.iter().filter(|&&f| f > 0).count();
        if used == 0 {
            return Ok(CodeTable::empty());
        }
        if used == 1 {
            let sym = freqs.iter().position(|&f| f > 0).expect("used>0") as u8;
            return Ok(CodeTable::single(sym));
        }
        // Rescale until depth fits. All frequencies stay >= 1, so this
        // converges: with all-equal frequencies the tree depth is at most
        // ceil(log2(256)) = 8 < MAX_LEN.
        let mut freqs = *freqs;
        let lengths = loop {
            let lengths = huffman_lengths(&freqs);
            if lengths.iter().all(|&l| l == 0 || l as usize <= MAX_LEN) {
                break lengths;
            }
            for f in freqs.iter_mut().filter(|f| **f > 0) {
                *f = (*f >> 1).max(1);
            }
        };

        // Canonical assignment: symbols sorted by (length, symbol).
        let mut order: Vec<(u8, u8)> = lengths
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l > 0)
            .map(|(s, &l)| (l, s as u8))
            .collect();
        order.sort_unstable();

        let mut symbols = Vec::with_capacity(order.len());
        let mut counts = [0u32; MAX_LEN + 1];
        let mut code_map = CodeMap::new_zeroed();
        for &(len, _sym) in &order {
            counts[len as usize] += 1;
        }
        let mut code = 0u32;
        let mut index = 0usize;
        for len in 1..=MAX_LEN {
            let c = counts[len];
            if c > 0 && code + c > (1 << len) {
                return Err(FormatError::CodeTooDeep);
            }
            for _ in 0..c {
                let sym = order[index].1;
                code_map.entries[sym as usize] = (code, len as u8);
                symbols.push(sym);
                code += 1;
                index += 1;
            }
            code <<= 1;
        }
        Ok(CodeTable {
            symbols,
            counts,
            code_of: Some(code_map),
            single: None,
        })
    }

    fn empty() -> Self {
        CodeTable {
            symbols: Vec::new(),
            counts: [0; MAX_LEN + 1],
            code_of: None,
            single: None,
        }
    }

    fn single(sym: u8) -> Self {
        let mut t = CodeTable::empty();
        t.symbols = vec![sym];
        t.single = Some(sym);
        t
    }

    fn encode_symbol(&self, w: &mut BitWriter, sym: u8) {
        if let Some(s) = self.single {
            debug_assert_eq!(s, sym);
            return; // no bits
        }
        let map = self
            .code_of
            .as_ref()
            .expect("encode_symbol requires a builder-built table");
        let (code, len) = map.entries[sym as usize];
        debug_assert!(len > 0);
        // Canonical codes are emitted MSB-first; BitWriter writes the low
        // bits of its argument first, so reverse them into write order.
        w.write(reverse_bits(code, len), len as u32);
    }

    fn decode_symbol(&self, r: &mut BitReader<'_>) -> Result<u8, FormatError> {
        if let Some(s) = self.single {
            return Ok(s); // no bits in the stream
        }
        if self.symbols.is_empty() {
            return Err(FormatError::Malformed("empty huffman context referenced"));
        }
        // Canonical decode (RFC 1951 §3.2.2 walk).
        let mut code: u32 = 0;
        let mut first: u32 = 0;
        let mut index: usize = 0;
        for len in 1..=MAX_LEN {
            let bit = r.read_bit().map_err(map_bit_err)?;
            code |= bit;
            let count = self.counts[len];
            if code >= first && code - first < count {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(FormatError::Malformed("invalid huffman code"))
    }

    /// Serialize as u16 n + n x (symbol, length) pairs, canonical order.
    fn serialize(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.symbols.len() as u16).to_le_bytes());
        let map = self.code_of.as_ref();
        for &sym in &self.symbols {
            let len = if self.single.is_some() {
                1
            } else {
                map.expect("serialize requires a builder-built table")
                    .entries[sym as usize]
                    .1
            };
            out.push(sym);
            out.push(len);
        }
    }

    /// Parse and validate; rebuilds the identical canonical table.
    fn parse(payload: &[u8], pos: &mut usize) -> Result<Self, FormatError> {
        if payload.len() < *pos + 2 {
            return Err(FormatError::Truncated);
        }
        let n = u16::from_le_bytes(payload[*pos..*pos + 2].try_into().expect("len")) as usize;
        *pos += 2;
        if payload.len() < *pos + n * 2 {
            return Err(FormatError::Truncated);
        }
        if n > 256 {
            return Err(FormatError::Malformed("huffman table too large"));
        }
        let mut pairs = Vec::with_capacity(n);
        let mut seen = [false; 256];
        for i in 0..n {
            let sym = payload[*pos + i * 2];
            let len = payload[*pos + i * 2 + 1];
            if len == 0 || len as usize > MAX_LEN {
                return Err(FormatError::Malformed("bad code length"));
            }
            if seen[sym as usize] {
                return Err(FormatError::Malformed("duplicate symbol in table"));
            }
            seen[sym as usize] = true;
            pairs.push((len, sym));
        }
        *pos += n * 2;
        if n == 0 {
            return Ok(CodeTable::empty());
        }
        if n == 1 {
            // The encoder always stores length 1 for single-symbol tables;
            // any other declared length is a noncanonical encoding.
            if pairs[0].0 != 1 {
                return Err(FormatError::Malformed(
                    "single-symbol table must declare length 1",
                ));
            }
            return Ok(CodeTable::single(pairs[0].1));
        }
        // Canonical ordering: the encoder writes pairs sorted by
        // (length, symbol); anything else is noncanonical input.
        if !pairs.is_sorted() {
            return Err(FormatError::Malformed("noncanonical table ordering"));
        }
        let mut symbols = Vec::with_capacity(n);
        let mut counts = [0u32; MAX_LEN + 1];
        for &(len, _sym) in &pairs {
            counts[len as usize] += 1;
        }
        let mut code = 0u32;
        let mut index = 0usize;
        for len in 1..=MAX_LEN {
            let c = counts[len];
            // Kraft / canonical bound: codes of this length must fit.
            if c > 0 && code + c > (1 << len) {
                return Err(FormatError::Malformed("huffman codes overflow length"));
            }
            for _ in 0..c {
                symbols.push(pairs[index].1);
                code += 1;
                index += 1;
            }
            code <<= 1;
        }
        // Completeness: after the final shift the canonical accumulator must
        // equal 2^(MAX_LEN+1); anything less means an incomplete (Kraft sum
        // < 1) code, which our encoder never produces — malformed input.
        if code != 1u32 << (MAX_LEN + 1) {
            return Err(FormatError::Malformed("incomplete huffman code"));
        }
        // Loaded tables are decode-only: no encoder code map is retained.
        Ok(CodeTable {
            symbols,
            counts,
            code_of: None,
            single: None,
        })
    }
}

fn map_bit_err(e: BitError) -> FormatError {
    let _ = e;
    FormatError::Malformed("bitstream ended mid-code")
}

fn reverse_bits(code: u32, len: u8) -> u32 {
    let mut out = 0u32;
    for i in 0..len {
        out |= ((code >> i) & 1) << (len - 1 - i);
    }
    out
}

/// Deterministic Huffman code lengths via a binary heap ordered by
/// (frequency, minimum symbol, node index).
fn huffman_lengths(freqs: &[u32; 256]) -> [u8; 256] {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    #[derive(Clone, PartialEq, Eq)]
    struct Node {
        freq: u32,
        min_sym: u8,
        idx: u32,
        left: Option<u32>,
        right: Option<u32>,
    }

    impl Ord for Node {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            (self.freq, self.min_sym, self.idx).cmp(&(other.freq, other.min_sym, other.idx))
        }
    }
    impl PartialOrd for Node {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    let mut heap: BinaryHeap<Reverse<Node>> = BinaryHeap::new();
    let mut nodes: Vec<Node> = Vec::new();
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            let idx = nodes.len() as u32;
            nodes.push(Node {
                freq: f,
                min_sym: sym as u8,
                idx,
                left: None,
                right: None,
            });
            heap.push(Reverse(nodes[idx as usize].clone()));
        }
    }
    while heap.len() > 1 {
        let a = heap.pop().expect("len>1").0;
        let b = heap.pop().expect("len>1").0;
        let idx = nodes.len() as u32;
        nodes.push(Node {
            freq: a.freq + b.freq,
            min_sym: a.min_sym.min(b.min_sym),
            idx,
            left: Some(a.idx),
            right: Some(b.idx),
        });
        heap.push(Reverse(nodes[idx as usize].clone()));
    }
    let mut lengths = [0u8; 256];
    // Depth-first traversal assigning depths.
    if let Some(root) = heap.pop() {
        let mut stack = vec![(root.0.idx, 0u8)];
        while let Some((idx, depth)) = stack.pop() {
            let n = &nodes[idx as usize];
            match (n.left, n.right) {
                (Some(l), Some(r)) => {
                    stack.push((l, depth + 1));
                    stack.push((r, depth + 1));
                }
                (None, None) => {
                    // A single-node tree gets depth 1 (one bit per symbol);
                    // it never occurs here because used >= 2 callers only.
                    let d = depth.max(1);
                    let sym = n.min_sym;
                    lengths[sym as usize] = d;
                }
                _ => unreachable!("huffman nodes always have 0 or 2 children"),
            }
        }
    }
    lengths
}

/// Shared encoded/decoded state for both Huffman formats.
struct HuffmanFont<'a> {
    model: ContextModel,
    block_shift: u8,
    tables: Vec<CodeTable>,
    block_offsets: Vec<u32>,
    stream: &'a [u8],
    rank_count: usize,
    index: &'a UnicodeIndex,
}

impl HuffmanFont<'_> {
    fn context_of(&self, y: usize, prev_row: u8) -> usize {
        match self.model {
            ContextModel::RowPos => y,
            ContextModel::PrevRow => prev_row as usize,
        }
    }

    /// Decode one glyph starting at the current reader position.
    fn decode_glyph_at(&self, r: &mut BitReader<'_>) -> Result<Glyph, FormatError> {
        let mut rows = [0u8; 8];
        let mut prev = 0u8;
        for (y, row) in rows.iter_mut().enumerate() {
            let table = &self.tables[self.context_of(y, prev)];
            *row = table.decode_symbol(r)?;
            prev = *row;
        }
        Ok(Glyph::from_rows(rows))
    }

    fn glyph(&self, rank: usize) -> Result<Glyph, FormatError> {
        if rank >= self.rank_count {
            return Err(FormatError::RankOutOfRange);
        }
        let block = rank >> self.block_shift;
        let off = *self
            .block_offsets
            .get(block)
            .ok_or(FormatError::Malformed("block index out of range"))?;
        let mut r = BitReader::new(self.stream);
        r.seek(off as u64).map_err(map_bit_err)?;
        for _ in 0..(rank - (block << self.block_shift)) {
            // Skip intervening glyphs inside the block; bounded by block size.
            self.decode_glyph_at(&mut r)?;
        }
        self.decode_glyph_at(&mut r)
    }
}

impl<'a> GlyphSource for HuffmanFont<'a> {
    fn glyph_count(&self) -> usize {
        self.rank_count
    }

    fn glyph(&self, rank: usize) -> Result<Glyph, FormatError> {
        HuffmanFont::glyph(self, rank)
    }

    fn index(&self) -> &UnicodeIndex {
        self.index
    }
}

fn encode_with_model(
    id: u8,
    font: &FontData,
    model: ContextModel,
    block_shift: u8,
) -> Result<Vec<u8>, FormatError> {
    let rank_count = font.glyph_count();
    let ctx_count = match model {
        ContextModel::RowPos => 8usize,
        ContextModel::PrevRow => 256usize,
    };
    // Pass 1: per-context frequencies.
    let mut freqs = vec![[0u32; 256]; ctx_count];
    for g in font.glyphs() {
        let rows = g.rows();
        let mut prev = 0u8;
        for (y, &row) in rows.iter().enumerate() {
            let ctx = match model {
                ContextModel::RowPos => y,
                ContextModel::PrevRow => prev as usize,
            };
            freqs[ctx][row as usize] += 1;
            prev = row;
        }
    }
    let tables: Vec<CodeTable> = freqs
        .iter()
        .map(CodeTable::build)
        .collect::<Result<Vec<_>, _>>()?;

    // Pass 2: emit glyph rows, recording block-start bit offsets.
    let block_count = rank_count.div_ceil(1usize << block_shift);
    let mut w = BitWriter::new();
    let mut offsets = Vec::with_capacity(block_count);
    for (rank, g) in font.glyphs().iter().enumerate() {
        if rank % (1usize << block_shift) == 0 {
            offsets.push(w.bit_len() as u32);
        }
        let rows = g.rows();
        let mut prev = 0u8;
        for (y, &row) in rows.iter().enumerate() {
            let ctx = match model {
                ContextModel::RowPos => y,
                ContextModel::PrevRow => prev as usize,
            };
            tables[ctx].encode_symbol(&mut w, row);
            prev = row;
        }
    }
    let stream = w.into_bytes();

    let mut payload = Vec::new();
    payload.extend_from_slice(&(rank_count as u32).to_le_bytes());
    // Context count is u16: the previous-row model has up to 256 contexts.
    payload.extend_from_slice(&(ctx_count as u16).to_le_bytes());
    payload.push(block_shift);
    payload.extend_from_slice(&(block_count as u16).to_le_bytes());
    for t in &tables {
        t.serialize(&mut payload);
    }
    for off in &offsets {
        payload.extend_from_slice(&off.to_le_bytes());
    }
    payload.extend_from_slice(&stream);
    Ok(blob::write(id, &payload))
}

fn open_with_model<'a>(
    blob_bytes: &'a [u8],
    id: u8,
    model: ContextModel,
    index: &'a UnicodeIndex,
    expected_block_shift: u8,
) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
    let payload = blob::read(blob_bytes, id)?;
    if payload.len() < 9 {
        return Err(FormatError::Truncated);
    }
    let rank_count = u32::from_le_bytes(payload[..4].try_into().expect("len")) as usize;
    let ctx_stored = u16::from_le_bytes(payload[4..6].try_into().expect("len")) as usize;
    let block_shift = payload[6];
    let block_count = u16::from_le_bytes(payload[7..9].try_into().expect("len")) as usize;
    let mut pos = 9usize;
    // Structural validation of the header: the context count must match the
    // format's model exactly (a PrevRow blob declaring 8 tables is malformed,
    // as is a RowPos blob declaring 256).
    let expected_ctx = match model {
        ContextModel::RowPos => 8usize,
        ContextModel::PrevRow => 256usize,
    };
    if ctx_stored != expected_ctx {
        return Err(FormatError::Malformed("bad context count for model"));
    }
    if rank_count != index.len() {
        return Err(FormatError::Malformed(
            "glyph count does not match unicode index",
        ));
    }
    // Each format variant owns one exact block size; a blob stored with a
    // different size is malformed for this format even though the model
    // would decode it.
    if block_shift != expected_block_shift {
        return Err(FormatError::Malformed(
            "block size does not match this format",
        ));
    }
    let expected_blocks = rank_count.div_ceil(1usize << block_shift);
    if block_count != expected_blocks {
        return Err(FormatError::Malformed(
            "block count does not match rank count",
        ));
    }

    let mut tables = Vec::with_capacity(ctx_stored);
    for _ in 0..ctx_stored {
        tables.push(CodeTable::parse(payload, &mut pos)?);
    }
    if payload.len() < pos + block_count * 4 {
        return Err(FormatError::Truncated);
    }
    let mut block_offsets = Vec::with_capacity(block_count);
    for i in 0..block_count {
        let off = u32::from_le_bytes(
            payload[pos + i * 4..pos + i * 4 + 4]
                .try_into()
                .expect("len"),
        );
        block_offsets.push(off);
    }
    pos += block_count * 4;
    let stream = &payload[pos..];
    let stream_bits = stream.len() as u64 * 8;
    let mut prev_off: Option<u32> = None;
    for &off in &block_offsets {
        // Non-decreasing: a font whose every body uses single-symbol tables
        // has an empty stream and all offsets equal 0.
        if prev_off.is_some_and(|p| off < p) {
            return Err(FormatError::Malformed("block offsets decreasing"));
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
    Ok(Box::new(HuffmanFont {
        model,
        block_shift,
        tables,
        block_offsets,
        stream,
        rank_count,
        index,
    }))
}

// ---------------------------------------------------------------------------
// (e) 7-bit-body Huffman: seven row-position contexts over a 128-symbol
// alphabet, plus packed7-style sparse exact outer-ring exceptions.
// ---------------------------------------------------------------------------

/// Glyphs per seek block for the huf7 variants is stored per format; the
/// body bit count is fixed.
const HUF7_CTX: usize = 7;
/// Outer-ring exception entry: (rank, outer bits), like packed7.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Huf7Exception {
    rank: u16,
    /// Low byte: row 8 (x=0 leftmost). Bits 8..15: column 8, bit (8+i) =
    /// pixel (x=7, y=i) for i in 0..7. Identical layout to packed7's.
    outer: u16,
}

fn huf7_outer_of(g: Glyph) -> u16 {
    let mut col = 0u16;
    for y in 0..7 {
        if g.pixel(7, y) {
            col |= 1 << y;
        }
    }
    (col << 8) | g.row(7) as u16
}

/// Fixed row->context maps. These are part of each variant's decoder, never
/// serialized: the payload stores only the resulting context count.
const HUF7_CTX_ROWS: [usize; 7] = [0, 1, 2, 3, 4, 5, 6];
/// One global table shared by all seven body rows.
const HUF7_CTX_SHARED: [usize; 7] = [0; 7];
/// Three deterministic bands: rows 0..=1 (top pair), rows 2..=5 (middle),
/// row 6 (bottom).
const HUF7_CTX_BANDS: [usize; 7] = [0, 0, 1, 1, 1, 1, 2];

/// Decoded huf7 font: canonical tables over the fixed context map, sparse
/// outer-ring exceptions, and the still-compressed bitstream cut into
/// bounded seek blocks.
struct Huf7Font<'a> {
    block_shift: u8,
    ctx_map: &'static [usize; 7],
    /// Glyphs are exactly transposed before band coding and transposed back
    /// after decode (transpose variant only).
    transposed: bool,
    tables: Vec<CodeTable>,
    exceptions: Vec<Huf7Exception>,
    block_offsets: Vec<u32>,
    stream: &'a [u8],
    rank_count: usize,
    index: &'a UnicodeIndex,
}

impl Huf7Font<'_> {
    /// Decode one glyph's Huffman-coded body symbols from the current
    /// position. With `want_outer` the exception table is searched; skips
    /// pass false to avoid the lookup.
    fn decode_body_at(
        &self,
        r: &mut BitReader<'_>,
        rank: Option<u16>,
    ) -> Result<Glyph, FormatError> {
        let mut rows = [0u8; 8];
        for (y, row) in rows.iter_mut().enumerate().take(HUF7_CTX) {
            let v = self.tables[self.ctx_map[y]].decode_symbol(r)?; // 0..=127
            *row = (v as u8) << 1; // bit 7 = x0 ... bit 1 = x6; bit 0 = x7
        }
        if let Some(rank) = rank {
            let outer = self
                .exceptions
                .binary_search_by_key(&rank, |e| e.rank)
                .map(|idx| self.exceptions[idx].outer)
                .unwrap_or(0);
            for y in 0..7usize {
                if (outer >> (8 + y)) & 1 == 1 {
                    rows[y] |= 0x01; // pixel (x=7, y)
                }
            }
            rows[7] = outer as u8; // row 8
        }
        let g = Glyph::from_rows(rows);
        // The transpose variant encoded the transposed glyph: undo it. Skips
        // (rank == None) never surface a glyph, so no transpose is needed.
        Ok(if self.transposed { g.transposed() } else { g })
    }

    fn glyph(&self, rank: usize) -> Result<Glyph, FormatError> {
        if rank >= self.rank_count {
            return Err(FormatError::RankOutOfRange);
        }
        let block = rank >> self.block_shift;
        let off = *self
            .block_offsets
            .get(block)
            .ok_or(FormatError::Malformed("block index out of range"))?;
        let mut r = BitReader::new(self.stream);
        r.seek(off as u64)
            .map_err(|_| FormatError::Malformed("bad block offset"))?;
        for _ in 0..(rank - (block << self.block_shift)) {
            // Skip intervening bodies (bounded by block size); outer bits
            // are irrelevant for skipped glyphs.
            self.decode_body_at(&mut r, None)?;
        }
        self.decode_body_at(&mut r, Some(rank as u16))
    }
}

impl<'a> GlyphSource for Huf7Font<'a> {
    fn glyph_count(&self) -> usize {
        self.rank_count
    }

    fn glyph(&self, rank: usize) -> Result<Glyph, FormatError> {
        Huf7Font::glyph(self, rank)
    }

    fn index(&self) -> &UnicodeIndex {
        self.index
    }

    fn exception_count(&self) -> Option<usize> {
        Some(self.exceptions.len())
    }
}

fn encode_huf7(
    id: u8,
    font: &FontData,
    block_shift: u8,
    ctx_map: &'static [usize; 7],
    transpose: bool,
) -> Result<Vec<u8>, FormatError> {
    let ctx_count = ctx_map.iter().max().expect("non-empty map") + 1;
    let rank_count = font.glyph_count();
    // Pass 1: per-context frequencies over the 7-bit body alphabet.
    let mut freqs = vec![[0u32; 256]; ctx_count];
    for g in font.glyphs() {
        let glyph = if transpose { g.transposed() } else { *g };
        let rows = glyph.rows();
        for (y, &row) in rows.iter().enumerate().take(HUF7_CTX) {
            let v = ((row >> 1) & 0x7F) as usize; // body bits x0..x6
            freqs[ctx_map[y]][v] += 1;
        }
    }
    let tables: Vec<CodeTable> = freqs
        .iter()
        .map(CodeTable::build)
        .collect::<Result<Vec<_>, _>>()?;

    // Pass 2: emit bodies, recording block-start bit offsets.
    let block_count = rank_count.div_ceil(1usize << block_shift);
    let mut w = BitWriter::new();
    let mut offsets = Vec::with_capacity(block_count);
    let mut exceptions: Vec<Huf7Exception> = Vec::new();
    for (rank, g) in font.glyphs().iter().enumerate() {
        if rank % (1usize << block_shift) == 0 {
            offsets.push(w.bit_len() as u32);
        }
        let glyph = if transpose { g.transposed() } else { *g };
        let rows = glyph.rows();
        for (y, &row) in rows.iter().enumerate().take(HUF7_CTX) {
            tables[ctx_map[y]].encode_symbol(&mut w, (row >> 1) & 0x7F);
        }
        let outer = huf7_outer_of(glyph);
        if outer != 0 {
            exceptions.push(Huf7Exception {
                rank: rank as u16,
                outer,
            });
        }
    }
    let stream = w.into_bytes();

    let mut payload = Vec::new();
    payload.extend_from_slice(&(rank_count as u32).to_le_bytes());
    payload.push(ctx_count as u8);
    payload.push(block_shift);
    payload.extend_from_slice(&(block_count as u16).to_le_bytes());
    for t in &tables {
        t.serialize(&mut payload);
    }
    payload.extend_from_slice(&(exceptions.len() as u32).to_le_bytes());
    for e in &exceptions {
        payload.extend_from_slice(&e.rank.to_le_bytes());
        payload.extend_from_slice(&e.outer.to_le_bytes());
    }
    for off in &offsets {
        payload.extend_from_slice(&off.to_le_bytes());
    }
    payload.extend_from_slice(&stream);
    Ok(blob::write(id, &payload))
}

fn open_huf7<'a>(
    blob_bytes: &'a [u8],
    id: u8,
    index: &'a UnicodeIndex,
    expected_block_shift: u8,
    ctx_map: &'static [usize; 7],
    transposed: bool,
) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
    let ctx_count = ctx_map.iter().max().expect("non-empty map") + 1;
    let payload = blob::read(blob_bytes, id)?;
    if payload.len() < 9 {
        return Err(FormatError::Truncated);
    }
    let rank_count = u32::from_le_bytes(payload[..4].try_into().expect("len")) as usize;
    // Exception ranks are u16: anything larger cannot be represented.
    if rank_count > u16::MAX as usize {
        return Err(FormatError::Malformed(
            "rank count exceeds u16 exception ranks",
        ));
    }
    let ctx_stored = payload[4] as usize;
    let block_shift = payload[5];
    let block_count = u16::from_le_bytes(payload[6..8].try_into().expect("len")) as usize;
    let mut pos = 8usize;
    if ctx_stored != ctx_count {
        return Err(FormatError::Malformed("bad context count"));
    }
    if rank_count != index.len() {
        return Err(FormatError::Malformed(
            "glyph count does not match unicode index",
        ));
    }
    if block_shift != expected_block_shift {
        return Err(FormatError::Malformed(
            "block size does not match this format",
        ));
    }
    let expected_blocks = rank_count.div_ceil(1usize << block_shift);
    if block_count != expected_blocks {
        return Err(FormatError::Malformed(
            "block count does not match rank count",
        ));
    }

    let mut tables = Vec::with_capacity(ctx_count);
    for _ in 0..ctx_count {
        tables.push(CodeTable::parse(payload, &mut pos)?);
    }
    // The alphabet is the 7-bit body: symbols above 127 are impossible.
    for t in &tables {
        if t.symbols.iter().any(|&s| s > 0x7F) {
            return Err(FormatError::Malformed("symbol outside 7-bit body alphabet"));
        }
    }

    if payload.len() < pos + 4 {
        return Err(FormatError::Truncated);
    }
    let exception_count =
        u32::from_le_bytes(payload[pos..pos + 4].try_into().expect("len")) as usize;
    pos += 4;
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
        exceptions.push(Huf7Exception { rank, outer });
    }
    pos += exc_len;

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
        // Non-decreasing: a font whose every body uses single-symbol tables
        // has an empty stream and all offsets equal 0.
        if prev_off.is_some_and(|p| off < p) {
            return Err(FormatError::Malformed("block offsets decreasing"));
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
    Ok(Box::new(Huf7Font {
        block_shift,
        ctx_map,
        transposed,
        tables,
        exceptions,
        block_offsets,
        stream,
        rank_count,
        index,
    }))
}

/// (c) Row-position contextual Huffman with a configurable seek block size.
///
/// All three variants share the identical model — one canonical Huffman
/// table per row position (8 contexts) — and differ only in block size, so
/// blob sizes and seek/skip latency can be compared in isolation. Each
/// variant's blob stores its block shift and `open` rejects any other
/// value, so a row16 blob can never be opened as row8.
pub struct RowHuffman {
    id: u8,
    name: &'static str,
    description: &'static str,
    block_shift: u8,
}

impl RowHuffman {
    /// 8-glyph seek blocks (id 2).
    pub const ROW8: Self = Self {
        id: ids::HUF_ROWPOS,
        name: "huf-row8",
        description: "canonical Huffman per row position (8 contexts), 8-glyph seek blocks",
        block_shift: 3,
    };
    /// 16-glyph seek blocks (id 6): half the offset table, longer skips.
    pub const ROW16: Self = Self {
        id: ids::HUF_ROW16,
        name: "huf-row16",
        description: "canonical Huffman per row position (8 contexts), 16-glyph seek blocks",
        block_shift: 4,
    };
    /// 64-glyph seek blocks (id 7): quarter of the row8 offset table,
    /// longest skips.
    pub const ROW64: Self = Self {
        id: ids::HUF_ROW64,
        name: "huf-row64",
        description: "canonical Huffman per row position (8 contexts), 64-glyph seek blocks",
        block_shift: 6,
    };
}

impl GlyphFormat for RowHuffman {
    fn id(&self) -> u8 {
        self.id
    }
    fn name(&self) -> &'static str {
        self.name
    }
    fn description(&self) -> &'static str {
        self.description
    }
    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        encode_with_model(self.id, font, ContextModel::RowPos, self.block_shift)
    }
    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        open_with_model(
            blob_bytes,
            self.id,
            ContextModel::RowPos,
            index,
            self.block_shift,
        )
    }
}

/// (d1) Previous-row contextual Huffman, 32-glyph seek blocks: a different
/// context model *and* a different block size than (c).
pub struct PrevRowHuffman;

impl GlyphFormat for PrevRowHuffman {
    fn id(&self) -> u8 {
        ids::HUF_PREVROW
    }
    fn name(&self) -> &'static str {
        "huf-prevrow32"
    }
    fn description(&self) -> &'static str {
        "canonical Huffman per previous-row value (256 contexts), 32-glyph seek blocks"
    }
    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        encode_with_model(ids::HUF_PREVROW, font, ContextModel::PrevRow, 5)
    }
    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        open_with_model(
            blob_bytes,
            ids::HUF_PREVROW,
            ContextModel::PrevRow,
            index,
            5,
        )
    }
}

/// (f) 7-bit-body row-position Huffman, 16-glyph seek blocks.
///
/// Identical model family to [`RowHuffman`] but restricted to the top-left
/// 7x7 body: seven row-position contexts over a 128-symbol alphabet (symbol
/// = body row `>> 1`), removing the eighth-row context and its impossible
/// odd symbols from the model. The 15 outer-ring bits are kept exactly via
/// packed7-style sparse `(rank, outer)` exceptions. All 64 pixels preserved.
pub struct Huf7Row16;

impl GlyphFormat for Huf7Row16 {
    fn id(&self) -> u8 {
        ids::HUF7_ROW16
    }
    fn name(&self) -> &'static str {
        "huf7-row16"
    }
    fn description(&self) -> &'static str {
        "7-bit-body Huffman per row position (7 contexts), sparse outer exceptions, 16-glyph seek blocks"
    }
    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        encode_huf7(ids::HUF7_ROW16, font, 4, &HUF7_CTX_ROWS, false)
    }
    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        open_huf7(blob_bytes, ids::HUF7_ROW16, index, 4, &HUF7_CTX_ROWS, false)
    }
}

/// (f) 7-bit-body row-position Huffman, 64-glyph seek blocks: same model as
/// [`Huf7Row16`], quarter of the offset table, longer skips.
pub struct Huf7Row64;

impl GlyphFormat for Huf7Row64 {
    fn id(&self) -> u8 {
        ids::HUF7_ROW64
    }
    fn name(&self) -> &'static str {
        "huf7-row64"
    }
    fn description(&self) -> &'static str {
        "7-bit-body Huffman per row position (7 contexts), sparse outer exceptions, 64-glyph seek blocks"
    }
    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        encode_huf7(ids::HUF7_ROW64, font, 6, &HUF7_CTX_ROWS, false)
    }
    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        open_huf7(blob_bytes, ids::HUF7_ROW64, index, 6, &HUF7_CTX_ROWS, false)
    }
}

/// (g) 7-bit-body Huffman with ONE global table shared by all seven body
/// rows, 64-glyph seek blocks. The context map is fixed in the decoder and
/// never serialized; only the resulting 1-context table count is stored.
/// Experimental: trades model bytes (7 tables -> 1) for a coarser model.
pub struct Huf7Shared64;

impl GlyphFormat for Huf7Shared64 {
    fn id(&self) -> u8 {
        ids::HUF7_SHARED
    }
    fn name(&self) -> &'static str {
        "huf7-shared64"
    }
    fn description(&self) -> &'static str {
        "7-bit-body Huffman, one global table (1 context), sparse outer exceptions, 64-glyph seek blocks"
    }
    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        encode_huf7(ids::HUF7_SHARED, font, 6, &HUF7_CTX_SHARED, false)
    }
    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        open_huf7(
            blob_bytes,
            ids::HUF7_SHARED,
            index,
            6,
            &HUF7_CTX_SHARED,
            false,
        )
    }
}

/// (g) 7-bit-body Huffman with three deterministic bands — [rows 0..=1],
/// [rows 2..=5], [row 6] — and 64-glyph seek blocks. The top pair carries
/// half-row shapes, the middle band shares full-width patterns. The band
/// map is fixed in the decoder and never serialized.
pub struct Huf7Band64;

impl GlyphFormat for Huf7Band64 {
    fn id(&self) -> u8 {
        ids::HUF7_BAND
    }
    fn name(&self) -> &'static str {
        "huf7-band64"
    }
    fn description(&self) -> &'static str {
        "7-bit-body Huffman, 3 fixed bands [rows 0-1|rows 2-5|row 6], sparse outer exceptions, 64-glyph seek blocks"
    }
    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        encode_huf7(ids::HUF7_BAND, font, 6, &HUF7_CTX_BANDS, false)
    }
    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        open_huf7(blob_bytes, ids::HUF7_BAND, index, 6, &HUF7_CTX_BANDS, false)
    }
}

/// (h) Orientation experiment: the exact 8x8 transpose of the huf7 band
/// model — every glyph is transposed before the fixed 3-band coding (so the
/// bands become original columns 0..=1 / 2..=5 / 6) and transposed back
/// after decode. Tests whether the same fixed-band model works better in the
/// orthogonal direction. All 64 pixels preserved exactly; exceptions carry
/// the transposed outer ring and roundtrip through the double transpose.
pub struct Huf7Band64Transpose;

impl GlyphFormat for Huf7Band64Transpose {
    fn id(&self) -> u8 {
        ids::HUF7_BAND_TRANSPOSE
    }
    fn name(&self) -> &'static str {
        "huf7-band64-transpose"
    }
    fn description(&self) -> &'static str {
        "transposed 7-bit-body Huffman, 3 fixed bands, sparse outer exceptions, 64-glyph seek blocks"
    }
    fn encode(&self, font: &FontData) -> Result<Vec<u8>, FormatError> {
        encode_huf7(ids::HUF7_BAND_TRANSPOSE, font, 6, &HUF7_CTX_BANDS, true)
    }
    fn open<'a>(
        &self,
        blob_bytes: &'a [u8],
        index: &'a UnicodeIndex,
    ) -> Result<Box<dyn GlyphSource + 'a>, FormatError> {
        open_huf7(
            blob_bytes,
            ids::HUF7_BAND_TRANSPOSE,
            index,
            6,
            &HUF7_CTX_BANDS,
            true,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_font() -> (FontData, UnicodeIndex) {
        // Varied rows to exercise several contexts and codes.
        let glyphs: Vec<Glyph> = [
            [0x00u8, 0x7E, 0x40, 0x40, 0x40, 0x7E, 0x00, 0x00],
            [0x7E, 0x41, 0x41, 0x7E, 0x41, 0x41, 0x7E, 0x00],
            [0x00, 0x00, 0xFF, 0x81, 0x81, 0xFF, 0x00, 0x00],
            [0x18, 0x3C, 0x7E, 0x18, 0x18, 0x18, 0x18, 0x00],
            [0x81, 0x42, 0x24, 0x18, 0x18, 0x24, 0x42, 0x81],
            [0x7E, 0x7E, 0x7E, 0x7E, 0x7E, 0x7E, 0x7E, 0x7E],
        ]
        .iter()
        .map(|r| Glyph::from_rows(*r))
        .chain(std::iter::repeat(Glyph::from_rows([0x00; 8])).take(40))
        .collect();
        let scalars: Vec<char> = (0u32..glyphs.len() as u32)
            .map(|i| char::from_u32(0x30A0 + i).expect("scalar"))
            .collect();
        FontData::synthetic(&scalars, &glyphs)
    }

    fn all_formats_under_test() -> Vec<Box<dyn GlyphFormat>> {
        vec![
            Box::new(RowHuffman::ROW8),
            Box::new(RowHuffman::ROW16),
            Box::new(RowHuffman::ROW64),
            Box::new(PrevRowHuffman),
            Box::new(Huf7Row16),
            Box::new(Huf7Row64),
            Box::new(Huf7Shared64),
            Box::new(Huf7Band64),
            Box::new(Huf7Band64Transpose),
        ]
    }
    #[test]
    fn roundtrip_all_ranks_both_variants() {
        let (font, index) = sample_font();
        for f in all_formats_under_test() {
            let blob_bytes = f.encode(&font).expect(f.name());
            let src = f.open(&blob_bytes, &index).expect(f.name());
            assert_eq!(src.glyph_count(), font.glyph_count());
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
        for f in all_formats_under_test() {
            let blob_bytes = f.encode(&font).unwrap();
            let src = f.open(&blob_bytes, &index).unwrap();
            for (r, &cp) in font.scalars().iter().enumerate() {
                assert_eq!(src.glyph_by_unicode(cp).unwrap(), font.glyphs()[r]);
            }
            assert_eq!(src.glyph_by_unicode('A'), None);
            assert_eq!(src.glyph_by_unicode('\u{10FFFF}'), None);
        }
    }

    #[test]
    fn deterministic_encoding() {
        let (font, _) = sample_font();
        for f in all_formats_under_test() {
            assert!(f.encode_twice_is_identical(&font).unwrap(), "{}", f.name());
        }
    }

    #[test]
    fn truncation_rejected() {
        let (font, index) = sample_font();
        for f in all_formats_under_test() {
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
    fn corruption_rejected_by_checksum() {
        let (font, index) = sample_font();
        for f in all_formats_under_test() {
            let mut blob_bytes = f.encode(&font).unwrap();
            let mid = blob_bytes.len() * 2 / 3;
            blob_bytes[mid] ^= 0x5A;
            assert!(
                f.open(&blob_bytes, &index).is_err(),
                "{} must reject bit flip",
                f.name()
            );
        }
    }

    #[test]
    fn structural_corruption_with_repaired_checksum() {
        let (font, index) = sample_font();
        for f in all_formats_under_test() {
            let blob_bytes = f.encode(&font).unwrap();
            // Bad block shift: header is payload bytes 4..6 (ctx_count u16),
            // 6 (block_shift), 7..9 (block_count); payload starts at byte 10.
            let mut bad = blob_bytes.clone();
            bad[10 + 6] = 9;
            repair_checksum(&mut bad);
            assert!(
                matches!(f.open(&bad, &index), Err(FormatError::Malformed(_))),
                "{} must reject bad block shift",
                f.name()
            );
            // Bad block count.
            let mut bad = blob_bytes.clone();
            bad[10 + 7] ^= 0xFF;
            bad[10 + 8] ^= 0xFF;
            repair_checksum(&mut bad);
            assert!(
                matches!(f.open(&bad, &index), Err(FormatError::Malformed(_))),
                "{} must reject bad block count",
                f.name()
            );
        }
    }

    #[test]
    fn empty_font_roundtrip() {
        let (font, index) = FontData::synthetic(&[], &[]);
        for f in all_formats_under_test() {
            let blob_bytes = f.encode(&font).unwrap();
            let src = f.open(&blob_bytes, &index).unwrap();
            assert_eq!(src.glyph_count(), 0);
            assert_eq!(src.glyph(0), Err(FormatError::RankOutOfRange));
            assert_eq!(src.glyph_by_unicode('あ'), None);
        }
    }

    #[test]
    fn single_glyph_roundtrip() {
        let (font, index) = FontData::synthetic(&['あ'], &[Glyph::from_rows([0x7E; 8])]);
        for f in all_formats_under_test() {
            let blob_bytes = f.encode(&font).unwrap();
            let src = f.open(&blob_bytes, &index).unwrap();
            assert_eq!(src.glyph(0).unwrap(), Glyph::from_rows([0x7E; 8]));
        }
    }

    #[test]
    fn deep_frequency_scales_instead_of_failing() {
        // 17 symbols with exponential frequencies force a raw Huffman depth
        // of 16 > 15; the builder must rescale deterministically and still
        // roundtrip exactly.
        let mut font_glyphs = Vec::new();
        for i in 0..17u32 {
            let mut rows = [0u8; 8];
            rows[0] = i as u8;
            let g = Glyph::from_rows(rows);
            for _ in 0..(1usize << i).min(200) {
                font_glyphs.push(g);
            }
        }
        let scalars: Vec<char> = (0u32..font_glyphs.len() as u32)
            .map(|i| char::from_u32(0x4E00 + i).expect("scalar"))
            .collect();
        let (font, index) = FontData::synthetic(&scalars, &font_glyphs);
        for f in all_formats_under_test() {
            let blob_bytes = f.encode(&font).expect(f.name());
            let src = f.open(&blob_bytes, &index).expect(f.name());
            for (r, want) in font.glyphs().iter().enumerate() {
                assert_eq!(src.glyph(r).unwrap(), *want, "{} rank {r}", f.name());
            }
        }
    }

    fn repair_checksum(blob_bytes: &mut [u8]) {
        let sum = crate::checksum::fnv1a32(&blob_bytes[10..blob_bytes.len() - 4]);
        let n = blob_bytes.len();
        blob_bytes[n - 4..].copy_from_slice(&sum.to_le_bytes());
    }

    #[test]
    fn parsed_tables_are_decode_only_and_compact() {
        // Layout regression: a parsed table must not retain the ~2 KB
        // encoder code map, and its inline size must stay small.
        assert!(
            core::mem::size_of::<CodeTable>() <= 128,
            "CodeTable inline size {} exceeds the 128 B budget",
            core::mem::size_of::<CodeTable>()
        );
        let mut freqs = [0u32; 256];
        for (i, f) in freqs.iter_mut().enumerate().take(200) {
            *f = ((i * 7) % 13 + 1) as u32;
        }
        let built = CodeTable::build(&freqs).unwrap();
        assert!(built.code_of.is_some(), "builder table keeps the code map");
        let mut bytes = Vec::new();
        built.serialize(&mut bytes);
        let mut pos = 0usize;
        let parsed = CodeTable::parse(&bytes, &mut pos).unwrap();
        assert_eq!(pos, bytes.len());
        assert!(parsed.code_of.is_none(), "parsed table must be decode-only");
        // Decode-behavior equality: parsed == builder modulo the code map.
        assert_eq!(parsed, built);
        // And it decodes identically: roundtrip every symbol through both.
        for &sym in &built.symbols {
            let mut w = BitWriter::new();
            built.encode_symbol(&mut w, sym);
            let bytes = w.into_bytes();
            let mut r = BitReader::new(&bytes);
            assert_eq!(parsed.decode_symbol(&mut r).unwrap(), sym);
        }
    }

    #[test]
    fn noncanonical_table_ordering_rejected() {
        let (font, index) = sample_font();
        let blob_bytes = RowHuffman::ROW8.encode(&font).unwrap();
        // First table header (u16 n) at payload 9..11; swap the first two
        // pair symbols so (length, symbol) order breaks.
        let n = u16::from_le_bytes(blob_bytes[19..21].try_into().unwrap()) as usize;
        assert!(n >= 2, "sample font table must have multiple symbols");
        let mut bad = blob_bytes.clone();
        // Swap the two complete pairs (sym,len bytes): with len1 <= len2 and
        // sym1 != sym2 the result is never in (length, symbol) order.
        bad.swap(21, 23);
        bad.swap(22, 24);
        repair_checksum(&mut bad);
        assert!(matches!(
            RowHuffman::ROW8.open(&bad, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn single_symbol_table_length_enforced() {
        // A blank single-glyph font gives all-single tables; the encoder
        // stores length 1. A crafted length != 1 must be rejected instead of
        // being silently ignored.
        let (font, index) = FontData::synthetic(&['あ'], &[Glyph::blank()]);
        let blob_bytes = RowHuffman::ROW8.encode(&font).unwrap();
        let mut bad = blob_bytes.clone();
        // First table layout: u16 n at payload 9..11, single pair at
        // payload 11..13 as (sym, len) -> blob offsets 21 (sym), 22 (len).
        bad[22] = 5;
        repair_checksum(&mut bad);
        assert!(matches!(
            RowHuffman::ROW8.open(&bad, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn prevrow_ctx_count_must_match_model() {
        let (font, index) = sample_font();
        let blob_bytes = PrevRowHuffman.encode(&font).unwrap();
        // Patch the stored context count 256 -> 8 (payload 4..6): a PrevRow
        // blob declaring 8 tables must be rejected outright.
        let mut bad = blob_bytes.clone();
        bad[10 + 5] = 8;
        repair_checksum(&mut bad);
        assert!(matches!(
            PrevRowHuffman.open(&bad, &index),
            Err(FormatError::Malformed(_))
        ));
        // Symmetrically, a RowPos blob declaring 256 tables.
        let mut bad = RowHuffman::ROW8.encode(&font).unwrap();
        bad[10 + 4] = 1; // 256 little-endian low byte -> 1
        bad[10 + 5] = 1;
        repair_checksum(&mut bad);
        assert!(matches!(
            RowHuffman::ROW8.open(&bad, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn mismatched_index_rejected() {
        // Every representation must refuse a blob whose glyph count
        // disagrees with the index it is opened against.
        let (font, index) = sample_font();
        let half = font.glyph_count() / 2;
        let scalars: Vec<char> = font.scalars().iter().take(half).copied().collect();
        let (_, small_index) = FontData::synthetic(&scalars, &font.glyphs()[..half]);
        for f in all_formats_under_test() {
            let blob_bytes = f.encode(&font).unwrap();
            assert!(
                matches!(
                    f.open(&blob_bytes, &small_index),
                    Err(FormatError::Malformed(_))
                ),
                "{} must reject a mismatched index",
                f.name()
            );
            assert!(f.open(&blob_bytes, &index).is_ok(), "{}", f.name());
        }
    }

    #[test]
    fn wrong_id_rejected() {
        let (font, index) = sample_font();
        let blob_bytes = RowHuffman::ROW8.encode(&font).unwrap();
        assert!(matches!(
            PrevRowHuffman.open(&blob_bytes, &index),
            Err(FormatError::IdMismatch { .. })
        ));
    }

    #[test]
    fn huf7_every_outer_bit_and_body() {
        // Row 8 (x = 0..8) and column 8 (y = 0..7) each as its own glyph,
        // plus body-only and blank glyphs — all 64 pixels exact.
        let mut glyphs = Vec::new();
        for x in 0..8usize {
            glyphs.push(pixel_of(x, 7));
        }
        for y in 0..7usize {
            glyphs.push(pixel_of(7, y));
        }
        glyphs.push(Glyph::from_rows([0xFF; 8]));
        glyphs.push(Glyph::blank());
        glyphs.push(Glyph::from_rows([
            0x7E, 0x40, 0x40, 0x40, 0x40, 0x40, 0x7E, 0x00,
        ]));
        let scalars: Vec<char> = (0u32..glyphs.len() as u32)
            .map(|i| char::from_u32(0x3040 + i * 7).expect("scalar"))
            .collect();
        let (font, index) = FontData::synthetic(&scalars, &glyphs);
        for f in [
            Box::new(Huf7Row16) as Box<dyn GlyphFormat>,
            Box::new(Huf7Row64),
        ] {
            let blob_bytes = f.encode(&font).unwrap();
            let src = f.open(&blob_bytes, &index).unwrap();
            // The 15 single outer-bit glyphs plus the full-0xFF glyph are
            // exactly the exceptions; body-only and blank glyphs are not.
            assert_eq!(
                src.exception_count(),
                Some(16),
                "{} outer exceptions",
                f.name()
            );
            for (r, want) in glyphs.iter().enumerate() {
                assert_eq!(src.glyph(r).unwrap(), *want, "{} rank {r}", f.name());
            }
            assert_eq!(src.glyph_by_unicode('A'), None);
        }
    }

    #[test]
    fn huf7_wrong_block_size_and_id() {
        let (font, index) = sample_font();
        let row16_blob = Huf7Row16.encode(&font).unwrap();
        assert_eq!(row16_blob[10 + 5], 4, "huf7-row16 stores shift 4");
        assert_eq!(row16_blob[10 + 4], 7, "huf7 stores 7 contexts");
        // Sibling ids refuse each other before the shift is checked.
        assert!(matches!(
            Huf7Row64.open(&row16_blob, &index),
            Err(FormatError::IdMismatch { .. })
        ));
        // A row8 (non-huf7) blob cannot be opened as huf7 (id first).
        let row8_blob = RowHuffman::ROW8.encode(&font).unwrap();
        assert!(matches!(
            Huf7Row16.open(&row8_blob, &index),
            Err(FormatError::IdMismatch { .. })
        ));
        // Patched shift with repaired checksum -> malformed.
        let mut patched = row16_blob.clone();
        patched[10 + 5] = 6; // row64's shift, wrong for row16
        repair_checksum(&mut patched);
        assert!(matches!(
            Huf7Row16.open(&patched, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn huf7_symbol_alphabet_enforced() {
        let (font, index) = sample_font();
        let mut blob_bytes = Huf7Row16.encode(&font).unwrap();
        // First table: u16 n at payload 8..10, first symbol at payload 10 ->
        // blob offset 20. Force an impossible 8-bit symbol.
        blob_bytes[20] = 0xC8; // 200 > 127
        repair_checksum(&mut blob_bytes);
        assert!(matches!(
            Huf7Row16.open(&blob_bytes, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn huf7_exception_table_rules() {
        // Exceptions at ranks 2 and 9 (the latter unaligned inside a
        // 16-glyph block); every rank verified.
        let mut glyphs = vec![Glyph::blank(); 40];
        glyphs[2] = pixel_of(7, 5);
        glyphs[9] = pixel_of(0, 7);
        let scalars: Vec<char> = (0u32..glyphs.len() as u32)
            .map(|i| char::from_u32(0x3040 + i * 3).expect("scalar"))
            .collect();
        let (font, index) = FontData::synthetic(&scalars, &glyphs);
        let blob_bytes = Huf7Row16.encode(&font).unwrap();
        let src = Huf7Row16.open(&blob_bytes, &index).unwrap();
        assert_eq!(src.exception_count(), Some(2));
        for (r, want) in glyphs.iter().enumerate() {
            assert_eq!(src.glyph(r).unwrap(), *want, "rank {r}");
        }

        // Locate the exception table by walking the tables like open does:
        // payload header 8, then 7 x (u16 n + n x (sym, len)), then u32
        // exception count, then pairs.
        let payload = &blob_bytes[10..blob_bytes.len() - 4];
        let mut pos = 8usize;
        for _ in 0..7 {
            let n = u16::from_le_bytes(payload[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2 + n * 2;
        }
        let exc_pos = pos + 4; // skip exception_count u32
        let mut bad = blob_bytes.clone();
        bad[10 + exc_pos] = 0xFF;
        bad[10 + exc_pos + 1] = 0xFF; // rank 65535 >= rank_count 40
        repair_checksum(&mut bad);
        assert!(matches!(
            Huf7Row16.open(&bad, &index),
            Err(FormatError::Malformed(_))
        ));
        // Zero outer bits.
        let mut bad = blob_bytes.clone();
        bad[10 + exc_pos + 2] = 0;
        bad[10 + exc_pos + 3] = 0;
        repair_checksum(&mut bad);
        assert!(matches!(
            Huf7Row16.open(&bad, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn huf7_real_font_all_ranks() {
        let atlas_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../source-fonts/misaki_png_2021-05-05a/misaki_mincho.png");
        let atlas = crate::atlas::Atlas::load_png(atlas_path).expect("atlas loads");
        let (font, _report) = FontData::build(&atlas).expect("mapping succeeds");
        for f in [
            Box::new(Huf7Row16) as Box<dyn GlyphFormat>,
            Box::new(Huf7Row64),
            Box::new(Huf7Band64Transpose),
        ] {
            let blob_bytes = f.encode(&font).unwrap();
            let src = f.open(&blob_bytes, font.index()).unwrap();
            assert_eq!(src.glyph_count(), font.glyph_count());
            for (r, want) in font.glyphs().iter().enumerate() {
                assert_eq!(src.glyph(r).unwrap(), *want, "{} rank {r}", f.name());
            }
            // Assigned blank whitespace stays blank through the format.
            assert_eq!(src.glyph_by_unicode('　'), Some(Glyph::blank()));
            assert_eq!(
                src.exception_count(),
                Some(31),
                "{} must match the measured 31 outer-ring glyphs",
                f.name()
            );
        }
    }

    fn pixel_of(x: usize, y: usize) -> Glyph {
        Glyph(1u64 << (63 - (y * 8 + x)))
    }

    #[test]
    fn huf7_model_context_counts() {
        let (font, index) = sample_font();
        // Each variant stores its fixed context count: 7 (row), 1 (shared),
        // 3 (bands) — at payload offset 4 = blob offset 14.
        assert_eq!(Huf7Row16.encode(&font).unwrap()[14], 7);
        assert_eq!(Huf7Row64.encode(&font).unwrap()[14], 7);
        assert_eq!(Huf7Shared64.encode(&font).unwrap()[14], 1);
        assert_eq!(Huf7Band64.encode(&font).unwrap()[14], 3);
        // And each format refuses a blob whose stored count disagrees.
        let mut bad = Huf7Shared64.encode(&font).unwrap();
        bad[14] = 7;
        repair_checksum(&mut bad);
        assert!(matches!(
            Huf7Shared64.open(&bad, &index),
            Err(FormatError::Malformed(_))
        ));
        let mut bad = Huf7Band64.encode(&font).unwrap();
        bad[14] = 1;
        repair_checksum(&mut bad);
        assert!(matches!(
            Huf7Band64.open(&bad, &index),
            Err(FormatError::Malformed(_))
        ));
    }

    #[test]
    fn huf7_shared_and_band_real_font_all_ranks() {
        let atlas_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../source-fonts/misaki_png_2021-05-05a/misaki_mincho.png");
        let atlas = crate::atlas::Atlas::load_png(atlas_path).expect("atlas loads");
        let (font, _report) = FontData::build(&atlas).expect("mapping succeeds");
        for f in [
            Box::new(Huf7Shared64) as Box<dyn GlyphFormat>,
            Box::new(Huf7Band64),
        ] {
            let blob_bytes = f.encode(&font).unwrap();
            let src = f.open(&blob_bytes, font.index()).unwrap();
            assert_eq!(src.glyph_count(), font.glyph_count());
            for (r, want) in font.glyphs().iter().enumerate() {
                assert_eq!(src.glyph(r).unwrap(), *want, "{} rank {r}", f.name());
            }
            assert_eq!(src.glyph_by_unicode('　'), Some(Glyph::blank()));
            assert_eq!(
                src.exception_count(),
                Some(31),
                "{} outer exceptions",
                f.name()
            );
        }
        // Pinned real-font totals (deterministic, measured): the coarser
        // models shrink the model section but grow the stream.
        assert_eq!(Huf7Shared64.encode(&font).unwrap().len(), 39_436);
        assert_eq!(Huf7Band64.encode(&font).unwrap().len(), 39_369);
    }

    #[test]
    fn huf7_degenerate_multi_block_font() {
        // Every body identical -> single-symbol tables, empty stream, all
        // block offsets equal 0 across many blocks; decode must still be
        // exact for every rank in both partition variants.
        let glyphs = vec![Glyph::from_rows([0x7E; 8]); 200];
        let scalars: Vec<char> = (0u32..glyphs.len() as u32)
            .map(|i| char::from_u32(0x3040 + i * 3).expect("scalar"))
            .collect();
        let (font, index) = FontData::synthetic(&scalars, &glyphs);
        for f in [
            Box::new(Huf7Shared64) as Box<dyn GlyphFormat>,
            Box::new(Huf7Band64),
            Box::new(Huf7Row64),
            Box::new(Huf7Row16),
            Box::new(Huf7Band64Transpose),
        ] {
            let blob_bytes = f.encode(&font).unwrap();
            let src = f.open(&blob_bytes, &index).unwrap();
            for r in [0, 1, 63, 64, 100, 199] {
                assert_eq!(src.glyph(r).unwrap(), glyphs[r], "{} rank {r}", f.name());
            }
        }
    }

    #[test]
    fn huf7_transpose_is_exact_on_asymmetric_glyphs() {
        // Corner/basis/full/non-symmetric glyphs through the transpose
        // wrapper: pixel (x,y) must come back at pixel (x,y), including
        // outer-ring pixels (row 8 / column 8) that ride in the exception
        // table of the transposed glyph.
        let mut glyphs = Vec::new();
        glyphs.push(pixel_of(0, 0)); // diagonal corner (fixed point)
        glyphs.push(pixel_of(2, 5)); // body basis
        glyphs.push(pixel_of(7, 3)); // column-8 pixel (outer bits)
        glyphs.push(pixel_of(4, 7)); // row-8 pixel (outer bits)
        glyphs.push(pixel_of(7, 7)); // bottom-right corner
        glyphs.push(Glyph::from_rows([0xF0, 0x0F, 0, 0, 0, 0, 0, 0])); // non-symmetric
        glyphs.push(Glyph::from_rows([0x18; 8])); // vertical bar
        glyphs.push(Glyph::blank());
        glyphs.push(Glyph::from_rows([0xFF; 8])); // full board
        let scalars: Vec<char> = (0u32..glyphs.len() as u32)
            .map(|i| char::from_u32(0x3040 + i * 7).expect("scalar"))
            .collect();
        let (font, index) = FontData::synthetic(&scalars, &glyphs);
        let blob_bytes = Huf7Band64Transpose.encode(&font).unwrap();
        let src = Huf7Band64Transpose.open(&blob_bytes, &index).unwrap();
        for (r, want) in glyphs.iter().enumerate() {
            assert_eq!(
                src.glyph(r).unwrap(),
                *want,
                "transpose rank {r}: all 64 pixels must survive"
            );
        }
        // Exceptions carry the transposed outer ring: exactly the glyphs
        // whose transposed outer ring is nonzero (count already asserted).
        let expected = glyphs
            .iter()
            .filter(|g| huf7_outer_of(g.transposed()) != 0)
            .count();
        assert_eq!(src.exception_count(), Some(expected));
    }

    #[test]
    fn cross_variant_block_size_rejected() {
        // Same model, different block sizes: a row16 blob stores shift 4 and
        // must be rejected by row16 itself if patched to another size, and a
        // sibling variant refuses it by id before the shift is even checked.
        let (font, index) = sample_font();
        let row16_blob = RowHuffman::ROW16.encode(&font).unwrap();
        assert_eq!(row16_blob[10 + 6], 4, "row16 stores shift 4");
        assert!(matches!(
            RowHuffman::ROW8.open(&row16_blob, &index),
            Err(FormatError::IdMismatch { .. })
        ));

        let mut patched = row16_blob.clone();
        patched[10 + 6] = 3; // row8's shift, wrong for row16
        repair_checksum(&mut patched);
        assert!(matches!(
            RowHuffman::ROW16.open(&patched, &index),
            Err(FormatError::Malformed(_))
        ));

        // All three variants store their own distinct shifts.
        assert_eq!(RowHuffman::ROW8.encode(&font).unwrap()[10 + 6], 3);
        assert_eq!(RowHuffman::ROW16.encode(&font).unwrap()[10 + 6], 4);
        assert_eq!(RowHuffman::ROW64.encode(&font).unwrap()[10 + 6], 6);
    }

    #[test]
    fn variant_ids_are_unique_and_distinct() {
        use crate::formats::GlyphFormat as _;
        let ids: Vec<u8> = all_formats_under_test().iter().map(|f| f.id()).collect();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(ids.len(), sorted.len(), "ids must be unique");
        assert_eq!(RowHuffman::ROW8.id(), crate::formats::ids::HUF_ROWPOS);
        assert_eq!(RowHuffman::ROW16.id(), crate::formats::ids::HUF_ROW16);
        assert_eq!(RowHuffman::ROW64.id(), crate::formats::ids::HUF_ROW64);
    }

    #[test]
    fn reverse_bits_util() {
        assert_eq!(reverse_bits(0b1, 1), 0b1);
        assert_eq!(reverse_bits(0b101, 3), 0b101);
        assert_eq!(reverse_bits(0b110, 3), 0b011);
    }
}
