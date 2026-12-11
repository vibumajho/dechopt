//! Static-context binary arithmetic coding for 8x8 bitmap glyphs.
//!
//! Each glyph is 8 bytes, top row first, with bit 7 the leftmost pixel.  A
//! glyph is therefore exactly 64 binary decisions in row-major order.  The
//! model is a set of *static* probabilities, one per context, trained from the
//! glyph corpus and stored in the serialized font.  A context is a function of
//! the pixel position and of already-decoded two-dimensional neighbours
//! (`left`, `up`, `up-left`, `up-right`, and optionally `left-left`).
//!
//! The coder is a textbook 32-bit binary arithmetic coder (Witten-Neal-Cleary
//! style) with E1/E2/E3 renormalisation and pending underflow bits.  It is not
//! a fixed-width or Huffman stand-in: improbable decisions genuinely consume
//! more bits and likely decisions consume fewer.
//!
//! Random access is block based.  Glyphs are split into blocks of
//! [`RangeConfig::block_glyphs`] glyphs.  Every block is an independent
//! arithmetic-coded stream starting on a byte boundary, and the serialized
//! font stores an absolute byte offset for every block (plus a sentinel for the
//! end of the final block).  Decoding a glyph starts at its block offset and
//! decodes only the glyphs before it in that block; it never starts at the
//! beginning of the font.
//!
//! Integer safety: the coder keeps `low`, `high`, `code` and the interval width
//! in `u64`, although their values are always below `2^32`.  The only large
//! multiplication is `width * count`, bounded by `2^32 * 2^15 = 2^47`, and the
//! model trainer uses `u128` for `count * probability_scale`.  Probability
//! scales are limited to 15 bits, so each probability is non-zero and strictly
//! below the scale; that also proves the interval split is never zero and never
//! consumes the whole interval.

use std::fmt;

/// Serialized magic.  The final byte is bumped when the format changes.
const MAGIC: [u8; 4] = *b"RNG1";
/// Current serialized format version.
const VERSION: u8 = 1;
/// `magic + version + model + prob_bits + reserved + block_glyphs + prior +
/// num_glyphs`.
const HEADER_LEN: usize = 16;

/// Minimum supported probability precision.
pub const MIN_PROB_BITS: u8 = 8;
/// Maximum supported probability precision.  Keeping this at 15 guarantees a
/// quantized probability fits in `u16` and that `scale - 1` is representable.
pub const MAX_PROB_BITS: u8 = 15;
/// Largest accepted block size.  This bounds the work needed to reach a glyph
/// from the beginning of its block.
pub const MAX_BLOCK_GLYPHS: usize = 4096;
/// Largest accepted pseudo-count prior.
pub const MAX_PRIOR: u16 = 4096;

/// A conservative cap on encoded glyph count so that the `u32` block-data
/// offsets cannot overflow.  Even the worst 15-bit probability consumes at
/// most 64 * 15 = 960 bits = 120 bytes per glyph.
const MAX_ENCODABLE_GLYPHS: usize = (u32::MAX as usize) / 128;

const TOP: u64 = 0xFFFF_FFFF;
const HALF: u64 = 0x8000_0000;
const QUARTER: u64 = 0x4000_0000;
const THREE_QUARTERS: u64 = 0xC000_0000;

/// The static context function used by a [`RangeConfig`].
///
/// `Position`: only the pixel's row and column are used (64 contexts).
///
/// `Edge`: position plus the already-decoded `left` and `up` pixels
/// (256 contexts).
///
/// `Neighborhood`: position plus `left`, `up`, `up-left` and `up-right`
/// (1024 contexts).  This is the default.
///
/// `Wide`: `Neighborhood` plus `left-left`, which helps with horizontal runs
/// (2048 contexts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ContextModel {
    /// Position only.
    Position = 0,
    /// Position, left, and up.
    Edge = 1,
    /// Position and the four causal 2D neighbours.
    Neighborhood = 2,
    /// Neighborhood plus the second pixel to the left.
    Wide = 3,
}

impl ContextModel {
    /// Number of probability entries used by this model.
    pub fn context_count(self) -> usize {
        match self {
            ContextModel::Position => 64,
            ContextModel::Edge => 64 * 4,
            ContextModel::Neighborhood => 64 * 16,
            ContextModel::Wide => 64 * 32,
        }
    }

    /// Stable short name used in benchmark labels.
    pub fn name(self) -> &'static str {
        match self {
            ContextModel::Position => "position",
            ContextModel::Edge => "edge",
            ContextModel::Neighborhood => "neighborhood",
            ContextModel::Wide => "wide",
        }
    }

    fn from_byte(byte: u8) -> Result<Self, String> {
        match byte {
            0 => Ok(ContextModel::Position),
            1 => Ok(ContextModel::Edge),
            2 => Ok(ContextModel::Neighborhood),
            3 => Ok(ContextModel::Wide),
            other => Err(format!("invalid context model {}", other)),
        }
    }
}

/// Tuning parameters for the static-context arithmetic coder.
///
/// All fields are public so benchmark harnesses can sweep them.  [`encode`]
/// normalizes out-of-range values with [`RangeConfig::normalized`] rather than
/// panicking.
///
/// [`encode`]: RangeFont::encode
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeConfig {
    /// Causal context function.
    pub model: ContextModel,
    /// Number of glyphs per independently decodable block.
    pub block_glyphs: usize,
    /// Probability precision in bits, in `8..=15`.
    pub prob_bits: u8,
    /// Additive pseudo-count applied to both zero and one before
    /// quantization.  It keeps all probabilities finite and non-extreme.
    pub prior: u16,
}

impl Default for RangeConfig {
    fn default() -> Self {
        Self {
            model: ContextModel::Neighborhood,
            block_glyphs: 64,
            prob_bits: 12,
            prior: 2,
        }
    }
}

impl RangeConfig {
    /// Context-table size implied by [`RangeConfig::model`].
    pub fn context_count(&self) -> usize {
        self.model.context_count()
    }

    /// Clamp every field into the supported range.
    ///
    /// This is applied by [`RangeFont::encode`], so an arbitrary config never
    /// produces a font that [`RangeFont::from_bytes`] would reject.
    pub fn normalized(self) -> Self {
        Self {
            model: self.model,
            block_glyphs: self.block_glyphs.clamp(1, MAX_BLOCK_GLYPHS),
            prob_bits: self.prob_bits.clamp(MIN_PROB_BITS, MAX_PROB_BITS),
            prior: self.prior.clamp(1, MAX_PRIOR),
        }
    }

    /// Stable, compact label suitable for benchmark names.
    pub fn label(&self) -> String {
        format!(
            "{}-b{}-p{}-a{}",
            self.model.name(),
            self.block_glyphs,
            self.prob_bits,
            self.prior
        )
    }

    /// Human-readable summary.
    pub fn summary(&self) -> String {
        format!(
            "{} model ({} contexts), {} glyphs/block, {}-bit probabilities, prior {}",
            self.model.name(),
            self.context_count(),
            self.block_glyphs,
            self.prob_bits,
            self.prior
        )
    }
}

impl fmt::Display for RangeConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

/// Deterministic candidate configurations for benchmarks.
///
/// The four configurations deliberately differ in context model, block size,
/// probability precision, and prior.  They are all practical for a vocabulary
/// of roughly 7k glyphs; the smallest block (32 glyphs) still keeps decoding
/// work tightly bounded.
pub fn candidate_configs() -> Vec<RangeConfig> {
    vec![
        RangeConfig {
            model: ContextModel::Position,
            block_glyphs: 64,
            prob_bits: 12,
            prior: 2,
        },
        RangeConfig {
            model: ContextModel::Edge,
            block_glyphs: 32,
            prob_bits: 10,
            prior: 4,
        },
        RangeConfig {
            model: ContextModel::Neighborhood,
            block_glyphs: 64,
            prob_bits: 12,
            prior: 2,
        },
        RangeConfig {
            model: ContextModel::Wide,
            block_glyphs: 128,
            prob_bits: 14,
            prior: 8,
        },
    ]
}

/// A trained, serializable font.
///
/// All data needed to decode is owned by this value: the normalized config, the
/// static probability table, the block offsets, and the arithmetic-coded block
/// bytes.
pub struct RangeFont {
    config: RangeConfig,
    num_glyphs: u32,
    model: Vec<u16>,
    /// `offsets[i]` is the start of block `i` in `data`; the last entry is
    /// `data.len()`.
    offsets: Vec<u32>,
    data: Vec<u8>,
}

impl RangeFont {
    /// Train a static model on `glyphs` and arithmetic-code them.
    ///
    /// Training is deterministic: contexts are visited in row-major order over
    /// the input slice, counts are exact integers, and quantization rounds half
    /// up.  Ties are therefore broken in exactly one way on every platform.
    ///
    /// A slice longer than the `u32` serialized offset limit is truncated
    /// deterministically at [`MAX_ENCODABLE_GLYPHS`].
    pub fn encode(glyphs: &[[u8; 8]], config: RangeConfig) -> Self {
        let config = config.normalized();
        let glyph_count = glyphs.len().min(MAX_ENCODABLE_GLYPHS);
        let glyphs = &glyphs[..glyph_count];
        let model = train_model(glyphs, config);

        let mut data = Vec::new();
        let mut offsets = Vec::new();
        offsets.push(0u32);

        for chunk in glyphs.chunks(config.block_glyphs) {
            let mut encoder = ArithmeticEncoder::new();
            for glyph in chunk {
                encode_glyph(&mut encoder, &model, config, glyph);
            }
            let block = encoder.finish();
            data.extend_from_slice(&block);
            // The input cap plus the 128-bytes-per-glyph worst case above
            // guarantees this cast is in range.
            debug_assert!(data.len() <= u32::MAX as usize);
            offsets.push(data.len() as u32);
        }

        Self {
            config,
            num_glyphs: glyph_count as u32,
            model,
            offsets,
            data,
        }
    }

    /// Decode one glyph by index.
    ///
    /// Returns `None` for an out-of-range index or a malformed internal state.
    /// Decoding starts at the beginning of the containing block and replays at
    /// most `block_glyphs - 1` earlier glyphs; it never touches earlier blocks.
    pub fn decode(&self, glyph_index: usize) -> Option<[u8; 8]> {
        if glyph_index as u64 >= self.num_glyphs as u64 {
            return None;
        }

        let block = glyph_index / self.config.block_glyphs;
        let skip = glyph_index % self.config.block_glyphs;
        let start = *self.offsets.get(block)? as usize;
        let end = *self.offsets.get(block + 1)? as usize;
        if start >= end || end > self.data.len() {
            return None;
        }
        let block_data = self.data.get(start..end)?;

        let reader = BitReader::new(block_data);
        let mut decoder = ArithmeticDecoder::new(reader);
        let mut glyph = [0u8; 8];

        for _ in 0..=skip {
            glyph = [0u8; 8];
            for row in 0..8 {
                for col in 0..8 {
                    let context = context_index(self.config.model, row, col, &glyph);
                    let p1 = *self.model.get(context)? as u32;
                    let bit = decoder.decode_bit(p1, self.config.prob_bits);
                    if bit {
                        glyph[row] |= 1 << (7 - col);
                    }
                }
            }
        }

        Some(glyph)
    }

    /// Serialize the font into its canonical byte representation.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_size());
        out.extend_from_slice(&MAGIC);
        out.push(VERSION);
        out.push(self.config.model as u8);
        out.push(self.config.prob_bits);
        out.push(0); // reserved
        out.extend_from_slice(&(self.config.block_glyphs as u16).to_le_bytes());
        out.extend_from_slice(&self.config.prior.to_le_bytes());
        out.extend_from_slice(&self.num_glyphs.to_le_bytes());

        for probability in &self.model {
            out.extend_from_slice(&probability.to_le_bytes());
        }
        for offset in &self.offsets {
            out.extend_from_slice(&offset.to_le_bytes());
        }
        out.extend_from_slice(&self.data);
        out
    }

    /// Parse and fully validate a serialized font.
    ///
    /// Rejects truncated input, trailing bytes, unknown versions/models,
    /// invalid tuning values, out-of-range probabilities, and impossible or
    /// non-monotonic block offsets.  All allocations are bounded by the input
    /// length before they are made.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_LEN + 4 {
            return Err("font too short".to_string());
        }

        let mut reader = Reader::new(bytes);
        if reader.take(4)? != MAGIC {
            return Err("bad magic".to_string());
        }
        if reader.u8()? != VERSION {
            return Err("unsupported version".to_string());
        }
        let model_kind = ContextModel::from_byte(reader.u8()?)?;
        let prob_bits = reader.u8()?;
        if !(MIN_PROB_BITS..=MAX_PROB_BITS).contains(&prob_bits) {
            return Err(format!("invalid probability precision {}", prob_bits));
        }
        if reader.u8()? != 0 {
            return Err("reserved header byte is not zero".to_string());
        }
        let block_glyphs = reader.u16()? as usize;
        if !(1..=MAX_BLOCK_GLYPHS).contains(&block_glyphs) {
            return Err(format!("invalid block size {}", block_glyphs));
        }
        let prior = reader.u16()?;
        if !(1..=MAX_PRIOR).contains(&prior) {
            return Err(format!("invalid prior {}", prior));
        }
        let num_glyphs = reader.u32()?;

        let scale = 1u32 << prob_bits;
        let context_count = model_kind.context_count();
        let model_bytes = context_count
            .checked_mul(2)
            .ok_or_else(|| "model size overflow".to_string())?;
        let remaining = bytes.len() - reader.position();
        if remaining < model_bytes + 4 {
            return Err("truncated model or offset table".to_string());
        }

        let mut model = Vec::with_capacity(context_count);
        for _ in 0..context_count {
            let probability = reader.u16()?;
            if probability == 0 || probability as u32 >= scale {
                return Err(format!("invalid probability {}", probability));
            }
            model.push(probability);
        }

        let num_blocks_u64 = if num_glyphs == 0 {
            0
        } else {
            ((num_glyphs as u64) - 1) / block_glyphs as u64 + 1
        };
        let offset_count_u64 = num_blocks_u64
            .checked_add(1)
            .ok_or_else(|| "block count overflow".to_string())?;
        let offset_bytes_u64 = offset_count_u64
            .checked_mul(4)
            .ok_or_else(|| "offset table size overflow".to_string())?;
        let remaining = bytes.len() - reader.position();
        if offset_bytes_u64 > remaining as u64 {
            return Err("truncated offset table".to_string());
        }

        // Safe because offset_bytes_u64 <= remaining <= usize::MAX.
        let num_blocks = num_blocks_u64 as usize;
        let mut offsets = Vec::with_capacity(num_blocks + 1);
        for _ in 0..=num_blocks {
            offsets.push(reader.u32()?);
        }

        if offsets[0] != 0 {
            return Err("first block offset is not zero".to_string());
        }
        for pair in offsets.windows(2) {
            if pair[1] <= pair[0] {
                return Err("block offsets are not strictly increasing".to_string());
            }
        }

        let data_len = bytes.len() - reader.position();
        let last = offsets
            .last()
            .copied()
            .ok_or_else(|| "missing final block offset".to_string())?;
        if last as u64 != data_len as u64 {
            return Err("block data length mismatch or trailing bytes".to_string());
        }
        if num_glyphs > 0 && num_blocks == 0 {
            return Err("non-empty font has no blocks".to_string());
        }

        let data = bytes[reader.position()..].to_vec();
        Ok(Self {
            config: RangeConfig {
                model: model_kind,
                block_glyphs,
                prob_bits,
                prior,
            },
            num_glyphs,
            model,
            offsets,
            data,
        })
    }

    /// Exact serialized size in bytes.
    pub fn encoded_size(&self) -> usize {
        HEADER_LEN + self.model.len() * 2 + self.offsets.len() * 4 + self.data.len()
    }

    /// Normalized configuration actually used by this font.
    pub fn config(&self) -> RangeConfig {
        self.config
    }

    /// Number of glyphs in this font.
    pub fn len(&self) -> usize {
        self.num_glyphs as usize
    }

    /// Whether the font contains no glyphs.
    pub fn is_empty(&self) -> bool {
        self.num_glyphs == 0
    }
}

impl fmt::Debug for RangeFont {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RangeFont")
            .field("config", &self.config)
            .field("num_glyphs", &self.num_glyphs)
            .field("contexts", &self.model.len())
            .field("blocks", &self.offsets.len().saturating_sub(1))
            .field("encoded_size", &self.encoded_size())
            .finish()
    }
}

#[inline]
fn bit_at(glyph: &[u8; 8], row: usize, col: usize) -> usize {
    if row >= 8 || col >= 8 {
        return 0;
    }
    ((glyph[row] >> (7 - col)) & 1) as usize
}

/// Map `(row, col)` and the causal neighbourhood of `glyph` to a model index.
///
/// Pixels outside the glyph (above the top row, left of the first column, right
/// of the last column) deterministically read as zero.  Decode calls this with
/// the partially reconstructed glyph, so every neighbour used here has already
/// been decoded in row-major order.
#[inline]
fn context_index(model: ContextModel, row: usize, col: usize, glyph: &[u8; 8]) -> usize {
    let position = row * 8 + col;
    let left = if col > 0 {
        bit_at(glyph, row, col - 1)
    } else {
        0
    };
    let up = if row > 0 {
        bit_at(glyph, row - 1, col)
    } else {
        0
    };
    let up_left = if row > 0 && col > 0 {
        bit_at(glyph, row - 1, col - 1)
    } else {
        0
    };
    let up_right = if row > 0 && col < 7 {
        bit_at(glyph, row - 1, col + 1)
    } else {
        0
    };
    let left_left = if col > 1 {
        bit_at(glyph, row, col - 2)
    } else {
        0
    };

    match model {
        ContextModel::Position => position,
        ContextModel::Edge => position * 4 + left + (up << 1),
        ContextModel::Neighborhood => {
            position * 16 + left + (up << 1) + (up_left << 2) + (up_right << 3)
        }
        ContextModel::Wide => {
            position * 32 + left + (up << 1) + (up_left << 2) + (up_right << 3) + (left_left << 4)
        }
    }
}

/// Deterministic integer model training.
fn train_model(glyphs: &[[u8; 8]], config: RangeConfig) -> Vec<u16> {
    let context_count = config.model.context_count();
    let mut zeros = vec![0u64; context_count];
    let mut ones = vec![0u64; context_count];

    for glyph in glyphs {
        for row in 0..8 {
            for col in 0..8 {
                let context = context_index(config.model, row, col, glyph);
                if bit_at(glyph, row, col) != 0 {
                    ones[context] += 1;
                } else {
                    zeros[context] += 1;
                }
            }
        }
    }

    let scale = 1u128 << config.prob_bits;
    let prior = config.prior as u128;
    let mut model = Vec::with_capacity(context_count);
    for context in 0..context_count {
        let total = zeros[context] as u128 + ones[context] as u128 + 2 * prior;
        // Round half up.  `total` is at least 2 because prior >= 1.
        let numerator = (ones[context] as u128 + prior) * scale + total / 2;
        let mut probability = (numerator / total) as u64;
        if probability == 0 {
            probability = 1;
        }
        let max_probability = (1u64 << config.prob_bits) - 1;
        if probability > max_probability {
            probability = max_probability;
        }
        model.push(probability as u16);
    }
    model
}

fn encode_glyph(
    encoder: &mut ArithmeticEncoder,
    model: &[u16],
    config: RangeConfig,
    glyph: &[u8; 8],
) {
    for row in 0..8 {
        for col in 0..8 {
            let context = context_index(config.model, row, col, glyph);
            let probability = model[context] as u32;
            encoder.encode_bit(bit_at(glyph, row, col) != 0, probability, config.prob_bits);
        }
    }
}

/// MSB-first bit sink.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    current: u8,
    used: u8,
}

impl BitWriter {
    fn write_bit(&mut self, bit: bool) {
        self.current = (self.current << 1) | bit as u8;
        self.used += 1;
        if self.used == 8 {
            self.bytes.push(self.current);
            self.current = 0;
            self.used = 0;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.used != 0 {
            self.current <<= 8 - self.used;
            self.bytes.push(self.current);
        }
        self.bytes
    }
}

/// MSB-first bit source.  Reads beyond the supplied slice return zero.
///
/// Returning zero past the end is required for the first few decoder bits of a
/// very short block; the encoder's finalisation guarantees that those zeros are
/// the correct continuation.  Bounds are still checked on every access, so a
/// malformed block cannot panic.
struct BitReader<'a> {
    data: &'a [u8],
    bit_position: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_position: 0,
        }
    }

    #[inline]
    fn read_bit(&mut self) -> bool {
        let byte_index = self.bit_position >> 3;
        let bit_index = self.bit_position & 7;
        self.bit_position = self.bit_position.saturating_add(1);
        if byte_index >= self.data.len() {
            return false;
        }
        ((self.data[byte_index] >> (7 - bit_index)) & 1) != 0
    }
}

/// 32-bit binary arithmetic encoder with pending underflow bits.
struct ArithmeticEncoder {
    low: u64,
    high: u64,
    pending: u64,
    writer: BitWriter,
}

impl ArithmeticEncoder {
    fn new() -> Self {
        Self {
            low: 0,
            high: TOP,
            pending: 0,
            writer: BitWriter::default(),
        }
    }

    #[inline]
    fn encode_bit(&mut self, bit: bool, probability_one: u32, prob_bits: u8) {
        let total = 1u64 << prob_bits;
        // Clamping is defensive: trained and parsed models are already strictly
        // inside (0, total).  It keeps the interval split non-zero even if this
        // private helper is ever misused.
        let p1 = (probability_one as u64).clamp(1, total - 1);
        let count_zero = total - p1;

        let width = self.high - self.low + 1;
        debug_assert!(width >= QUARTER + 1);
        debug_assert!(width > total);
        let split = (width * count_zero) / total;
        debug_assert!(split > 0 && split < width);

        if bit {
            self.low += split;
        } else {
            self.high = self.low + split - 1;
        }
        self.renormalize();
    }

    fn renormalize(&mut self) {
        loop {
            if self.high < HALF {
                self.emit(false);
            } else if self.low >= HALF {
                self.emit(true);
                self.low -= HALF;
                self.high -= HALF;
            } else if self.low >= QUARTER && self.high < THREE_QUARTERS {
                self.pending += 1;
                self.low -= QUARTER;
                self.high -= QUARTER;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
        }
    }

    fn emit(&mut self, bit: bool) {
        self.writer.write_bit(bit);
        let complement = !bit;
        for _ in 0..self.pending {
            self.writer.write_bit(complement);
        }
        self.pending = 0;
    }

    fn finish(mut self) -> Vec<u8> {
        self.pending += 1;
        if self.low < QUARTER {
            self.emit(false);
        } else {
            self.emit(true);
        }
        self.writer.finish()
    }
}

/// Mirror of [`ArithmeticEncoder`].
struct ArithmeticDecoder<'a> {
    low: u64,
    high: u64,
    code: u64,
    reader: BitReader<'a>,
}

impl<'a> ArithmeticDecoder<'a> {
    fn new(mut reader: BitReader<'a>) -> Self {
        let mut code = 0u64;
        for _ in 0..32 {
            code = (code << 1) | reader.read_bit() as u64;
        }
        Self {
            low: 0,
            high: TOP,
            code,
            reader,
        }
    }

    #[inline]
    fn decode_bit(&mut self, probability_one: u32, prob_bits: u8) -> bool {
        let total = 1u64 << prob_bits;
        let p1 = (probability_one as u64).clamp(1, total - 1);
        let count_zero = total - p1;

        let width = self.high - self.low + 1;
        debug_assert!(width >= QUARTER + 1);
        debug_assert!(width > total);
        let split = (width * count_zero) / total;
        debug_assert!(split > 0 && split < width);

        let bit = self.code >= self.low + split;
        if bit {
            self.low += split;
        } else {
            self.high = self.low + split - 1;
        }
        self.renormalize();
        bit
    }

    fn renormalize(&mut self) {
        loop {
            if self.high < HALF {
                // Nothing to subtract.
            } else if self.low >= HALF {
                self.low -= HALF;
                self.high -= HALF;
                self.code -= HALF;
            } else if self.low >= QUARTER && self.high < THREE_QUARTERS {
                self.low -= QUARTER;
                self.high -= QUARTER;
                self.code -= QUARTER;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.code = (self.code << 1) | self.reader.read_bit() as u64;
        }
    }
}

/// Bounds-checked little-endian reader used by [`RangeFont::from_bytes`].
struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn position(&self) -> usize {
        self.position
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .position
            .checked_add(len)
            .ok_or_else(|| "length overflow".to_string())?;
        if end > self.bytes.len() {
            return Err("truncated input".to_string());
        }
        let slice = &self.bytes[self.position..end];
        self.position = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_glyphs(count: usize) -> Vec<[u8; 8]> {
        let mut out = Vec::with_capacity(count);
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for index in 0..count {
            let mut glyph = [0u8; 8];
            for row in 0..8 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(index as u64 + 1);
                glyph[row] = (state >> 33) as u8;
            }
            // Structured corners keep the corpus from being pure noise while
            // still exercising arbitrary bit patterns.
            if index % 3 == 0 {
                glyph[0] |= 0x80;
            }
            if index % 5 == 0 {
                glyph[7] |= 0x01;
            }
            if index % 7 == 0 {
                glyph[3] ^= 0x18;
            }
            out.push(glyph);
        }
        out
    }

    fn assert_roundtrip(glyphs: &[[u8; 8]], config: RangeConfig) {
        let font = RangeFont::encode(glyphs, config);
        assert_eq!(font.len(), glyphs.len());
        assert_eq!(font.is_empty(), glyphs.is_empty());
        for (index, expected) in glyphs.iter().enumerate() {
            assert_eq!(
                font.decode(index),
                Some(*expected),
                "config {} glyph {}",
                config.label(),
                index
            );
        }
        assert_eq!(font.decode(glyphs.len()), None);

        let bytes = font.to_bytes();
        assert_eq!(font.encoded_size(), bytes.len());
        let parsed = RangeFont::from_bytes(&bytes).expect("serialized font must parse");
        assert_eq!(parsed.encoded_size(), bytes.len());
        assert_eq!(parsed.to_bytes(), bytes);
        assert_eq!(parsed.config(), config.normalized());
        for (index, expected) in glyphs.iter().enumerate() {
            assert_eq!(
                parsed.decode(index),
                Some(*expected),
                "parsed config {} glyph {}",
                config.label(),
                index
            );
        }
        assert_eq!(parsed.decode(glyphs.len()), None);
        assert_eq!(parsed.decode(usize::MAX), None);
    }

    fn coder_roundtrip(bits: &[bool], probability_one: u32, prob_bits: u8) {
        let mut encoder = ArithmeticEncoder::new();
        for &bit in bits {
            encoder.encode_bit(bit, probability_one, prob_bits);
        }
        let bytes = encoder.finish();
        let reader = BitReader::new(&bytes);
        let mut decoder = ArithmeticDecoder::new(reader);
        for &expected in bits {
            assert_eq!(
                decoder.decode_bit(probability_one, prob_bits),
                expected,
                "p1={} bits={} len={}",
                probability_one,
                prob_bits,
                bits.len()
            );
        }
    }

    #[test]
    fn arithmetic_coder_boundaries_roundtrip() {
        let lengths = [0usize, 1, 2, 7, 8, 31, 32, 63, 64, 127, 257, 4096];
        for &prob_bits in &[MIN_PROB_BITS, 12, MAX_PROB_BITS] {
            let scale = 1u32 << prob_bits;
            for &probability in &[1, 2, scale / 2, scale - 2, scale - 1] {
                for &len in &lengths {
                    let mut all_zero = Vec::with_capacity(len);
                    let mut all_one = Vec::with_capacity(len);
                    let mut alternating = Vec::with_capacity(len);
                    let mut mixed = Vec::with_capacity(len);
                    let mut state = 0xD1B5_4A32_D192_ED03u64;
                    for index in 0..len {
                        all_zero.push(false);
                        all_one.push(true);
                        alternating.push(index % 2 == 1);
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(0x9E37_79B9);
                        mixed.push((state >> 63) != 0);
                    }
                    coder_roundtrip(&all_zero, probability, prob_bits);
                    coder_roundtrip(&all_one, probability, prob_bits);
                    coder_roundtrip(&alternating, probability, prob_bits);
                    coder_roundtrip(&mixed, probability, prob_bits);
                }
            }
        }
    }

    #[test]
    fn tiny_known_vectors_roundtrip() {
        let checker = {
            let mut glyph = [0u8; 8];
            for (row, byte) in glyph.iter_mut().enumerate() {
                *byte = if row % 2 == 0 { 0xAA } else { 0x55 };
            }
            glyph
        };
        let glyphs = vec![
            [0u8; 8],
            [0xFF; 8],
            checker,
            [0x80, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0x01],
            [0x7F, 0xBF, 0xDF, 0xEF, 0xF7, 0xFB, 0xFD, 0xFE],
        ];
        for config in candidate_configs() {
            assert_roundtrip(&glyphs, config);
        }
    }

    #[test]
    fn every_pixel_position_and_bit_order_roundtrip() {
        let mut glyphs = Vec::with_capacity(64);
        for row in 0..8 {
            for col in 0..8 {
                let mut glyph = [0u8; 8];
                glyph[row] = 1 << (7 - col);
                glyphs.push(glyph);
            }
        }
        // A pattern that distinguishes bit 7 from bit 0 unambiguously.
        glyphs.push([0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01]);
        glyphs.push([0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00]);
        for config in candidate_configs() {
            assert_roundtrip(&glyphs, config);
        }
    }

    #[test]
    fn all_256_first_row_patterns_roundtrip() {
        let mut glyphs = Vec::with_capacity(256);
        for value in 0u16..=255 {
            let mut glyph = [0u8; 8];
            glyph[0] = value as u8;
            if value % 2 == 0 {
                glyph[7] = (value as u8).rotate_left(3);
            }
            glyphs.push(glyph);
        }
        for config in candidate_configs() {
            assert_roundtrip(&glyphs, config);
        }
    }

    #[test]
    fn generated_varied_glyphs_roundtrip() {
        let glyphs = make_glyphs(513);
        for config in candidate_configs() {
            assert_roundtrip(&glyphs, config);
        }
    }

    #[test]
    fn empty_single_and_blank_fonts() {
        for config in candidate_configs() {
            let empty = RangeFont::encode(&[], config);
            assert!(empty.is_empty());
            assert_eq!(empty.len(), 0);
            assert_eq!(empty.decode(0), None);
            assert_eq!(empty.decode(usize::MAX), None);
            let bytes = empty.to_bytes();
            assert_eq!(empty.encoded_size(), bytes.len());
            let parsed = RangeFont::from_bytes(&bytes).expect("empty font must parse");
            assert!(parsed.is_empty());
            assert_eq!(parsed.decode(0), None);

            let single = RangeFont::encode(&[[0u8; 8]], config);
            assert_eq!(single.decode(0), Some([0u8; 8]));
            assert_eq!(single.decode(1), None);
            assert_roundtrip(&[[0u8; 8]], config);

            let blank = vec![[0u8; 8]; 1000];
            assert_roundtrip(&blank, config);
            let blank_font = RangeFont::encode(&blank, config);
            assert!(
                blank_font.encoded_size() < blank.len() * 8,
                "blank corpus should compress; config {} produced {} bytes",
                config.label(),
                blank_font.encoded_size()
            );
        }
    }

    #[test]
    fn repeated_glyph_corpus_compresses_substantially() {
        let glyph = [0xA5u8, 0x5A, 0x81, 0x7E, 0x18, 0x24, 0x42, 0x99];
        let glyphs = vec![glyph; 2048];
        let raw_size = glyphs.len() * 8;
        for config in candidate_configs() {
            assert_roundtrip(&glyphs, config);
            let font = RangeFont::encode(&glyphs, config);
            assert!(
                font.encoded_size() < raw_size / 3,
                "config {} did not compress repeated glyphs: {} >= {}",
                config.label(),
                font.encoded_size(),
                raw_size / 3
            );
        }
    }

    #[test]
    fn encoding_is_deterministic() {
        let glyphs = make_glyphs(129);
        for config in candidate_configs() {
            let first = RangeFont::encode(&glyphs, config);
            let second = RangeFont::encode(&glyphs, config);
            assert_eq!(first.to_bytes(), second.to_bytes());
            assert_eq!(first.encoded_size(), second.encoded_size());
        }

        let empty_first = RangeFont::encode(&[], RangeConfig::default());
        let empty_second = RangeFont::encode(&[], RangeConfig::default());
        assert_eq!(empty_first.to_bytes(), empty_second.to_bytes());
    }

    #[test]
    fn candidate_configs_are_distinct_and_practical() {
        let configs = candidate_configs();
        assert!(configs.len() >= 3);
        let mut labels = Vec::new();
        for config in &configs {
            let normalized = config.normalized();
            assert_eq!(*config, normalized);
            assert!((MIN_PROB_BITS..=MAX_PROB_BITS).contains(&config.prob_bits));
            assert!((1..=MAX_BLOCK_GLYPHS).contains(&config.block_glyphs));
            assert!((1..=MAX_PRIOR).contains(&config.prior));
            assert!(!labels.contains(&config.label()));
            labels.push(config.label());
        }

        let glyphs = make_glyphs(97);
        let mut sizes = Vec::new();
        let mut configs_seen = Vec::new();
        for config in configs {
            let font = RangeFont::encode(&glyphs, config);
            sizes.push(font.encoded_size());
            configs_seen.push(font.config());
        }
        assert!(sizes.iter().any(|size| *size != sizes[0]));
        assert!(configs_seen.iter().any(|config| *config != configs_seen[0]));
    }

    #[test]
    fn serialization_rejects_every_truncated_prefix() {
        let glyphs = make_glyphs(6);
        for config in candidate_configs() {
            let bytes = RangeFont::encode(&glyphs, config).to_bytes();
            for prefix_len in 0..bytes.len() {
                assert!(
                    RangeFont::from_bytes(&bytes[..prefix_len]).is_err(),
                    "config {} accepted truncated prefix of {} / {} bytes",
                    config.label(),
                    prefix_len,
                    bytes.len()
                );
            }
        }
    }

    #[test]
    fn serialization_rejects_trailing_bytes() {
        let glyphs = make_glyphs(37);
        for config in candidate_configs() {
            let bytes = RangeFont::encode(&glyphs, config).to_bytes();
            for extra in [&[0u8][..], &[0xFFu8][..], &[1, 2, 3, 4][..]] {
                let mut extended = bytes.clone();
                extended.extend_from_slice(extra);
                assert!(
                    RangeFont::from_bytes(&extended).is_err(),
                    "config {} accepted {} trailing bytes",
                    config.label(),
                    extra.len()
                );
            }
        }
    }

    #[test]
    fn serialization_rejects_corrupt_header_and_model() {
        let glyphs = make_glyphs(23);
        let config = RangeConfig {
            model: ContextModel::Neighborhood,
            block_glyphs: 8,
            prob_bits: 12,
            prior: 3,
        };
        let font = RangeFont::encode(&glyphs, config);
        let bytes = font.to_bytes();
        let model_start = HEADER_LEN;

        // Invalid magic, version, model byte, precision, reserved byte.
        for (position, value) in [(0usize, 0u8), (4, 0), (5, 0xFF), (6, 7), (6, 16), (7, 1)] {
            let mut corrupt = bytes.clone();
            corrupt[position] = value;
            assert!(
                RangeFont::from_bytes(&corrupt).is_err(),
                "accepted corruption at byte {}",
                position
            );
        }

        // Zero block size and zero prior.
        for position in [8usize, 10] {
            let mut corrupt = bytes.clone();
            corrupt[position] = 0;
            corrupt[position + 1] = 0;
            assert!(
                RangeFont::from_bytes(&corrupt).is_err(),
                "accepted zero field at byte {}",
                position
            );
        }

        // Invalid probability entries: zero and the full scale.
        for entry in [0usize, font.model.len() / 2, font.model.len() - 1] {
            for invalid in [0u16, 1u16 << config.prob_bits] {
                let mut corrupt = bytes.clone();
                let at = model_start + entry * 2;
                corrupt[at..at + 2].copy_from_slice(&invalid.to_le_bytes());
                assert!(
                    RangeFont::from_bytes(&corrupt).is_err(),
                    "accepted invalid probability {} at entry {}",
                    invalid,
                    entry
                );
            }
        }

        // A header that claims more glyphs than the offset table can hold.
        let mut corrupt = bytes.clone();
        corrupt[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(RangeFont::from_bytes(&corrupt).is_err());
    }

    #[test]
    fn serialization_rejects_corrupt_offsets() {
        let glyphs = make_glyphs(300);
        let config = RangeConfig {
            model: ContextModel::Position,
            block_glyphs: 64,
            prob_bits: 12,
            prior: 2,
        };
        let font = RangeFont::encode(&glyphs, config);
        assert!(font.offsets.len() >= 4, "need several blocks");
        let bytes = font.to_bytes();
        let offset_start = HEADER_LEN + font.model.len() * 2;

        let mut mutations: Vec<(usize, u32)> = Vec::new();
        mutations.push((0, font.offsets[0] + 1));
        mutations.push((
            font.offsets.len() - 1,
            font.offsets[font.offsets.len() - 1] + 1,
        ));
        mutations.push((1, font.offsets[0]));
        mutations.push((2, font.offsets[1]));
        mutations.push((font.offsets.len() - 2, u32::MAX));

        for (entry, value) in mutations {
            let mut corrupt = bytes.clone();
            let at = offset_start + entry * 4;
            corrupt[at..at + 4].copy_from_slice(&value.to_le_bytes());
            assert!(
                RangeFont::from_bytes(&corrupt).is_err(),
                "accepted corrupt offset entry {} = {}",
                entry,
                value
            );
        }
    }

    #[test]
    fn malformed_block_data_does_not_panic() {
        let glyphs = make_glyphs(19);
        let font = RangeFont::encode(&glyphs, RangeConfig::default());
        let mut bytes = font.to_bytes();
        let data_start = HEADER_LEN + font.model.len() * 2 + font.offsets.len() * 4;
        for byte in &mut bytes[data_start..] {
            *byte = 0xFF;
        }
        let corrupt = RangeFont::from_bytes(&bytes).expect("structure is still valid");
        for index in 0..glyphs.len() {
            let _ = corrupt.decode(index);
        }
        assert_eq!(corrupt.decode(glyphs.len()), None);

        for byte in &mut bytes[data_start..] {
            *byte = 0;
        }
        let zeroed = RangeFont::from_bytes(&bytes).expect("structure is still valid");
        for index in 0..glyphs.len() {
            let _ = zeroed.decode(index);
        }
    }

    #[test]
    fn config_normalization_prevents_panics() {
        let glyph = [0xAAu8, 0x55, 0xFF, 0x00, 0x81, 0x18, 0x42, 0x24];
        let weird = [
            RangeConfig {
                model: ContextModel::Wide,
                block_glyphs: 0,
                prob_bits: 0,
                prior: 0,
            },
            RangeConfig {
                model: ContextModel::Position,
                block_glyphs: usize::MAX,
                prob_bits: 255,
                prior: u16::MAX,
            },
        ];
        for config in weird {
            let normalized = config.normalized();
            assert!((1..=MAX_BLOCK_GLYPHS).contains(&normalized.block_glyphs));
            assert!((MIN_PROB_BITS..=MAX_PROB_BITS).contains(&normalized.prob_bits));
            assert!((1..=MAX_PRIOR).contains(&normalized.prior));
            let font = RangeFont::encode(&[glyph], config);
            assert_eq!(font.config(), normalized);
            assert_eq!(font.decode(0), Some(glyph));
            let parsed = RangeFont::from_bytes(&font.to_bytes()).unwrap();
            assert_eq!(parsed.decode(0), Some(glyph));
        }
    }

    #[test]
    fn model_training_tie_and_prior_behavior() {
        // With no observations every context is exactly one-half.
        let empty = RangeFont::encode(&[], RangeConfig::default());
        let half = 1u16 << (empty.config.prob_bits - 1);
        assert!(empty.model.iter().all(|probability| *probability == half));

        // All-zero glyphs push probabilities toward zero but quantization and
        // the prior keep them strictly positive.
        let config = RangeConfig {
            model: ContextModel::Position,
            block_glyphs: 4,
            prob_bits: 12,
            prior: 2,
        };
        let zeros = vec![[0u8; 8]; 64];
        let font = RangeFont::encode(&zeros, config);
        assert!(font.model.iter().all(|probability| *probability >= 1));
        assert!(font.model.iter().all(|probability| *probability < 4096));
    }
}
