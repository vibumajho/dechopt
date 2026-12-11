//! Checked little-endian bit I/O used by the entropy and dictionary formats.
//!
//! Bits are consumed/produced starting from the least significant bit of the
//! first byte (DEFLATE-style ordering). Every read is bounds-checked; no
//! function here panics on malformed input.

/// Errors from bit-level decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitError {
    /// Tried to read past the end of the stream.
    OutOfBits,
    /// Unsupported bit width requested.
    BadWidth,
}

impl core::fmt::Display for BitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            BitError::OutOfBits => write!(f, "unexpected end of bitstream"),
            BitError::BadWidth => write!(f, "unsupported bit width"),
        }
    }
}

/// Writes bits into a byte vector, LSB-first within each byte.
#[derive(Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    /// Number of valid bits in the trailing byte (0-7 after a partial byte).
    bit_len: usize,
}

impl BitWriter {
    pub fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_len: 0,
        }
    }

    /// Append `n` bits taken from the low bits of `value`
    /// (low bit first). `n` must be <= 32.
    pub fn write(&mut self, value: u32, n: u32) {
        debug_assert!(n <= 32);
        let mut remaining = n;
        let mut v = value;
        while remaining > 0 {
            if self.bit_len == 0 {
                self.bytes.push(0);
            }
            let take = remaining.min((8 - self.bit_len) as u32);
            let chunk = v & ((1u32 << take) - 1);
            *self.bytes.last_mut().expect("byte just pushed") |= (chunk as u8) << self.bit_len;
            self.bit_len = (self.bit_len + take as usize) % 8;
            v >>= take;
            remaining -= take;
        }
    }

    /// Zero-padded byte length of the stream so far.
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    /// Total bits written.
    pub fn bit_len(&self) -> u64 {
        if self.bit_len == 0 {
            // No partial trailing byte.
            self.bytes.len() as u64 * 8
        } else {
            (self.bytes.len() as u64 - 1) * 8 + self.bit_len as u64
        }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Reads bits from a byte slice, LSB-first within each byte.
pub struct BitReader<'a> {
    bytes: &'a [u8],
    pos: u64,
    len_bits: u64,
}

impl<'a> BitReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            len_bits: bytes.len() as u64 * 8,
        }
    }

    pub fn bits_total(&self) -> u64 {
        self.len_bits
    }

    pub fn bits_consumed(&self) -> u64 {
        self.pos
    }

    /// Seek to an absolute bit position; fails when out of range.
    pub fn seek(&mut self, bit_pos: u64) -> Result<(), BitError> {
        if bit_pos > self.len_bits {
            return Err(BitError::OutOfBits);
        }
        self.pos = bit_pos;
        Ok(())
    }

    /// Read `n` bits (<= 32) as an integer, first-read bit in bit 0.
    pub fn read(&mut self, n: u32) -> Result<u32, BitError> {
        if n > 32 {
            return Err(BitError::BadWidth);
        }
        if self.pos + n as u64 > self.len_bits {
            return Err(BitError::OutOfBits);
        }
        let mut out: u32 = 0;
        let mut got: u32 = 0;
        while got < n {
            let byte = self.bytes[(self.pos / 8) as usize];
            let in_byte = (self.pos % 8) as u32;
            let take = (n - got).min(8 - in_byte);
            let chunk = (byte >> in_byte) & ((1u32 << take) - 1) as u8;
            out |= (chunk as u32) << got;
            self.pos += take as u64;
            got += take;
        }
        Ok(out)
    }

    /// Read a single bit.
    pub fn read_bit(&mut self) -> Result<u32, BitError> {
        self.read(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_read_roundtrip() {
        let mut w = BitWriter::new();
        w.write(0b101, 3);
        w.write(0xFFFF_FFFF, 32);
        w.write(0b1, 1);
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read(3).unwrap(), 0b101);
        assert_eq!(r.read(32).unwrap(), 0xFFFF_FFFF);
        assert_eq!(r.read_bit().unwrap(), 1);
    }

    #[test]
    fn widths_up_to_32() {
        let mut w = BitWriter::new();
        w.write(u32::MAX, 32);
        w.write(0, 13);
        w.write(0x7F, 7);
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read(32).unwrap(), u32::MAX);
        assert_eq!(r.read(13).unwrap(), 0);
        assert_eq!(r.read(7).unwrap(), 0x7F);
        // 52 bits were written into 7 bytes; the remaining padding bits are
        // readable until the stream truly ends.
        assert!(r.read(4).is_ok());
        assert!(r.read(1).is_err()); // exhausted at 56 bits
    }

    #[test]
    fn seek_and_bounds() {
        let mut w = BitWriter::new();
        w.write(0b1101, 4);
        w.write(0b1010_1010, 8);
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        r.seek(4).unwrap();
        assert_eq!(r.read(8).unwrap(), 0b1010_1010);
        assert!(r.seek(999).is_err());
    }

    #[test]
    fn zero_width_ok() {
        let mut r = BitReader::new(&[0]);
        assert_eq!(r.read(0).unwrap(), 0);
        let mut w = BitWriter::new();
        w.write(0, 0);
        assert_eq!(w.byte_len(), 0);
    }
}
