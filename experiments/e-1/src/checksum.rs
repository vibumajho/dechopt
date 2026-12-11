//! 32-bit FNV-1a checksum (Fowler-Noll-Vo), used as the corruption guard in
//! every serialized blob of this experiment. Not cryptographic; it exists to
//! make truncation and bit-flips detectable.

/// FNV-1a over `bytes`, returning the 32-bit digest.
pub fn fnv1a32(bytes: &[u8]) -> u32 {
    // FNV-1a 32-bit parameters (http://www.isthe.com/chongo/tech/comp/fnv/).
    const PRIME: u32 = 0x0100_0193;
    let mut hash: u32 = 0x811C_9DC5; // offset basis
    for &b in bytes {
        hash ^= b as u32;
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_vectors() {
        // Published FNV-1a 32-bit test vectors.
        assert_eq!(fnv1a32(b""), 0x811C_9DC5);
        assert_eq!(fnv1a32(b"a"), 0xE40C_292C);
        assert_eq!(fnv1a32(b"foobar"), 0xBF9C_F968);
    }

    #[test]
    fn deterministic_and_order_sensitive() {
        assert_eq!(fnv1a32(&[1, 2, 3]), fnv1a32(&[1, 2, 3]));
        assert_ne!(fnv1a32(&[1, 2, 3]), fnv1a32(&[3, 2, 1]));
    }
}
