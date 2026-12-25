//! Content keys: FNV-1a 128 (the constants of `effectcraft-render`'s `disk_cache::Hash128`), so a
//! key is the same in every build and process. Never `DefaultHasher`.

/// A 128-bit content key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key(pub u128);

impl Key {
    /// 32 lowercase hex digits (the entry's file name without extension).
    pub fn hex(&self) -> String {
        format!("{:032x}", self.0)
    }

    /// The key of [`Key::hex`]'s output (`None` for anything else).
    pub fn from_hex(s: &str) -> Option<Key> {
        if s.len() != 32 || !s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
            return None;
        }
        u128::from_str_radix(s, 16).ok().map(Key)
    }
}

const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

/// FNV-1a 128-bit hasher for [`Key`]s.
#[derive(Clone, Copy, Debug)]
pub struct KeyHasher(u128);

impl Default for KeyHasher {
    fn default() -> Self {
        KeyHasher(OFFSET)
    }
}

impl KeyHasher {
    pub fn new() -> KeyHasher {
        KeyHasher::default()
    }

    pub fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u128;
            self.0 = self.0.wrapping_mul(PRIME);
        }
    }

    /// Little-endian bytes.
    pub fn write_u64(&mut self, v: u64) {
        self.write(&v.to_le_bytes());
    }

    /// Length-prefixed (`write_u64(len)` then the UTF-8 bytes), so `("ab", "c")` and `("a", "bc")`
    /// hash differently.
    pub fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write(s.as_bytes());
    }

    pub fn finish(&self) -> Key {
        Key(self.0)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    #[test]
    fn hasher_values_are_pinned() {
        // FNV-1a 128 reference values: the offset basis, and the published vector for "a".
        assert_eq!(KeyHasher::new().finish(), Key(0x6c62_272e_07bb_0142_62b8_2175_6295_c58d));
        let mut h = KeyHasher::new();
        h.write(b"a");
        assert_eq!(h.finish(), Key(0xd228_cb69_6f1a_8caf_7891_2b70_4e4a_8964));
        // A fixed mixed input (computed independently with the same definition).
        let mut h = KeyHasher::new();
        h.write_str("depth");
        h.write_u64(42);
        assert_eq!(h.finish().hex(), PINNED_MIXED);
        // Length prefixes keep string boundaries apart.
        let (mut a, mut b) = (KeyHasher::new(), KeyHasher::new());
        a.write_str("ab");
        a.write_str("c");
        b.write_str("a");
        b.write_str("bc");
        assert_ne!(a.finish(), b.finish());
    }

    const PINNED_MIXED: &str = "246308658a69be7c425cc01adea11db7";

    #[test]
    fn hex_round_trips() {
        let k = Key(0x0123_4567_89ab_cdef_0011_2233_4455_6677);
        assert_eq!(k.hex(), "0123456789abcdef0011223344556677");
        assert_eq!(Key::from_hex(&k.hex()), Some(k));
        assert_eq!(Key::from_hex(&Key(1).hex()), Some(Key(1)));
        assert_eq!(Key::from_hex("0123"), None);
        assert_eq!(Key::from_hex("0123456789ABCDEF0011223344556677"), None);
        assert_eq!(Key::from_hex("+123456789abcdef0011223344556677"), None);
    }
}
