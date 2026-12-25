//! Entry bytes: header, payload, trailing checksum.
//!
//! | Bytes | Field |
//! |---|---|
//! | 4 | magic `ECS1` |
//! | 1 | format version (1) |
//! | 1 + n | kind id length, kind id (UTF-8) |
//! | 16 | key (little-endian) |
//! | 1 | flags: bit 0 LZ4, bits 1-2 byte shuffle (1: element size 2, 2: element size 4) |
//! | 8 | raw length (little-endian) |
//! | … | payload |
//! | 8 | FNV-1a 64 of everything before (little-endian) |
//!
//! [`decode`] answers `None` for anything that isn't an intact entry of that kind and key.

use crate::key::Key;
use crate::kind::{Kind, Precision};

const MAGIC: &[u8; 4] = b"ECS1";
const FORMAT: u8 = 1;
const FLAG_LZ4: u8 = 1;
const SHUFFLE_SHIFT: u8 = 1;
const SHUFFLE_MASK: u8 = 0b110;
/// Largest raw payload a file may claim (a corrupt length must not allocate the machine away).
const MAX_RAW: u64 = 1 << 36;

/// Byte shuffle before compression: the bytes of each element go into separate planes, so the
/// slowly changing high bytes of f16 / u16 / f32 samples compress well.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Shuffle {
    #[default]
    None,
    /// 2-byte elements (f16, u16, i16).
    Bytes2,
    /// 4-byte elements (f32).
    Bytes4,
}

impl Shuffle {
    fn size(self) -> usize {
        match self {
            Shuffle::None => 1,
            Shuffle::Bytes2 => 2,
            Shuffle::Bytes4 => 4,
        }
    }

    fn bits(self) -> u8 {
        let v = match self {
            Shuffle::None => 0,
            Shuffle::Bytes2 => 1,
            Shuffle::Bytes4 => 2,
        };
        v << SHUFFLE_SHIFT
    }

    fn from_bits(flags: u8) -> Option<Shuffle> {
        match (flags & SHUFFLE_MASK) >> SHUFFLE_SHIFT {
            0 => Some(Shuffle::None),
            1 => Some(Shuffle::Bytes2),
            2 => Some(Shuffle::Bytes4),
            _ => None,
        }
    }
}

/// How a payload is written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Codec {
    /// LZ4-compress (stored uncompressed when compression doesn't make it smaller).
    pub lz4: bool,
    pub shuffle: Shuffle,
}

impl Codec {
    /// Stored as is.
    pub const RAW: Codec = Codec { lz4: false, shuffle: Shuffle::None };
    /// LZ4 without shuffling (bytes, JSON).
    pub const LZ4: Codec = Codec { lz4: true, shuffle: Shuffle::None };

    /// LZ4 with the byte shuffle that suits a precision.
    pub fn for_precision(p: Precision) -> Codec {
        let shuffle = match p {
            Precision::F16 | Precision::U16 | Precision::I16 => Shuffle::Bytes2,
            Precision::F32 => Shuffle::Bytes4,
            Precision::U8 | Precision::Json => Shuffle::None,
        };
        Codec { lz4: true, shuffle }
    }
}

fn checksum(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn shuffle(raw: &[u8], size: usize) -> Vec<u8> {
    let n = raw.len() / size;
    let mut out = vec![0u8; raw.len()];
    for (i, elem) in raw.chunks_exact(size).enumerate() {
        for (j, &b) in elem.iter().enumerate() {
            if let Some(o) = out.get_mut(j * n + i) {
                *o = b;
            }
        }
    }
    out
}

fn unshuffle(planes: &[u8], size: usize) -> Vec<u8> {
    let n = planes.len() / size;
    let mut out = vec![0u8; planes.len()];
    for (j, plane) in planes.chunks_exact(n.max(1)).take(size).enumerate() {
        for (i, &b) in plane.iter().enumerate() {
            if let Some(o) = out.get_mut(i * size + j) {
                *o = b;
            }
        }
    }
    out
}

/// The entry bytes of `raw` for `kind` and `key`.
pub fn encode(kind: Kind, key: Key, codec: Codec, raw: &[u8]) -> Vec<u8> {
    let id = kind.id().as_bytes();
    // Shuffle only whole elements.
    let sh = if codec.shuffle != Shuffle::None && raw.len().is_multiple_of(codec.shuffle.size()) { codec.shuffle } else { Shuffle::None };
    let shuffled;
    let body: &[u8] = if sh == Shuffle::None {
        raw
    } else {
        shuffled = shuffle(raw, sh.size());
        &shuffled
    };
    let compressed = codec.lz4.then(|| lz4_flex::block::compress(body)).filter(|c| c.len() < body.len());
    let mut flags = sh.bits();
    let payload: &[u8] = match &compressed {
        Some(c) => {
            flags |= FLAG_LZ4;
            c
        }
        None => body,
    };
    let mut out = Vec::with_capacity(4 + 2 + id.len() + 16 + 1 + 8 + payload.len() + 8);
    out.extend_from_slice(MAGIC);
    out.push(FORMAT);
    out.push(id.len() as u8);
    out.extend_from_slice(id);
    out.extend_from_slice(&key.0.to_le_bytes());
    out.push(flags);
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    out.extend_from_slice(payload);
    let sum = checksum(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    out
}

/// A little reader over the header (every read is bounds-checked).
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let s = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }
    fn byte(&mut self) -> Option<u8> {
        self.take(1)?.first().copied()
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn u128(&mut self) -> Option<u128> {
        Some(u128::from_le_bytes(self.take(16)?.try_into().ok()?))
    }
}

/// The raw bytes of an entry written by [`encode`] for this kind and key (`None` when the bytes
/// are damaged, truncated, or belong to another kind or key).
pub fn decode(kind: Kind, key: Key, bytes: &[u8]) -> Option<Vec<u8>> {
    let body_len = bytes.len().checked_sub(8)?;
    let (body, sum) = (bytes.get(..body_len)?, bytes.get(body_len..)?);
    if checksum(body) != u64::from_le_bytes(sum.try_into().ok()?) {
        return None;
    }
    let mut r = Reader { data: body, pos: 0 };
    if r.take(4)? != MAGIC || r.byte()? != FORMAT {
        return None;
    }
    let id_len = r.byte()? as usize;
    if r.take(id_len)? != kind.id().as_bytes() || r.u128()? != key.0 {
        return None;
    }
    let flags = r.byte()?;
    if flags & !(FLAG_LZ4 | SHUFFLE_MASK) != 0 {
        return None;
    }
    let sh = Shuffle::from_bits(flags)?;
    let raw_len = r.u64()?;
    if raw_len > MAX_RAW {
        return None;
    }
    let raw_len = usize::try_from(raw_len).ok()?;
    let payload = body.get(r.pos..)?;
    let body = if flags & FLAG_LZ4 != 0 {
        // LZ4 can't expand more than ~255×: a larger claim is a damaged file.
        if raw_len > payload.len().saturating_mul(255).saturating_add(16) {
            return None;
        }
        lz4_flex::block::decompress(payload, raw_len).ok()?
    } else {
        payload.to_vec()
    };
    if body.len() != raw_len {
        return None;
    }
    if sh == Shuffle::None {
        return Some(body);
    }
    if !raw_len.is_multiple_of(sh.size()) {
        return None;
    }
    Some(unshuffle(&body, sh.size()))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    fn samples() -> Vec<u8> {
        // A slow 16-bit staircase (each value 16 times, high bytes all zero): compressible as is,
        // and more so once shuffled into planes.
        (0..4096u32).flat_map(|i| ((i / 16) as u16).to_le_bytes()).collect()
    }

    fn flags_of(entry: &[u8], kind: Kind) -> u8 {
        entry[4 + 2 + kind.id().len() + 16]
    }

    #[test]
    fn round_trips_with_and_without_lz4_and_shuffle() {
        let raw = samples();
        let key = Key(0xabc);
        for codec in [
            Codec::RAW,
            Codec::LZ4,
            Codec { lz4: false, shuffle: Shuffle::Bytes2 },
            Codec { lz4: true, shuffle: Shuffle::Bytes2 },
            Codec { lz4: true, shuffle: Shuffle::Bytes4 },
        ] {
            let e = encode(Kind::Depth, key, codec, &raw);
            assert_eq!(decode(Kind::Depth, key, &e).as_deref(), Some(&raw[..]), "{codec:?}");
            let f = flags_of(&e, Kind::Depth);
            assert_eq!(f & FLAG_LZ4 != 0, codec.lz4, "{codec:?}: compressible data is compressed");
            assert_eq!(Shuffle::from_bits(f), Some(codec.shuffle), "{codec:?}");
        }
        // Shuffled and compressed is smaller than compressed alone for 16-bit samples.
        let plain = encode(Kind::Depth, key, Codec::LZ4, &raw).len();
        let shuffled = encode(Kind::Depth, key, Codec::for_precision(Precision::U16), &raw).len();
        assert!(shuffled < plain, "{shuffled} vs {plain}");
        // Odd lengths aren't shuffled; empty payloads and incompressible bytes round-trip.
        let odd = &raw[..raw.len() - 1];
        let e = encode(Kind::Depth, key, Codec { lz4: true, shuffle: Shuffle::Bytes4 }, odd);
        assert_eq!(Shuffle::from_bits(flags_of(&e, Kind::Depth)), Some(Shuffle::None));
        assert_eq!(decode(Kind::Depth, key, &e).as_deref(), Some(odd));
        let e = encode(Kind::Flow, key, Codec::LZ4, &[]);
        assert_eq!(decode(Kind::Flow, key, &e), Some(vec![]));
        let noise: Vec<u8> = (0..64u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        let e = encode(Kind::Flow, key, Codec::LZ4, &noise);
        assert_eq!(flags_of(&e, Kind::Flow) & FLAG_LZ4, 0, "incompressible bytes are stored raw");
        assert_eq!(decode(Kind::Flow, key, &e), Some(noise));
    }

    #[test]
    fn one_flipped_byte_anywhere_is_none() {
        let raw = samples();
        let key = Key(7);
        for codec in [Codec::RAW, Codec::for_precision(Precision::U16)] {
            let e = encode(Kind::Upscale, key, codec, &raw[..600]);
            for i in 0..e.len() {
                let mut d = e.clone();
                d[i] ^= 0x10;
                assert_eq!(decode(Kind::Upscale, key, &d), None, "byte {i} of {}", e.len());
            }
            for n in 0..e.len() {
                assert_eq!(decode(Kind::Upscale, key, &e[..n]), None, "truncated to {n}");
            }
            let mut longer = e.clone();
            longer.push(0);
            assert_eq!(decode(Kind::Upscale, key, &longer), None);
        }
    }

    #[test]
    fn another_kind_or_key_is_none() {
        let e = encode(Kind::Depth, Key(1), Codec::LZ4, b"hello hello hello hello");
        assert!(decode(Kind::Depth, Key(1), &e).is_some());
        assert_eq!(decode(Kind::Depth, Key(2), &e), None);
        assert_eq!(decode(Kind::Flow, Key(1), &e), None);
        assert_eq!(decode(Kind::Upscale, Key(1), &e), None);
        assert_eq!(decode(Kind::Depth, Key(1), b""), None);
        assert_eq!(decode(Kind::Depth, Key(1), b"ECS1"), None);
    }
}
