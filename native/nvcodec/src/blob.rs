//! C structures as aligned byte blobs, read and written at the offsets in [`crate::layout`].
//! Out-of-range offsets read zero and write nothing (they can't happen with generated offsets,
//! but nothing here can panic either way).

use std::ffi::c_void;

use crate::layout::Bits;

/// Read access to a C structure's bytes.
pub(crate) trait Fields {
    fn bytes(&self) -> &[u8];

    fn get<const K: usize>(&self, off: usize) -> [u8; K] {
        let mut o = [0u8; K];
        if let Some(s) = self.bytes().get(off..off.saturating_add(K)) {
            o.copy_from_slice(s);
        }
        o
    }
    fn u8_at(&self, off: usize) -> u8 {
        self.get::<1>(off)[0]
    }
    fn u16_at(&self, off: usize) -> u16 {
        u16::from_le_bytes(self.get(off))
    }
    fn u32_at(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.get(off))
    }
    fn i32_at(&self, off: usize) -> i32 {
        i32::from_le_bytes(self.get(off))
    }
    fn u64_at(&self, off: usize) -> u64 {
        u64::from_le_bytes(self.get(off))
    }
    fn i64_at(&self, off: usize) -> i64 {
        i64::from_le_bytes(self.get(off))
    }
    fn ptr_at(&self, off: usize) -> *mut c_void {
        self.u64_at(off) as usize as *mut c_void
    }
    fn bits_at(&self, b: Bits) -> u32 {
        (self.u32_at(b.off) & b.mask) >> b.mask.trailing_zeros()
    }
}

/// An owned, zeroed C structure of `N` bytes.
#[repr(C, align(16))]
pub(crate) struct Blob<const N: usize>(pub [u8; N]);

impl<const N: usize> Blob<N> {
    pub fn zeroed() -> Box<Self> {
        Box::new(Blob([0u8; N]))
    }
    pub fn as_ptr(&mut self) -> *mut c_void {
        self.0.as_mut_ptr().cast()
    }
    pub fn put(&mut self, off: usize, b: &[u8]) {
        if let Some(d) = self.0.get_mut(off..off.saturating_add(b.len())) {
            d.copy_from_slice(b);
        }
    }
    pub fn set_u16(&mut self, off: usize, v: u16) {
        self.put(off, &v.to_le_bytes());
    }
    pub fn set_u32(&mut self, off: usize, v: u32) {
        self.put(off, &v.to_le_bytes());
    }
    pub fn set_i32(&mut self, off: usize, v: i32) {
        self.put(off, &v.to_le_bytes());
    }
    pub fn set_i16(&mut self, off: usize, v: i16) {
        self.put(off, &v.to_le_bytes());
    }
    pub fn set_u64(&mut self, off: usize, v: u64) {
        self.put(off, &v.to_le_bytes());
    }
    pub fn set_i64(&mut self, off: usize, v: i64) {
        self.put(off, &v.to_le_bytes());
    }
    pub fn set_u8(&mut self, off: usize, v: u8) {
        self.put(off, &[v]);
    }
    pub fn set_ptr(&mut self, off: usize, p: *const c_void) {
        self.set_u64(off, p as usize as u64);
    }
    pub fn set_bits(&mut self, b: Bits, v: u32) {
        let word = (self.u32_at(b.off) & !b.mask) | ((v << b.mask.trailing_zeros()) & b.mask);
        self.set_u32(b.off, word);
    }
}

impl<const N: usize> Fields for Blob<N> {
    fn bytes(&self) -> &[u8] {
        &self.0
    }
}

/// A borrowed view of a C structure the driver handed us.
pub(crate) struct View<'a>(pub &'a [u8]);

impl Fields for View<'_> {
    fn bytes(&self) -> &[u8] {
        self.0
    }
}

/// A Windows `GUID` passed by value (the generated constants hold its in-memory bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Guid {
    d1: u32,
    d2: u16,
    d3: u16,
    d4: [u8; 8],
}

impl Guid {
    pub fn from_bytes(b: [u8; 16]) -> Guid {
        Guid {
            d1: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            d2: u16::from_le_bytes([b[4], b[5]]),
            d3: u16::from_le_bytes([b[6], b[7]]),
            d4: [b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_round_trip() {
        let mut b = Blob::<8>::zeroed();
        let f = Bits { off: 4, mask: 0x0000_0600 };
        b.set_bits(f, 3);
        assert_eq!(b.u32_at(4), 0x600);
        assert_eq!(b.bits_at(f), 3);
        b.set_bits(f, 1);
        assert_eq!(b.bits_at(f), 1);
        assert_eq!(b.u32_at(4), 0x200);
    }

    #[test]
    fn out_of_range_is_harmless() {
        let mut b = Blob::<4>::zeroed();
        b.set_u64(2, u64::MAX);
        assert_eq!(b.u64_at(2), 0);
        assert_eq!(b.0, [0; 4]);
    }

    #[test]
    fn guid_keeps_its_bytes() {
        let bytes = crate::layout::enc::CODEC_H264;
        let g = Guid::from_bytes(bytes);
        assert_eq!(g.d1.to_le_bytes(), [bytes[0], bytes[1], bytes[2], bytes[3]]);
    }
}
