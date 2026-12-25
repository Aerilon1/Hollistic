//! Hollistic: hardware video decoding on any GPU through Windows Media Foundation.
//!
//! The decoder is a Media Foundation transform (MFT) that is Direct3D 11 aware (Microsoft's own
//! H.264 decoder ships with Windows; HEVC needs the "HEVC Video Extensions" from the Store). Given
//! a D3D11 device through an `IMFDXGIDeviceManager`, it decodes on the GPU with DXVA, so it works on
//! AMD, Intel and NVIDIA cards alike. The caller feeds already-demuxed access units (Annex B H.264 /
//! HEVC, parameter sets first after a reset) with their timestamps; pictures come back in display
//! order, copied to host memory as planar 4:2:0 planes cropped to the bitstream's window.
//!
//! A picture that did not come from a GPU surface is reported (`Picture::hardware` false) so the
//! caller can tell hardware decoding from the MFT's own software path. Only synchronous MFTs are
//! used: vendor-specific asynchronous hardware MFTs are left out (they need an event loop, and none
//! could be tested here).
//!
//! Like `native/nvcodec`, this is the only place its `unsafe` lives (the Hollistic workspace forbids
//! it and excludes `native/`); everything it exposes is safe. Windows only: elsewhere every call
//! reports "unavailable".

use std::fmt;

/// An error from Media Foundation or Direct3D (or "not available").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

#[cfg_attr(not(windows), allow(dead_code))] // only the Windows decoder copies surfaces
mod planes;

#[cfg(windows)]
mod mf;

/// A codec Media Foundation decodes here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codec {
    H264,
    Hevc,
}

impl Codec {
    /// "H.264" / "HEVC".
    pub fn label(self) -> &'static str {
        match self {
            Codec::H264 => "H.264",
            Codec::Hevc => "HEVC",
        }
    }
}

/// The picture window inside the decoded (coded) picture, in luma samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Crop {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// What a stream needs from the decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub codec: Codec,
    /// 8 (NV12 surfaces) or 10 (P010).
    pub bits: u32,
    /// Coded size in luma samples.
    pub coded: (u32, u32),
    /// The window to return.
    pub crop: Crop,
}

/// Planar 4:2:0 samples: 8-bit, or 10-bit in the low bits of `u16`.
#[derive(Clone, Debug)]
pub enum Planes {
    U8([Vec<u8>; 3]),
    U16([Vec<u16>; 3]),
}

/// A decoded picture.
#[derive(Clone, Debug)]
pub struct Picture {
    /// The cropped size.
    pub width: u32,
    pub height: u32,
    pub bit_depth: u32,
    pub planes: Planes,
    /// The timestamp of the access unit that carried it.
    pub pts: i64,
    /// It came from a GPU surface (DXVA), not the transform's software path.
    pub hardware: bool,
}

/// The GPU Media Foundation decodes on (the system's default Direct3D 11 adapter).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Adapter {
    /// e.g. "AMD Radeon RX 6600".
    pub name: String,
    /// PCI vendor id: 0x1002 AMD, 0x8086 Intel, 0x10de NVIDIA.
    pub vendor_id: u32,
    /// Dedicated video memory in bytes (0 for most integrated GPUs).
    pub dedicated_memory: u64,
}

impl Adapter {
    /// "AMD", "Intel", "NVIDIA" or "other".
    pub fn vendor(&self) -> &'static str {
        vendor_name(self.vendor_id)
    }
}

/// The vendor of a PCI vendor id.
pub fn vendor_name(id: u32) -> &'static str {
    match id {
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        0x10de => "NVIDIA",
        _ => "other",
    }
}

/// The GPU's facts (creates the shared Direct3D 11 device on first use).
pub fn adapter() -> Result<Adapter> {
    #[cfg(windows)]
    {
        mf::adapter()
    }
    #[cfg(not(windows))]
    {
        Err(unavailable())
    }
}

/// Whether hardware decoding of `codec` at `bits` and this coded size works here: the GPU has a
/// DXVA decoder for it and a Direct3D 11 aware decoder transform takes it. `Ok(false)` is a clear
/// "no"; `Err` says why it couldn't be asked.
pub fn supports(codec: Codec, bits: u32, width: u32, height: u32) -> Result<bool> {
    #[cfg(windows)]
    {
        mf::supports(codec, bits, width, height)
    }
    #[cfg(not(windows))]
    {
        let _ = (codec, bits, width, height);
        Err(unavailable())
    }
}

/// The name of the decoder transform that would take `codec` at `bits` ("Microsoft H264 Video
/// Decoder MFT"), for the system check and the log.
pub fn decoder_name(codec: Codec, bits: u32) -> Result<String> {
    #[cfg(windows)]
    {
        mf::decoder_name(codec, bits)
    }
    #[cfg(not(windows))]
    {
        let _ = (codec, bits);
        Err(unavailable())
    }
}

/// What the system check reports: `(codec, bits, decodes)` for H.264 8-bit and HEVC 8 / 10-bit
/// at 1920x1080.
pub fn decode_support() -> Vec<(Codec, u32, bool)> {
    [(Codec::H264, 8), (Codec::Hevc, 8), (Codec::Hevc, 10)].into_iter().map(|(c, b)| (c, b, supports(c, b, 1920, 1080).unwrap_or(false))).collect()
}

#[cfg(windows)]
pub use mf::Decoder;

#[cfg(not(windows))]
fn unavailable() -> Error {
    Error("Media Foundation decoding is only wired up on Windows".into())
}
