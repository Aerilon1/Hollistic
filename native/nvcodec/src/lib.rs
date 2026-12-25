//! NVIDIA hardware video encoding (NVENC) and decoding (NVDEC) for EffectCraft.
//!
//! Everything goes through the DLLs every NVIDIA driver installs: `nvcuda.dll`,
//! `nvEncodeAPI64.dll` and `nvcuvid.dll`. They're loaded at runtime, so there's no SDK or CUDA
//! toolkit to install and no link-time dependency; on a machine without them every call returns
//! `Err` and the caller uses its software codec. Structures are laid out from NVIDIA's
//! MIT-licensed Video Codec SDK 13.0 headers (`include/`, via `layout_gen.c` → `layout.rs`).
//!
//! This is the only crate in the fork with `unsafe` (the EffectCraft workspace forbids it, and
//! excludes `native/`); its public API is safe. Windows x64 only; elsewhere it reports
//! "unavailable".

use std::fmt;

/// An error from the driver (or "not available").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

#[cfg(all(windows, target_arch = "x86_64"))]
mod blob;
#[cfg(all(windows, target_arch = "x86_64"))]
mod cuda;
#[cfg(all(windows, target_arch = "x86_64"))]
mod layout;
#[cfg(all(windows, target_arch = "x86_64"))]
mod nvdec;
#[cfg(all(windows, target_arch = "x86_64"))]
mod nvenc;
#[cfg(all(windows, target_arch = "x86_64"))]
mod recover;
#[cfg(all(windows, target_arch = "x86_64"))]
mod wait;

#[cfg(all(windows, target_arch = "x86_64"))]
pub use recover::WINDOW as RESET_WINDOW;

/// After a CUDA fault in the codecs (sticky: the context is unusable), reset the
/// codecs' context now if no call is in flight and no encoder session is open, and say whether
/// hardware decoding and encoding work again. `true` when the context is healthy (no fault);
/// `false` while it is still in use, when the codecs are off for the process (a second fault
/// within [`RESET_WINDOW`] of a reset, or a reset that failed) and without CUDA. Opening a
/// decoder or encoder does the same; the media layer calls this at a GOP boundary to decide
/// whether to leave software decoding.
pub fn recover() -> bool {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        cuda::Cuda::get().and_then(|c| c.open()).is_ok()
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        false
    }
}

/// The codecs' CUDA context faulted and isn't reset yet, or the hardware codecs are
/// off for the process. `false` without CUDA (nothing to recover).
pub fn context_faulted() -> bool {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        cuda::Cuda::get().is_ok_and(|c| c.faulted())
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        false
    }
}

/// Why the hardware codecs are off for the process after CUDA faults (`None`:
/// they aren't, or there is no CUDA).
pub fn codecs_off() -> Option<String> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        cuda::Cuda::get().ok().and_then(|c| c.off())
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        None
    }
}

/// How many times the codecs' context was reset after a fault in this process.
pub fn context_resets() -> u64 {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        cuda::Cuda::get().map_or(0, |c| c.resets())
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        0
    }
}

/// Where the reset's log line goes (one line per reset: what faulted, the sessions
/// that ended, reset ok / failed; and one when a second fault turns the codecs off). The first
/// call wins; until then the lines go to standard error.
pub fn set_log(sink: fn(&str)) {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        let _ = cuda::LOG.set(sink);
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        let _ = sink;
    }
}

/// tests: the next CUDA driver result the codecs check reads
/// `CUDA_ERROR_ILLEGAL_ADDRESS`, a sticky fault (whichever thread makes that call). The context
/// itself is fine, so what follows is the real recovery: sessions end, the context resets. It is
/// process-wide: a test that uses it runs in its own process.
#[doc(hidden)]
pub fn inject_fault() {
    #[cfg(all(windows, target_arch = "x86_64"))]
    cuda::INJECT.store(true, std::sync::atomic::Ordering::Release);
}

/// Hollistic: tests: a session of the current context is held as if it stalled (the GPU may still
/// run it), as a decoder whose picture never came is: the context is then never reset, and after
/// a fault the codecs open a new one beside it. Process-wide, as [`inject_fault`].
#[doc(hidden)]
pub fn inject_stall() {
    #[cfg(all(windows, target_arch = "x86_64"))]
    if let Ok(c) = cuda::Cuda::get() {
        c.hold_current();
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub use nvdec::{Chroma, DecCaps, DecCodec, Decoder, Picture, Planes, Signal, decode_caps, decoder_available};
#[cfg(all(windows, target_arch = "x86_64"))]
pub use nvenc::{EncCodec, EncConfig, EncPacket, Encoder, Picture as EncPicture, Rate, encode_codecs, encoder_available};
#[cfg(all(windows, target_arch = "x86_64"))]
pub use wait::{DEFAULT_SECS as WAIT_DEFAULT_SECS, WAIT_ENV};

/// Codecs to treat as missing from this GPU's NVENC, comma-separated (`av1`,
/// `hevc`, `h264`): stands in for an older card (Turing has no AV1 encoder) in tests and live
/// checks. Unset on users' machines.
pub const DENY_ENV: &str = "EFFECTCRAFT_NVCODEC_DENY";

/// Whether `spec` (a [`DENY_ENV`] value) names `codec`.
pub fn deny_names(spec: &str, codec: &str) -> bool {
    spec.split([',', ' ', ';']).any(|s| s.trim().eq_ignore_ascii_case(codec))
}

/// Whether [`DENY_ENV`] names `codec`.
pub fn denied(codec: &str) -> bool {
    std::env::var(DENY_ENV).is_ok_and(|v| deny_names(&v, codec))
}

/// What the system check reports about the codecs' GPU (the one in the lowest PCI
/// slot, as the codecs use), straight from the driver: it needs no AI runtime.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceFacts {
    /// e.g. "NVIDIA GeForce RTX 5060 Ti".
    pub name: String,
    /// e.g. "00000000:01:00.0" ("" when the driver doesn't say).
    pub pci_bus_id: String,
    /// Compute capability: (12, 0) for the RTX 5060 Ti, (7, 5) for Turing (GTX 1660, RTX 2080 Ti).
    pub compute: Option<(u32, u32)>,
    /// Video memory in bytes.
    pub total_memory: Option<u64>,
    /// The driver's CUDA version as the driver reports it: 13020 = CUDA 13.2.
    pub driver_version: Option<u32>,
}

impl DeviceFacts {
    /// [`DeviceFacts::driver_version`] as (major, minor).
    pub fn cuda_version(&self) -> Option<(u32, u32)> {
        self.driver_version.map(|v| (v / 1000, (v % 1000) / 10))
    }
}

/// The codecs' GPU's facts (opens CUDA's context on first use).
pub fn device_facts() -> Result<DeviceFacts> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        cuda::Cuda::get().map(|c| DeviceFacts {
            name: c.name.clone(),
            pci_bus_id: c.bus_id().to_string(),
            compute: c.compute,
            total_memory: c.total_memory,
            driver_version: c.driver_version,
        })
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        Err(Error("NVIDIA codecs are only wired up on Windows x64".into()))
    }
}

/// Hollistic: one NVIDIA card's memory as CUDA reports it ([`cards`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CardMemory {
    /// e.g. "NVIDIA GeForce RTX 2080 Ti".
    pub name: String,
    /// Lowercase, e.g. "00000000:05:00.0" ("" when the driver doesn't say).
    pub pci_bus_id: String,
    /// Video memory in bytes (`None`: the driver didn't say).
    pub total_memory: Option<u64>,
}

/// Hollistic: every NVIDIA card with its memory, straight from the driver, read once per process.
/// It creates no CUDA context (nothing is allocated on any card), so the editor can size its GPU
/// budgets at startup without the AI worker. `Err` without an NVIDIA driver and off Windows x64.
pub fn cards() -> Result<Vec<CardMemory>> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        cuda::cards().map(|v| v.into_iter().map(|(name, pci_bus_id, total_memory)| CardMemory { name, pci_bus_id, total_memory }).collect())
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        Err(Error("NVIDIA codecs are only wired up on Windows x64".into()))
    }
}

/// What NVDEC decodes on this GPU, one row per codec / chroma / depth the footage
/// importer asks for (for the system check): `(codec, chroma, bits, decodes)`.
#[cfg(all(windows, target_arch = "x86_64"))]
pub fn decode_support() -> Vec<(DecCodec, Chroma, u32, bool)> {
    use Chroma::*;
    use DecCodec::*;
    let rows = [
        (H264, C420, 8),
        (H264, C420, 10),
        (H264, C422, 8),
        (H264, C422, 10),
        (Hevc, C420, 8),
        (Hevc, C420, 10),
        (Hevc, C422, 10),
        (Hevc, C444, 8),
        (Av1, C420, 8),
        (Av1, C420, 10),
        (Vp9, C420, 8),
        (Vp9, C420, 10),
    ];
    rows.into_iter().map(|(c, ch, b)| (c, ch, b, decode_caps(c, ch, b).is_ok_and(|k| k.supported))).collect()
}

/// The NVIDIA GPU's name (e.g. "NVIDIA GeForce RTX 5060 Ti"), when CUDA is available.
pub fn gpu_name() -> Result<String> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        cuda::Cuda::get().map(|c| c.name.clone())
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        Err(Error("NVIDIA codecs are only wired up on Windows x64".into()))
    }
}

/// The PCI bus id of that GPU (e.g. "00000000:01:00.0"; empty when the driver doesn't
/// say). The GPU is the NVIDIA one in the lowest PCI slot, the same rule as the editor window's.
pub fn gpu_pci_bus_id() -> Result<String> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        cuda::Cuda::get().map(|c| c.bus_id().to_string())
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        Err(Error("NVIDIA codecs are only wired up on Windows x64".into()))
    }
}

/// The log line naming the card NVDEC / NVENC use: `role` is "NVDEC" or "NVENC", `pick`
/// the rule that chose it (empty: not said). Pure, so it can be tested without a GPU.
pub fn card_line(role: &str, name: &str, bus: &str, pick: &str) -> String {
    let name = if name.trim().is_empty() { "unknown GPU" } else { name.trim() };
    let bus = if bus.trim().is_empty() { "PCI bus unknown".to_string() } else { format!("PCI {}", bus.trim()) };
    let pick = if pick.is_empty() { String::new() } else { format!(", {pick}") };
    format!("{role} card: {name} ({bus}){pick}")
}

/// [`card_line`] for the GPU the codecs use now (call it after a decoder / encoder
/// opened, so the driver is loaded already). Without CUDA the line says why.
pub fn describe_card(role: &str) -> String {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        match cuda::Cuda::get() {
            Ok(c) => card_line(role, &c.name, c.bus_id(), &c.pick()),
            Err(e) => format!("{role} card: none ({})", e.0),
        }
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        format!("{role} card: none (NVIDIA codecs are only wired up on Windows x64)")
    }
}

#[cfg(test)]
mod card_tests {
    use super::card_line;

    /// The line names the card, its PCI bus id and the rule; missing parts are said.
    #[test]
    fn the_card_line_names_card_bus_and_rule() {
        assert_eq!(
            card_line("NVENC", "NVIDIA GeForce RTX 5060 Ti", "0000:01:00.0", "the lowest PCI slot of 2 CUDA devices"),
            "NVENC card: NVIDIA GeForce RTX 5060 Ti (PCI 0000:01:00.0), the lowest PCI slot of 2 CUDA devices"
        );
        assert_eq!(card_line("NVDEC", "", "", ""), "NVDEC card: unknown GPU (PCI bus unknown)");
    }
}
