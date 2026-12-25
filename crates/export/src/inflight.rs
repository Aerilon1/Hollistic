//! Export frames in flight, decided by the fork (upstream's
//! [`crate::pipeline::GPU_INFLIGHT_DEFAULT`] and its doc stay as they are).
//!
//! **GPU frames in flight** when `EFFECTCRAFT_GPU_INFLIGHT` is unset: measured idle on the main
//! PC (RTX 5060 Ti 16 GB, `perf --ab`, 5 pairs), two frames at once export a 1080p sequence 27 %
//! and a 1080p effects comp 47 % faster than one (the GPU waited while the next frame decoded and
//! uploaded), while a 4K sequence gained nothing (its GPU is busy with one frame already). So
//! frames up to 1080p's pixel count render two at a time on a card at least as big as the main
//! PC's; bigger frames, and every frame on a smaller card (upstream measured 7.0-7.8 GB with two
//! 1080p frames on an 8 GB card), keep upstream's one.

/// Output frames of at most this many pixels (1920 × 1080, either way up) render two at a time
/// on a big card.
pub const TWO_FRAME_PIXELS: u64 = 1920 * 1080;
/// Cards of at least this much video memory count as big: a 16 GB card reports a
/// little less than 16 GiB (16 311 MiB), so the line sits at 15 GiB.
pub const BIG_CARD_BYTES: u64 = 15 << 30;
/// Frames in flight on a big card for a frame of at most [`TWO_FRAME_PIXELS`].
pub const BIG_INFLIGHT: usize = 2;

/// GPU frames in flight for an output frame of `pixels` pixels on a card of `vram` bytes
/// (`None`: not known, so not big).
pub fn gpu_inflight_for(pixels: u64, vram: Option<u64>) -> usize {
    if pixels <= TWO_FRAME_PIXELS && vram.is_some_and(|v| v >= BIG_CARD_BYTES) { BIG_INFLIGHT } else { crate::pipeline::GPU_INFLIGHT_DEFAULT }
}

/// Whether a streamed export (NVENC, 16 / 32 bpc) whose compositor is still to
/// choose renders its first frames as a batch so `Cx::probe` measures both compositors, on a card
/// of `vram` bytes: not on a big card ([`BIG_CARD_BYTES`]), which stays on the GPU unmeasured as
/// before. Measured on an RTX 5060 Ti (NVENC, a 6000 x 4000 still pushed in): the probe's
/// first frames timed the CPU at 5.2 ms a frame and the GPU at 8.3, so the export went to the CPU
/// at 58 fps against 150-160 on the GPU (the CPU's first frames are its cheapest). `None`
/// (not known, so not big): measured.
///
/// `Cx::probe` follows it for every export (batched ones too: software
/// H.264, ProRes, image sequences): on the 5060 Ti a software H.264 export measured the CPU
/// faster on its first frames (21.7 against 40.9 ms a frame), then took 64 s on one CPU frame at
/// a time, where the same job on the GPU (NVENC) took 26 s.
pub fn probes_streamed(vram: Option<u64>) -> bool {
    !vram.is_some_and(|v| v >= BIG_CARD_BYTES)
}

/// Why a job on a big card renders on the GPU without measuring
/// (`Cx::probe`; batched and streamed exports alike).
pub const BIG_CARD_WHY: &str = "the project's renderer (a big card: not measured)";

thread_local! {
    /// Set by [`with_card_vram`] (`None`: not set).
    static TEST_VRAM: std::cell::Cell<Option<Option<u64>>> = const { std::cell::Cell::new(None) };
}

/// Puts back the card memory [`with_card_vram`] replaced, also when its closure panics.
struct TestVram(Option<Option<u64>>);

impl Drop for TestVram {
    fn drop(&mut self) {
        TEST_VRAM.with(|c| c.set(self.0));
    }
}

/// tests: run `f` with every export started on this thread seeing a card
/// of `vram` bytes (`None`: not known), whatever card this PC has. Per thread, so tests running
/// beside it are unaffected.
#[doc(hidden)]
pub fn with_card_vram<R>(vram: Option<u64>, f: impl FnOnce() -> R) -> R {
    let _back = TestVram(TEST_VRAM.with(|c| c.replace(Some(vram))));
    f()
}

/// The memory of the card an export started on this thread renders on,
/// adapter `adapter` (`None`: no accelerator): [`with_card_vram`]'s, else [`card_vram`].
pub(crate) fn job_card_vram(adapter: Option<&str>) -> Option<u64> {
    if let Some(v) = TEST_VRAM.with(std::cell::Cell::get) {
        return v;
    }
    adapter.and_then(card_vram)
}

/// The memory of the export's card, adapter `adapter` (the accelerator's name, "NVIDIA GeForce
/// RTX 5060 Ti (Vulkan)"): what the CUDA driver reports (read once; `EFFECTCRAFT_EMULATE`'s
/// `vram` replaces it) when its device is that adapter, `None` without an NVIDIA driver or when
/// the export renders on another card (integrated graphics, a second GPU).
pub fn card_vram(adapter: &str) -> Option<u64> {
    let (name, total) = cuda_card()?;
    vram_of(adapter, name, *total)
}

/// [`card_vram`] of an adapter called `adapter` with the CUDA device `cuda` of `total` bytes.
pub fn vram_of(adapter: &str, cuda: &str, total: u64) -> Option<u64> {
    (!cuda.is_empty() && adapter.starts_with(cuda)).then_some(total)
}

/// The CUDA device's name and memory (emulated memory when set), read once.
fn cuda_card() -> Option<&'static (String, u64)> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        static CARD: std::sync::OnceLock<Option<(String, u64)>> = std::sync::OnceLock::new();
        CARD.get_or_init(|| {
            let f = effectcraft_nvcodec::device_facts().ok()?;
            let real = f.total_memory?;
            let e = effectcraft_ml_protocol::emulate::Emulation::active();
            Some((f.name, e.vram(effectcraft_ml_protocol::Vram { total: real, free: real }).total))
        })
        .as_ref()
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        None
    }
}

/// Set by [`set_gpu_inflight`] (0: not set).
static FORCED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Tests: GPU frames in flight for every export from now on, ahead of `EFFECTCRAFT_GPU_INFLIGHT`
/// and the chooser; 0 goes back to them. Process-wide, as [`crate::set_stream_workers`].
#[doc(hidden)]
pub fn set_gpu_inflight(n: usize) {
    FORCED.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// What [`set_gpu_inflight`] set (`None`: nothing).
pub(crate) fn forced() -> Option<usize> {
    Some(FORCED.load(std::sync::atomic::Ordering::Relaxed)).filter(|n| *n > 0)
}
