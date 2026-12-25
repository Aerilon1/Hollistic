//! Hollistic: hardware decoding on any GPU through Windows Media Foundation (DXVA on Direct3D
//! 11: AMD, Intel and NVIDIA), the second hardware path after NVIDIA NVDEC (Settings ▸ Import ▸
//! Hardware Decoding). It takes H.264 8-bit and HEVC 8 / 10-bit 4:2:0 progressive streams when the
//! GPU has a DXVA decoder for them and a Direct3D 11 aware decoder transform is installed
//! (Microsoft's H.264 decoder ships with Windows; HEVC needs the HEVC Video Extensions), and hands
//! back the same planar YUV frames FilmCraft's decoders do, with the colour and pixel aspect
//! FilmCraft reads from the same parameter sets.
//!
//! The rules are NVDEC's ([`crate::nvdec`]): sessions are capped ([`max_sessions`]); a decoder
//! takes one at each GOP and gives it back at the next when others wait (without one that GOP
//! decodes in software); when the hardware fails mid-stream (or hands back a picture that did not
//! come from the GPU) it switches to FilmCraft's decoder and replays the GOP so far. After a GPU
//! reset (device removed) it goes back to the hardware at the next GOP.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use effectcraft_mfdecode as mf;
/// The native crate (the system check and tests ask it what this GPU decodes).
pub use effectcraft_mfdecode as backend;
use filmcraft_codecs::hw::{NalCodec, NalStreamInfo};
use filmcraft_codecs::{DecodedFrame, VideoDecoder};
use filmcraft_isobmff::SampleEntry;

static SESSIONS: AtomicUsize = AtomicUsize::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
/// Tests: the hardware decode of the n-th sample from now fails (0: off).
static FAIL_IN: AtomicU32 = AtomicU32::new(0);

/// Replay at most this much of a GOP after a hardware failure (bytes of compressed samples).
const REPLAY_BYTES: usize = 256 << 20;

/// Frames Media Foundation decoded on the GPU in this process (diagnostics and tests).
pub fn frames() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Media Foundation decoders that switched to software mid-stream (diagnostics and tests).
pub fn fallbacks() -> u64 {
    FALLBACKS.load(Ordering::Relaxed)
}

/// Hardware sessions held now.
pub fn sessions() -> usize {
    SESSIONS.load(Ordering::Acquire)
}

/// Whether every session is taken (none held: never, without asking for the adapter).
pub(crate) fn sessions_full() -> bool {
    let n = sessions();
    n > 0 && n >= max_sessions()
}

/// The session cap: NVDEC's rule ([`crate::nvdec::session_cap`]) on the GPU's dedicated memory
/// (an integrated GPU reports little or none: half the cap).
pub fn max_sessions() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| crate::nvdec::session_cap(mf::adapter().ok().map(|a| a.dedicated_memory)))
}

/// Tests: make the hardware decode of the `n`-th sample fed from now fail, as a GPU that gives up
/// mid-GOP would (process-wide, once).
#[doc(hidden)]
pub fn inject_failure(n: u32) {
    FAIL_IN.store(n, Ordering::Release);
}

/// Whether Media Foundation can decode on the GPU here at all (an H.264 decoder, 1080p).
pub fn available() -> bool {
    supported(mf::Codec::H264, 8, 1920, 1088)
}

/// Whether the GPU decodes this codec / depth / coded size (answers cached per process).
fn supported(codec: mf::Codec, bits: u32, width: u32, height: u32) -> bool {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static CAPS: Mutex<Option<HashMap<(mf::Codec, u32, u32, u32), bool>>> = Mutex::new(None);
    let key = (codec, bits, width, height);
    let mut g = CAPS.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(HashMap::new);
    if let Some(&ok) = m.get(&key) {
        return ok;
    }
    // Only answers are kept: a question that failed (no device yet) is asked again.
    match mf::supports(codec, bits, width, height) {
        Ok(ok) => {
            if m.len() < 256 {
                m.insert(key, ok);
            }
            ok
        }
        Err(e) => {
            log::debug!("Media Foundation: {e}");
            false
        }
    }
}

/// What a stream needs from Media Foundation (`None`: it doesn't take this stream).
fn config(e: &SampleEntry) -> Option<(mf::Config, NalStreamInfo)> {
    let info = NalStreamInfo::from_entry(e)?.ok()?;
    let codec = match info.codec {
        NalCodec::H264 => mf::Codec::H264,
        NalCodec::Hevc => mf::Codec::Hevc,
    };
    let bits = info.bit_depth_luma;
    let depth_ok = match codec {
        mf::Codec::H264 => bits == 8,
        mf::Codec::Hevc => bits == 8 || bits == 10,
    };
    if info.interlaced || info.chroma_format_idc != 1 || info.bit_depth_chroma != bits || !depth_ok {
        return None;
    }
    let (x, y, width, height) = info.crop;
    if width == 0 || height == 0 || info.coded.0 == 0 || info.coded.1 == 0 {
        return None;
    }
    let cfg = mf::Config { codec, bits, coded: info.coded, crop: mf::Crop { x, y, width, height } };
    Some((cfg, info))
}

/// A Media Foundation decoder for `e` when the GPU takes it (`None`: it doesn't).
pub(crate) fn open(e: &SampleEntry) -> Option<Box<dyn VideoDecoder>> {
    let (cfg, info) = config(e)?;
    if !supported(cfg.codec, cfg.bits, cfg.coded.0, cfg.coded.1) {
        return None;
    }
    Some(Box::new(MfDecoder::new(e.clone(), cfg, info)))
}

/// The first hardware decoder this process opens logs the GPU and the transform it uses.
fn log_card_once(d: &mf::Decoder) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let a = mf::adapter().unwrap_or_default();
        log::info!("Media Foundation card: {} ({}), decoder: {}", if a.name.is_empty() { "unknown GPU" } else { &a.name }, a.vendor(), d.name());
    });
}

/// A held hardware session slot (released on drop).
struct Slot;

impl Slot {
    fn take() -> Option<Slot> {
        SESSIONS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| (n < max_sessions()).then_some(n + 1)).ok().map(|_| Slot)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        SESSIONS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// FilmCraft's own decoder for `e`.
fn software(e: &SampleEntry) -> Option<Box<dyn VideoDecoder>> {
    filmcraft_codecs::software_video_decoder(e).ok()
}

/// The Media Foundation decoder, with FilmCraft's decoder for this stream as its fallback and for
/// bitstream questions (random access, disposable samples).
pub struct MfDecoder {
    entry: SampleEntry,
    cfg: mf::Config,
    info: NalStreamInfo,
    /// The hardware session for the current GOP (with its slot).
    hw: Option<(mf::Decoder, Slot)>,
    /// Software decoding: for this GOP (no slot free) or for good (the hardware failed).
    sw: Option<Box<dyn VideoDecoder>>,
    probe: Option<Box<dyn VideoDecoder>>,
    on_software: bool,
    hw_failed: bool,
    /// The GPU was reset (device removed), not this stream's fault: back to hardware at a GOP.
    retry_hw: bool,
    primed: bool,
    replay: Vec<(Arc<[u8]>, i64)>,
    replay_bytes: usize,
    replay_ok: bool,
}

impl MfDecoder {
    fn new(entry: SampleEntry, cfg: mf::Config, info: NalStreamInfo) -> MfDecoder {
        let probe = software(&entry);
        MfDecoder {
            entry,
            cfg,
            info,
            hw: None,
            sw: None,
            probe,
            on_software: false,
            hw_failed: false,
            retry_hw: false,
            primed: false,
            replay: Vec::new(),
            replay_bytes: 0,
            replay_ok: true,
        }
    }

    /// The sample as Annex B, with the parameter sets first after a reset.
    fn bitstream(&self, sample: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(sample.len() + 64);
        let sets = if self.primed { &[][..] } else { &self.info.parameter_sets[..] };
        for nal in sets.iter().map(Vec::as_slice).chain(self.info.nals(sample)) {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(nal);
        }
        out
    }

    fn convert(&self, p: mf::Picture) -> DecodedFrame {
        let chroma = filmcraft_frame::Chroma::C420;
        let data = match p.planes {
            mf::Planes::U8([y, u, v]) => filmcraft_frame::PixelData::Yuv8 { planes: [Arc::new(y), Arc::new(u), Arc::new(v)], chroma, alpha: None },
            mf::Planes::U16([y, u, v]) => {
                filmcraft_frame::PixelData::Yuv16 { planes: [Arc::new(y), Arc::new(u), Arc::new(v)], chroma, bits: p.bit_depth, alpha: None }
            }
        };
        let frame =
            filmcraft_frame::VideoFrame { width: p.width, height: p.height, data, color: self.info.color, par: self.info.par, pts: filmcraft_time::Tick::ZERO };
        FRAMES.fetch_add(1, Ordering::Relaxed);
        DecodedFrame { pts: p.pts, frame, draft: false }
    }

    /// Hardware pictures as frames; one that did not come from the GPU is a failure (the
    /// transform's own software path is not ours to trust).
    fn frames(&mut self, pics: Vec<mf::Picture>) -> filmcraft_codecs::Result<Vec<DecodedFrame>> {
        if pics.iter().any(|p| !p.hardware) {
            return self.fall_back("the decoder didn't use the GPU");
        }
        Ok(pics.into_iter().map(|p| self.convert(p)).collect())
    }

    /// Switch to the software decoder and replay the GOP so far.
    fn fall_back(&mut self, why: &str) -> filmcraft_codecs::Result<Vec<DecodedFrame>> {
        let lost = self.hw.as_ref().is_some_and(|(h, _)| h.device_lost());
        if !self.hw_failed {
            FALLBACKS.fetch_add(1, Ordering::Relaxed);
            if lost {
                log::warn!("Media Foundation: {why}; the GPU was reset, decoding in software until the next GOP");
            } else {
                log::warn!("Media Foundation: {why}; decoding this footage in software");
            }
        }
        self.hw_failed = true;
        self.retry_hw = lost;
        self.hw = None;
        self.on_software = true;
        let mut sw = software(&self.entry)
            .ok_or_else(|| filmcraft_codecs::CodecError::Decode(format!("Media Foundation failed ({why}) and there is no software decoder for this stream")))?;
        if !self.replay_ok {
            return Err(filmcraft_codecs::CodecError::Decode(format!("Media Foundation failed ({why}) too far into a GOP to replay")));
        }
        let mut out = Vec::new();
        for (data, pts) in &self.replay {
            out.extend(sw.decode(data, *pts)?);
        }
        self.sw = Some(sw);
        Ok(out)
    }

    /// No hardware session free: this GOP decodes in software; the next reset tries again.
    fn decode_software_gop(&mut self, sample: &[u8], pts: i64) -> filmcraft_codecs::Result<Vec<DecodedFrame>> {
        if self.sw.is_none() {
            self.sw = software(&self.entry);
        }
        let Some(sw) = self.sw.as_mut() else {
            return Err(filmcraft_codecs::CodecError::Unsupported("no hardware session free and no software decoder for this stream".into()));
        };
        sw.reset();
        sw.decode(sample, pts)
    }
}

impl VideoDecoder for MfDecoder {
    fn decode(&mut self, sample: &[u8], pts: i64) -> filmcraft_codecs::Result<Vec<DecodedFrame>> {
        if self.is_random_access(sample) == Some(true) {
            self.replay.clear();
            self.replay_bytes = 0;
            self.replay_ok = true;
        }
        if self.replay_ok {
            self.replay_bytes += sample.len();
            if self.replay_bytes > REPLAY_BYTES {
                self.replay_ok = false;
                self.replay.clear();
            } else {
                self.replay.push((Arc::from(sample), pts));
            }
        }
        if self.on_software {
            if self.sw.is_none() {
                self.sw = software(&self.entry);
            }
            let Some(sw) = self.sw.as_mut() else { return Err(filmcraft_codecs::CodecError::Unsupported("no software decoder for this stream".into())) };
            return sw.decode(sample, pts);
        }
        if self.hw.is_none() {
            match Slot::take().map(|slot| mf::Decoder::new(&self.cfg).map(|d| (d, slot))) {
                Some(Ok(h)) => {
                    log_card_once(&h.0);
                    self.hw = Some(h);
                }
                Some(Err(e)) => return self.fall_back(&e.0),
                None => {
                    self.on_software = true;
                    return self.decode_software_gop(sample, pts);
                }
            }
        }
        let data = self.bitstream(sample);
        self.primed = true;
        if FAIL_IN.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)) == Ok(1) {
            return self.fall_back("test failure");
        }
        let Some((hw, _)) = self.hw.as_mut() else { return self.fall_back("no session") };
        match hw.decode(&data, pts) {
            Ok(pics) => self.frames(pics),
            Err(e) => self.fall_back(&e.0),
        }
    }

    fn flush(&mut self) -> Vec<DecodedFrame> {
        if self.on_software {
            return self.sw.as_mut().map(|d| d.flush()).unwrap_or_default();
        }
        let Some((hw, _)) = self.hw.as_mut() else { return Vec::new() };
        match hw.flush() {
            Ok(pics) => {
                self.primed = false;
                match self.frames(pics) {
                    // It switched to software just now: that decoder still holds the last frames.
                    Ok(mut f) if self.on_software => {
                        f.extend(self.sw.as_mut().map(|d| d.flush()).unwrap_or_default());
                        f
                    }
                    Ok(f) => f,
                    Err(e) => {
                        log::warn!("Media Foundation flush: {e}");
                        Vec::new()
                    }
                }
            }
            Err(e) => {
                log::warn!("Media Foundation flush: {e}");
                // The software decoder holds what the hardware didn't hand back.
                match self.fall_back(&e.0) {
                    Ok(mut out) => {
                        out.extend(self.sw.as_mut().map(|d| d.flush()).unwrap_or_default());
                        out
                    }
                    Err(_) => Vec::new(),
                }
            }
        }
    }

    fn reset(&mut self) {
        self.primed = false;
        self.replay.clear();
        self.replay_bytes = 0;
        self.replay_ok = true;
        if let Some(sw) = self.sw.as_mut() {
            sw.reset();
        }
        if self.hw_failed {
            // After a GPU reset, the next GOP tries a new session on the new device.
            if !self.retry_hw {
                return;
            }
            (self.hw_failed, self.retry_hw) = (false, false);
        }
        self.on_software = false;
        if SESSIONS.load(Ordering::Acquire) >= max_sessions() || self.hw.as_ref().is_some_and(|(hw, _)| hw.device_lost()) {
            self.hw = None;
        } else if let Some((hw, _)) = self.hw.as_mut() {
            hw.reset();
        }
    }

    fn name(&self) -> &str {
        if self.on_software { "Media Foundation (software fallback)" } else { "Windows Media Foundation" }
    }

    fn is_random_access(&self, sample: &[u8]) -> Option<bool> {
        self.probe.as_ref().and_then(|p| p.is_random_access(sample))
    }

    fn is_disposable(&self, sample: &[u8]) -> bool {
        self.probe.as_ref().is_some_and(|p| p.is_disposable(sample))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_isobmff::{AvcConfig, CodecConfig, FourCc, VideoParams};

    /// A stream Media Foundation can't take is left to the others (NVDEC, then software).
    #[test]
    fn only_progressive_420_streams_of_supported_depths_are_taken() {
        // Not a parseable avcC (no parameter sets): declined, never a panic.
        let bad = SampleEntry {
            format: FourCc(*b"avc1"),
            data_reference_index: 1,
            codec: CodecConfig::Avc(AvcConfig::new(vec![], vec![], 4)),
            video: Some(VideoParams { width: 32, height: 32, ..Default::default() }),
            audio: None,
            bitrate: None,
        };
        assert!(config(&bad).is_none());
        assert!(open(&bad).is_none());
    }
}
