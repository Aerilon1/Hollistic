//! NVIDIA NVDEC hardware decoding for footage (Preferences ▸ Import ▸ Hardware
//! Accelerated Decoding). Registered with FilmCraft's decoder registry, it takes H.264
//! (including High 10 / 4:2:2, which FilmCraft can't decode), HEVC (Main, Main 10, 4:2:2), AV1
//! and VP9 when the GPU can decode the stream, and hands back the same planar YUV frames
//! FilmCraft's decoders do (decoding is bit-exact, so caches stay valid).
//!
//! Hardware sessions are capped ([`MAX_SESSIONS`]) to leave video memory for the GPU
//! compositor. A decoder takes a session at each sync point (after `reset`) and gives it back at
//! the next one when others are waiting; without one it decodes that GOP in software. If the
//! hardware fails mid-stream it switches to the software decoder and replays the GOP so far.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use effectcraft_nvcodec as nv;
use filmcraft_codecs::{DecodedFrame, VideoDecoder};
use filmcraft_isobmff::{CodecConfig, SampleEntry};

/// Hardware decode sessions at once (each holds a few decoded surfaces in video memory).
pub const MAX_SESSIONS: usize = 8;

/// The session cap for a card with `total` bytes of video memory: [`MAX_SESSIONS`],
/// or half that below 8 GB (a 6 GB GTX 1660 shares its memory with the compositor and the AI
/// worker). The threshold sits at 7.5 GiB so an 8 GB card that reports a little less keeps 8.
pub fn session_cap(total: Option<u64>) -> usize {
    match total {
        Some(t) if t < (15 << 29) => MAX_SESSIONS / 2,
        _ => MAX_SESSIONS,
    }
}

/// [`session_cap`] of this GPU (its memory read once, from the driver).
pub fn max_sessions() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| session_cap(nv::device_facts().ok().and_then(|f| f.total_memory)))
}

/// Every hardware session is taken (none held: never, without loading CUDA).
pub fn sessions_full() -> bool {
    let n = sessions();
    n > 0 && n >= max_sessions()
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static SESSIONS: AtomicUsize = AtomicUsize::new(0);
static FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Frames NVDEC has decoded in this process (diagnostics and tests).
pub fn frames() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Hardware decode sessions held now (diagnostics and tests).
pub fn sessions() -> usize {
    SESSIONS.load(Ordering::Acquire)
}

/// Replay at most this much of a GOP after a hardware failure (bytes of compressed samples).
const REPLAY_BYTES: usize = 256 << 20;

/// Turn hardware decoding (NVDEC and Media Foundation, as [`crate::hardware_decoder`] allows) on
/// or off for footage opened from now on. The first call registers the decoder with FilmCraft.
pub fn set_enabled(on: bool) {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    ENABLED.store(on, Ordering::Relaxed);
    nv::set_log(|line| log::warn!("{line}")); // The CUDA reset's log line
    if on {
        REGISTER.call_once(|| filmcraft_codecs::register_video_decoder(factory));
    }
}

/// Whether hardware decoding is on.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// What a sample entry needs from NVDEC.
#[derive(Clone)]
struct Stream {
    codec: nv::DecCodec,
    chroma: nv::Chroma,
    bits: u32,
    width: u32,
    height: u32,
    /// Bytes sent before the first sample after a reset: Annex-B parameter sets (H.264 /
    /// HEVC) or the configuration OBUs (AV1).
    prefix: Vec<u8>,
    /// Length-prefixed NAL units (MP4 / Matroska H.264 / HEVC): the size of the length field.
    length_size: Option<usize>,
    /// VP9: transfer / primaries / range from the container (not in the bitstream).
    vpc: Option<(u8, u8, u8, bool)>,
}

fn annexb(nalus: impl IntoIterator<Item = impl AsRef<[u8]>>) -> Vec<u8> {
    let mut out = Vec::new();
    for n in nalus {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(n.as_ref());
    }
    out
}

fn stream(e: &SampleEntry) -> Option<Stream> {
    let (width, height) = e.video.as_ref().map(|v| (v.width as u32, v.height as u32))?;
    let s = match &e.codec {
        CodecConfig::Avc(a) => {
            // High-profile extension: chroma_format_idc (2 bits), bit depths minus 8 (3 bits each).
            let (chroma, bits) = match (a.ext.first(), a.ext.get(1)) {
                (Some(c), Some(b)) if matches!(a.profile, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) => {
                    (c & 3, (b & 7) as u32 + 8)
                }
                _ => match a.profile {
                    110 => (1, 10),
                    122 => (2, 10),
                    244 | 44 => (3, 10),
                    _ => (1, 8),
                },
            };
            Stream {
                codec: nv::DecCodec::H264,
                chroma: match chroma {
                    1 => nv::Chroma::C420,
                    2 => nv::Chroma::C422,
                    _ => return None,
                },
                bits,
                width,
                height,
                prefix: annexb(a.sps.iter().chain(a.pps.iter())),
                length_size: Some(a.length_size.clamp(1, 4) as usize),
                vpc: None,
            }
        }
        CodecConfig::Hevc(h) => Stream {
            codec: nv::DecCodec::Hevc,
            chroma: match h.chroma_format_idc {
                1 => nv::Chroma::C420,
                2 => nv::Chroma::C422,
                3 => nv::Chroma::C444,
                _ => return None,
            },
            bits: (h.bit_depth_luma as u32).max(8),
            width,
            height,
            prefix: annexb(h.arrays.iter().flat_map(|a| a.nalus.iter())),
            length_size: Some((h.length_size as usize).clamp(1, 4)),
            vpc: None,
        },
        CodecConfig::Av1(a) => Stream {
            codec: nv::DecCodec::Av1,
            chroma: match (a.monochrome, a.chroma_subsampling_x, a.chroma_subsampling_y) {
                (false, true, true) => nv::Chroma::C420,
                _ => return None,
            },
            bits: if a.twelve_bit {
                12
            } else if a.high_bitdepth {
                10
            } else {
                8
            },
            width,
            height,
            prefix: a.config_obus.clone(),
            length_size: None,
            vpc: None,
        },
        CodecConfig::Vp9(v) => Stream {
            codec: nv::DecCodec::Vp9,
            chroma: match v.chroma_subsampling {
                0 | 1 => nv::Chroma::C420,
                2 => nv::Chroma::C422,
                3 => nv::Chroma::C444,
                _ => return None,
            },
            bits: (v.bit_depth as u32).max(8),
            width,
            height,
            prefix: Vec::new(),
            length_size: None,
            vpc: Some((v.colour_primaries, v.transfer_characteristics, v.matrix_coefficients, v.full_range)),
        },
        _ => return None,
    };
    Some(s)
}

/// Whether the GPU decodes `s` (cached per codec / chroma / depth).
fn supported(s: &Stream) -> bool {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static CAPS: Mutex<Option<HashMap<(u8, u8, u32), Option<nv::DecCaps>>>> = Mutex::new(None);
    let key = (s.codec as u8, s.chroma as u8, s.bits);
    let caps = {
        let mut g = CAPS.lock().unwrap_or_else(|e| e.into_inner());
        let m = g.get_or_insert_with(HashMap::new);
        // Only answers are kept: a query that failed (a CUDA fault not yet
        // recovered from) is asked again, not "unsupported" for the rest of the session.
        match m.get(&key) {
            Some(c) => *c,
            None => {
                let c = nv::decode_caps(s.codec, s.chroma, s.bits).ok();
                if c.is_some() {
                    m.insert(key, c);
                }
                c
            }
        }
    };
    let Some(c) = caps else { return false };
    c.supported
        && (c.min_width..=c.max_width).contains(&s.width)
        && (c.min_height..=c.max_height).contains(&s.height)
        && (c.max_mb_count == 0 || s.width.div_ceil(16) * s.height.div_ceil(16) <= c.max_mb_count)
}

/// FilmCraft's own decoder for `e` (`None` when it has none for this stream). Straight from
/// its factories, not the registry (whose lock is held while our factory runs).
fn software(e: &SampleEntry) -> Option<Box<dyn VideoDecoder>> {
    use filmcraft_codecs::video;
    let f = match &e.codec {
        CodecConfig::Avc(_) => video::h264_factory(e),
        CodecConfig::Hevc(_) => video::hevc_factory(e),
        CodecConfig::Av1(_) => video::av1_factory(e),
        CodecConfig::Vp9(_) => video::vp9_factory(e),
        _ => None,
    };
    f.and_then(Result::ok)
}

fn factory(e: &SampleEntry) -> Option<filmcraft_codecs::Result<Box<dyn VideoDecoder>>> {
    if !enabled() {
        return None;
    }
    let s = stream(e)?;
    // Hollistic: NVDEC, then Media Foundation (any GPU), then software, as the setting allows.
    let mode = crate::hardware_decoder();
    let gpu = mode.nvidia() && nv::decoder_available().is_ok();
    if gpu && supported(&s) {
        return Some(Ok(Box::new(NvdecDecoder::new(e.clone(), s))));
    }
    if mode.windows()
        && let Some(d) = crate::mfdec::open(e)
    {
        return Some(Ok(d));
    }
    no_decoder_error(&s, gpu) // was `None`
}

/// A stream NVDEC can't take here and FilmCraft has no decoder for (H.264 10-bit /
/// 4:2:2, HEVC 4:2:2 / 4:4:4; the Turing cards have no H.264 10-bit / 4:2:2 decoder) fails with
/// a message that says why, instead of FilmCraft's parser error. `None` (FilmCraft's decoders
/// take it) for every other stream. `gpu`: NVDEC is there at all.
fn no_decoder_error(s: &Stream, gpu: bool) -> Option<filmcraft_codecs::Result<Box<dyn VideoDecoder>>> {
    no_decoder_message(s.codec, s.chroma, s.bits, gpu).map(|msg| Err(filmcraft_codecs::CodecError::Unsupported(msg)))
}

/// [`no_decoder_error`]'s message, for the streams only a hardware decoder could
/// take (`None` for the others): FilmCraft decodes H.264 8-bit 4:2:0 and HEVC 4:2:0 up to 12-bit only
/// (its H.264 decoder opens on a High 10 stream and fails at the first frame, so it can't be
/// asked; `tests/nvdec.rs` `nvdec_decodes_h264_422_10bit_like_ffmpeg` says when that changes).
fn no_decoder_message(codec: nv::DecCodec, chroma: nv::Chroma, bits: u32, gpu: bool) -> Option<String> {
    let name = match codec {
        nv::DecCodec::H264 => "H.264",
        nv::DecCodec::Hevc => "HEVC",
        _ => return None,
    };
    let mut what = vec![];
    // (HEVC 4:2:0 up to 12-bit has a software decoder: only its chroma counts.
    // review — was 10-bit, which failed 12-bit clips FilmCraft decodes)
    if bits > 8 && (codec == nv::DecCodec::H264 || bits > 12) {
        what.push(format!("{bits}-bit"));
    }
    match chroma {
        nv::Chroma::C420 => {}
        nv::Chroma::C422 => what.push("4:2:2".into()),
        nv::Chroma::C444 => what.push("4:4:4".into()),
    }
    if what.is_empty() {
        return None;
    }
    let what = what.join(" ");
    Some(if gpu {
        format!("this GPU can't decode {name} {what} and there is no software decoder for it; transcode the clip")
    } else {
        format!("{name} {what} needs an NVIDIA GPU that decodes it and there is no software decoder for it; transcode the clip")
    })
}

#[cfg(test)]
#[path = "nvdec_tests.rs"]
mod tests;

/// The first hardware decoder this process opens logs the card NVDEC uses (once, not per
/// session: `effectcraft.log` shows which GPU decoded and by which rule it was chosen).
fn log_card_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| log::info!("{}", nv::describe_card("NVDEC")));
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

/// The NVDEC decoder, with FilmCraft's software decoder for this stream as its fallback and
/// for bitstream questions (random access, disposable samples).
pub struct NvdecDecoder {
    entry: SampleEntry,
    s: Stream,
    /// The hardware session for the current GOP (with its slot).
    hw: Option<(nv::Decoder, Slot)>,
    /// Software decoding: for this GOP (no slot free) or for good (the hardware failed).
    sw: Option<Box<dyn VideoDecoder>>,
    /// FilmCraft's parser-only questions.
    probe: Option<Box<dyn VideoDecoder>>,
    on_software: bool,
    hw_failed: bool,
    /// The hardware failed because its CUDA context faulted (not this stream):
    /// back to hardware at a GOP boundary once the context is reset ([`nv::recover`]).
    retry_hw: bool,
    primed: bool,
    /// Samples since the last reset, for the software fallback.
    replay: Vec<(Arc<[u8]>, i64)>,
    replay_bytes: usize,
    replay_ok: bool,
    buf: Vec<u8>,
}

impl NvdecDecoder {
    fn new(entry: SampleEntry, s: Stream) -> NvdecDecoder {
        let probe = software(&entry);
        NvdecDecoder {
            entry,
            s,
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
            buf: Vec::new(),
        }
    }

    /// The sample as NVDEC's parser wants it: Annex-B for length-prefixed H.264 / HEVC, with
    /// the parameter sets / configuration OBUs first after a reset.
    fn bitstream(&mut self, sample: &[u8]) -> &[u8] {
        self.buf.clear();
        if !self.primed {
            self.buf.extend_from_slice(&self.s.prefix);
        }
        match self.s.length_size {
            Some(n) => {
                let mut i = 0usize;
                while let Some(len_bytes) = sample.get(i..i + n) {
                    let len = len_bytes.iter().fold(0usize, |a, &b| (a << 8) | b as usize);
                    i += n;
                    let Some(nal) = sample.get(i..i + len) else { break };
                    self.buf.extend_from_slice(&[0, 0, 0, 1]);
                    self.buf.extend_from_slice(nal);
                    i += len;
                }
            }
            None => self.buf.extend_from_slice(sample),
        }
        &self.buf
    }

    fn convert(&self, p: nv::Picture) -> DecodedFrame {
        use filmcraft_color::{ColorInfo, Matrix, Primaries, Range, Transfer};
        let mut color = ColorInfo { matrix: filmcraft_frame::default_matrix(p.width, p.height), ..ColorInfo::REC709 };
        let (mut prim, mut transfer, mut matrix, mut full) = (p.signal.primaries, p.signal.transfer, p.signal.matrix, p.signal.full_range);
        if let Some((cp, tc, mc, fr)) = self.s.vpc {
            // VP9 carries only the matrix in the bitstream; the rest comes from the container.
            (prim, transfer, full) = (cp, tc, fr || full);
            if matrix == 2 || matrix == 0 {
                matrix = mc;
            }
        }
        if let Some(m) = Matrix::from_code(matrix) {
            color.matrix = m;
        }
        if let Some(t) = Transfer::from_code(transfer) {
            color.transfer = t;
        }
        color.primaries = match prim {
            9 => Primaries::Bt2020,
            12 => Primaries::P3D65,
            5 => Primaries::Bt601_625,
            6 => Primaries::Bt601_525,
            _ => Primaries::Bt709,
        };
        if full {
            color.range = Range::Full;
        }
        let chroma = match p.chroma {
            nv::Chroma::C420 => filmcraft_frame::Chroma::C420,
            nv::Chroma::C422 => filmcraft_frame::Chroma::C422,
            nv::Chroma::C444 => filmcraft_frame::Chroma::C444,
        };
        let data = match p.planes {
            nv::Planes::U8([y, u, v]) => filmcraft_frame::PixelData::Yuv8 { planes: [Arc::new(y), Arc::new(u), Arc::new(v)], chroma, alpha: None },
            nv::Planes::U16([y, u, v]) => {
                filmcraft_frame::PixelData::Yuv16 { planes: [Arc::new(y), Arc::new(u), Arc::new(v)], chroma, bits: p.bit_depth, alpha: None }
            }
        };
        let frame = filmcraft_frame::VideoFrame { width: p.width, height: p.height, data, color, par: (1, 1), pts: filmcraft_time::Tick::ZERO };
        FRAMES.fetch_add(1, Ordering::Relaxed);
        DecodedFrame { pts: p.pts, frame, draft: false }
    }

    /// Switch to the software decoder and replay the GOP so far (outputs that were already
    /// returned are left out).
    fn fall_back(&mut self, why: &str) -> filmcraft_codecs::Result<Vec<DecodedFrame>> {
        // A CUDA fault (this session's context, or the one a new session would open
        // in) is not this stream's failure: software until the context is reset.
        let lost = self.hw.as_ref().map_or_else(nv::context_faulted, |(h, _)| h.context_lost()) && nv::codecs_off().is_none();
        if !self.hw_failed {
            if lost {
                log::warn!("NVDEC: {why}; decoding in software until the GPU context is reset");
            } else {
                log::warn!("NVDEC: {why}; decoding this footage in software");
            }
        }
        self.hw_failed = true;
        self.retry_hw = lost;
        self.hw = None;
        self.on_software = true;
        let mut sw = software(&self.entry)
            .ok_or_else(|| filmcraft_codecs::CodecError::Decode(format!("NVDEC failed ({why}) and there is no software decoder for this stream")))?;
        if !self.replay_ok {
            return Err(filmcraft_codecs::CodecError::Decode(format!("NVDEC failed ({why}) too far into a GOP to replay")));
        }
        let mut out = Vec::new();
        for (data, pts) in &self.replay {
            out.extend(sw.decode(data, *pts)?);
        }
        self.sw = Some(sw);
        Ok(out)
    }
}

impl VideoDecoder for NvdecDecoder {
    fn decode(&mut self, sample: &[u8], pts: i64) -> filmcraft_codecs::Result<Vec<DecodedFrame>> {
        // A sync point: the replay buffer starts over.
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
            // A GOP starts: take a hardware session, or decode this GOP in software.
            match Slot::take().map(|slot| nv::Decoder::new(self.s.codec).map(|d| (d, slot))) {
                Some(Ok(h)) => {
                    log_card_once();
                    self.hw = Some(h);
                }
                Some(Err(e)) => return self.fall_back(&e.0),
                None => {
                    self.on_software = true;
                    return self.decode_software_gop(sample, pts);
                }
            }
        }
        let data = self.bitstream(sample).to_vec();
        self.primed = true;
        let Some((hw, _)) = self.hw.as_mut() else { return self.fall_back("no session") };
        match hw.decode(&data, pts) {
            Ok(pics) => Ok(pics.into_iter().map(|p| self.convert(p)).collect()),
            // Pictures the hardware already returned come out again; the frame cache keeps one.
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
                pics.into_iter().map(|p| self.convert(p)).collect()
            }
            Err(e) => {
                log::warn!("NVDEC flush: {e}");
                Vec::new()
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
        // After a CUDA fault, hardware again once the context is reset.
        if self.hw_failed {
            if !(self.retry_hw && nv::recover()) {
                return;
            }
            (self.hw_failed, self.retry_hw) = (false, false);
        }
        // Back to hardware at the next GOP; give the session back if others may be waiting.
        self.on_software = false;
        // The card's cap
        if SESSIONS.load(Ordering::Acquire) >= max_sessions() {
            self.hw = None;
        } else if self.hw.as_ref().is_some_and(|(hw, _)| hw.context_lost()) {
            self.hw = None; // Its context faulted or was reset: a new session next GOP
        } else if let Some((hw, _)) = self.hw.as_mut() {
            hw.reset();
        }
    }

    fn name(&self) -> &str {
        if self.on_software { "NVDEC (software fallback)" } else { "NVIDIA NVDEC" }
    }

    fn is_random_access(&self, sample: &[u8]) -> Option<bool> {
        self.probe.as_ref().and_then(|p| p.is_random_access(sample))
    }

    fn is_disposable(&self, sample: &[u8]) -> bool {
        self.probe.as_ref().is_some_and(|p| p.is_disposable(sample))
    }
}

impl NvdecDecoder {
    /// No hardware session free: this GOP decodes in software (a fresh decoder from the sync
    /// sample), and the next reset tries the hardware again.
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
