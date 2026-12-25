//! NVIDIA NVENC for the MP4 movie writer (Output Module ▸ Encoder ▸ NVIDIA NVENC):
//! H.264 (`avc1`), HEVC (`hvc1`) and AV1 (`av01`) through `effectcraft-nvcodec`. Colour goes
//! through the same BT.709 limited-range converters as the software encoders; the Annex-B
//! output becomes length-prefixed samples with the parameter sets in the sample entry.

use effectcraft_project::render_queue::{OutputFormat, OutputModule, RateControlMode};
use effectcraft_time::FrameRate;

use crate::encode::VideoEncoder;

/// NVENC two-pass rate control (quarter-resolution first pass) for bitrate
/// exports: `1` / `on` turns it on. Off by default until the user decides; the
/// before / after speed and quality numbers come from `nvenc::bench_nvenc_multi_pass`.
pub const NVENC_MULTI_PASS_ENV: &str = "EFFECTCRAFT_NVENC_MULTIPASS";

static MULTI_PASS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turn NVENC two-pass on or off for the whole process (default off; also
/// [`NVENC_MULTI_PASS_ENV`]): measurements compare the two.
#[doc(hidden)]
pub fn set_nvenc_multi_pass(on: bool) {
    MULTI_PASS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether bitrate exports use NVENC two-pass: [`set_nvenc_multi_pass`] or [`NVENC_MULTI_PASS_ENV`].
#[cfg_attr(not(windows), allow(dead_code))]
fn multi_pass() -> bool {
    MULTI_PASS.load(std::sync::atomic::Ordering::Relaxed) || std::env::var(NVENC_MULTI_PASS_ENV).is_ok_and(|v| matches!(v.trim(), "1" | "on"))
}

/// Why NVENC wasn't used: this GPU has no encoder for the format (Turing has no
/// AV1), or the session failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Unavailable {
    NoEncoder(String),
    Failed(String),
}

impl Unavailable {
    /// The render log's note.
    pub(crate) fn note(&self) -> String {
        match self {
            Unavailable::NoEncoder(why) => format!("{why}; used the software encoder"),
            Unavailable::Failed(why) => format!("NVENC unavailable ({why}); used the software encoder"),
        }
    }

    /// [`Unavailable::NoEncoder`] when `codecs` (what this GPU's NVENC encodes,
    /// `None` = unknown) lacks `codec`.
    #[cfg(windows)]
    pub(crate) fn missing(codec: effectcraft_nvcodec::EncCodec, codecs: Option<&[effectcraft_nvcodec::EncCodec]>) -> Option<Unavailable> {
        codecs.filter(|c| !c.contains(&codec)).map(|_| Unavailable::NoEncoder(codec.missing_reason()))
    }
}

thread_local! {
    static FORCE_UNAVAILABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// tests: NVENC opens on this thread fail as on a machine without NVENC, so the
/// Automatic encoder's software fallback is checked without a GPU (per thread: the other tests
/// of a test binary keep their NVENC).
#[doc(hidden)]
pub fn force_nvenc_unavailable(on: bool) {
    FORCE_UNAVAILABLE.with(|f| f.set(on));
}

thread_local! {
    /// [`force_nvenc_failure_after`].
    static FAIL_AFTER: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    /// Hollistic: [`force_nvenc_resume`].
    static RESUME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Why NVENC failed in this thread's last export: its retry encodes in software.
    static FAILED: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// tests: the encoder a movie export on this thread chose under Automatic or NVIDIA
/// NVENC (NVENC, or software where it can't open) fails at frame `n` as NVENC does mid-export, so
/// Automatic's software restart is checked without a GPU fault. `None` turns it off. A shared
/// render's module threads take the switch of the thread that started them.
#[doc(hidden)]
pub fn force_nvenc_failure_after(n: Option<u64>) {
    FAIL_AFTER.with(|f| f.set(n));
}

/// Hollistic: tests: the failure [`force_nvenc_failure_after`] forces is one a new NVENC session
/// can carry on from (`crate::resume`), as a real one is; off (the default), it restarts the movie
/// as before, so the restart's tests keep checking the restart.
#[doc(hidden)]
pub fn force_nvenc_resume(on: bool) {
    RESUME.with(|f| f.set(on));
}

/// Hollistic: a new NVENC session for a movie whose session failed mid-export, once the codecs
/// have recovered (`effectcraft_nvcodec::recover`: the failed session closed, the CUDA context
/// reset or replaced); `None` when they don't within [`crate::resume::RECOVER_WAIT`] or it can't
/// open.
pub(crate) fn reopen(format: OutputFormat, w: u32, h: u32, rate: FrameRate, om: &OutputModule) -> Option<Box<dyn VideoEncoder>> {
    #[cfg(windows)]
    {
        let t0 = std::time::Instant::now();
        while !effectcraft_nvcodec::recover() {
            if effectcraft_nvcodec::codecs_off().is_some() || t0.elapsed() > crate::resume::RECOVER_WAIT {
                log::warn!(target: "effectcraft_export", "NVENC: the GPU's codecs didn't recover: the movie starts over");
                return None;
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
    }
    match open(format, w, h, rate, om) {
        Ok(e) => Some(e),
        Err(why) => {
            log::warn!(target: "effectcraft_export", "NVENC: no new session ({}): the movie starts over", why.note());
            None
        }
    }
}

/// This thread's test switches, for the module threads of a shared render.
#[derive(Clone, Copy)]
pub(crate) struct TestSwitches(bool, Option<u64>);

impl TestSwitches {
    pub(crate) fn here() -> TestSwitches {
        TestSwitches(FORCE_UNAVAILABLE.with(std::cell::Cell::get), FAIL_AFTER.with(std::cell::Cell::get))
    }
    pub(crate) fn apply(self) {
        force_nvenc_unavailable(self.0);
        force_nvenc_failure_after(self.1);
    }
}

/// The error prefix of every NVENC encode failure ([`mid_export_failure`] reads it).
const ERR_PREFIX: &str = "NVENC: ";

/// `e` is an NVENC failure while encoding: its message, for Automatic's restart in
/// software (`None` for every other error: a cancel, a write, a frame, the software encoders).
pub(crate) fn mid_export_failure(e: &crate::ExportError) -> Option<String> {
    match e {
        crate::ExportError::Encode(m) if m.starts_with(ERR_PREFIX) => Some(m.clone()),
        _ => None,
    }
}

/// A shared render's module whose NVENC failed exports again on its own: its
/// movie then encodes in software and says why ([`take_failure`]).
pub(crate) fn set_failure(why: Option<String>) {
    FAILED.with(|f| *f.borrow_mut() = why);
}

/// The failure [`set_failure`] left for this thread's next movie (taken once).
pub(crate) fn take_failure() -> Option<String> {
    FAILED.with(|f| f.borrow_mut().take())
}

/// `inner` (the chosen encoder) with [`force_nvenc_failure_after`]'s failure, or
/// `inner` itself when the switch is off.
pub(crate) fn with_test_failure(inner: Box<dyn VideoEncoder>) -> Box<dyn VideoEncoder> {
    match FAIL_AFTER.with(std::cell::Cell::get) {
        Some(left) => Box::new(FailAfter { inner, left, resume: RESUME.with(std::cell::Cell::get) }),
        None => inner,
    }
}

/// See [`force_nvenc_failure_after`].
struct FailAfter {
    inner: Box<dyn VideoEncoder>,
    left: u64,
    /// Hollistic: [`force_nvenc_resume`].
    resume: bool,
}

impl VideoEncoder for FailAfter {
    fn sample_entry(&self) -> craft_media::isobmff::SampleEntry {
        self.inner.sample_entry()
    }
    fn encode(&mut self, px: &crate::pixels::Pixels, index: u64) -> crate::Result<Vec<crate::encode::Packet>> {
        if self.left == 0 {
            return Err(crate::ExportError::Encode(format!("{ERR_PREFIX}failed at frame {index} (forced for this test)")));
        }
        self.left -= 1;
        self.inner.encode(px, index)
    }
    fn flush(&mut self) -> crate::Result<Vec<crate::encode::Packet>> {
        self.inner.flush()
    }
    fn wants_deep(&self) -> bool {
        self.inner.wants_deep()
    }
    fn media_start(&self) -> Option<i64> {
        self.inner.media_start()
    }
    fn convert(&self) -> Option<crate::encode::Convert> {
        self.inner.convert()
    }
    fn resumable(&self) -> bool {
        self.resume && self.inner.resumable()
    }
    fn resume_at(&mut self, written: u64) {
        self.inner.resume_at(written);
    }
}

/// An NVENC encoder for `format`, or why there isn't one (then the caller uses software).
pub(crate) fn open(format: OutputFormat, w: u32, h: u32, rate: FrameRate, om: &OutputModule) -> std::result::Result<Box<dyn VideoEncoder>, Unavailable> {
    if FORCE_UNAVAILABLE.with(|f| f.get()) {
        return Err(Unavailable::Failed("turned off for this test".into()));
    }
    #[cfg(windows)]
    {
        // The CUDA reset's log line (after a fault the session opens once the
        // context is reset, `effectcraft_nvcodec::recover`).
        effectcraft_nvcodec::set_log(|line| log::warn!("{line}"));
        // A GPU without the format's encoder says so (its session used to fail at
        // the preset query with a driver error).
        if let Some(codec) = imp::codec(format)
            && let Some(u) = Unavailable::missing(codec, effectcraft_nvcodec::encode_codecs().ok().as_deref())
        {
            return Err(u);
        }
        imp::Nvenc::new(format, w, h, rate, om).map(|e| Box::new(e) as Box<dyn VideoEncoder>).map_err(Unavailable::Failed)
    }
    #[cfg(not(windows))]
    {
        let _ = (format, w, h, rate, om);
        Err(Unavailable::Failed("NVENC needs Windows with an NVIDIA GPU".into()))
    }
}

/// Hollistic: an NVENC H.264 encoder without B-frames for a recording (`crate::record`), or
/// why there isn't one.
pub(crate) fn open_recording(w: u32, h: u32, rate: FrameRate, kbps: u32) -> std::result::Result<Box<dyn VideoEncoder>, String> {
    if FORCE_UNAVAILABLE.with(|f| f.get()) {
        return Err("turned off for this test".into());
    }
    #[cfg(windows)]
    {
        effectcraft_nvcodec::set_log(|line| log::warn!("{line}"));
        imp::Nvenc::new_recording(w, h, rate, kbps).map(|e| Box::new(e) as Box<dyn VideoEncoder>)
    }
    #[cfg(not(windows))]
    {
        let _ = (w, h, rate, kbps);
        Err("NVENC needs Windows with an NVIDIA GPU".into())
    }
}

/// RGBA → the NVENC encoder's host picture (`out`, see `Encoder::staging`): NV12, or
/// P010 for `ten_bit`, in one parallel pass. The samples are those of the software encoders'
/// BT.709 converters (`rgba_to_yuv420`, `rgba_to_yuv420_bits`: the same arithmetic, the 8-bit
/// one being the 10-bit one at scale 1), so the encoded bytes don't change: they were converted
/// to planes, then interleaved row by row on the encode thread, then copied once more. `false`
/// when the sizes don't match.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn rgba_to_nv12(rgba: &[u8], w: usize, h: usize, ten_bit: bool, out: &mut [u8]) -> bool {
    semi_planar(rgba, w, h, ten_bit, out)
}

/// 16-bit RGBA → P010 (`out` as for [`rgba_to_nv12`] with `ten_bit`): the same
/// arithmetic from `v / 65535`, so a 16 or 32 bpc comp keeps its 10 bits. `false` when the sizes
/// don't match.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn rgba16_to_p010(rgba: &[u16], w: usize, h: usize, out: &mut [u8]) -> bool {
    semi_planar(rgba, w, h, true, out)
}

/// The body of [`rgba_to_nv12`] / [`rgba16_to_p010`] over 8 or 16-bit samples.
fn semi_planar<S: crate::pixels::Sample>(rgba: &[S], w: usize, h: usize, ten_bit: bool, out: &mut [u8]) -> bool {
    use rayon::prelude::*;
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let bytes = if ten_bit { 2 } else { 1 };
    let row = w * bytes;
    if w == 0 || h == 0 || out.len() != row * (h + ch) || rgba.len() < w * h * 4 {
        return false;
    }
    let scale: f32 = if ten_bit { 4.0 } else { 1.0 };
    let (lo, hi) = (scale, 254.0 * scale + (scale - 1.0));
    let put = |dst: &mut [u8], v: f32| {
        if ten_bit {
            dst.copy_from_slice(&((v as u16) << 6).to_le_bytes());
        } else if let Some(d) = dst.first_mut() {
            *d = v as u8;
        }
    };
    let (ys, uvs) = out.split_at_mut(row * h);
    ys.par_chunks_mut(row * 2).zip(uvs.par_chunks_mut(row)).enumerate().for_each_init(
        || vec![(0f32, 0f32, 0f32); cw],
        |acc, (cy, (yr, uvr))| {
            acc.fill((0.0, 0.0, 0.0));
            for (dy, yrow) in yr.chunks_exact_mut(row).enumerate() {
                let Some(src) = rgba.get((cy * 2 + dy) * w * 4..(cy * 2 + dy + 1) * w * 4) else { return };
                for (x, (px, o)) in src.as_chunks::<4>().0.iter().zip(yrow.chunks_exact_mut(bytes)).enumerate() {
                    let (r, g, b) = (px[0].unit(), px[1].unit(), px[2].unit());
                    let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    put(o, effectcraft_raster::yuv::round_pos((16.0 + 219.0 * l) * scale).clamp(lo, hi));
                    if let Some(a) = acc.get_mut(x / 2) {
                        a.0 += (b - l) / 1.8556;
                        a.1 += (r - l) / 1.5748;
                        a.2 += 1.0;
                    }
                }
            }
            // Cb Cr pairs: `w / 2` of them fill the row (the encoder takes even sizes only).
            let mut pairs = uvr.chunks_exact_mut(bytes * 2);
            for (a, pair) in acc.iter().zip(&mut pairs) {
                let (cb, cr) = pair.split_at_mut(bytes);
                put(cb, effectcraft_raster::yuv::round_pos((128.0 + 224.0 * a.0 / a.2) * scale).clamp(lo, hi));
                put(cr, effectcraft_raster::yuv::round_pos((128.0 + 224.0 * a.1 / a.2) * scale).clamp(lo, hi));
            }
            pairs.into_remainder().fill(0);
        },
    );
    true
}

/// Split an Annex-B stream into NAL units (without start codes).
pub(crate) fn annexb_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut i = 0;
    let mut start: Option<usize> = None;
    while i + 2 < data.len() {
        if data.get(i..i + 3) == Some(&[0, 0, 1]) {
            if let Some(s) = start {
                let mut end = i;
                while end > s && data.get(end - 1) == Some(&0) {
                    end -= 1;
                }
                if let Some(n) = data.get(s..end).filter(|n| !n.is_empty()) {
                    out.push(n);
                }
            }
            i += 3;
            start = Some(i);
        } else {
            i += 1;
        }
    }
    if let Some(s) = start {
        let mut end = data.len();
        while end > s && data.get(end - 1) == Some(&0) {
            end -= 1;
        }
        if let Some(n) = data.get(s..end).filter(|n| !n.is_empty()) {
            out.push(n);
        }
    }
    out
}

/// NAL unit payload with emulation-prevention bytes removed (the first `max` bytes are enough
/// for the fields read here).
fn rbsp(nal: &[u8], max: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(max.min(nal.len()));
    let mut zeros = 0;
    for &b in nal {
        if out.len() >= max {
            break;
        }
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// A big-endian bit reader that yields zeros past the end.
struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> u32 {
        let b = self.d.get(self.pos / 8).map_or(0, |&b| (b >> (7 - (self.pos % 8))) & 1) as u32;
        self.pos += 1;
        b
    }
    fn bits(&mut self, n: u32) -> u64 {
        (0..n).fold(0u64, |a, _| (a << 1) | self.bit() as u64)
    }
    /// AV1 `uvlc()`.
    fn uvlc(&mut self) -> u64 {
        let mut zeros = 0;
        while self.bit() == 0 && zeros < 32 {
            zeros += 1;
        }
        if zeros >= 32 { u64::MAX } else { self.bits(zeros) + (1u64 << zeros) - 1 }
    }
}

/// The `hvcC` record from Annex-B VPS / SPS / PPS (profile, tier and level from the SPS).
pub(crate) fn hevc_config(header: &[u8], bits: u8) -> craft_media::isobmff::HevcConfig {
    use craft_media::isobmff::{HevcConfig, HevcNalArray};
    let nals = annexb_nals(header);
    let of = |t: u8| -> Vec<Vec<u8>> { nals.iter().filter(|n| n.first().map(|b| (b >> 1) & 0x3F) == Some(t)).map(|n| n.to_vec()).collect() };
    let (vps, sps, pps) = (of(32), of(33), of(34));
    let mut c = HevcConfig {
        chroma_format_idc: 1,
        bit_depth_luma: bits,
        bit_depth_chroma: bits,
        num_temporal_layers: 1,
        temporal_id_nested: true,
        length_size: 4,
        ..Default::default()
    };
    if let Some(s) = sps.first() {
        // After the 2-byte NAL header: vps id (4), max_sub_layers_minus1 (3), nesting (1), then
        // profile_tier_level's general fields.
        let r = rbsp(s.get(2..).unwrap_or(&[]), 16);
        let mut b = Bits { d: &r, pos: 0 };
        let _vps_id = b.bits(4);
        let sub = b.bits(3) as u8;
        c.temporal_id_nested = b.bit() == 1;
        c.num_temporal_layers = sub + 1;
        c.general_profile_space = b.bits(2) as u8;
        c.general_tier_flag = b.bit() == 1;
        c.general_profile_idc = b.bits(5) as u8;
        c.general_profile_compatibility_flags = b.bits(32) as u32;
        c.general_constraint_indicator_flags = b.bits(48);
        c.general_level_idc = b.bits(8) as u8;
    }
    c.arrays = [(32u8, vps), (33, sps), (34, pps)]
        .into_iter()
        .filter(|(_, v)| !v.is_empty())
        .map(|(nal_type, nalus)| HevcNalArray { completeness: true, nal_type, nalus })
        .collect();
    c
}

/// The `av1C` record from a sequence header OBU (profile, level and tier read from it).
pub(crate) fn av1_config(seq_obu: &[u8], ten_bit: bool) -> craft_media::isobmff::Av1Config {
    let mut c = craft_media::isobmff::Av1Config {
        high_bitdepth: ten_bit,
        chroma_subsampling_x: true,
        chroma_subsampling_y: true,
        config_obus: seq_obu.to_vec(),
        ..Default::default()
    };
    // OBU header (+ extension), leb128 size, then sequence_header_obu().
    let Some(&h) = seq_obu.first() else { return c };
    let mut i = if h & 0x04 != 0 { 2 } else { 1 };
    if h & 0x02 != 0 {
        while seq_obu.get(i).is_some_and(|b| b & 0x80 != 0) {
            i += 1;
        }
        i += 1;
    }
    let Some(p) = seq_obu.get(i..) else { return c };
    let mut b = Bits { d: p, pos: 0 };
    c.seq_profile = b.bits(3) as u8;
    let _still = b.bit();
    let reduced = b.bit() == 1;
    if reduced {
        c.seq_level_idx_0 = b.bits(5) as u8;
        return c;
    }
    let timing = b.bit() == 1;
    let mut decoder_model = false;
    let mut delay_len = 0;
    if timing {
        b.bits(32);
        b.bits(32);
        if b.bit() == 1 {
            b.uvlc();
        }
        decoder_model = b.bit() == 1;
        if decoder_model {
            delay_len = b.bits(5) as u32 + 1;
            b.bits(32);
            b.bits(5);
            b.bits(5);
        }
    }
    let _initial_display_delay = b.bit();
    let _ops = b.bits(5);
    let _idc = b.bits(12);
    c.seq_level_idx_0 = b.bits(5) as u8;
    if c.seq_level_idx_0 > 7 {
        c.seq_tier_0 = b.bit() == 1;
    }
    let _ = (decoder_model, delay_len);
    c
}

/// MP4 sample from an Annex-B access unit: 4-byte length-prefixed NAL units, parameter sets and
/// access unit delimiters left out (they live in the sample entry).
pub(crate) fn mp4_sample(annexb: &[u8], hevc: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(annexb.len() + 16);
    for n in annexb_nals(annexb) {
        let Some(&first) = n.first() else { continue };
        let skip = if hevc { matches!((first >> 1) & 0x3F, 32..=35) } else { matches!(first & 0x1F, 7..=9) };
        if skip {
            continue;
        }
        out.extend_from_slice(&(n.len() as u32).to_be_bytes());
        out.extend_from_slice(n);
    }
    out
}

/// AV1 temporal unit for MP4: OBUs without the temporal delimiter. the
/// B-frame-free reference for [`Av1Units`] (which the encoder uses now).
#[cfg(test)]
pub(crate) fn av1_sample(tu: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(tu.len());
    let mut i = 0;
    while let Some(&h) = tu.get(i) {
        let start = i;
        i += if h & 0x04 != 0 { 2 } else { 1 };
        let mut size = 0usize;
        if h & 0x02 != 0 {
            let mut shift = 0;
            while let Some(&b) = tu.get(i) {
                size |= ((b & 0x7F) as usize) << shift;
                i += 1;
                shift += 7;
                if b & 0x80 == 0 || shift > 56 {
                    break;
                }
            }
        } else {
            size = tu.len().saturating_sub(i);
        }
        let end = (i + size).min(tu.len());
        if (h >> 3) & 0x0F != 2
            && let Some(obu) = tu.get(start..end)
        {
            out.extend_from_slice(obu);
        }
        i = end;
    }
    out
}

/// AV1 encoder packets → MP4 samples. An ISOBMFF AV1 sample is
/// one temporal unit: the OBUs up to and including exactly one shown frame, in decode order,
/// with no composition offset. With B-frames the encoder codes a future reference frame hidden
/// (`show_frame = 0`) and shows it later with a show-existing-frame header, so a packet holding
/// only hidden frames waits for the next shown one, and a packet holding two shown frames
/// becomes two samples. Temporal delimiters are left out (as [`av1_sample`]). Without B-frames
/// every packet is one sample with the bytes [`av1_sample`] gives.
#[derive(Default)]
pub(crate) struct Av1Units {
    /// OBUs of the unit being assembled.
    pending: Vec<u8>,
    /// `pending` holds its shown frame.
    shown: bool,
    /// `pending` started at a packet's start, in a packet the encoder marked as a key frame.
    key: bool,
    /// The unit spans more than one packet (its first frame is a hidden one).
    merged: bool,
    /// The sequence header says `reduced_still_picture_header` (every frame is shown).
    reduced: bool,
}

impl Av1Units {
    /// The samples `(data, sync)` that `packet` (the encoder's `key` flag) completes.
    pub(crate) fn push(&mut self, packet: &[u8], key: bool) -> Vec<(Vec<u8>, bool)> {
        let mut out = Vec::new();
        if !self.pending.is_empty() {
            self.merged = true;
        }
        let mut at_start = true;
        let mut i = 0;
        while let Some(&h) = packet.get(i) {
            let start = i;
            let ty = (h >> 3) & 0x0F;
            i += if h & 0x04 != 0 { 2 } else { 1 };
            let mut size = 0usize;
            if h & 0x02 != 0 {
                let mut shift = 0;
                while let Some(&b) = packet.get(i) {
                    size |= ((b & 0x7F) as usize) << shift;
                    i += 1;
                    shift += 7;
                    if b & 0x80 == 0 || shift > 56 {
                        break;
                    }
                }
            } else {
                size = packet.len().saturating_sub(i);
            }
            let payload = packet.get(i).copied().unwrap_or(0);
            let end = i.saturating_add(size).min(packet.len());
            i = end;
            if ty == 2 {
                continue; // temporal delimiter
            }
            // A sequence header or a frame after the shown frame begins the next unit.
            if self.shown && matches!(ty, 1 | 3 | 6) {
                out.push(self.take());
                at_start = false;
            }
            if self.pending.is_empty() {
                self.key = key && at_start;
            }
            if let Some(obu) = packet.get(start..end) {
                self.pending.extend_from_slice(obu);
            }
            match ty {
                // seq_profile (3), still_picture (1), reduced_still_picture_header (1).
                // Bit 3 (0x08); 0x04 is timing_info_present_flag.
                1 => self.reduced = payload & 0x08 != 0,
                // show_existing_frame (1); else frame_type (2), show_frame (1).
                3 | 6 => self.shown |= self.reduced || payload & 0x80 != 0 || payload & 0x10 != 0,
                _ => {}
            }
        }
        if self.shown {
            out.push(self.take());
        }
        out
    }

    fn take(&mut self) -> (Vec<u8>, bool) {
        let sync = self.key && !self.merged;
        self.shown = false;
        self.key = false;
        self.merged = false;
        (std::mem::take(&mut self.pending), sync)
    }
}

/// The sequence header OBU in an AV1 temporal unit.
pub(crate) fn av1_sequence_header(tu: &[u8]) -> Option<Vec<u8>> {
    let mut i = 0;
    while let Some(&h) = tu.get(i) {
        let start = i;
        i += if h & 0x04 != 0 { 2 } else { 1 };
        let mut size = 0usize;
        let mut shift = 0;
        while let Some(&b) = tu.get(i) {
            size |= ((b & 0x7F) as usize) << shift;
            i += 1;
            shift += 7;
            if b & 0x80 == 0 || shift > 56 {
                break;
            }
        }
        let end = (i + size).min(tu.len());
        if (h >> 3) & 0x0F == 1 {
            return tu.get(start..end).map(<[u8]>::to_vec);
        }
        i = end;
    }
    None
}

/// NVENC rate control for an output module.
pub(crate) fn rate(format: OutputFormat, om: &OutputModule) -> (u32, u32, Option<u8>) {
    let kbps = om.bitrate_kbps.max(100);
    // Saturating (a hand-edited project or template can hold any bitrate).
    let peak = u32::try_from(u64::from(kbps) * 3 / 2).unwrap_or(u32::MAX);
    if format == OutputFormat::H264 {
        // As the software H.264 path: VBR with a 1.5× peak.
        return (kbps, peak, None);
    }
    match om.codec.rate_control {
        RateControlMode::Bitrate => (kbps, peak, None),
        // The software encoders' QP for this quality; NVENC's AV1 scale runs to 63.
        RateControlMode::Quality => {
            let qp = om.codec.hevc_qp();
            (0, 0, Some(if format == OutputFormat::Av1 { (qp as u32 * 63 / 51) as u8 } else { qp }))
        }
    }
}

#[cfg(windows)]
mod imp {
    use craft_media::isobmff::{AvcConfig, CodecConfig, FourCc, SampleEntry};
    use effectcraft_nvcodec as nv;
    use effectcraft_project::render_queue::{OutputFormat, OutputModule};
    use effectcraft_time::FrameRate;

    use crate::encode::{Packet, VideoEncoder};
    use crate::pixels::Pixels;
    use crate::{ExportError, Result};

    pub(crate) struct Nvenc {
        enc: nv::Encoder,
        format: OutputFormat,
        w: u32,
        h: u32,
        ten_bit: bool,
        rate: FrameRate,
        /// Output packets so far (decode order).
        out: u64,
        /// Reorder delay in frames (1 with B-frames; AV1 has none: its samples are temporal units
        /// in display order).
        delay: i64,
        av1_seq: Option<Vec<u8>>,
        /// AV1 packets into temporal units.
        av1: super::Av1Units,
    }

    impl Nvenc {
        pub(crate) fn new(format: OutputFormat, w: u32, h: u32, rate: FrameRate, om: &OutputModule) -> std::result::Result<Nvenc, String> {
            let Some(codec) = codec(format) else { return Err(format!("{} isn't an NVENC format", format.label())) };
            let ten_bit = format != OutputFormat::H264 && om.codec.profile.bit_depth() > 8;
            let (kbps, max_kbps, quality) = super::rate(format, om);
            let keyint = if format == OutputFormat::H264 { (rate.as_f64() * 2.0).round().max(1.0) as u32 } else { om.keyint(rate.as_f64()) };
            let cfg = nv::EncConfig {
                codec,
                width: w,
                height: h,
                fps_num: rate.num as u32,
                fps_den: rate.den as u32,
                ten_bit,
                rate: match quality {
                    Some(q) => nv::Rate::Quality(q),
                    None => nv::Rate::Vbr { kbps, max_kbps },
                },
                keyint,
                bframes: if keyint > 2 { 2 } else { 0 },
                // Off until the user decides.
                multi_pass: super::multi_pass(),
            };
            let enc = nv::Encoder::new(cfg).map_err(|e| e.0)?;
            log_card_once();
            let delay = if enc.config().bframes > 0 && format != OutputFormat::Av1 { 1 } else { 0 };
            Ok(Nvenc { enc, format, w, h, ten_bit, rate, out: 0, delay, av1_seq: None, av1: super::Av1Units::default() })
        }

        /// Hollistic: H.264 for a recording (`crate::record`): no B-frames, so every packet
        /// is one frame in order and the writer can give it any duration.
        pub(crate) fn new_recording(w: u32, h: u32, rate: FrameRate, kbps: u32) -> std::result::Result<Nvenc, String> {
            let kbps = kbps.max(100);
            let cfg = nv::EncConfig {
                codec: nv::EncCodec::H264,
                width: w,
                height: h,
                fps_num: rate.num as u32,
                fps_den: rate.den as u32,
                ten_bit: false,
                rate: nv::Rate::Vbr { kbps, max_kbps: kbps.saturating_mul(3) / 2 },
                keyint: (rate.as_f64() * 2.0).round().max(1.0) as u32,
                bframes: 0,
                multi_pass: false,
            };
            let enc = nv::Encoder::new(cfg).map_err(|e| e.0)?;
            log_card_once();
            Ok(Nvenc { enc, format: OutputFormat::H264, w, h, ten_bit: false, rate, out: 0, delay: 0, av1_seq: None, av1: super::Av1Units::default() })
        }

        fn packets(&mut self, ps: Vec<nv::EncPacket>) -> Vec<Packet> {
            let dur = self.rate.den;
            let mut out = Vec::with_capacity(ps.len());
            for p in ps {
                if self.format == OutputFormat::Av1 {
                    if self.av1_seq.is_none() {
                        self.av1_seq = super::av1_sequence_header(&p.data);
                    }
                    // One sample per temporal unit, never a composition offset.
                    out.extend(self.av1.push(&p.data, p.key).into_iter().map(|(data, key)| Packet { data, key, cto: 0 }));
                    continue;
                }
                let data = super::mp4_sample(&p.data, self.format == OutputFormat::Hevc);
                // dts of the k-th packet is k − delay frames; pts is the submitted frame.
                let cto = (p.pts as i64 + self.delay - self.out as i64).max(0) * dur;
                self.out += 1;
                out.push(Packet { data, key: p.key, cto: cto.min(i32::MAX as i64) as i32 });
            }
            out
        }
    }

    /// The NVENC codec of `format` (`None`: not an NVENC format).
    pub(crate) fn codec(format: OutputFormat) -> Option<nv::EncCodec> {
        match format {
            OutputFormat::H264 => Some(nv::EncCodec::H264),
            OutputFormat::Hevc => Some(nv::EncCodec::Hevc),
            OutputFormat::Av1 => Some(nv::EncCodec::Av1),
            _ => None,
        }
    }

    /// The first encoder this process opens logs the card NVENC uses (once, not per
    /// export), so `effectcraft.log` shows which GPU encoded and by which rule it was chosen.
    fn log_card_once() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| log::info!("{}", nv::describe_card("NVENC")));
    }

    fn enc_err(e: nv::Error) -> ExportError {
        ExportError::Encode(format!("{}{e}", super::ERR_PREFIX)) // Automatic restarts on it
    }

    impl VideoEncoder for Nvenc {
        fn sample_entry(&self) -> SampleEntry {
            let header = self.enc.sequence_header();
            match self.format {
                OutputFormat::Hevc => SampleEntry::hevc(super::hevc_config(header, if self.ten_bit { 10 } else { 8 }), self.w as u16, self.h as u16),
                OutputFormat::Av1 => {
                    let seq = self.av1_seq.clone().or_else(|| super::av1_sequence_header(header)).unwrap_or_default();
                    SampleEntry::video(FourCc(*b"av01"), CodecConfig::Av1(super::av1_config(&seq, self.ten_bit)), self.w as u16, self.h as u16)
                }
                _ => {
                    let nals = super::annexb_nals(header);
                    let of = |t: u8| -> Vec<Vec<u8>> { nals.iter().filter(|n| n.first().map(|b| b & 0x1F) == Some(t)).map(|n| n.to_vec()).collect() };
                    let mut cfg = AvcConfig::new(of(7), of(8), 4);
                    if matches!(cfg.profile, 100 | 110 | 122 | 144) {
                        // High-profile extension: 4:2:0, 8-bit, no SPS extensions.
                        cfg.ext = vec![0xFD, 0xF8, 0xF8, 0x00];
                    }
                    SampleEntry::avc(cfg, self.w as u16, self.h as u16)
                }
            }
        }
        fn encode(&mut self, px: &Pixels, index: u64) -> Result<Vec<Packet>> {
            let (w, h) = (self.w as usize, self.h as usize);
            // Straight into the encoder's (page-locked) picture, in parallel; P010
            // from 16-bit frames.
            let ok = match px {
                // Converted on a frame worker.
                Pixels::SemiPlanar(pic) => {
                    let staging = self.enc.staging();
                    staging.len() == pic.len() && {
                        staging.copy_from_slice(pic);
                        true
                    }
                }
                Pixels::Yuv420 { .. } => return Err(ExportError::Encode("NVENC: expected RGBA pixels".into())),
                Pixels::Rgba16(deep) if self.ten_bit => super::rgba16_to_p010(deep, w, h, self.enc.staging()),
                Pixels::Rgba16(_) => return Err(ExportError::Encode("NVENC: expected 8-bit pixels".into())),
                Pixels::Rgba8(rgba) => super::rgba_to_nv12(rgba, w, h, self.ten_bit, self.enc.staging()),
            };
            if !ok {
                let n = px.as_rgba8().map_or_else(|| px.as_rgba16().map_or(0, <[u16]>::len), <[u8]>::len);
                return Err(ExportError::Encode(format!("NVENC: a {n} sample frame isn't {w}×{h} RGBA")));
            }
            let ps = self.enc.encode_staged(index).map_err(enc_err)?;
            Ok(self.packets(ps))
        }
        fn flush(&mut self) -> Result<Vec<Packet>> {
            let ps = self.enc.flush().map_err(enc_err)?;
            Ok(self.packets(ps))
        }
        fn media_start(&self) -> Option<i64> {
            (self.delay > 0).then_some(self.rate.den * self.delay)
        }
        fn wants_deep(&self) -> bool {
            self.ten_bit
        }
        fn convert(&self) -> Option<crate::encode::Convert> {
            Some(crate::encode::Convert::SemiPlanar { ten_bit: self.ten_bit })
        }
        // Hollistic: H.264 and HEVC sessions start with an IDR picture and give the same
        // sequence header for the same settings (`crate::resume`); AV1's temporal units aren't.
        fn resumable(&self) -> bool {
            matches!(self.format, OutputFormat::H264 | OutputFormat::Hevc)
        }
        fn resume_at(&mut self, written: u64) {
            self.out = written;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With AV1 on the deny list (`EFFECTCRAFT_NVCODEC_DENY=av1`, what a Turing
    /// card's NVENC reports) an AV1 export's note says the GPU has no AV1 encoder; H.264 / HEVC
    /// and an unknown list keep NVENC; a failed session keeps its own note.
    #[cfg(windows)]
    #[test]
    fn a_gpu_without_av1_says_so_in_the_note() {
        use effectcraft_nvcodec::{EncCodec, deny_names};
        let left: Vec<EncCodec> = EncCodec::ALL.into_iter().filter(|c| !deny_names("av1", c.name())).collect();
        let av1 = imp::codec(OutputFormat::Av1).and_then(|c| Unavailable::missing(c, Some(&left)));
        assert_eq!(av1.map(|u| u.note()).as_deref(), Some("this GPU's NVENC has no AV1 encoder; used the software encoder"));
        assert_eq!(Unavailable::missing(EncCodec::Hevc, Some(&left)), None);
        assert_eq!(Unavailable::missing(EncCodec::Av1, None), None);
        assert_eq!(imp::codec(OutputFormat::ProRes), None);
        assert_eq!(Unavailable::Failed("x".into()).note(), "NVENC unavailable (x); used the software encoder");
    }

    #[test]
    fn annexb_splits_and_mp4_sample_drops_parameter_sets() {
        let s = [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 1, 0x65, 9, 8, 0];
        let nals = annexb_nals(&s);
        assert_eq!(nals, vec![&[0x67, 1, 2][..], &[0x68, 3][..], &[0x65, 9, 8][..]]);
        assert_eq!(mp4_sample(&s, false), vec![0, 0, 0, 3, 0x65, 9, 8]);
    }

    #[test]
    fn av1_sample_drops_temporal_delimiter() {
        // TD (type 2, size 0), sequence header (type 1, size 2), frame (type 6, size 1).
        let tu = [0x12, 0x00, 0x0A, 0x02, 0xAA, 0xBB, 0x32, 0x01, 0xCC];
        assert_eq!(av1_sample(&tu), vec![0x0A, 0x02, 0xAA, 0xBB, 0x32, 0x01, 0xCC]);
        assert_eq!(av1_sequence_header(&tu), Some(vec![0x0A, 0x02, 0xAA, 0xBB]));
    }

    /// AV1 OBUs for the scripted packets below: a temporal delimiter, a sequence
    /// header, a key frame, a shown and a hidden inter frame (`OBU_FRAME`), a show-existing
    /// frame header.
    const TD: [u8; 2] = [0x12, 0x00];
    const SEQ: [u8; 4] = [0x0A, 0x02, 0x00, 0xAA];
    const KEY: [u8; 4] = [0x32, 0x02, 0x10, 0x01];
    const SHOWN: [u8; 4] = [0x32, 0x02, 0x30, 0x02];
    const HIDDEN: [u8; 4] = [0x32, 0x02, 0x20, 0x03];
    const EXISTING: [u8; 3] = [0x1A, 0x01, 0x80];

    fn pkt(obus: &[&[u8]]) -> Vec<u8> {
        obus.concat()
    }

    /// Review 4 S-28: AV1 packets become one sample per shown frame. Without
    /// hidden frames every packet is its own sample with the bytes it had before; a hidden frame
    /// joins the next shown frame's sample (in its packet or the next one, which is then no sync
    /// sample); a packet with two shown frames becomes two samples. Nothing is lost.
    #[test]
    fn av1_packets_become_one_sample_per_shown_frame() {
        let mut u = Av1Units::default();
        let (p0, p1) = (pkt(&[&TD, &SEQ, &KEY]), pkt(&[&TD, &SHOWN]));
        assert_eq!(u.push(&p0, true), vec![(av1_sample(&p0), true)]);
        assert_eq!(u.push(&p1, false), vec![(av1_sample(&p1), false)]);

        // What NVENC gives (`native/nvcodec` test `av1_b_frames_come_as_one_shown_frame_per_packet`).
        let mut u = Av1Units::default();
        assert_eq!(u.push(&p0, true).len(), 1);
        assert_eq!(u.push(&pkt(&[&TD, &HIDDEN, &SHOWN]), false), vec![(pkt(&[&HIDDEN, &SHOWN]), false)]);
        assert_eq!(u.push(&pkt(&[&TD, &EXISTING]), false), vec![(EXISTING.to_vec(), false)]);

        // A hidden frame in a packet of its own waits for the next shown frame.
        let mut u = Av1Units::default();
        assert!(u.push(&pkt(&[&TD, &SEQ, &HIDDEN]), true).is_empty());
        assert_eq!(u.push(&pkt(&[&TD, &SHOWN]), false), vec![(pkt(&[&SEQ, &HIDDEN, &SHOWN]), false)]);
        assert!(u.push(&pkt(&[&TD, &HIDDEN]), true).is_empty());
        assert_eq!(u.push(&pkt(&[&TD, &KEY]), true), vec![(pkt(&[&HIDDEN, &KEY]), false)], "a unit started by a hidden frame isn't a sync sample");

        // Two shown frames in one packet: two samples, only the first can be a sync sample.
        let mut u = Av1Units::default();
        assert_eq!(u.push(&pkt(&[&TD, &KEY, &EXISTING]), true), vec![(KEY.to_vec(), true), (EXISTING.to_vec(), false)]);
        assert_eq!(u.push(&pkt(&[&TD, &SHOWN, &SEQ, &KEY]), false), vec![(SHOWN.to_vec(), false), (pkt(&[&SEQ, &KEY]), false)]);
    }

    /// The sequence header's reduced_still_picture_header is its fifth bit
    /// (0x08). A header with timing info (0x04, `timing_info_present_flag`) is not a reduced
    /// one: its hidden frames still join the next shown frame's sample (it read 0x04, which split
    /// every hidden frame into a sample of its own: one sample too many per hidden frame).
    #[test]
    fn av1_timing_info_is_not_a_reduced_still_picture_header() {
        const SEQ_TIMING: [u8; 4] = [0x0A, 0x02, 0x04, 0xAA];
        let mut u = Av1Units::default();
        assert_eq!(u.push(&pkt(&[&TD, &SEQ_TIMING, &KEY]), true).len(), 1);
        assert_eq!(u.push(&pkt(&[&TD, &HIDDEN, &SHOWN]), false), vec![(pkt(&[&HIDDEN, &SHOWN]), false)]);
        // A reduced still picture header (still_picture and reduced bits): every frame is shown,
        // whatever its header's first bits read as.
        const SEQ_REDUCED: [u8; 4] = [0x0A, 0x02, 0x18, 0x00];
        const BARE: [u8; 4] = [0x32, 0x02, 0x00, 0x05];
        let mut u = Av1Units::default();
        assert_eq!(u.push(&pkt(&[&TD, &SEQ_REDUCED, &BARE]), true), vec![(pkt(&[&SEQ_REDUCED, &BARE]), true)]);
        assert_eq!(u.push(&pkt(&[&TD, &BARE]), false), vec![(BARE.to_vec(), false)]);
    }

    /// The peak bitrate of a huge bitrate (only a hand-edited file holds one)
    /// saturates instead of overflowing.
    #[test]
    fn rate_control_of_extreme_bitrates() {
        let mut om = OutputModule { bitrate_kbps: u32::MAX, ..Default::default() };
        assert_eq!(rate(OutputFormat::H264, &om), (u32::MAX, u32::MAX, None));
        om.bitrate_kbps = 0;
        assert_eq!(rate(OutputFormat::H264, &om), (100, 150, None));
    }

    /// The NV12 / P010 picture as the encoder built it before: the software converters' planes,
    /// interleaved row by row (zero where nothing was written).
    fn nv12_before(rgba: &[u8], w: usize, h: usize, ten_bit: bool) -> Vec<u8> {
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let bytes = if ten_bit { 2 } else { 1 };
        let row = w * bytes;
        let mut out = vec![0u8; row * (h + ch)];
        let (ys, uvs) = out.split_at_mut(row * h);
        if ten_bit {
            let (mut y, mut u, mut v) = (vec![], vec![], vec![]);
            crate::hevc_av1::rgba_to_yuv420_bits(rgba, w, h, 10, &mut y, &mut u, &mut v);
            for (o, &s) in ys.as_chunks_mut::<2>().0.iter_mut().zip(y.iter()) {
                *o = (s << 6).to_le_bytes();
            }
            for (r, out) in uvs.chunks_exact_mut(row).enumerate() {
                for (k, quad) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let ([a0, a1], [b0, b1]) = ((u[r * cw + k] << 6).to_le_bytes(), (v[r * cw + k] << 6).to_le_bytes());
                    *quad = [a0, a1, b0, b1];
                }
            }
        } else {
            let (mut y, mut u, mut v) = (vec![], vec![], vec![]);
            crate::encode::rgba_to_yuv420(rgba, w, h, &mut y, &mut u, &mut v);
            ys.copy_from_slice(&y);
            for (r, out) in uvs.chunks_exact_mut(row).enumerate() {
                for (k, pair) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    *pair = [u[r * cw + k], v[r * cw + k]];
                }
            }
        }
        out
    }

    /// The NVENC picture made in one parallel pass has the bytes the planar converters
    /// and the encoder's interleave made (so the encoded movie doesn't change), 8 and 10-bit.
    #[test]
    fn nv12_in_one_pass_matches_the_planes_interleaved() {
        for (w, h) in [(2usize, 2usize), (64, 36), (6, 10), (1920, 1080)] {
            let rgba: Vec<u8> = (0..w * h * 4).map(|i| (i.wrapping_mul(2_654_435_761) >> 7) as u8).collect();
            for ten_bit in [false, true] {
                let want = nv12_before(&rgba, w, h, ten_bit);
                let mut got = vec![0xAB; want.len()];
                assert!(rgba_to_nv12(&rgba, w, h, ten_bit, &mut got));
                assert!(got == want, "{w}x{h} ten_bit {ten_bit}");
            }
        }
        assert!(!rgba_to_nv12(&[0; 16], 4, 4, false, &mut [0; 24]), "short RGBA");
        assert!(!rgba_to_nv12(&[0; 64], 4, 4, false, &mut [0; 23]), "wrong picture size");
    }

    /// P010 from 16-bit frames holds the software Main10 converter's samples
    /// (`rgba16_to_yuv420_bits`) interleaved, and a 1024-step ramp keeps more than 256 luma codes.
    /// A pure function: runs without a GPU.
    #[test]
    fn p010_from_16_bit_matches_the_software_planes() {
        for (w, h) in [(2usize, 2usize), (64, 36), (6, 10), (1024, 4)] {
            let rgba: Vec<u16> = (0..w * h * 4).map(|i| (i.wrapping_mul(2_654_435_761) >> 5) as u16).collect();
            let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
            let (mut y, mut u, mut v) = (vec![], vec![], vec![]);
            crate::pixels::rgba16_to_yuv420_bits(&rgba, w, h, 10, &mut y, &mut u, &mut v);
            let mut want = vec![0u8; w * 2 * (h + ch)];
            let (ys, uvs) = want.split_at_mut(w * 2 * h);
            for (o, &s) in ys.as_chunks_mut::<2>().0.iter_mut().zip(y.iter()) {
                *o = (s << 6).to_le_bytes();
            }
            for (r, out) in uvs.chunks_exact_mut(w * 2).enumerate() {
                for (k, quad) in out.as_chunks_mut::<4>().0.iter_mut().enumerate().take(cw) {
                    let ([a0, a1], [b0, b1]) = ((u[r * cw + k] << 6).to_le_bytes(), (v[r * cw + k] << 6).to_le_bytes());
                    *quad = [a0, a1, b0, b1];
                }
            }
            let mut got = vec![0xAB; want.len()];
            assert!(rgba16_to_p010(&rgba, w, h, &mut got));
            assert!(got == want, "{w}x{h}");
        }
        let (w, h) = (1024usize, 2usize);
        let ramp: Vec<u16> = (0..w * h)
            .flat_map(|i| {
                let g = ((i % w) * 65535 / (w - 1)) as u16;
                [g, g, g, 65535]
            })
            .collect();
        let mut out = vec![0u8; w * 2 * (h + 1)];
        assert!(rgba16_to_p010(&ramp, w, h, &mut out));
        let codes: std::collections::BTreeSet<u16> = out[..w * 2 * h].as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b) >> 6).collect();
        assert!(codes.len() > 800, "{} luma codes from a 1024-step ramp", codes.len());
        assert!(!rgba16_to_p010(&[0; 16], 4, 4, &mut [0; 48]), "short RGBA");
        assert!(!rgba16_to_p010(&[0; 64], 4, 4, &mut [0; 47]), "wrong picture size");
    }

    /// `cargo test --release -p effectcraft-export --lib bench_nv12 -- --ignored --nocapture`
    #[test]
    #[ignore = "needs an NVIDIA GPU with NVENC/NVDEC, slow"]
    fn bench_nv12_1080p() {
        let (w, h) = (1920usize, 1080usize);
        let rgba: Vec<u8> = (0..w * h * 4).map(|i| (i.wrapping_mul(2_654_435_761) >> 7) as u8).collect();
        for ten_bit in [false, true] {
            for _ in 0..2 {
                // Before: planes into kept buffers, then the encoder's serial interleave into its
                // kept staging (cleared first).
                let (mut y, mut u, mut v, mut y16, mut u16, mut v16) = (vec![], vec![], vec![], vec![], vec![], vec![]);
                let mut staging: Vec<u8> = Vec::new();
                let t = std::time::Instant::now();
                for _ in 0..20 {
                    let row = w * if ten_bit { 2 } else { 1 };
                    staging.clear();
                    staging.resize(row * (h + h / 2), 0);
                    let (ys, uvs) = staging.split_at_mut(row * h);
                    if ten_bit {
                        crate::hevc_av1::rgba_to_yuv420_bits(&rgba, w, h, 10, &mut y16, &mut u16, &mut v16);
                        for (o, &s) in ys.as_chunks_mut::<2>().0.iter_mut().zip(y16.iter()) {
                            *o = (s << 6).to_le_bytes();
                        }
                        for (r, out) in uvs.chunks_exact_mut(row).enumerate() {
                            for (k, quad) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                                let ([a0, a1], [b0, b1]) = ((u16[r * w / 2 + k] << 6).to_le_bytes(), (v16[r * w / 2 + k] << 6).to_le_bytes());
                                *quad = [a0, a1, b0, b1];
                            }
                        }
                    } else {
                        crate::encode::rgba_to_yuv420(&rgba, w, h, &mut y, &mut u, &mut v);
                        ys.copy_from_slice(&y);
                        for (r, out) in uvs.chunks_exact_mut(row).enumerate() {
                            for (k, pair) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                                *pair = [u[r * w / 2 + k], v[r * w / 2 + k]];
                            }
                        }
                    }
                    std::hint::black_box(&staging);
                }
                let before = t.elapsed() / 20;
                let mut out = vec![0u8; w * if ten_bit { 2 } else { 1 } * (h + h / 2)];
                let t = std::time::Instant::now();
                for _ in 0..20 {
                    rgba_to_nv12(&rgba, w, h, ten_bit, &mut out);
                }
                eprintln!("ten_bit {ten_bit}: planes + interleave {before:?}, one pass {:?}", t.elapsed() / 20);
            }
        }
    }

    #[test]
    fn rbsp_removes_emulation_prevention() {
        assert_eq!(rbsp(&[0, 0, 3, 1, 0, 0, 3, 0], 16), vec![0, 0, 1, 0, 0, 0]);
    }
}
