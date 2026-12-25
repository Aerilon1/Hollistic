//! Movie export: H.264 (`craft_video::h264`), HEVC (`craft_video::hevc`) and AV1 (`craft_video::av1`)
//! → MP4 (+ AAC), ProRes and uncompressed `raw ` → MOV (+ PCM), muxed by
//! craft-media's ISO BMFF / QuickTime writer.

use std::io::Write;

use craft_media::isobmff::{Brand, CodecConfig, ColorInfo, FieldInfo, FourCc, Mp4Writer, PcmConfig, SampleEntry, TrackConfig, WriteSample, WriterOptions};
use effectcraft_project::render_queue::{AudioFormat, Channels, FieldRender, OutputFormat, ProResProfile, ResizeQuality};
use effectcraft_project::{Comp, ProjectSettings};
use effectcraft_time::{FrameRate, Tick};
use rayon::prelude::*;

use crate::pixels::Pixels;
use crate::timings::Stage;
use crate::{Cx, ExportError, Report, Result, State, batch_size, wants_audio};

fn enc(e: impl std::fmt::Display) -> ExportError {
    ExportError::Encode(e.to_string())
}
fn mux_err(e: impl std::fmt::Display) -> ExportError {
    ExportError::Io(e.to_string())
}

/// What a render's frames are, as ITU-T H.273 code points, for the `colr` box and the encoders'
/// own colour description. The matrix is BT.709, the one every encoder here converts with
/// (`rgba_to_yuv420`, `rgba_to_yuv_10` and `rgba_to_yuv420_bits` all use the 0.2126/0.7152/0.0722
/// luma). Primaries and transfer follow the render path (`Pipe::output`): only a working space
/// converts to the output space, so unmanaged frames pass through. sRGB output keeps transfer 1
/// rather than 13, and an alpha matte is not in the output space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Codes {
    pub(crate) primaries: u8,
    pub(crate) transfer: u8,
    pub(crate) matrix: u8,
}

pub(crate) fn output_codes(settings: &ProjectSettings, channels: Channels) -> Codes {
    use effectcraft_project::ColorSpace as Space;
    let output = settings.working_space.and(settings.output_space).filter(|_| channels != Channels::Alpha);
    let (primaries, transfer) = match output {
        None | Some(Space::Srgb | Space::Rec709) => (1, 1),
        Some(Space::Rec2020) => (9, 1),
        Some(Space::DisplayP3) => (12, 13),
        Some(Space::Rec2100Pq) => (9, 16),
        Some(Space::Rec2100Hlg) => (9, 18),
        // H.273 has no code for the ACES primaries: unspecified, in linear light.
        Some(Space::AcesCg | Space::Aces2065) => (2, 8),
    };
    Codes { primaries, transfer, matrix: 1 }
}

/// Tag a video [`SampleEntry`] with the limited-range (16–235 luma, as every encoder here
/// writes) `colr` (nclx) box for `c`. Without it a re-import falls back to the
/// container's resolution-based `default_matrix` — BT.601 below 1024×577 — and shifts the
/// colours (pure red came back as [232,0,1]).
pub(crate) fn tag_nclx_limited(entry: &mut SampleEntry, c: Codes) {
    if let Some(v) = entry.video.as_mut() {
        v.color = Some(ColorInfo::Nclx { primaries: c.primaries.into(), transfer: c.transfer.into(), matrix: c.matrix.into(), full_range: false });
    }
}

pub(crate) struct Packet {
    pub(crate) data: Vec<u8>,
    pub(crate) key: bool,
    /// pts − dts in the track timescale.
    pub(crate) cto: i32,
}

/// The accelerator's 4:2:0 planes of a `w`×`h` frame, packed Y then U then V
/// ([`Cx::h264_frames`]), as the software H.264 encoder's frame.
/// The fork's frames are [`Pixels`]; upstream's `Pixels` / `Yuv420` types are
/// not used, its packed planes become [`Pixels::Yuv420`].
fn packed_yuv420(planes: Vec<u8>, w: u32, h: u32) -> Pixels {
    let (w, h) = (w as usize, h as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let mut y = planes;
    let mut u = y.split_off(w.saturating_mul(h).min(y.len()));
    let v = u.split_off(cw.saturating_mul(ch).min(u.len()));
    Pixels::Yuv420 { y, u, v }
}

pub(crate) trait VideoEncoder: Send {
    fn sample_entry(&self) -> SampleEntry;
    // 8 or 16-bit RGBA (`wants_deep`), not always 8-bit; or the frame
    // already in the encoder's own picture (`convert`, upstream's accelerator planes too).
    fn encode(&mut self, px: &Pixels, index: u64) -> Result<Vec<Packet>>;
    fn flush(&mut self) -> Result<Vec<Packet>>;
    /// The encoder keeps more than 8 bits: the writers hand it 16-bit frames.
    fn wants_deep(&self) -> bool {
        false
    }
    /// Edit-list media start (B-frame delay) in the track timescale.
    fn media_start(&self) -> Option<i64> {
        None
    }
    /// The colour conversion the frame workers may make for this encoder, so
    /// the export thread only encodes (`None`: the encoder converts).
    fn convert(&self) -> Option<Convert> {
        None
    }
    /// Hollistic: a new session of this encoder can take over its stream mid-way
    /// ([`crate::resume`]): it starts with an IDR picture and the same sequence header (NVENC
    /// H.264 and HEVC).
    fn resumable(&self) -> bool {
        false
    }
    /// Hollistic: the stream so far holds `written` samples: the next packet is sample
    /// `written` (its composition offsets count from there).
    fn resume_at(&mut self, written: u64) {
        let _ = written;
    }
}

/// Whether the frame workers make the encoders' colour conversion
/// ([`set_worker_conversion`]).
static WORKER_CONVERSION: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The frame workers convert each frame into the encoder's own picture (4:2:0
/// planes for software H.264, NV12 / P010 for NVENC) instead of the export thread, which then
/// only encodes; off, the encoder converts as before. Process-wide; both give the same files
/// (tests and benches compare them).
#[doc(hidden)]
pub fn set_worker_conversion(on: bool) {
    WORKER_CONVERSION.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// An encoder's colour conversion, made on a frame worker ([`Convert::apply`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Convert {
    /// BT.709 limited 8-bit 4:2:0 planes ([`rgba_to_yuv420`]).
    Yuv420,
    /// NVENC's host picture: NV12, or P010 when `ten_bit` (`nvenc::rgba_to_nv12` / `rgba16_to_p010`).
    SemiPlanar { ten_bit: bool },
}

impl Convert {
    /// `px` (a `w` x `h` frame) in the encoder's layout: the very bytes the encoder would make
    /// from it. A frame the conversion doesn't take (another sample type, a wrong size) stays as
    /// it is, so the encoder sees and reports it as before.
    pub(crate) fn apply(self, px: Pixels, w: u32, h: u32) -> Pixels {
        let (w, h) = (w as usize, h as usize);
        // Hollistic: the host picture is allocated fallibly; without its memory the frame stays as
        // it is and the encode's pre-flight (`Cx::encode_room`) fails the job with the reason.
        let semi = |ten_bit: bool| effectcraft_raster::try_filled(w * if ten_bit { 2 } else { 1 } * (h + h.div_ceil(2)), 0u8);
        match (self, &px) {
            (Convert::Yuv420, Pixels::Rgba8(rgba)) if w > 0 && rgba.len() >= w * h * 4 && effectcraft_raster::can_reserve((w * h * 2) as u64) => {
                let (mut y, mut u, mut v) = (vec![], vec![], vec![]);
                rgba_to_yuv420(rgba, w, h, &mut y, &mut u, &mut v);
                Pixels::Yuv420 { y, u, v }
            }
            (Convert::SemiPlanar { ten_bit }, Pixels::Rgba8(rgba)) => {
                let done = semi(ten_bit).and_then(|mut out| crate::nvenc::rgba_to_nv12(rgba, w, h, ten_bit, &mut out).then_some(out));
                done.map_or(px, Pixels::SemiPlanar)
            }
            (Convert::SemiPlanar { ten_bit: true }, Pixels::Rgba16(deep)) => {
                let done = semi(true).and_then(|mut out| crate::nvenc::rgba16_to_p010(deep, w, h, &mut out).then_some(out));
                done.map_or(px, Pixels::SemiPlanar)
            }
            _ => px,
        }
    }
}

// ---------------------------------------------------------------- H.264

struct H264 {
    enc: craft_video::h264::Encoder,
    w: u32,
    h: u32,
    rate: FrameRate,
    codes: Codes,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

impl H264 {
    fn new(w: u32, h: u32, rate: FrameRate, kbps: u32, codes: Codes) -> Result<H264> {
        let mut cfg = craft_video::h264::EncoderConfig::new(w, h, rate.num as u32, rate.den as u32);
        cfg.format = craft_video::h264::PacketFormat::LengthPrefixed;
        cfg.aud = false;
        cfg.keyint = (rate.as_f64() * 2.0).round().max(1.0) as u32;
        let kbps = kbps.max(100);
        cfg.rate = craft_video::h264::RateControl::Vbr { target_kbps: kbps, max_kbps: kbps * 3 / 2 };
        cfg.color = craft_video::h264::ColorConfig { primaries: codes.primaries, transfer: codes.transfer, matrix: codes.matrix, full_range: false };
        let enc = craft_video::h264::Encoder::new(cfg).map_err(enc)?;
        Ok(H264 { enc, w, h, rate, codes, y: vec![], u: vec![], v: vec![] })
    }
    fn packets(&self, ps: Vec<craft_video::h264::Packet>) -> Vec<Packet> {
        ps.into_iter().map(|p| Packet { data: p.data, key: p.keyframe, cto: (p.pts - p.dts) as i32 }).collect()
    }
}

impl VideoEncoder for H264 {
    fn sample_entry(&self) -> SampleEntry {
        let cfg = craft_media::isobmff::AvcConfig::parse(&self.enc.avcc()).unwrap_or_else(|_| {
            let (sps, pps) = self.enc.sps_pps();
            craft_media::isobmff::AvcConfig::new(vec![sps], vec![pps], 4)
        });
        let mut entry = SampleEntry::avc(cfg, self.w as u16, self.h as u16);
        tag_nclx_limited(&mut entry, self.codes);
        entry
    }
    fn encode(&mut self, px: &Pixels, index: u64) -> Result<Vec<Packet>> {
        // Planes the frame workers (or the accelerator) made, else converted here.
        let (y, u, v) = match px {
            Pixels::Yuv420 { y, u, v } => (y, u, v),
            _ => {
                let rgba = px.eight()?;
                rgba_to_yuv420(rgba, self.w as usize, self.h as usize, &mut self.y, &mut self.u, &mut self.v);
                (&self.y, &self.u, &self.v)
            }
        };
        let cw = (self.w as usize).div_ceil(2);
        let frame = craft_video::h264::YuvFrame { y, u, v, y_stride: self.w as usize, uv_stride: cw };
        let ps = self.enc.try_encode(&frame, index as i64 * self.rate.den).map_err(enc)?;
        Ok(self.packets(ps))
    }
    fn convert(&self) -> Option<Convert> {
        Some(Convert::Yuv420)
    }
    fn flush(&mut self) -> Result<Vec<Packet>> {
        let ps = self.enc.flush();
        Ok(self.packets(ps))
    }
    fn media_start(&self) -> Option<i64> {
        (self.enc.delay() > 0).then_some(self.rate.den)
    }
}

pub(crate) use effectcraft_raster::yuv::rgba_to_yuv420;

/// Mark a QuickTime sample entry when its rows still represent two fields. An odd top crop or
/// padding swaps the field at the first stored row because the frames are woven before Crop.
fn tag_fields(entry: &mut SampleEntry, fields: FieldRender, top: i32) {
    let upper = match fields {
        FieldRender::Off => return,
        FieldRender::UpperFirst => true,
        FieldRender::LowerFirst => false,
    };
    let upper = upper != (top % 2 != 0);
    if let CodecConfig::Unknown { raw, .. } = &mut entry.codec {
        // Apple TN2162: rows stored woven in spatial order use detail 9 when the first row's
        // field is earlier and 14 when it is later. The raw sample entry is written verbatim.
        let detail = if upper { 9 } else { 14 };
        raw.extend_from_slice(&[0, 0, 0, 10, b'f', b'i', b'e', b'l', 2, detail]);
    } else if let Some(v) = entry.video.as_mut() {
        // Preserve the ProRes container convention. This does not change the codec's scan mode.
        v.field_info = Some(FieldInfo { fields: 2, detail: if upper { 1 } else { 6 } });
    }
}

// ---------------------------------------------------------------- ProRes

struct ProRes {
    enc: craft_video::prores::Encoder,
    profile: craft_video::prores::Profile,
    w: u32,
    h: u32,
    alpha: bool,
    colr: ColorInfo,
    frame: Option<craft_video::prores::Frame>,
}

/// The `colr` atom of a ProRes render ([`output_codes`]). MOV uses QuickTime's `nclc`, which has
/// no range flag; ProRes frames are limited range.
fn prores_colr(c: Codes) -> ColorInfo {
    ColorInfo::Nclc { primaries: c.primaries.into(), transfer: c.transfer.into(), matrix: c.matrix.into() }
}

fn prores_profile(p: ProResProfile) -> craft_video::prores::Profile {
    use craft_video::prores::Profile;
    match p {
        ProResProfile::Proxy => Profile::Proxy,
        ProResProfile::Lt => Profile::Lt,
        ProResProfile::Standard => Profile::Standard,
        ProResProfile::Hq => Profile::Hq,
        ProResProfile::P4444 => Profile::P4444,
        ProResProfile::P4444Xq => Profile::P4444Xq,
    }
}

impl ProRes {
    fn new(w: u32, h: u32, profile: ProResProfile, channels: Channels, colr: ColorInfo) -> ProRes {
        // Alpha needs a 4444 flavour.
        let profile = if channels == Channels::Rgba && !profile.is_4444() { ProResProfile::P4444 } else { profile };
        let profile = prores_profile(profile);
        let alpha = channels == Channels::Rgba;
        let mut cfg = craft_video::prores::EncoderConfig::new(profile, w, h);
        cfg.encode_alpha = alpha;
        // The frame header carries the same H.273 codes as the `colr` atom, so readers that trust
        // either one agree.
        if let ColorInfo::Nclc { primaries, transfer, matrix } = colr {
            let code = |c| u8::try_from(c).unwrap_or(2);
            cfg.color = craft_video::prores::ColorInfo { primaries: code(primaries), transfer: code(transfer), matrix: code(matrix) };
        }
        ProRes { enc: craft_video::prores::Encoder::with_config(cfg), profile, w, h, alpha, colr, frame: None }
    }
    fn is_444(&self) -> bool {
        matches!(self.profile, craft_video::prores::Profile::P4444 | craft_video::prores::Profile::P4444Xq)
    }
}

impl VideoEncoder for ProRes {
    fn sample_entry(&self) -> SampleEntry {
        let mut entry = SampleEntry::prores(FourCc(self.profile.fourcc()), self.w as u16, self.h as u16);
        if let Some(v) = entry.video.as_mut() {
            v.color = Some(self.colr.clone());
        }
        entry
    }
    fn encode(&mut self, px: &Pixels, _index: u64) -> Result<Vec<Packet>> {
        let (w, h, full, alpha) = (self.w as usize, self.h as usize, self.is_444(), self.alpha);
        let chroma = if full { craft_video::prores::ChromaFormat::Yuv444 } else { craft_video::prores::ChromaFormat::Yuv422 };
        let fr = match self.frame.as_mut() {
            Some(f) => f,
            None => self.frame.insert(craft_video::prores::Frame::new(self.w, self.h, chroma, 10, alpha).map_err(enc)?),
        };
        // 16-bit frames convert straight to the 10-bit samples.
        if let Some(deep) = px.as_rgba16() {
            crate::pixels::rgba16_to_yuv_10(deep, w, h, full, &mut fr.y, &mut fr.cb, &mut fr.cr);
            if let Some(a) = fr.alpha.as_mut() {
                a.par_iter_mut().zip(deep.as_chunks::<4>().0.par_iter()).for_each(|(d, s)| {
                    *d = crate::pixels::alpha16_to_10(s[3]);
                });
            }
            let data = self.enc.encode(fr).map_err(enc)?;
            return Ok(vec![Packet { data, key: true, cto: 0 }]);
        }
        let rgba = px.eight()?;
        rgba_to_yuv_10(rgba, w, h, full, &mut fr.y, &mut fr.cb, &mut fr.cr);
        if let Some(a) = fr.alpha.as_mut() {
            a.par_iter_mut().zip(rgba.as_chunks::<4>().0.par_iter()).for_each(|(d, s)| {
                *d = ((s[3] as u32 * 1023 + 127) / 255) as u16;
            });
        }
        let data = self.enc.encode(fr).map_err(enc)?;
        Ok(vec![Packet { data, key: true, cto: 0 }])
    }
    fn flush(&mut self) -> Result<Vec<Packet>> {
        Ok(vec![])
    }
    /// ProRes is always 10-bit.
    fn wants_deep(&self) -> bool {
        true
    }
}

/// BT.709 limited-range 10-bit 4:2:2 (horizontal chroma average) or 4:4:4 from RGBA8.
pub(crate) fn rgba_to_yuv_10(rgba: &[u8], w: usize, h: usize, full_chroma: bool, y: &mut [u16], cb: &mut [u16], cr: &mut [u16]) {
    let cw = if full_chroma { w } else { w.div_ceil(2) };
    debug_assert!(y.len() >= w * h && rgba.len() >= w * h * 4);
    let yuv = |s: &[u8; 4]| {
        let (r, g, b) =
            (effectcraft_raster::yuv::UNIT8[s[0] as usize], effectcraft_raster::yuv::UNIT8[s[1] as usize], effectcraft_raster::yuv::UNIT8[s[2] as usize]);
        let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        (effectcraft_raster::yuv::round_pos(64.0 + 876.0 * l).clamp(4.0, 1019.0) as u16, (b - l) / 1.8556, (r - l) / 1.5748)
    };
    y.par_chunks_mut(w).zip(cb.par_chunks_mut(cw).zip(cr.par_chunks_mut(cw))).enumerate().for_each(|(row, (yr, (cbr, crr)))| {
        let src = &rgba[row * w * 4..(row + 1) * w * 4];
        let px = src.as_chunks::<4>().0;
        let out_c = cw.min(cbr.len()).min(crr.len());
        if full_chroma {
            for ((s, yo), (cbo, cro)) in px.iter().zip(yr.iter_mut()).zip(cbr[..out_c].iter_mut().zip(crr[..out_c].iter_mut())) {
                let (yy, u, v) = yuv(s);
                *yo = yy;
                *cbo = effectcraft_raster::yuv::round_pos(512.0 + 896.0 * u).clamp(4.0, 1019.0) as u16;
                *cro = effectcraft_raster::yuv::round_pos(512.0 + 896.0 * v).clamp(4.0, 1019.0) as u16;
            }
        } else {
            for cx in 0..out_c {
                let a = cx * 2;
                let (Some(sa), Some(ya)) = (px.get(a), yr.get_mut(a)) else { break };
                let (yy0, u0, v0) = yuv(sa);
                *ya = yy0;
                let (u1, v1) = if let (Some(sb), Some(yb)) = (px.get(a + 1), yr.get_mut(a + 1)) {
                    let (yy1, u1, v1) = yuv(sb);
                    *yb = yy1;
                    (u1, v1)
                } else {
                    (u0, v0)
                };
                cbr[cx] = effectcraft_raster::yuv::round_pos(512.0 + 896.0 * ((u0 + u1) * 0.5)).clamp(4.0, 1019.0) as u16;
                crr[cx] = effectcraft_raster::yuv::round_pos(512.0 + 896.0 * ((v0 + v1) * 0.5)).clamp(4.0, 1019.0) as u16;
            }
        }
    });
}

// ---------------------------------------------------------------- audio

enum Audio {
    Aac(Box<craft_audio::aac::Encoder>),
    Pcm,
}

fn deinterleave(buf: &[f32], channels: usize) -> Vec<Vec<f32>> {
    (0..channels).map(|c| buf.chunks_exact(channels).map(|p| p[c]).collect()).collect()
}

/// The comp's audio over `n` samples from `start`, interleaved with the module's channel count
/// (mono = the average of left and right).
pub(crate) fn mix(cx: &Cx, start: effectcraft_time::Tick, n: usize, sr: u32) -> Vec<f32> {
    // The loudness normaliser, when the export has one.
    if let Some(out) = crate::loudness::pull(cx, start, n, sr) {
        return out;
    }
    raw_mix(cx, start, n, sr)
}

/// [`mix`] without the loudness normaliser.
pub(crate) fn raw_mix(cx: &Cx, start: effectcraft_time::Tick, n: usize, sr: u32) -> Vec<f32> {
    // Through the decode watch (failed audio reads are noted).
    let _strict = effectcraft_render::audio::processed_audio::strict(); // A miss stops the export
    // Through the job's chunk cache (effects without per-block pre-roll).
    let st = effectcraft_render::audio::mix_comp_cached(&cx.project, &cx.watch, cx.expr, cx.comp, start, n, sr, &cx.audio_chunks);
    if cx.output.audio_channels == 1 { st.as_chunks::<2>().0.iter().map(|p| (p[0] + p[1]) * 0.5).collect() } else { st }
}

/// Hollistic: how long the sound of an AAC export fades out at its very end (seconds). A hard
/// stop on loud, limited sound makes the encoder's last frame ring: speech limited to −1.5 dBTP
/// decoded at +3.5 dBTP in its last two milliseconds. The fade also takes away the click.
pub(crate) const END_FADE_SECONDS: f64 = 0.01;

/// Fade `buf` (interleaved `channels`, its first frame at sample index `first`) out over the
/// [`END_FADE_SECONDS`] before sample index `end` (raised cosine; silence from `end` on).
pub(crate) fn fade_out_end(buf: &mut [f32], channels: usize, first: i64, end: i64, rate: u32) {
    let len = ((END_FADE_SECONDS * f64::from(rate)).round() as i64).max(1);
    let from = end.saturating_sub(len);
    for (k, frame) in buf.chunks_exact_mut(channels.max(1)).enumerate() {
        let i = first.saturating_add(k as i64);
        if i < from {
            continue;
        }
        let g = if i >= end { 0.0 } else { 0.5 - 0.5 * (std::f64::consts::PI * (end - i) as f64 / len as f64).cos() };
        for v in frame {
            *v = (f64::from(*v) * g) as f32;
        }
    }
}

/// PCM bytes of samples in `fmt` (little or big endian).
pub(crate) fn pcm_bytes(buf: &[f32], fmt: AudioFormat, big_endian: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(buf.len() * 4);
    for &s in buf {
        let s = s.clamp(-1.0, 1.0);
        match fmt {
            AudioFormat::S16 => {
                let v = (s * 32767.0).round() as i16;
                out.extend_from_slice(&if big_endian { v.to_be_bytes() } else { v.to_le_bytes() });
            }
            AudioFormat::S24 => {
                let v = (s * 8_388_607.0).round() as i32;
                let b = v.to_le_bytes();
                if big_endian {
                    out.extend_from_slice(&[b[2], b[1], b[0]]);
                } else {
                    out.extend_from_slice(&b[..3]);
                }
            }
            AudioFormat::F32 => out.extend_from_slice(&if big_endian { s.to_be_bytes() } else { s.to_le_bytes() }),
        }
    }
    out
}

// ---------------------------------------------------------------- the movie

type Writer<'f, 's> = Mp4Writer<&'f mut crate::out::Out<'s>>;

/// The container [`movie`] writes a format in: MOV for ProRes and Uncompressed
/// (with PCM sound), MP4 otherwise (with AAC).
fn brand_of(fmt: OutputFormat) -> Brand {
    if matches!(fmt, OutputFormat::ProRes | OutputFormat::Uncompressed) { Brand::Mov } else { Brand::Mp4 }
}

/// [`movie`]'s sound track layout: the sample rate (8–192 kHz) and channels (1 or 2).
pub(crate) fn audio_layout(om: &effectcraft_project::render_queue::OutputModule) -> (u32, u32) {
    // The rule the Render Queue's processed-audio prepare uses too.
    (effectcraft_render::audio::processed_audio::written_audio_rate(om), if om.audio_channels == 1 { 1 } else { 2 })
}

/// The AAC bitrate (bit/s) [`movie`] encodes at: 160 kbit/s per channel.
fn aac_bitrate(chans: u32) -> u32 {
    160_000 * chans
}

/// [`movie`]'s PCM sample format: bits per sample and whether float.
fn pcm_bits(f: AudioFormat) -> (u16, bool) {
    match f {
        AudioFormat::S16 => (16, false),
        AudioFormat::S24 => (24, false),
        AudioFormat::F32 => (32, true),
    }
}

/// The bits per second of the sound track [`movie`] writes for `om` (when it
/// writes one): AAC's set rate in MP4, the PCM rate in MOV.
pub(crate) fn audio_bitrate(om: &effectcraft_project::render_queue::OutputModule) -> f64 {
    let (sr, chans) = audio_layout(om);
    match brand_of(om.format) {
        Brand::Mp4 => f64::from(aac_bitrate(chans)),
        _ => f64::from(sr) * f64::from(chans) * f64::from(pcm_bits(om.audio_format).0),
    }
}

pub(crate) async fn movie(job: &Cx<'_>, comp: &Comp, w: u32, h: u32, st: &mut State<'_>) -> Result<Report> {
    // Automatic restarts the movie on the software encoder when NVENC fails
    // mid-export (a shared render's module can't rewind its feed: it exports again on its own,
    // `fanout::module`); an explicit NVIDIA NVENC choice reports the error.
    let failed = crate::nvenc::take_failure();
    let restart = failed.is_none() && job.output.encoder == effectcraft_project::render_queue::VideoEncoder::Auto;
    let done = st.done;
    let written = job.written_count();
    match movie_with(job, comp, w, h, st, failed).await {
        Err(e) if restart && matches!(job.fan, crate::fanout::Role::Alone) => {
            let Some(why) = crate::nvenc::mid_export_failure(&e) else { return Err(e) };
            log::warn!(target: "effectcraft_export", "NVENC failed mid-export ({why}); restarting on the software encoder");
            st.done = done;
            // The failed attempt's partial movie goes before the restart places it again.
            job.discard_written_since(written);
            crate::loudness::rewind(job);
            movie_with(job, comp, w, h, st, Some(why)).await
        }
        r => r,
    }
}

/// [`movie`]; `failed`: NVENC failed in an earlier attempt (why), so Automatic encodes in software.
async fn movie_with(job: &Cx<'_>, comp: &Comp, w: u32, h: u32, st: &mut State<'_>, failed: Option<String>) -> Result<Report> {
    let rate = job.settings.rate(comp);
    let fmt = job.output.format;
    let channels = match job.output.channels {
        Channels::Rgba if !matches!(fmt, OutputFormat::ProRes | OutputFormat::Uncompressed) => Channels::Rgb,
        c => c,
    };
    // Auto bitrate resolved once for the written size and rate; every encoder below
    // (software H.264 / HEVC / AV1, NVENC) reads the module's `bitrate_kbps`.
    let resolved = job.output.with_effective_bitrate(w, h, rate.as_f64());
    let om = &resolved;
    let codes = output_codes(&job.project.settings, channels);
    // Output Module ▸ Encoder ▸ NVIDIA NVENC, or software when the GPU can't.
    // Automatic tries NVENC the same way and says what it chose.
    let auto = job.output.encoder == effectcraft_project::render_queue::VideoEncoder::Auto;
    let restarted = failed.is_some();
    let tries_nvenc = (auto || job.output.encoder == effectcraft_project::render_queue::VideoEncoder::Nvenc)
        && effectcraft_project::render_queue::VideoEncoder::applies_to(fmt);
    let nvenc = if tries_nvenc {
        // After a mid-export failure: software, and the note says why.
        let opened = match failed {
            Some(why) => Err(crate::nvenc::Unavailable::Failed(format!("failed mid-export: {why}"))),
            None => crate::nvenc::open(fmt, w, h, rate, om),
        };
        match opened {
            Ok(e) => {
                if auto {
                    job.info("Encoder: Automatic -> NVENC".into());
                }
                Some(e)
            }
            Err(why) if auto => {
                job.info(format!("Encoder: Automatic -> software: {}", why.note()));
                None
            }
            Err(why) => {
                job.note(why.note()); // a GPU without the codec's encoder says so
                None
            }
        }
    } else {
        None
    };
    let mut venc: Box<dyn VideoEncoder> = match fmt {
        _ if nvenc.is_some() => nvenc.ok_or_else(|| ExportError::Encode("NVENC".into()))?,
        OutputFormat::H264 => Box::new(H264::new(w, h, rate, om.bitrate_kbps, codes)?),
        OutputFormat::Hevc => Box::new(crate::hevc_av1::Hevc::new(w, h, rate, om, codes)?),
        OutputFormat::Av1 => Box::new(crate::hevc_av1::Av1::new(w, h, rate, om, codes)?),
        OutputFormat::Uncompressed => Box::new(crate::uncompressed::Raw::new(w, h, channels == Channels::Rgba)?),
        _ => Box::new(ProRes::new(w, h, job.output.prores_profile, if channels == Channels::Alpha { Channels::Rgb } else { channels }, prores_colr(codes))),
    };
    // tests: the chosen encoder fails as NVENC does mid-export (not on a restart).
    if tries_nvenc && !restarted {
        venc = crate::nvenc::with_test_failure(venc);
    }
    let brand = brand_of(fmt); // shared with `audio_bitrate`
    // 16-bit frames for the encoders that keep more than 8 bits.
    let deep = venc.wants_deep();
    // The encoder's colour conversion on the frame workers too.
    let convert = venc.convert().filter(|_| WORKER_CONVERSION.load(std::sync::atomic::Ordering::Relaxed));
    let render = |_: u64, img: &effectcraft_raster::Image| -> Pixels {
        let px = job.pixels_deep(img, comp, channels, w, h, deep);
        match convert {
            Some(c) => c.apply(px, w, h),
            None => px,
        }
    };
    // H.264 frames the accelerator can convert itself come back as planes (12 MB instead of
    // 133 MB of RGBA f32 read back at 4K); everything else renders and converts as before.
    // Deferred readbacks (a browser worker) keep their pass-based path: no blocking there.
    // Those exports render in upstream's batches, each encoded beside the next
    // one's render; every other export streams (`Cx::stream`).
    let gpu_fmt = match venc.convert() {
        Some(Convert::Yuv420) => Some(crate::pipeline::GpuYuv::Yuv420),
        Some(Convert::SemiPlanar { ten_bit: false }) => Some(crate::pipeline::GpuYuv::Nv12),
        Some(Convert::SemiPlanar { ten_bit: true }) => Some(crate::pipeline::GpuYuv::P010),
        None => None,
    };
    let gpu_yuv = gpu_fmt.is_some_and(|f| channels == Channels::Rgb && job.takes_gpu_yuv(comp, w, h, f));
    let batch = batch_size();
    let batch_frames = async |ks: Vec<u64>| -> Vec<Pixels> {
        let Some(f) = gpu_fmt else { return Vec::new() };
        job.gpu_yuv_frames(
            comp,
            ks,
            w,
            h,
            f,
            |p| match f {
                crate::pipeline::GpuYuv::Yuv420 => packed_yuv420(p, w, h),
                crate::pipeline::GpuYuv::Nv12 | crate::pipeline::GpuYuv::P010 => Pixels::SemiPlanar(p),
            },
            |k, img| render(k, &img),
        )
    };
    let beside = crate::pipeline::Beside::shared();
    let total = st.total;
    let base = st.done; // Hollistic: the progress count at the movie's start (a resume rewinds it)

    // Encode the first frames before creating tracks: encoders finalise their config on frame 1.
    let (first_end, pending, mut ready) = if gpu_yuv {
        // Each batch encodes while the next one renders.
        let first_end = batch.min(total);
        let first: Vec<Pixels> = batch_frames((0..first_end).collect()).await;
        let next_end = (first_end + batch).min(total);
        let (pending, ready) = job
            .beside(beside, batch_frames((first_end..next_end).collect()), || -> Result<Vec<Packet>> {
                let _t = job.time(Stage::Encode);
                let mut pending = Vec::new();
                for (k, px) in first.iter().enumerate() {
                    pending.extend(venc.encode(px, k as u64)?);
                }
                Ok(pending)
            })
            .await?;
        (first_end, pending?, ready)
    } else {
        // The frames stream in order (Cx::stream). Frame 0 renders and encodes on
        // its own first. Hollistic: with the compositor still to choose, the first frames are as
        // many as `Cx::probe` times both compositors on: frame 0 alone settled every NVENC export
        // on the GPU unmeasured ("too few pending frames"), at a third of the CPU's speed on a
        // plain timeline.
        // On a big card the GPU stays unmeasured, as before (`inflight::probes_streamed`).
        let first_end = if job.choice().is_none() && job.probes_streamed() { total.min(crate::pipeline::PROBE_PREFIX as u64) } else { total.min(1) };
        let mut pending = Vec::new();
        job.stream_deep(comp, &(0..first_end).collect::<Vec<u64>>(), deep, &render, |k, px| {
            let _t = job.time(Stage::Encode);
            job.encode_room(k, Cx::pixel_bytes(&px))?; // Hollistic
            pending.extend(venc.encode(&px, k)?);
            Ok(())
        })
        .await?;
        (first_end, pending, Vec::new())
    };

    let path = job.place(job.path, 1);
    let mut file = job.create(&path)?;
    let sr = job.output.audio_sample_rate.clamp(8_000, 192_000);
    let (span_start, span_end) = job.settings.span(comp);
    let mut cursor = span_start.to_units_floor(i64::from(sr));
    let samples = span_end.to_units_floor(i64::from(sr)) - cursor;
    let with_audio = wants_audio(job) && (brand != Brand::Mp4 || samples > 0);
    let mut opts = WriterOptions::new(brand);
    if brand == Brand::Mp4 && with_audio {
        // A common clock keeps both sample and frame boundaries exact. If an unusual
        // rate overflows the movie timescale, still give AAC one tick per sample.
        let ratio = FrameRate::new(rate.num, i64::from(sr));
        opts.movie_timescale = u32::try_from(ratio.num).ok().and_then(|n| sr.checked_mul(n)).unwrap_or(sr);
    }
    let movie_ts = opts.movie_timescale.max(1) as i128;
    let mut mux: Writer = Mp4Writer::new(&mut file, opts).map_err(mux_err)?;
    let mut entry = venc.sample_entry();
    // The `colr` tags on every MP4 track, NVENC's too (its encoder doesn't add them).
    if brand == Brand::Mp4 && entry.video.as_ref().is_some_and(|v| v.color.is_none()) {
        tag_nclx_limited(&mut entry, codes);
    }
    // Hollistic: what a new NVENC session must match to carry on the stream (`resume`).
    let raw_entry = venc.sample_entry();
    if brand == Brand::Mov && job.settings.field_render != FieldRender::Off {
        let (fw, fh) = job.settings.output_size(comp);
        let (top, left, bottom, right) = job.output.crop.edges(fw, fh, job.settings.effective_scale(comp));
        let cropped_width = (fw as i32 - left - right).max(1) as u32;
        let cropped_height = (fh as i32 - top - bottom).max(1) as u32;
        // Resize works on the woven frame. Changing its height mixes the fields. Low quality
        // also halves both axes as a prefilter at mean scale < 0.5 (sqrt of the scale product),
        // even at unchanged height when the new width is less than a quarter of the old one.
        let mixes_rows = h != cropped_height || (job.output.resize.quality == ResizeQuality::Low && w * 4 < cropped_width);
        if !mixes_rows {
            tag_fields(&mut entry, job.settings.field_render, top);
        }
    }
    let mut vcfg = TrackConfig::new(entry, rate.num as u32);
    if let Some(start) = venc.media_start() {
        // An explicit edit: the convenience `media_start` edit would subtract the B-frame delay
        // from the media duration and drop the last frame.
        let frames_ts = st.total as i128 * rate.den as i128;
        let seg = (frames_ts * movie_ts + rate.num as i128 / 2) / rate.num as i128;
        vcfg.edits = vec![craft_media::isobmff::Edit { segment_duration: seg as u64, media_time: start, media_rate: 0x10000 }];
    }
    // Hollistic: whole groups of pictures only, so a broken NVENC session can be followed by a new
    // one from the open group's key frame (streamed exports; a shared render's feed can't rewind).
    let mut hold = crate::resume::GopHold::new(venc.resumable() && matches!(job.fan, crate::fanout::Role::Alone), venc.media_start(), rate.den);
    let vt = mux.add_track(vcfg).map_err(mux_err)?;
    let (_, chans) = audio_layout(job.output); // shared with `audio_bitrate`
    let afmt = job.output.audio_format;
    let mut audio = None;
    if with_audio {
        let (a, entry, start) = if brand == Brand::Mp4 {
            let e = craft_audio::aac::Encoder::new(craft_audio::aac::EncoderConfig::cbr(sr, chans as usize, aac_bitrate(chans))).map_err(enc)?;
            let entry = SampleEntry::aac(e.audio_specific_config(), chans, sr);
            let priming = e.priming_samples() as i64;
            (Audio::Aac(Box::new(e)), entry, Some(priming))
        } else {
            let (bits, float) = pcm_bits(afmt);
            let pcm = PcmConfig { bits, float, big_endian: false, signed: true, channels: chans, sample_rate: sr as f64 };
            (Audio::Pcm, SampleEntry::pcm(pcm), None)
        };
        let mut c = TrackConfig::new(entry, sr);
        if let Some(priming) = start {
            // Keep full AAC packets but present only the mixed range after encoder priming.
            // A start-only edit would also play the final packet's padding.
            let segment_duration = samples as u64 * (movie_ts as u64 / u64::from(sr));
            c.edits = vec![craft_media::isobmff::Edit { segment_duration, media_time: priming, media_rate: 0x10000 }];
        }
        let at = mux.add_track(c).map_err(mux_err)?;
        audio = Some((a, at));
    }

    let write_video = |mux: &mut Writer, ps: Vec<Packet>| -> Result<()> {
        let _t = job.time(Stage::Mux);
        for p in ps {
            mux.write_sample(vt, WriteSample { data: &p.data, duration: rate.den as u32, composition_offset: p.cto, is_sync: p.key }).map_err(mux_err)?;
        }
        Ok(())
    };
    let span_end_units = span_end.to_units_floor(sr as i64);
    let mut write_audio_until = |mux: &mut Writer, until: Tick, cursor: &mut i64| -> Result<()> {
        let Some((a, at)) = audio.as_mut() else { return Ok(()) };
        let end = until.to_units_floor(sr as i64);
        if end <= *cursor {
            return Ok(());
        }
        let n = (end - *cursor) as usize;
        let start = crate::webm::block_start(*cursor, sr); // The one G3 helper
        let mut buf = {
            let _t = job.time(Stage::AudioMix);
            mix(job, start, n, sr)
        };
        let first = *cursor;
        *cursor = end;
        match a {
            Audio::Aac(e) => {
                fade_out_end(&mut buf, chans as usize, first, span_end_units, sr); // Hollistic
                let aus = {
                    let _t = job.time(Stage::AudioEncode);
                    let planar = deinterleave(&buf, chans as usize);
                    let refs: Vec<&[f32]> = planar.iter().map(Vec::as_slice).collect();
                    e.encode(&refs)
                };
                let _t = job.time(Stage::Mux);
                for au in aus {
                    mux.write_sample(*at, WriteSample { data: &au, duration: 1024, composition_offset: 0, is_sync: true }).map_err(mux_err)?;
                }
            }
            Audio::Pcm => {
                let pcm = {
                    let _t = job.time(Stage::AudioEncode);
                    pcm_bytes(&buf, afmt, false)
                };
                let _t = job.time(Stage::Mux);
                mux.write_sample(*at, WriteSample { data: &pcm, duration: n as u32, composition_offset: 0, is_sync: true }).map_err(mux_err)?;
            }
        }
        Ok(())
    };
    let frame_end_time = |k: u64| -> Tick { if k >= total { span_end } else { job.settings.frame_time(comp, k) } };
    write_video(&mut mux, hold.push(pending))?;
    write_audio_until(&mut mux, frame_end_time(first_end), &mut cursor)?;
    st.advance(first_end)?;
    if gpu_yuv {
        let mut i = first_end;
        while i < total {
            let end = (i + batch).min(total);
            let next_end = (end + batch).min(total);
            let frames = std::mem::take(&mut ready);
            let mut encoded = 0u64;
            let (done, next) = job
                .beside(beside, batch_frames((end..next_end).collect()), || -> Result<()> {
                    for (k, px) in frames.iter().enumerate() {
                        let ps = {
                            let _t = job.time(Stage::Encode);
                            venc.encode(px, i + k as u64)?
                        };
                        write_video(&mut mux, hold.push(ps))?;
                        encoded += 1;
                    }
                    write_audio_until(&mut mux, frame_end_time(end), &mut cursor)
                })
                .await?;
            st.advance(encoded)?;
            if let Err(e) = done {
                let Some(why) = crate::nvenc::mid_export_failure(&e) else { return Err(e) };
                let open = || crate::nvenc::reopen(fmt, w, h, rate, om);
                let Some(at) = crate::resume::reopen(&mut hold, &mut venc, &raw_entry, open) else { return Err(e) };
                let lost = st.done.saturating_sub(base + at);
                job.info(format!("NVENC failed mid-export ({why}); a new NVENC session carried on from frame {at} ({lost} frame(s) rendered again)"));
                st.done = base + at;
                i = at;
                ready = batch_frames((i..(i + batch).min(total)).collect()).await;
                continue;
            }
            ready = next;
            i = end;
        }
    } else {
        // Every other frame: encoded, muxed and followed by its audio as soon as it
        // is its turn (Cx::stream), one frame of progress each.
        let mut from = first_end;
        loop {
            let rest: Vec<u64> = (from..total).collect();
            let streamed = job
                .stream_deep(comp, &rest, deep, &render, |k, px| {
                    let ps = {
                        let _t = job.time(Stage::Encode);
                        job.encode_room(k, Cx::pixel_bytes(&px))?; // Hollistic
                        venc.encode(&px, k)?
                    };
                    write_video(&mut mux, hold.push(ps))?;
                    write_audio_until(&mut mux, frame_end_time(k + 1), &mut cursor)?;
                    st.advance(1)
                })
                .await;
            let Err(e) = streamed else { break };
            // Hollistic: NVENC failed: carry on from the open group's key frame on a new session
            // (`resume`); otherwise the error goes up (Automatic restarts the movie in software).
            let Some(why) = crate::nvenc::mid_export_failure(&e) else { return Err(e) };
            let open = || crate::nvenc::reopen(fmt, w, h, rate, om);
            let Some(at) = crate::resume::reopen(&mut hold, &mut venc, &raw_entry, open) else { return Err(e) };
            let lost = st.done.saturating_sub(base + at);
            job.info(format!("NVENC failed mid-export ({why}); a new NVENC session carried on from frame {at} ({lost} frame(s) rendered again)"));
            st.done = base + at;
            from = at;
        }
    }
    let flushed = {
        let _t = job.time(Stage::Encode);
        venc.flush()?
    };
    let mut flushed = hold.push(flushed);
    flushed.extend(hold.finish());
    write_video(&mut mux, flushed)?;
    write_audio_until(&mut mux, span_end, &mut cursor)?;
    if let Some((Audio::Aac(e), at)) = audio.as_mut() {
        for au in e.flush() {
            mux.write_sample(*at, WriteSample { data: &au, duration: 1024, composition_offset: 0, is_sync: true }).map_err(mux_err)?;
        }
    }
    let out = mux.finish().map_err(mux_err)?;
    out.flush().map_err(mux_err)?;
    // The markers as chapters (a file the patch can't use stays as written).
    let chapters = crate::chapters::list(comp, job.output.chapters, span_start, span_end);
    if let Err(why) = crate::chapters::attach(&mut file, &chapters) {
        job.note(format!("chapters not written: {why}"));
    }
    let bytes = file.finish()?;
    Ok(Report { path, frames: 0, width: w, height: h, seconds: 0.0, bytes, audio: with_audio, log: None, overflow: vec![], timings: None, notes: vec![] })
}

#[cfg(test)]
mod tests {
    use effectcraft_raster::yuv::{UNIT8, round_pos};

    use super::*;

    /// The conversion as first written (per-pixel division and `f32::round`).
    fn yuv420_reference(rgba: &[u8], w: usize, h: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let (mut y, mut u, mut v) = (vec![0u8; w * h], vec![0u8; cw * ch], vec![0u8; cw * ch]);
        for cy in 0..ch {
            let mut acc = vec![(0f32, 0f32, 0f32); cw];
            for row in cy * 2..(cy * 2 + 2).min(h) {
                for x in 0..w {
                    let s = &rgba[(row * w + x) * 4..];
                    let (r, g, b) = (s[0] as f32 / 255.0, s[1] as f32 / 255.0, s[2] as f32 / 255.0);
                    let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    y[row * w + x] = (16.0 + 219.0 * l).round().clamp(1.0, 254.0) as u8;
                    let a = &mut acc[x / 2];
                    a.0 += (b - l) / 1.8556;
                    a.1 += (r - l) / 1.5748;
                    a.2 += 1.0;
                }
            }
            for (cx, a) in acc.iter().enumerate() {
                u[cy * cw + cx] = (128.0 + 224.0 * a.0 / a.2).round().clamp(1.0, 254.0) as u8;
                v[cy * cw + cx] = (128.0 + 224.0 * a.1 / a.2).round().clamp(1.0, 254.0) as u8;
            }
        }
        (y, u, v)
    }

    /// H1: the end fade touches only the last [`END_FADE_SECONDS`] before the end, falls
    /// smoothly to silence, and gives the same samples for any block split.
    #[test]
    fn the_end_fade_is_short_smooth_and_split_proof() {
        let sr = 48_000u32;
        let frames = 4_800usize;
        let src: Vec<f32> = (0..frames).flat_map(|_| [0.8f32, -0.5]).collect();
        let mut whole = src.clone();
        fade_out_end(&mut whole, 2, 1_000, 1_000 + frames as i64, sr);
        let len = (END_FADE_SECONDS * f64::from(sr)) as usize;
        assert_eq!(len, 480);
        assert_eq!(whole[..(frames - len) * 2], src[..(frames - len) * 2]);
        let gains: Vec<f32> = whole.as_chunks::<2>().0.iter().map(|p| p[0] / 0.8).collect();
        assert!(gains[frames - len..].windows(2).all(|w| w[1] <= w[0]), "falls monotonically");
        assert!(gains[frames - 1] < 1e-4 && (gains[frames - len] - 1.0).abs() < 1e-4);
        // In blocks of 333 frames: the same samples.
        let mut split = src.clone();
        for (k, block) in split.chunks_mut(333 * 2).enumerate() {
            fade_out_end(block, 2, 1_000 + (k * 333) as i64, 1_000 + frames as i64, sr);
        }
        assert_eq!(split, whole);
        // Sound past the end (a last block that overruns) is silent; mono works too.
        let mut over = vec![0.5f32; 100];
        fade_out_end(&mut over, 1, 0, 50, sr);
        assert!(over[50..].iter().all(|v| *v == 0.0) && over[..50].iter().all(|v| *v < 0.5));
    }

    #[test]
    fn round_pos_is_round() {
        for i in 0..2_000_000u32 {
            let v = i as f32 * 0.000_25;
            assert_eq!(round_pos(v).to_bits(), v.round().to_bits(), "{v}");
            let n = f32::from_bits(v.to_bits().wrapping_sub(1)).max(0.0);
            assert_eq!(round_pos(n).to_bits(), n.round().to_bits(), "{n}");
        }
        for k in 0..1024u32 {
            for v in [k as f32 + 0.5, f32::from_bits((k as f32 + 0.5).to_bits() - 1), f32::from_bits((k as f32 + 0.5).to_bits() + 1)] {
                assert_eq!(round_pos(v), v.round(), "{v}");
            }
        }
        for (i, u) in UNIT8.iter().enumerate() {
            assert_eq!(u.to_bits(), (i as f32 / 255.0).to_bits());
        }
    }

    #[test]
    fn yuv420_matches_the_reference() {
        // Every 8-bit level in every channel, odd sizes, and pseudo-random pixels.
        for (w, h) in [(1, 1), (2, 2), (3, 5), (17, 9), (64, 33)] {
            let mut rgba = vec![0u8; w * h * 4];
            let mut seed = (w * 31 + h) as u32;
            for (i, b) in rgba.iter_mut().enumerate() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *b = if i % 7 == 0 { (i / 4 % 256) as u8 } else { (seed >> 24) as u8 };
            }
            let (mut y, mut u, mut v) = (vec![], vec![], vec![]);
            rgba_to_yuv420(&rgba, w, h, &mut y, &mut u, &mut v);
            assert_eq!((y, u, v), yuv420_reference(&rgba, w, h), "{w}x{h}");
        }
        let grey: Vec<u8> = (0..=255u8).flat_map(|g| [g, g, g, 255, g, 255 - g, g / 2, 255]).collect();
        let (mut y, mut u, mut v) = (vec![], vec![], vec![]);
        rgba_to_yuv420(&grey, 512, 1, &mut y, &mut u, &mut v);
        assert_eq!((y, u, v), yuv420_reference(&grey, 512, 1));
    }

    #[test]
    fn yuv_of_primaries() {
        let rgba = [255u8, 255, 255, 255, 0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255];
        let (mut y, mut u, mut v) = (vec![], vec![], vec![]);
        rgba_to_yuv420(&rgba, 2, 2, &mut y, &mut u, &mut v);
        assert_eq!(y[0], 235);
        assert_eq!(y[1], 16);
        assert_eq!((u.len(), v.len()), (1, 1));
        let (mut y10, mut cb, mut cr) = (vec![0u16; 4], vec![0u16; 4], vec![0u16; 4]);
        rgba_to_yuv_10(&rgba, 2, 2, true, &mut y10, &mut cb, &mut cr);
        assert_eq!(y10[0], 940);
        assert_eq!(y10[1], 64);
        assert_eq!(cb[0], 512);
        assert!(cr[2] > 900, "red has high Cr: {}", cr[2]);
    }
}
