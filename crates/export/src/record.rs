//! Hollistic: movies written while they are recorded (File ▸ Record ▸ Screen… / Webcam…).
//!
//! [`MovieWriter`] takes pictures and sound as they come and streams an MP4 to disk: H.264 through
//! NVENC when the card has it, else the software encoder (`craft_video::h264`), both **without
//! B-frames**, and AAC-LC sound. Nothing is held in memory beyond the encoders' own look-ahead,
//! however long the recording.
//!
//! Frames carry their index on the recording's frame clock (`fps`). A gap in the indices (the
//! recorder dropped frames because the encoder fell behind) makes the frame before it last
//! longer: each sample's duration is only written once the next frame's index is known, which
//! works because without B-frames every packet is one frame, in order. A recording without
//! dropped frames is therefore constant frame rate.
//!
//! [`fit_size`] and [`scale_bgra`] turn a captured picture (any size, BGRA) into the movie's
//! frame: fitted inside, centred on black, even sides (H.264 4:2:0).

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use craft_media::isobmff::{Brand, Mp4Writer, SampleEntry, TrackConfig, WriteSample, WriterOptions};
use effectcraft_time::FrameRate;
use rayon::prelude::*;

use crate::encode::{Codes, Packet, VideoEncoder, rgba_to_yuv420, tag_nclx_limited};
use crate::pixels::Pixels;
use crate::{ExportError, Result};

/// Which H.264 encoder a recording uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RecordEncoder {
    /// NVENC when it opens, else software.
    #[default]
    Auto,
    Software,
}

/// What a [`MovieWriter`] writes.
#[derive(Clone, Debug)]
pub struct MovieOptions {
    /// Even, 16 … 8192.
    pub width: u32,
    pub height: u32,
    /// Frames per second of the frame clock, 1 … 120.
    pub fps: u32,
    /// Video bitrate (0: [`auto_kbps`]).
    pub kbps: u32,
    /// The sound's sample rate and channels (1 or 2); `None`: no sound track.
    pub audio: Option<(u32, u32)>,
    pub encoder: RecordEncoder,
}

/// A finished recording.
#[derive(Clone, Debug, PartialEq)]
pub struct MovieDone {
    pub path: PathBuf,
    /// Frames written (dropped ones aren't counted).
    pub frames: u64,
    /// The video's length.
    pub seconds: f64,
    pub bytes: u64,
    /// "NVENC" or "software".
    pub encoder: String,
    pub audio: bool,
}

/// A bitrate for screen and camera pictures: about 0.13 bit per pixel per frame (8 Mbit/s at
/// 1080p30), 1–60 Mbit/s.
pub fn auto_kbps(w: u32, h: u32, fps: u32) -> u32 {
    let bits = f64::from(w) * f64::from(h) * f64::from(fps.max(1)) * 0.13;
    ((bits / 1000.0) as u32).clamp(1_000, 60_000)
}

/// The movie size for a `w`×`h` source no taller than `max_h` (0: the source's size): the same
/// shape, even sides, at least 16 pixels, at most 8192 wide.
pub fn fit_size(w: u32, h: u32, max_h: u32) -> (u32, u32) {
    let (w, h) = (w.max(1), h.max(1));
    let mut s = 1.0f64;
    if max_h > 0 && h > max_h {
        s = f64::from(max_h) / f64::from(h);
    }
    if f64::from(w) * s > 8192.0 {
        s = 8192.0 / f64::from(w);
    }
    let even = |v: f64| ((v.round() as u32) & !1).clamp(16, 8192);
    (even(f64::from(w) * s), even(f64::from(h) * s))
}

/// The source pixels and weights each of `n` output pixels reads along one axis: the output
/// spans `len` source pixels (scale `k = len / n`); one bilinear sample when enlarging or keeping
/// the size, `ceil(k)` bilinear samples spread over the pixel's footprint when shrinking (an
/// average, so small text doesn't shimmer). The weights of a pixel add up to 1.
fn taps(n: usize, len: usize) -> Vec<Vec<(usize, f32)>> {
    let k = len as f64 / n.max(1) as f64;
    let samples: Vec<f64> = if k <= 1.0 {
        vec![0.0]
    } else {
        let m = (k.ceil() as usize).clamp(2, 8);
        (0..m).map(|i| -(k - 1.0) / 2.0 + i as f64 * (k - 1.0) / (m - 1) as f64).collect()
    };
    let w = 1.0 / samples.len() as f32;
    let last = len.saturating_sub(1);
    (0..n)
        .map(|o| {
            let centre = (o as f64 + 0.5) * k - 0.5;
            let mut t: Vec<(usize, f32)> = Vec::with_capacity(samples.len() * 2);
            let mut add = |i: f64, wt: f32| {
                let i = (i.max(0.0) as usize).min(last);
                match t.iter_mut().find(|(j, _)| *j == i) {
                    Some(e) => e.1 += wt,
                    None => t.push((i, wt)),
                }
            };
            for d in &samples {
                let x = centre + d;
                let x0 = x.floor();
                let a = (x - x0) as f32;
                add(x0, w * (1.0 - a));
                add(x0 + 1.0, w * a);
            }
            t.retain(|(_, wt)| *wt > 0.0);
            t
        })
        .collect()
}

/// `src` (BGRA, `sw`×`sh`, rows of `sw * 4`) fitted into a `dw`×`dh` RGBA picture, centred on
/// black, with bilinear filtering (averaged over the footprint when shrinking; separable, in
/// parallel by rows). A `src` too short for its size gives a black picture.
pub fn scale_bgra(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let (sw, sh, dw, dh) = (sw as usize, sh as usize, dw as usize, dh as usize);
    let mut out = vec![0u8; dw * dh * 4];
    for px in out.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || src.len() < sw * sh * 4 {
        return out;
    }
    if (sw, sh) == (dw, dh) {
        // The same size: only the channel order changes.
        out.par_chunks_mut(4 * 1024).zip(src.par_chunks(4 * 1024)).for_each(|(o, s)| {
            for (d, p) in o.as_chunks_mut::<4>().0.iter_mut().zip(s.as_chunks::<4>().0) {
                *d = [p[2], p[1], p[0], 255];
            }
        });
        return out;
    }
    // The fitted rectangle inside the output.
    let s = (dw as f64 / sw as f64).min(dh as f64 / sh as f64);
    let fw = ((sw as f64 * s).round() as usize).clamp(1, dw);
    let fh = ((sh as f64 * s).round() as usize).clamp(1, dh);
    let (ox, oy) = ((dw - fw) / 2, (dh - fh) / 2);
    let (tx, ty) = (taps(fw, sw), taps(fh, sh));
    let row_bytes = sw * 4;
    out.par_chunks_mut(dw * 4).enumerate().for_each(|(y, row)| {
        let Some(rows) = y.checked_sub(oy).and_then(|r| ty.get(r)) else { return };
        // The source rows this output row reads, weighted, summed into one float row.
        let mut line = vec![0.0f32; sw * 3];
        for &(sy, wy) in rows {
            let Some(srow) = src.get(sy * row_bytes..sy * row_bytes + row_bytes) else { continue };
            for (l, p) in line.as_chunks_mut::<3>().0.iter_mut().zip(srow.as_chunks::<4>().0) {
                l[0] += wy * f32::from(p[2]);
                l[1] += wy * f32::from(p[1]);
                l[2] += wy * f32::from(p[0]);
            }
        }
        for (x, cols) in tx.iter().enumerate() {
            let mut acc = [0.0f32; 3];
            for &(sx, wx) in cols {
                if let Some(l) = line.get(sx * 3..sx * 3 + 3) {
                    acc[0] += wx * l[0];
                    acc[1] += wx * l[1];
                    acc[2] += wx * l[2];
                }
            }
            if let Some(px) = row.get_mut((ox + x) * 4..(ox + x) * 4 + 4) {
                for c in 0..3 {
                    px[c] = acc[c].round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    });
    out
}

// ---------------------------------------------------------------- encoders

/// The software H.264 encoder as a recording needs it: the fastest preset, no B-frames.
struct SoftH264 {
    enc: craft_video::h264::Encoder,
    w: u32,
    h: u32,
}

impl SoftH264 {
    fn new(w: u32, h: u32, fps: u32, kbps: u32) -> Result<SoftH264> {
        let mut cfg = craft_video::h264::EncoderConfig::new(w, h, fps, 1);
        cfg.format = craft_video::h264::PacketFormat::LengthPrefixed;
        cfg.aud = false;
        cfg.bframes = 0;
        cfg.preset = craft_video::h264::Preset::Speed;
        cfg.scenecut = false;
        cfg.keyint = fps.saturating_mul(2).max(1);
        let kbps = kbps.max(100);
        cfg.rate = craft_video::h264::RateControl::Vbr { target_kbps: kbps, max_kbps: kbps.saturating_mul(3) / 2 };
        let enc = craft_video::h264::Encoder::new(cfg).map_err(|e| ExportError::Encode(e.to_string()))?;
        Ok(SoftH264 { enc, w, h })
    }
}

impl VideoEncoder for SoftH264 {
    fn sample_entry(&self) -> SampleEntry {
        let cfg = craft_media::isobmff::AvcConfig::parse(&self.enc.avcc()).unwrap_or_else(|_| {
            let (sps, pps) = self.enc.sps_pps();
            craft_media::isobmff::AvcConfig::new(vec![sps], vec![pps], 4)
        });
        SampleEntry::avc(cfg, self.w as u16, self.h as u16)
    }
    fn encode(&mut self, px: &Pixels, index: u64) -> Result<Vec<Packet>> {
        let (w, h) = (self.w as usize, self.h as usize);
        let planes;
        let (y, u, v) = match px {
            Pixels::Yuv420 { y, u, v } => (y, u, v),
            _ => {
                let (mut y, mut u, mut v) = (vec![], vec![], vec![]);
                rgba_to_yuv420(px.eight()?, w, h, &mut y, &mut u, &mut v);
                planes = (y, u, v);
                (&planes.0, &planes.1, &planes.2)
            }
        };
        let frame = craft_video::h264::YuvFrame { y, u, v, y_stride: w, uv_stride: w.div_ceil(2) };
        let ps = self.enc.try_encode(&frame, index as i64).map_err(|e| ExportError::Encode(e.to_string()))?;
        Ok(ps.into_iter().map(|p| Packet { data: p.data, key: p.keyframe, cto: 0 }).collect())
    }
    fn flush(&mut self) -> Result<Vec<Packet>> {
        Ok(self.enc.flush().into_iter().map(|p| Packet { data: p.data, key: p.keyframe, cto: 0 }).collect())
    }
    fn convert(&self) -> Option<crate::encode::Convert> {
        Some(crate::encode::Convert::Yuv420)
    }
}

// ---------------------------------------------------------------- the writer

/// The most sound held before the first picture (seconds); more is dropped.
const EARLY_AUDIO_SECONDS: u32 = 10;

struct Mux {
    mux: Mp4Writer<BufWriter<File>>,
    video: usize,
    audio: Option<usize>,
}

/// An MP4 being recorded (see the module doc).
pub struct MovieWriter {
    path: PathBuf,
    opts: MovieOptions,
    file: Option<BufWriter<File>>,
    mux: Option<Mux>,
    venc: Box<dyn VideoEncoder>,
    encoder: &'static str,
    /// Frames submitted to the encoder, in order.
    submitted: u64,
    /// Their clock indices, oldest first, until their packets come out.
    indices: VecDeque<u64>,
    /// The newest packet and its index, written once the next index is known.
    held: Option<(Packet, u64)>,
    last_index: Option<u64>,
    written: u64,
    aac: Option<Box<craft_audio::aac::Encoder>>,
    early_audio: Vec<f32>,
}

fn io(e: impl std::fmt::Display) -> ExportError {
    ExportError::Io(e.to_string())
}

impl MovieWriter {
    /// Create `path` (replacing it) and the encoders.
    pub fn create(path: &Path, opts: MovieOptions) -> Result<MovieWriter> {
        let (w, h) = (opts.width, opts.height);
        if !(16..=8192).contains(&w) || !(16..=8192).contains(&h) || !w.is_multiple_of(2) || !h.is_multiple_of(2) {
            return Err(ExportError::Unsupported(format!("a recording can't be {w}x{h} (even sides, 16 to 8192)")));
        }
        if !(1..=120).contains(&opts.fps) {
            return Err(ExportError::Unsupported(format!("a recording can't run at {} frames a second", opts.fps)));
        }
        if let Some((rate, ch)) = opts.audio
            && (!(8_000..=96_000).contains(&rate) || !(1..=2).contains(&ch))
        {
            return Err(ExportError::Unsupported(format!("sound at {rate} Hz with {ch} channels can't be recorded")));
        }
        let kbps = if opts.kbps == 0 { auto_kbps(w, h, opts.fps) } else { opts.kbps };
        let rate = FrameRate { num: i64::from(opts.fps), den: 1 };
        let nv = match opts.encoder {
            RecordEncoder::Auto => match crate::nvenc::open_recording(w, h, rate, kbps) {
                Ok(e) => Some(e),
                Err(why) => {
                    log::info!(target: "effectcraft_export", "recording: software H.264 ({why})");
                    None
                }
            },
            RecordEncoder::Software => None,
        };
        let (venc, encoder): (Box<dyn VideoEncoder>, &'static str) = match nv {
            Some(e) => (e, "NVENC"),
            None => (Box::new(SoftH264::new(w, h, opts.fps, kbps)?), "software"),
        };
        let aac = match opts.audio {
            Some((sr, ch)) => Some(Box::new(
                craft_audio::aac::Encoder::new(craft_audio::aac::EncoderConfig::cbr(sr, ch as usize, 128_000 * ch))
                    .map_err(|e| ExportError::Encode(e.to_string()))?,
            )),
            None => None,
        };
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(io)?;
        }
        let file = BufWriter::with_capacity(1 << 20, File::create(path).map_err(io)?);
        Ok(MovieWriter {
            path: path.to_path_buf(),
            opts,
            file: Some(file),
            mux: None,
            venc,
            encoder,
            submitted: 0,
            indices: VecDeque::new(),
            held: None,
            last_index: None,
            written: 0,
            aac,
            early_audio: Vec::new(),
        })
    }

    /// "NVENC" or "software".
    pub fn encoder(&self) -> &'static str {
        self.encoder
    }

    /// Frames written so far.
    pub fn frames(&self) -> u64 {
        self.written
    }

    /// The tracks, made once the encoder knows its parameter sets (after the first frame).
    fn open_mux(&mut self) -> Result<()> {
        if self.mux.is_some() {
            return Ok(());
        }
        let file = self.file.take().ok_or_else(|| io("the recording's file is gone"))?;
        let mut mux = Mp4Writer::new(file, WriterOptions::new(Brand::Mp4)).map_err(io)?;
        let mut entry = self.venc.sample_entry();
        if entry.video.as_ref().is_some_and(|v| v.color.is_none()) {
            tag_nclx_limited(&mut entry, Codes { primaries: 1, transfer: 1, matrix: 1 });
        }
        let video = mux.add_track(TrackConfig::new(entry, self.opts.fps)).map_err(io)?;
        let audio = match (&self.aac, self.opts.audio) {
            (Some(e), Some((sr, ch))) => {
                let mut c = TrackConfig::new(SampleEntry::aac(e.audio_specific_config(), ch, sr), sr);
                c.media_start = Some(e.priming_samples() as i64);
                Some(mux.add_track(c).map_err(io)?)
            }
            _ => None,
        };
        self.mux = Some(Mux { mux, video, audio });
        let early = std::mem::take(&mut self.early_audio);
        if !early.is_empty() {
            self.write_audio(&early)?;
        }
        Ok(())
    }

    fn put(&mut self, p: Packet, duration: u64) -> Result<()> {
        let m = self.mux.as_mut().ok_or_else(|| io("the recording isn't open"))?;
        let duration = u32::try_from(duration.max(1)).unwrap_or(u32::MAX);
        m.mux.write_sample(m.video, WriteSample { data: &p.data, duration, composition_offset: 0, is_sync: p.key }).map_err(io)?;
        self.written += 1;
        Ok(())
    }

    /// Packets out of the encoder: each is the oldest submitted frame; the one before it is
    /// written now that its length is known.
    fn packets(&mut self, ps: Vec<Packet>) -> Result<()> {
        for p in ps {
            let Some(idx) = self.indices.pop_front() else { continue };
            self.open_mux()?;
            if let Some((prev, at)) = self.held.take() {
                self.put(prev, idx.saturating_sub(at))?;
            }
            self.held = Some((p, idx));
        }
        Ok(())
    }

    /// One `width`×`height` RGBA picture at clock index `index` (later than the last one; an
    /// earlier or equal index is ignored).
    pub fn write_frame(&mut self, rgba: Vec<u8>, index: u64) -> Result<()> {
        if self.last_index.is_some_and(|l| index <= l) {
            return Ok(());
        }
        let (w, h) = (self.opts.width, self.opts.height);
        if rgba.len() != w as usize * h as usize * 4 {
            return Err(ExportError::Encode(format!("a recorded frame of {} bytes isn't {w}x{h}", rgba.len())));
        }
        let px = Pixels::Rgba8(rgba);
        let px = match self.venc.convert() {
            Some(c) => c.apply(px, w, h),
            None => px,
        };
        self.indices.push_back(index);
        self.last_index = Some(index);
        let ps = self.venc.encode(&px, self.submitted)?;
        self.submitted += 1;
        self.packets(ps)
    }

    /// Interleaved sound in −1 … 1 at the options' rate and channels.
    pub fn write_audio(&mut self, samples: &[f32]) -> Result<()> {
        let Some((sr, ch)) = self.opts.audio else { return Ok(()) };
        let ch = ch as usize;
        if self.mux.is_none() {
            let room = (sr * EARLY_AUDIO_SECONDS) as usize * ch;
            let n = samples.len().min(room.saturating_sub(self.early_audio.len()));
            self.early_audio.extend_from_slice(samples.get(..n).unwrap_or(&[]));
            return Ok(());
        }
        let (Some(aac), Some(m)) = (self.aac.as_mut(), self.mux.as_mut()) else { return Ok(()) };
        let Some(at) = m.audio else { return Ok(()) };
        let whole = samples.len() / ch * ch;
        let planar: Vec<Vec<f32>> = (0..ch).map(|c| samples.get(..whole).unwrap_or(&[]).iter().skip(c).step_by(ch).copied().collect()).collect();
        let refs: Vec<&[f32]> = planar.iter().map(Vec::as_slice).collect();
        for au in aac.encode(&refs) {
            m.mux.write_sample(at, WriteSample { data: &au, duration: 1024, composition_offset: 0, is_sync: true }).map_err(io)?;
        }
        Ok(())
    }

    /// Finish the file: the last frame lasts until clock index `end` (at least one frame). An
    /// encoder that already failed still leaves a playable file of what was written.
    ///
    /// When the file can't be completed (a full disk) what was written has no index and no player
    /// opens it: it is renamed `….unfinished`, so it isn't mistaken for a movie, and never deleted.
    pub fn finish(mut self, end: u64) -> Result<MovieDone> {
        let mut playable = false;
        let done = self.finish_file(end, &mut playable);
        let Err(e) = done else { return done };
        if self.submitted == 0 || self.written == 0 || playable {
            return Err(e);
        }
        // (closed first: Windows doesn't rename an open file)
        drop(self.mux.take());
        drop(self.file.take());
        let mut name = self.path.clone().into_os_string();
        name.push(".unfinished");
        let kept = PathBuf::from(name);
        if kept.exists() || std::fs::rename(&self.path, &kept).is_err() {
            return Err(e);
        }
        Err(ExportError::Io(format!("{e}. What was recorded is kept in {}, but it can't be played as it is", kept.display())))
    }

    /// [`MovieWriter::finish`]'s work; `playable` is set once the file has its index.
    fn finish_file(&mut self, end: u64, playable: &mut bool) -> Result<MovieDone> {
        let flushed = self.venc.flush();
        if let Ok(ps) = flushed {
            self.packets(ps)?;
        }
        if self.mux.is_none() {
            // Not one frame: nothing to keep.
            drop(self.file.take());
            let _ = std::fs::remove_file(&self.path);
            return Err(ExportError::Encode("nothing was recorded".into()));
        }
        if let Some((p, at)) = self.held.take() {
            self.put(p, end.saturating_sub(at).max(1))?;
        }
        if let (Some(aac), Some(m)) = (self.aac.as_mut(), self.mux.as_mut())
            && let Some(at) = m.audio
        {
            for au in aac.flush() {
                m.mux.write_sample(at, WriteSample { data: &au, duration: 1024, composition_offset: 0, is_sync: true }).map_err(io)?;
            }
        }
        let m = self.mux.take().ok_or_else(|| io("the recording isn't open"))?;
        let mut file = m.mux.finish().map_err(io)?;
        file.flush().map_err(io)?;
        let file = file.into_inner().map_err(|e| io(e.error()))?;
        *playable = true;
        file.sync_all().map_err(io)?;
        let bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
        let end = end.max(self.last_index.map_or(0, |l| l + 1));
        Ok(MovieDone {
            path: self.path.clone(),
            frames: self.written,
            seconds: end as f64 / f64::from(self.opts.fps),
            bytes,
            encoder: self.encoder.to_string(),
            audio: self.opts.audio.is_some(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_fit_and_stay_even() {
        assert_eq!(fit_size(2560, 1440, 1080), (1920, 1080));
        assert_eq!(fit_size(1280, 720, 1080), (1280, 720));
        assert_eq!(fit_size(1001, 601, 0), (1000, 600));
        assert_eq!(fit_size(3, 3, 1080), (16, 16));
        assert_eq!(fit_size(20_000, 1000, 0), (8192, 410));
        assert_eq!(fit_size(0, 0, 1080), (16, 16));
    }

    #[test]
    fn the_bitrate_follows_the_picture() {
        assert_eq!(auto_kbps(1920, 1080, 30), 8087);
        assert_eq!(auto_kbps(16, 16, 1), 1000);
        assert_eq!(auto_kbps(8192, 8192, 120), 60_000);
    }

    #[test]
    fn scaling_keeps_colours_and_letterboxes() {
        // A 4x2 red / blue BGRA picture into 8x8: red left, blue right, black bars above and below.
        let mut src = vec![];
        for _ in 0..2 {
            for x in 0..4 {
                src.extend_from_slice(if x < 2 { &[0, 0, 255, 255] } else { &[255, 0, 0, 255] });
            }
        }
        let out = scale_bgra(&src, 4, 2, 8, 8);
        let px = |x: usize, y: usize| &out[(y * 8 + x) * 4..(y * 8 + x) * 4 + 4];
        assert_eq!(px(0, 0), &[0, 0, 0, 255], "a bar above");
        assert_eq!(px(0, 4), &[255, 0, 0, 255], "red on the left");
        assert_eq!(px(7, 4), &[0, 0, 255, 255], "blue on the right");
        // Shrinking a lot averages: a 1-pixel checkerboard becomes grey.
        let mut chk = vec![];
        for y in 0..64u32 {
            for x in 0..64 {
                let v = if (x + y).is_multiple_of(2) { 255 } else { 0 };
                chk.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let small = scale_bgra(&chk, 64, 64, 8, 8);
        assert!(small.as_chunks::<4>().0.iter().all(|p| (100..=155).contains(&p[0])), "{small:?}");
        // A short source is black, not a crash.
        assert_eq!(scale_bgra(&[1, 2, 3], 4, 4, 2, 2), vec![0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]);
    }
}
