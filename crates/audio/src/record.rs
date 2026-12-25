//! Hollistic: recording a voice-over from a microphone, below the engine and without any audio
//! API (the desktop app supplies the microphone through cpal; tests and demos supply a
//! [`SyntheticMic`]).
//!
//! - A [`MicHost`] lists the input devices and opens one. The device pushes its samples, in
//!   whatever format and channel count it has, into a [`MicFeed`] from its own audio thread.
//! - A [`Take`] owns one recording: a writer thread drains the feed every few milliseconds, mixes
//!   the channels to mono (the channels that carry signal, so a one-input interface that shows up
//!   as stereo isn't 6 dB low), meters it, skips the count-in, and streams it to a WAV file at the
//!   device's own rate ([`WavWriter`], 24-bit PCM). Memory stays constant however long the take.
//! - The WAV header is rewritten and the file synced every second, so if the app dies the file is
//!   valid up to the last second; [`repair`] makes the header cover everything that reached the
//!   disk.
//! - A full disk, a device that disappears or stops sending, and the 4 GB WAV limit stop the take
//!   gracefully: what was recorded stays, and [`Status::error`] says why.

use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// The WAV header's length (RIFF, `fmt ` with 16 bytes, `data`).
pub const HEADER: u64 = 44;
/// The most audio data a take writes: a RIFF size is 32 bits.
pub const MAX_DATA: u64 = 0xFFFF_FFFF - 4096;
/// Channels a device may have (more are refused).
pub const MAX_CHANNELS: u16 = 32;
/// The lowest and highest sample rates accepted.
pub const RATES: (u32, u32) = (4_000, 768_000);
/// Seconds without a single sample from the device before the take says it stopped.
pub const STALL_SECONDS: f64 = 3.0;
/// How often the header is rewritten and the file synced.
const FLUSH_EVERY: Duration = Duration::from_secs(1);
/// How often free space is checked.
const SPACE_EVERY: Duration = Duration::from_secs(5);
/// Seconds of input the feed holds before it drops samples (a stalled disk).
const FEED_SECONDS: usize = 10;

/// Why a take stopped on its own when the disk is full.
pub const DISK_FULL: &str = "The disk is full, so the recording stopped. Everything recorded up to here is kept.";

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// ---------------------------------------------------------------- devices

/// An input device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MicDevice {
    pub name: String,
    /// The system's default input.
    pub default: bool,
}

/// What an opened device delivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MicFormat {
    pub rate: u32,
    pub channels: u16,
}

/// An opened device: it pushes into the feed until stopped.
pub trait MicStream: Send {
    fn stop(&mut self);
}

/// An opened device and what it delivers.
pub struct Opened {
    /// The device's name (the default device's real name when "" was asked for).
    pub name: String,
    pub format: MicFormat,
    pub stream: Box<dyn MicStream>,
}

/// The microphones a host offers (cpal in the desktop app).
pub trait MicHost: Send + Sync {
    /// The input devices; an error when the system refuses to list them.
    fn devices(&self) -> Result<Vec<MicDevice>, String>;
    /// Open `device` ("": the default) and start pushing its samples into `feed`.
    fn open(&self, device: &str, feed: Arc<MicFeed>) -> Result<Opened, String>;
}

// ---------------------------------------------------------------- samples

/// Interleaved samples as a device delivers them.
#[derive(Clone, Copy, Debug)]
pub enum Samples<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
    I8(&'a [i8]),
    I16(&'a [i16]),
    I32(&'a [i32]),
    U8(&'a [u8]),
    U16(&'a [u16]),
}

impl Samples<'_> {
    pub fn len(&self) -> usize {
        match self {
            Samples::F32(s) => s.len(),
            Samples::F64(s) => s.len(),
            Samples::I8(s) => s.len(),
            Samples::I16(s) => s.len(),
            Samples::I32(s) => s.len(),
            Samples::U8(s) => s.len(),
            Samples::U16(s) => s.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Append them to `out` as floats in −1 … 1 (non-finite floats become silence).
    pub fn extend_f32(&self, out: &mut Vec<f32>) {
        let fin = |v: f32| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
        match self {
            Samples::F32(s) => out.extend(s.iter().map(|v| fin(*v))),
            Samples::F64(s) => out.extend(s.iter().map(|v| fin(*v as f32))),
            Samples::I8(s) => out.extend(s.iter().map(|v| f32::from(*v) / 128.0)),
            Samples::I16(s) => out.extend(s.iter().map(|v| f32::from(*v) / 32_768.0)),
            Samples::I32(s) => out.extend(s.iter().map(|v| (f64::from(*v) / 2_147_483_648.0) as f32)),
            Samples::U8(s) => out.extend(s.iter().map(|v| (f32::from(*v) - 128.0) / 128.0)),
            Samples::U16(s) => out.extend(s.iter().map(|v| (f32::from(*v) - 32_768.0) / 32_768.0)),
        }
    }
}

/// Where a device pushes its samples (from its audio thread); the take's writer drains it.
#[derive(Default)]
pub struct MicFeed {
    inner: Mutex<FeedInner>,
}

#[derive(Default)]
struct FeedInner {
    buf: Vec<f32>,
    /// The most samples held (0: not limited yet).
    cap: usize,
    dropped: u64,
    error: Option<String>,
}

impl MicFeed {
    pub fn new() -> Arc<MicFeed> {
        Arc::new(MicFeed::default())
    }

    fn set_cap(&self, cap: usize) {
        lock(&self.inner).cap = cap;
    }

    /// Add interleaved samples. Past the cap (the writer is stuck) they are dropped and counted.
    pub fn push(&self, s: Samples) {
        let mut g = lock(&self.inner);
        if g.cap > 0 && g.buf.len().saturating_add(s.len()) > g.cap {
            g.dropped = g.dropped.saturating_add(s.len() as u64);
            return;
        }
        s.extend_f32(&mut g.buf);
    }

    /// The device failed (unplugged, access lost): the take stops with `why`.
    pub fn fail(&self, why: impl Into<String>) {
        let mut g = lock(&self.inner);
        if g.error.is_none() {
            g.error = Some(why.into());
        }
    }

    /// Hollistic: hold at most `cap` samples (0: no limit); past it, pushes are dropped and
    /// counted (the screen recorder's own drain, [`MicFeed::drain`]).
    pub fn limit(&self, cap: usize) {
        self.set_cap(cap);
    }

    /// Hollistic: move what arrived into `out` (cleared first); the dropped count and the
    /// device's error so far. For readers other than [`Take`] (the screen recorder).
    pub fn drain(&self, out: &mut Vec<f32>) -> (u64, Option<String>) {
        self.take(out)
    }

    /// Samples waiting for the writer.
    pub fn pending(&self) -> usize {
        lock(&self.inner).buf.len()
    }

    /// Move what arrived into `out` (cleared first); the dropped count and the error so far.
    fn take(&self, out: &mut Vec<f32>) -> (u64, Option<String>) {
        out.clear();
        let mut g = lock(&self.inner);
        std::mem::swap(&mut g.buf, out);
        (g.dropped, g.error.clone())
    }
}

/// A channel carries signal when its loudest sample so far is within −30 dB of the loudest
/// channel's.
const LIVE: f32 = 0.031_6;

/// Interleaved frames → mono: the mean of the channels that carry signal.
pub struct Downmix {
    peaks: Vec<f32>,
    live: Vec<bool>,
}

impl Downmix {
    pub fn new(channels: usize) -> Downmix {
        let ch = channels.max(1);
        Downmix { peaks: vec![0.0; ch], live: vec![true; ch] }
    }

    /// Whole frames of interleaved `data` as mono, appended to `out` (a partial frame at the end
    /// is ignored; devices deliver whole frames).
    pub fn mix(&mut self, data: &[f32], out: &mut Vec<f32>) {
        let ch = self.peaks.len();
        if ch == 1 {
            out.extend_from_slice(data);
            return;
        }
        for f in data.chunks_exact(ch) {
            for (p, s) in self.peaks.iter_mut().zip(f) {
                let v = s.abs();
                if v > *p {
                    *p = v;
                }
            }
        }
        let loud = self.peaks.iter().copied().fold(0.0f32, f32::max);
        for (l, p) in self.live.iter_mut().zip(&self.peaks) {
            *l = *p >= loud * LIVE;
        }
        let n = self.live.iter().filter(|l| **l).count().max(1) as f32;
        out.extend(data.chunks_exact(ch).map(|f| f.iter().zip(&self.live).filter(|(_, l)| **l).map(|(s, _)| *s).sum::<f32>() / n));
    }
}

// ---------------------------------------------------------------- the file

/// A mono PCM WAV written as it is recorded.
pub struct WavWriter {
    out: BufWriter<File>,
    rate: u32,
    bits: u16,
    data: u64,
}

fn header(rate: u32, bits: u16, data: u64) -> [u8; HEADER as usize] {
    let block = u32::from(bits / 8);
    let data32 = u32::try_from(data).unwrap_or(u32::MAX);
    let mut h = [0u8; HEADER as usize];
    let mut put = |at: usize, b: &[u8]| {
        if let Some(d) = h.get_mut(at..at + b.len()) {
            d.copy_from_slice(b);
        }
    };
    put(0, b"RIFF");
    put(4, &data32.saturating_add(36).to_le_bytes());
    put(8, b"WAVE");
    put(12, b"fmt ");
    put(16, &16u32.to_le_bytes());
    put(20, &1u16.to_le_bytes());
    put(22, &1u16.to_le_bytes());
    put(24, &rate.to_le_bytes());
    put(28, &rate.saturating_mul(block).to_le_bytes());
    put(32, &(bits / 8).to_le_bytes());
    put(34, &bits.to_le_bytes());
    put(36, b"data");
    put(40, &data32.to_le_bytes());
    h
}

impl WavWriter {
    /// A new file at `path` (never an existing one), `bits` 16 or 24.
    pub fn create(path: &Path, rate: u32, bits: u16) -> io::Result<WavWriter> {
        let bits = if bits == 16 { 16 } else { 24 };
        let f = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
        let mut out = BufWriter::with_capacity(1 << 18, f);
        out.write_all(&header(rate, bits, 0))?;
        Ok(WavWriter { out, rate, bits, data: 0 })
    }

    pub fn frames(&self) -> u64 {
        self.data / u64::from(self.bits / 8)
    }

    pub fn data_bytes(&self) -> u64 {
        self.data
    }

    /// Append mono samples.
    pub fn write(&mut self, mono: &[f32]) -> io::Result<()> {
        let mut bytes = Vec::with_capacity(mono.len() * 3);
        for v in mono {
            let v = if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
            if self.bits == 16 {
                bytes.extend_from_slice(&((v * 32_767.0).round() as i16).to_le_bytes());
            } else {
                let i = (v * 8_388_607.0).round() as i32;
                bytes.extend_from_slice(i.to_le_bytes().get(..3).unwrap_or(&[0, 0, 0]));
            }
        }
        self.out.write_all(&bytes)?;
        self.data += bytes.len() as u64;
        Ok(())
    }

    /// Write out what is buffered, rewrite the header's sizes and sync the file: after this the
    /// file on disk is a valid WAV of everything written so far.
    pub fn flush(&mut self) -> io::Result<()> {
        self.out.flush()?;
        let f = self.out.get_mut();
        f.seek(SeekFrom::Start(0))?;
        f.write_all(&header(self.rate, self.bits, self.data))?;
        f.seek(SeekFrom::End(0))?;
        f.sync_data()
    }

    /// Finish the file: the pad byte RIFF wants after odd-sized data, the final header. Its frames.
    pub fn finish(mut self) -> io::Result<u64> {
        if self.data % 2 == 1 {
            self.out.write_all(&[0])?;
        }
        self.flush()?;
        Ok(self.frames())
    }
}

/// The format of a WAV file this module wrote: (rate, bits, data bytes the header gives, data
/// bytes on disk).
pub fn inspect(path: &Path) -> io::Result<(u32, u16, u64, u64)> {
    let mut f = File::open(path)?;
    let len = f.metadata()?.len();
    let mut h = [0u8; HEADER as usize];
    f.read_exact(&mut h)?;
    let u32_at = |a: usize| h.get(a..a + 4).and_then(|b| <[u8; 4]>::try_from(b).ok()).map_or(0, u32::from_le_bytes);
    let u16_at = |a: usize| h.get(a..a + 2).and_then(|b| <[u8; 2]>::try_from(b).ok()).map_or(0, u16::from_le_bytes);
    let ours = h.get(0..4) == Some(b"RIFF")
        && h.get(8..16) == Some(b"WAVEfmt ")
        && h.get(36..40) == Some(b"data")
        && u32_at(16) == 16
        && u16_at(20) == 1
        && u16_at(22) == 1;
    let bits = u16_at(34);
    if !ours || !(bits == 16 || bits == 24) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a voice-over recording made by Hollistic"));
    }
    Ok((u32_at(24), bits, u64::from(u32_at(40)), len.saturating_sub(HEADER)))
}

/// Make the header of a recording cut short (the app closed or crashed mid-take) cover every
/// whole sample that reached the disk. Its frames.
pub fn repair(path: &Path) -> io::Result<u64> {
    let (rate, bits, _, on_disk) = inspect(path)?;
    let block = u64::from(bits / 8);
    let data = (on_disk.min(MAX_DATA) / block) * block;
    let mut f = std::fs::OpenOptions::new().write(true).open(path)?;
    f.write_all(&header(rate, bits, data))?;
    f.sync_data()?;
    Ok(data / block)
}

// ---------------------------------------------------------------- the take

/// Where a take is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// The count-in (the meter runs, nothing is kept).
    CountIn,
    Recording,
    Paused,
    /// It stopped on its own ([`Status::error`] says why); stop it to keep what was recorded.
    Stopped,
}

impl Phase {
    pub fn id(self) -> &'static str {
        match self {
            Phase::CountIn => "countIn",
            Phase::Recording => "recording",
            Phase::Paused => "paused",
            Phase::Stopped => "stopped",
        }
    }
}

/// A running take, as the meter and the dialog see it.
#[derive(Clone, Debug)]
pub struct Status {
    pub phase: Phase,
    pub path: PathBuf,
    pub device: String,
    pub rate: u32,
    pub channels: u16,
    pub bits: u16,
    /// Frames written.
    pub frames: u64,
    /// Seconds of count-in to go.
    pub count_in: f64,
    /// The meter: a peak (0 … 1) that falls back.
    pub level: f32,
    /// A sample reached full scale during the take.
    pub clipped: bool,
    /// Input samples dropped because the disk could not keep up.
    pub dropped: u64,
    /// Why the take stopped on its own.
    pub error: Option<String>,
}

impl Status {
    pub fn seconds(&self) -> f64 {
        self.frames as f64 / f64::from(self.rate.max(1))
    }

    pub fn to_json(&self) -> Value {
        json!({
            "state": self.phase.id(),
            "path": self.path.to_string_lossy(),
            "device": self.device,
            "rate": self.rate,
            "channels": self.channels,
            "bits": self.bits,
            "frames": self.frames,
            "seconds": self.seconds(),
            "countIn": self.count_in,
            "level": self.level,
            // Hollistic: floored at −120 dB (a near-silent block read −386 dB).
            "levelDb": if self.level > 0.0 { (20.0 * f64::from(self.level).log10()).max(-120.0) } else { -120.0 },
            "clipped": self.clipped,
            "dropped": self.dropped,
            "error": self.error,
        })
    }
}

/// Free bytes on the volume holding a path (`None`: unknown).
pub type FreeSpace = Arc<dyn Fn(&Path) -> Option<u64> + Send + Sync>;

/// How to record.
#[derive(Clone)]
pub struct TakeOptions {
    /// The new file (it must not exist).
    pub path: PathBuf,
    /// Seconds of count-in before anything is kept.
    pub count_in: f64,
    /// 16 or 24.
    pub bits: u16,
    pub free_space: Option<FreeSpace>,
    /// Stop when less than this is free.
    pub min_free: u64,
    /// The most data bytes (default [`MAX_DATA`]; tests make it small).
    pub max_data: u64,
}

impl TakeOptions {
    pub fn new(path: PathBuf) -> TakeOptions {
        TakeOptions { path, count_in: 0.0, bits: 24, free_space: None, min_free: 32 << 20, max_data: MAX_DATA }
    }
}

/// A finished take.
#[derive(Clone, Debug, PartialEq)]
pub struct Finished {
    pub path: PathBuf,
    pub frames: u64,
    pub rate: u32,
    pub bits: u16,
    pub device: String,
    pub clipped: bool,
    /// Why it stopped before it was asked to.
    pub error: Option<String>,
}

impl Finished {
    pub fn seconds(&self) -> f64 {
        self.frames as f64 / f64::from(self.rate.max(1))
    }
}

enum Ctl {
    Stop,
}

struct Shared {
    status: Mutex<Status>,
    paused: AtomicBool,
}

/// One recording in progress.
pub struct Take {
    shared: Arc<Shared>,
    stream: Option<Box<dyn MicStream>>,
    ctl: mpsc::Sender<Ctl>,
    writer: Option<JoinHandle<io::Result<u64>>>,
}

/// Whether an I/O error means the disk is full.
pub fn is_disk_full(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded) || matches!(e.raw_os_error(), Some(28) | Some(112) | Some(39))
}

impl Take {
    /// Open `device` ("": the default) on `host` and start recording into `opts.path`.
    pub fn start(host: &dyn MicHost, device: &str, opts: TakeOptions) -> Result<Take, String> {
        let feed = MicFeed::new();
        let opened = host.open(device, feed.clone())?;
        let Opened { name, format, mut stream } = opened;
        let fail = |mut stream: Box<dyn MicStream>, why: String| {
            stream.stop();
            Err(why)
        };
        if !(RATES.0..=RATES.1).contains(&format.rate) {
            return fail(
                stream,
                format!("The microphone runs at {} Hz, which Hollistic can't record: pick another rate for it in Windows' sound settings.", format.rate),
            );
        }
        if format.channels == 0 || format.channels > MAX_CHANNELS {
            return fail(stream, format!("The microphone has {} channels, which Hollistic can't record.", format.channels));
        }
        feed.set_cap(format.rate as usize * usize::from(format.channels) * FEED_SECONDS);
        if let Some(dir) = opts.path.parent()
            && let Err(e) = std::fs::create_dir_all(dir)
        {
            return fail(stream, format!("Can't create the folder {}: {e}", dir.display()));
        }
        let wav = match WavWriter::create(&opts.path, format.rate, opts.bits) {
            Ok(w) => w,
            Err(e) => return fail(stream, format!("Can't create {}: {e}", opts.path.display())),
        };
        let status = Status {
            phase: if opts.count_in > 0.0 { Phase::CountIn } else { Phase::Recording },
            path: opts.path.clone(),
            device: name,
            rate: format.rate,
            channels: format.channels,
            bits: if opts.bits == 16 { 16 } else { 24 },
            frames: 0,
            count_in: opts.count_in.max(0.0),
            level: 0.0,
            clipped: false,
            dropped: 0,
            error: None,
        };
        let shared = Arc::new(Shared { status: Mutex::new(status), paused: AtomicBool::new(false) });
        let (ctl, rx) = mpsc::channel();
        let sh = shared.clone();
        let writer = std::thread::Builder::new().name("hollistic-voice-over".into()).spawn(move || write_loop(wav, feed, format, opts, sh, rx));
        match writer {
            Ok(w) => Ok(Take { shared, stream: Some(stream), ctl, writer: Some(w) }),
            Err(e) => {
                stream.stop();
                Err(format!("Can't start recording: {e}"))
            }
        }
    }

    pub fn status(&self) -> Status {
        lock(&self.shared.status).clone()
    }

    /// Pause (nothing is kept, the meter runs) or go on.
    pub fn pause(&self, on: bool) {
        self.shared.paused.store(on, Ordering::SeqCst);
        let mut s = lock(&self.shared.status);
        match (s.phase, on) {
            (Phase::Recording, true) => s.phase = Phase::Paused,
            (Phase::Paused, false) => s.phase = Phase::Recording,
            _ => {}
        }
    }

    /// Stop the device, write what arrived and finish the file.
    pub fn stop(mut self) -> Result<Finished, String> {
        self.finish_now()
    }

    fn finish_now(&mut self) -> Result<Finished, String> {
        if let Some(mut s) = self.stream.take() {
            s.stop();
        }
        let _ = self.ctl.send(Ctl::Stop);
        let joined = match self.writer.take() {
            Some(w) => w.join().map_err(|_| "the recording's writer failed".to_string())?,
            None => return Err("the take was already finished".into()),
        };
        let st = self.status();
        let frames = match joined {
            Ok(n) => n,
            // The header could not be finished (the disk is gone): what the last flush wrote.
            Err(e) => {
                let n = repair(&st.path).map_err(|_| format!("The recording could not be saved: {e}"))?;
                n.min(st.frames)
            }
        };
        Ok(Finished { path: st.path, frames, rate: st.rate, bits: st.bits, device: st.device, clipped: st.clipped, error: st.error })
    }

    /// Stop and delete the file.
    pub fn cancel(mut self) -> PathBuf {
        let path = self.status().path;
        let _ = self.finish_now();
        let _ = std::fs::remove_file(&path);
        path
    }
}

impl Drop for Take {
    /// A take dropped without being stopped (the app closing) still finishes its file.
    fn drop(&mut self) {
        if self.writer.is_some() {
            let _ = self.finish_now();
        }
    }
}

fn write_loop(mut wav: WavWriter, feed: Arc<MicFeed>, format: MicFormat, opts: TakeOptions, sh: Arc<Shared>, rx: mpsc::Receiver<Ctl>) -> io::Result<u64> {
    let rate = f64::from(format.rate);
    let ch = usize::from(format.channels.max(1));
    let count_in = (opts.count_in.max(0.0) * rate).round() as u64;
    let max_data = opts.max_data.min(MAX_DATA);
    let block = u64::from(if opts.bits == 16 { 2u16 } else { 3 });
    let mut mix = Downmix::new(ch);
    let (mut raw, mut mono) = (Vec::new(), Vec::new());
    let mut heard: u64 = 0;
    let mut level = 0.0f32;
    let (mut last_flush, mut last_space, mut last_sound) = (Instant::now(), Instant::now(), Instant::now());
    let mut leftover: Vec<f32> = Vec::new();
    let mut stopped: Option<String> = None;
    let mut asked_to_stop = false;
    loop {
        match rx.recv_timeout(Duration::from_millis(15)) {
            Ok(Ctl::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => asked_to_stop = true,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        let (dropped, error) = feed.take(&mut raw);
        // Whole frames only; a partial one waits for the rest.
        if !leftover.is_empty() {
            leftover.extend_from_slice(&raw);
            std::mem::swap(&mut leftover, &mut raw);
            leftover.clear();
        }
        let whole = raw.len() / ch * ch;
        leftover.extend_from_slice(raw.get(whole..).unwrap_or(&[]));
        raw.truncate(whole);
        mono.clear();
        mix.mix(&raw, &mut mono);
        if !mono.is_empty() {
            last_sound = Instant::now();
        }
        let peak = mono.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        level = peak.max(level * 0.85);
        // The count-in's samples are heard, not kept.
        let skip = usize::try_from(count_in.saturating_sub(heard)).unwrap_or(usize::MAX).min(mono.len());
        heard = heard.saturating_add(mono.len() as u64);
        let paused = sh.paused.load(Ordering::SeqCst);
        let mut keep = if paused || stopped.is_some() { &[][..] } else { mono.get(skip..).unwrap_or(&[]) };
        // The WAV size limit.
        let room = (max_data.saturating_sub(wav.data_bytes()) / block) as usize;
        if keep.len() > room && stopped.is_none() {
            keep = keep.get(..room).unwrap_or(&[]);
            let hours = max_data as f64 / block as f64 / rate / 3600.0;
            stopped = Some(format!(
                "The take reached the longest a WAV file can hold (about {hours:.1} hours), so the recording stopped. Press Record again to go on in a new take."
            ));
        }
        let clip = keep.iter().any(|v| v.abs() >= 0.999);
        if !keep.is_empty()
            && let Err(e) = wav.write(keep)
        {
            stopped = Some(if is_disk_full(&e) {
                DISK_FULL.to_string()
            } else {
                format!("The recording stopped: writing the file failed ({e}). Everything up to here is kept.")
            });
        }
        if stopped.is_none()
            && let Some(e) = error
        {
            stopped = Some(format!("{e} The recording stopped; everything up to here is kept."));
        }
        if stopped.is_none() && !asked_to_stop && last_sound.elapsed().as_secs_f64() > STALL_SECONDS {
            stopped =
                Some("The microphone stopped sending sound (unplugged, or used by another app?). The recording stopped; everything up to here is kept.".into());
        }
        if stopped.is_none()
            && last_space.elapsed() >= SPACE_EVERY
            && let Some(free) = &opts.free_space
        {
            last_space = Instant::now();
            if free(&opts.path).is_some_and(|f| f < opts.min_free) {
                stopped = Some("The disk is almost full, so the recording stopped. Everything recorded up to here is kept.".into());
            }
        }
        if last_flush.elapsed() >= FLUSH_EVERY && stopped.is_none() {
            last_flush = Instant::now();
            if let Err(e) = wav.flush() {
                stopped = Some(if is_disk_full(&e) {
                    DISK_FULL.to_string()
                } else {
                    format!("The recording stopped: saving the file failed ({e}). Everything up to here is kept.")
                });
            }
        }
        {
            let mut s = lock(&sh.status);
            s.frames = wav.frames();
            s.level = level;
            s.clipped |= clip;
            s.dropped = dropped;
            s.count_in = (count_in.saturating_sub(heard)) as f64 / rate;
            if s.phase == Phase::CountIn && heard >= count_in {
                s.phase = if paused { Phase::Paused } else { Phase::Recording };
            }
            if let Some(why) = &stopped
                && s.phase != Phase::Stopped
            {
                s.phase = Phase::Stopped;
                s.error = Some(why.clone());
            }
        }
        if asked_to_stop {
            break;
        }
    }
    wav.finish()
}

// ---------------------------------------------------------------- a synthetic microphone

/// The sample format a [`SyntheticMic`] delivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthFormat {
    F32,
    I16,
    U16,
    I32,
}

/// A microphone made of a signal: tests, and demos over the control channel (nothing opens
/// a real microphone). It delivers `signal` (mono, copied to every channel) in 10 ms blocks.
#[derive(Clone)]
pub struct SyntheticMic {
    pub name: String,
    pub rate: u32,
    pub channels: u16,
    pub format: SynthFormat,
    pub signal: Arc<Vec<f32>>,
    /// Deliver in real time (else everything at once).
    pub realtime: bool,
    /// After the signal: keep delivering silence (a live microphone) rather than nothing.
    pub then_silence: bool,
    /// Report the device lost after this many frames.
    pub fail_after: Option<usize>,
    /// Refuse to open with this message (permission denied, exclusive mode…).
    pub refuse: Option<String>,
}

impl SyntheticMic {
    pub fn new(signal: Vec<f32>, rate: u32) -> SyntheticMic {
        SyntheticMic {
            name: "Test microphone".into(),
            rate,
            channels: 1,
            format: SynthFormat::F32,
            signal: Arc::new(signal),
            realtime: false,
            then_silence: false,
            fail_after: None,
            refuse: None,
        }
    }

    /// `seconds` of a 440 Hz sine at `amp` then as much silence, at `rate`.
    pub fn sine_then_silence(seconds: f64, amp: f32, rate: u32) -> Vec<f32> {
        let n = (seconds * f64::from(rate)).round() as usize;
        let mut v: Vec<f32> = (0..n).map(|i| amp * (std::f32::consts::TAU * 440.0 * i as f32 / rate as f32).sin()).collect();
        v.extend(std::iter::repeat_n(0.0, n));
        v
    }
}

struct SynthStream {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl MicStream for SynthStream {
    fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for SynthStream {
    fn drop(&mut self) {
        self.stop();
    }
}

fn push_block(feed: &MicFeed, format: SynthFormat, interleaved: &[f32]) {
    match format {
        SynthFormat::F32 => feed.push(Samples::F32(interleaved)),
        SynthFormat::I16 => {
            let v: Vec<i16> = interleaved.iter().map(|x| (x.clamp(-1.0, 1.0) * 32_767.0).round() as i16).collect();
            feed.push(Samples::I16(&v));
        }
        SynthFormat::U16 => {
            let v: Vec<u16> = interleaved.iter().map(|x| (x.clamp(-1.0, 1.0) * 32_767.0 + 32_768.0).round() as u16).collect();
            feed.push(Samples::U16(&v));
        }
        SynthFormat::I32 => {
            let v: Vec<i32> = interleaved.iter().map(|x| (f64::from(x.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32).collect();
            feed.push(Samples::I32(&v));
        }
    }
}

impl MicHost for SyntheticMic {
    fn devices(&self) -> Result<Vec<MicDevice>, String> {
        Ok(vec![MicDevice { name: self.name.clone(), default: true }])
    }

    fn open(&self, device: &str, feed: Arc<MicFeed>) -> Result<Opened, String> {
        if let Some(why) = &self.refuse {
            return Err(why.clone());
        }
        if !device.is_empty() && device != self.name {
            return Err(format!("The microphone \"{device}\" isn't connected."));
        }
        let me = self.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let thread = std::thread::Builder::new()
            .name("hollistic-synthetic-mic".into())
            .spawn(move || {
                let ch = usize::from(me.channels.max(1));
                let block = (me.rate as usize / 100).max(1);
                let t0 = Instant::now();
                let mut sent = 0usize;
                let mut buf = Vec::new();
                loop {
                    if flag.load(Ordering::SeqCst) {
                        return;
                    }
                    if let Some(n) = me.fail_after
                        && sent >= n
                    {
                        feed.fail("The microphone was unplugged.");
                        return;
                    }
                    let end = match me.fail_after {
                        Some(n) => (sent + block).min(n),
                        None => sent + block,
                    };
                    let from_signal = me.signal.get(sent..end.min(me.signal.len())).unwrap_or(&[]);
                    if from_signal.is_empty() && !me.then_silence && me.fail_after.is_none() {
                        // Everything was delivered: wait to be stopped.
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    buf.clear();
                    for i in sent..end {
                        let v = me.signal.get(i).copied().unwrap_or(0.0);
                        buf.extend(std::iter::repeat_n(v, ch));
                    }
                    push_block(&feed, me.format, &buf);
                    sent = end;
                    if me.realtime {
                        let due = Duration::from_secs_f64(sent as f64 / f64::from(me.rate.max(1)));
                        if let Some(wait) = due.checked_sub(t0.elapsed()) {
                            std::thread::sleep(wait);
                        }
                    } else {
                        // As fast as the writer takes it, never more than a second ahead.
                        while feed.pending() > me.rate as usize * ch && !flag.load(Ordering::SeqCst) {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Opened {
            name: self.name.clone(),
            format: MicFormat { rate: self.rate, channels: self.channels },
            stream: Box::new(SynthStream { stop, thread: Some(thread) }),
        })
    }
}

#[cfg(test)]
#[path = "record_tests.rs"]
mod tests;
