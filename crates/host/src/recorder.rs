//! Hollistic: the recorder behind File ▸ Record ▸ Screen… / Webcam…
//! ([`effectcraft_engine::commands::screen_record`]): pictures from `native/wincapture` (or a
//! [`SyntheticCapture`] in tests), sound from the voice-over's microphone and the computer's
//! own sound, written to an MP4 by the export layer's [`MovieWriter`] while it records.
//!
//! Three threads per recording:
//! - **pictures**: opens the source on its own thread (Windows capture objects stay on the thread
//!   that made them), counts in, then ticks at the frame rate on a fixed clock (tick `k` at
//!   `start + k / fps`). Each tick takes the newest picture (the last one again when the screen
//!   didn't change) and offers it to the encoder through a queue of [`QUEUE`] frames. When the
//!   queue is full the frame is **dropped and counted**, so a slow encoder never makes memory
//!   grow; the movie shows the frame before longer (its index says when the next one is).
//! - **encoder**: scales each picture to the movie's size (the source's, at most `max_height`
//!   tall), encodes it, and between frames mixes the sound in: the microphone (mono, at its own
//!   rate) and the computer's sound (stereo) are resampled to 48 kHz and added up, sample by
//!   sample, both counted from the first frame. It checks the free space every few seconds.
//! - the microphone's and the computer's sound threads (cpal's, WASAPI's), which only push into
//!   bounded buffers.
//!
//! Stopping finishes the file; a source that ends on its own (a closed window, an unplugged
//! camera, a full disk) stops the recording with a reason and keeps what was recorded.
//! `EFFECTCRAFT_FAKE_SCREEN=1` makes [`host`] a [`SyntheticCapture`] (demos over the
//! control channel never record the real screen).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use effectcraft_engine::commands::screen_record::cap::{CaptureHost, Finished, Kind, Preview, Recording, Request, Source, Sources, Status};
use effectcraft_engine::commands::voice_record::rec::{Downmix, MicFeed, MicStream};
use effectcraft_export::record::{MovieOptions, MovieWriter, RecordEncoder, fit_size, scale_bgra};

/// Frames waiting for the encoder before new ones are dropped.
pub const QUEUE: usize = 4;
/// The sound's sample rate in the movie.
pub const RATE: u32 = 48_000;
/// Seconds of sound the input buffers hold before dropping (a stuck encoder).
const SOUND_SECONDS: usize = 10;
/// How often free space is checked.
const SPACE_EVERY: Duration = Duration::from_secs(5);
/// The preview's width.
const PREVIEW_W: u32 = 320;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A picture from a source: BGRA, rows of `width * 4` bytes.
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
}

/// Where the pictures come from, used on the recorder's picture thread.
pub trait VideoSource {
    fn size(&self) -> (u32, u32);
    /// The newest picture since the last call (`None`: unchanged or none yet); an error when the
    /// source ended.
    fn grab(&mut self) -> Result<Option<Picture>, String>;
}

/// Opens the source on the picture thread.
pub type Opener = Box<dyn FnOnce() -> Result<Box<dyn VideoSource>, String> + Send>;

/// The computer's sound: started with a sink for interleaved floats; (rate, channels) and a
/// handle that stops it when dropped, with its error so far.
pub trait SystemSound: Send {
    fn rate(&self) -> u32;
    fn channels(&self) -> u16;
    fn error(&self) -> Option<String>;
}

/// Starts the computer's sound.
pub type SoundOpener = Box<dyn FnOnce(Box<dyn FnMut(&[f32]) + Send>) -> Result<Box<dyn SystemSound>, String> + Send>;

// ---------------------------------------------------------------- shared state

#[derive(Default)]
struct Shared {
    stop: AtomicBool,
    dropped: AtomicU64,
    status: Mutex<Status>,
    preview: Mutex<Option<Preview>>,
    /// Set by the picture thread when the first frame goes to the encoder.
    started: AtomicBool,
}

impl Shared {
    fn fail(&self, why: impl Into<String>) {
        let mut st = lock(&self.status);
        if st.error.is_none() {
            st.error = Some(why.into());
        }
        st.phase = "stopped";
        self.stop.store(true, Ordering::Relaxed);
    }
    fn note(&self, n: String) {
        let mut st = lock(&self.status);
        if !st.notes.contains(&n) {
            st.notes.push(n);
        }
    }
}

enum Msg {
    Frame(u64, Arc<Picture>),
    /// The recording's length in frames.
    End(u64),
}

// ---------------------------------------------------------------- sound

/// A streaming linear-phase resampler per channel (effectcraft-resample), or none at 48 kHz.
struct Resample(Option<effectcraft_resample::Resampler>);

impl Resample {
    fn new(from: u32) -> Resample {
        Resample((from != RATE).then(|| effectcraft_resample::Resampler::new(from, RATE)))
    }
    fn push(&mut self, x: Vec<f32>) -> Vec<f32> {
        match &mut self.0 {
            Some(r) => r.push(&x),
            None => x,
        }
    }
    fn finish(&mut self) -> Vec<f32> {
        self.0.as_mut().map(|r| r.finish()).unwrap_or_default()
    }
}

struct Mic {
    feed: Arc<MicFeed>,
    stream: Box<dyn MicStream>,
    down: Downmix,
    rs: Resample,
    buf: std::collections::VecDeque<f32>,
    raw: Vec<f32>,
    mono: Vec<f32>,
}

struct Sys {
    input: Arc<Mutex<Vec<f32>>>,
    handle: Box<dyn SystemSound>,
    channels: usize,
    rs: [Resample; 2],
    buf: [std::collections::VecDeque<f32>; 2],
}

/// The sound for the movie: the microphone and the computer's sound at 48 kHz, added up.
struct Mixer {
    mic: Option<Mic>,
    sys: Option<Sys>,
    out_channels: usize,
    level: f32,
}

impl Mixer {
    /// Take what arrived; before the first frame it is thrown away (the movie starts there).
    fn pull(&mut self, keep: bool, shared: &Shared) {
        if let Some(m) = self.mic.as_mut() {
            let (_, err) = m.feed.drain(&mut m.raw);
            if let Some(e) = err {
                shared.note(format!("The microphone stopped: {e}"));
            }
            m.mono.clear();
            m.down.mix(&m.raw, &mut m.mono);
            let peak = m.mono.iter().fold(0.0f32, |p, s| p.max(s.abs()));
            // A peak meter falling about 40 dB a second (pulled every 10 ms).
            self.level = (self.level * 0.95).max(peak);
            if keep {
                let out = m.rs.push(std::mem::take(&mut m.mono));
                m.buf.extend(out);
            }
        }
        if let Some(s) = self.sys.as_mut() {
            let raw = std::mem::take(&mut *lock(&s.input));
            if let Some(e) = s.handle.error() {
                shared.note(e);
            }
            if keep && s.channels > 0 {
                for c in 0..2 {
                    let ch = c.min(s.channels - 1);
                    let one: Vec<f32> = raw.iter().skip(ch).step_by(s.channels).copied().collect();
                    let out = s.rs[c].push(one);
                    s.buf[c].extend(out);
                }
            }
        }
    }

    /// Interleaved output ready to write. Each source is counted from the first frame; one that
    /// falls a second behind the other (stalled, unplugged) is padded with silence.
    fn take(&mut self, all: bool) -> Vec<f32> {
        let mic_n = self.mic.as_ref().map(|m| m.buf.len());
        let sys_n = self.sys.as_ref().map(|s| s.buf[0].len().min(s.buf[1].len()));
        let n = match (mic_n, sys_n) {
            (Some(a), Some(b)) if all || a.abs_diff(b) > RATE as usize => a.max(b),
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => 0,
        };
        let mut out = Vec::with_capacity(n * self.out_channels);
        for _ in 0..n {
            let m = self.mic.as_mut().and_then(|m| m.buf.pop_front()).unwrap_or(0.0);
            if self.out_channels == 1 {
                out.push(m.clamp(-1.0, 1.0));
            } else {
                let (l, r) = match self.sys.as_mut() {
                    Some(s) => (s.buf[0].pop_front().unwrap_or(0.0), s.buf[1].pop_front().unwrap_or(0.0)),
                    None => (0.0, 0.0),
                };
                out.push((m + l).clamp(-1.0, 1.0));
                out.push((m + r).clamp(-1.0, 1.0));
            }
        }
        out
    }

    /// The resamplers' tails, then everything left.
    fn finish(&mut self) -> Vec<f32> {
        if let Some(m) = self.mic.as_mut() {
            let tail = m.rs.finish();
            m.buf.extend(tail);
        }
        if let Some(s) = self.sys.as_mut() {
            for c in 0..2 {
                let tail = s.rs[c].finish();
                s.buf[c].extend(tail);
            }
        }
        self.take(true)
    }

    fn stop(&mut self) {
        if let Some(m) = self.mic.as_mut() {
            m.stream.stop();
        }
        self.sys = None;
    }
}

// ---------------------------------------------------------------- the recording

struct Running {
    shared: Arc<Shared>,
    picture: Option<JoinHandle<()>>,
    encoder: Option<JoinHandle<Result<effectcraft_export::record::MovieDone, String>>>,
    path: PathBuf,
}

impl Running {
    fn halt(&mut self) -> Option<Result<effectcraft_export::record::MovieDone, String>> {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.picture.take() {
            let _ = t.join();
        }
        self.encoder.take().map(|t| t.join().unwrap_or_else(|_| Err("the recorder stopped unexpectedly".into())))
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.halt();
    }
}

impl Recording for Running {
    fn status(&self) -> Status {
        let mut st = lock(&self.shared.status).clone();
        st.dropped = self.shared.dropped.load(Ordering::Relaxed);
        st
    }

    fn preview(&self) -> Option<Preview> {
        lock(&self.shared.preview).clone()
    }

    fn stop(mut self: Box<Self>) -> Result<Finished, String> {
        let done = self.halt().unwrap_or_else(|| Err("the recording already stopped".into()))?;
        let st = self.status();
        Ok(Finished {
            path: done.path,
            seconds: done.seconds,
            frames: done.frames,
            dropped: st.dropped,
            width: st.width,
            height: st.height,
            audio: done.audio,
            encoder: done.encoder,
            error: st.error,
            notes: st.notes,
        })
    }

    fn cancel(mut self: Box<Self>) -> PathBuf {
        let _ = self.halt();
        let _ = std::fs::remove_file(&self.path);
        self.path.clone()
    }
}

/// Start a recording from `open` (pictures) and the request's sound.
pub fn start(open: Opener, sound: Option<SoundOpener>, req: Request) -> Result<Box<dyn Recording>, String> {
    let shared = Arc::new(Shared::default());
    let fps = req.fps.clamp(1, 120);
    // The picture thread: open, report the size, wait for "go", count in, tick.
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(u32, u32), String>>();
    let (go_tx, go_rx) = mpsc::channel::<bool>();
    let (frame_tx, frame_rx) = mpsc::sync_channel::<Msg>(QUEUE);
    let sh = shared.clone();
    let count_in = req.count_in.clamp(0.0, 10.0);
    let picture = std::thread::Builder::new()
        .name("hollistic-record-pictures".into())
        .spawn(move || pictures(open, sh, fps, count_in, ready_tx, go_rx, frame_tx))
        .map_err(|e| format!("Couldn't start recording: {e}"))?;
    let stop_pictures = |picture: JoinHandle<()>, go: &mpsc::Sender<bool>| {
        let _ = go.send(false);
        let _ = picture.join();
    };
    let (sw, sh_) = match ready_rx.recv_timeout(Duration::from_secs(20)) {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            stop_pictures(picture, &go_tx);
            return Err(e);
        }
        Err(_) => {
            shared.stop.store(true, Ordering::Relaxed);
            let _ = go_tx.send(false);
            return Err("The picture source didn't start in time.".into());
        }
    };
    let (w, h) = fit_size(sw, sh_, req.max_height);
    // The sound: the microphone (mono) and the computer's sound (stereo).
    let mut mixer = Mixer { mic: None, sys: None, out_channels: 1, level: 0.0 };
    if let Some((host, device)) = &req.mic {
        let feed = MicFeed::new();
        match host.open(device, feed.clone()) {
            Ok(o) => {
                feed.limit(o.format.rate as usize * usize::from(o.format.channels.max(1)) * SOUND_SECONDS);
                lock(&shared.status).mic = Some(o.name.clone());
                mixer.mic = Some(Mic {
                    feed,
                    stream: o.stream,
                    down: Downmix::new(usize::from(o.format.channels.max(1))),
                    rs: Resample::new(o.format.rate.max(1)),
                    buf: Default::default(),
                    raw: vec![],
                    mono: vec![],
                });
            }
            Err(e) => {
                stop_pictures(picture, &go_tx);
                return Err(format!("{e} (or turn the microphone off to record without it)"));
            }
        }
    }
    if req.system_audio
        && let Some(open_sound) = sound
    {
        let input: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
        let sink_buf = input.clone();
        let cap = Arc::new(AtomicU64::new(0));
        let cap2 = cap.clone();
        let sink = Box::new(move |s: &[f32]| {
            let mut b = lock(&sink_buf);
            if (b.len() + s.len()) as u64 <= cap2.load(Ordering::Relaxed).max(1 << 16) {
                b.extend_from_slice(s);
            }
        });
        match open_sound(sink) {
            Ok(handle) => {
                let channels = usize::from(handle.channels().max(1));
                cap.store((handle.rate() as usize * channels * SOUND_SECONDS) as u64, Ordering::Relaxed);
                mixer.sys = Some(Sys {
                    input,
                    channels,
                    rs: [Resample::new(handle.rate().max(1)), Resample::new(handle.rate().max(1))],
                    buf: Default::default(),
                    handle,
                });
                mixer.out_channels = 2;
                lock(&shared.status).system_audio = true;
            }
            Err(e) => shared.note(format!("The computer's sound isn't in this recording: {e}")),
        }
    }
    let with_sound = mixer.mic.is_some() || mixer.sys.is_some();
    let opts = MovieOptions { width: w, height: h, fps, kbps: 0, audio: with_sound.then_some((RATE, mixer.out_channels as u32)), encoder: RecordEncoder::Auto };
    let writer = match MovieWriter::create(&req.path, opts) {
        Ok(m) => m,
        Err(e) => {
            mixer.stop();
            stop_pictures(picture, &go_tx);
            return Err(format!("Couldn't create the recording's file: {e}"));
        }
    };
    {
        let mut st = lock(&shared.status);
        st.phase = if count_in > 0.0 { "countIn" } else { "waiting" };
        st.count_in = count_in;
        st.width = w;
        st.height = h;
        st.fps = fps;
        st.encoder = writer.encoder().to_string();
    }
    let sh = shared.clone();
    let (free, min_free, path) = (req.free_space.clone(), req.min_free, req.path.clone());
    let encoder = std::thread::Builder::new()
        .name("hollistic-record-encode".into())
        .spawn(move || encode(writer, mixer, frame_rx, sh, (w, h), free, min_free, path))
        .map_err(|e| format!("Couldn't start recording: {e}"));
    let encoder = match encoder {
        Ok(t) => t,
        Err(e) => {
            stop_pictures(picture, &go_tx);
            let _ = std::fs::remove_file(&req.path);
            return Err(e);
        }
    };
    let _ = go_tx.send(true);
    Ok(Box::new(Running { shared, picture: Some(picture), encoder: Some(encoder), path: req.path }))
}

/// Whether `p` has a size and all of its pixels.
fn usable(p: &Picture) -> bool {
    p.width > 0 && p.height > 0 && p.bgra.len() >= p.width as usize * p.height as usize * 4
}

/// The picture thread (see the module doc).
fn pictures(
    open: Opener,
    sh: Arc<Shared>,
    fps: u32,
    count_in: f64,
    ready: mpsc::Sender<Result<(u32, u32), String>>,
    go: mpsc::Receiver<bool>,
    tx: SyncSender<Msg>,
) {
    let mut src = match open() {
        Ok(s) => s,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let (w, h) = src.size();
    if w == 0 || h == 0 {
        let _ = ready.send(Err("The picture source has no size.".into()));
        return;
    }
    let _ = ready.send(Ok((w, h)));
    if !go.recv().unwrap_or(false) {
        return;
    }
    // Count in. The newest picture is kept: a screen where nothing moves is sent only once, so
    // one dropped here would leave the recording waiting for the next change.
    let mut latest: Option<Arc<Picture>> = None;
    let t_count = Instant::now();
    while !sh.stop.load(Ordering::Relaxed) {
        let left = count_in - t_count.elapsed().as_secs_f64();
        if left <= 0.0 {
            break;
        }
        lock(&sh.status).count_in = left;
        // Keep the newest picture fresh (a camera keeps sending).
        match src.grab() {
            Ok(Some(p)) if usable(&p) => latest = Some(Arc::new(p)),
            Ok(_) => {}
            Err(e) => {
                sh.fail(e);
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    {
        let mut st = lock(&sh.status);
        st.count_in = 0.0;
        if st.phase == "countIn" {
            st.phase = "waiting";
        }
    }
    let period = Duration::from_secs_f64(1.0 / f64::from(fps));
    let mut first: Option<u64> = None;
    let mut last_preview = Instant::now() - Duration::from_secs(1);
    let mut preview_serial = 0u64;
    let t0 = Instant::now();
    let mut k: u64 = 0;
    let mut end = 0u64;
    while !sh.stop.load(Ordering::Relaxed) {
        match src.grab() {
            Ok(Some(p)) if usable(&p) => latest = Some(Arc::new(p)),
            Ok(_) => {}
            Err(e) => {
                sh.fail(e);
                break;
            }
        }
        if let Some(pic) = &latest {
            let start = *first.get_or_insert_with(|| {
                sh.started.store(true, Ordering::Relaxed);
                lock(&sh.status).phase = "recording";
                k
            });
            let index = k.saturating_sub(start);
            // Ticks skipped since the last slot (a slow grab) are frames the movie lacks: counted
            // here, once the next slot is known, so ticks skipped after the last slot (past the
            // movie's end) are not.
            sh.dropped.fetch_add(index.saturating_sub(end), Ordering::Relaxed);
            end = index + 1;
            match tx.try_send(Msg::Frame(index, pic.clone())) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => {
                    sh.dropped.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Disconnected(_)) => break,
            }
            if last_preview.elapsed() >= Duration::from_millis(250) {
                last_preview = Instant::now();
                let pw = PREVIEW_W.min(pic.width).max(2);
                let ph = ((u64::from(pw) * u64::from(pic.height) / u64::from(pic.width.max(1))) as u32).clamp(2, 4096);
                preview_serial += 1;
                *lock(&sh.preview) =
                    Some(Preview { width: pw, height: ph, rgba: Arc::new(scale_bgra(&pic.bgra, pic.width, pic.height, pw, ph)), serial: preview_serial });
            }
        }
        // The next tick on the fixed clock; ticks missed (a slow grab) are skipped (and counted
        // as dropped when the next frame lands, above).
        k += 1;
        let due = t0 + period.mul_f64(k as f64);
        let now = Instant::now();
        if due > now {
            std::thread::sleep(due - now);
        } else {
            let behind = ((now - t0).as_secs_f64() * f64::from(fps)) as u64;
            k = k.max(behind);
        }
    }
    let _ = tx.send(Msg::End(end));
}

/// The encoder thread (see the module doc).
#[allow(clippy::too_many_arguments)]
fn encode(
    mut writer: MovieWriter,
    mut mixer: Mixer,
    rx: Receiver<Msg>,
    sh: Arc<Shared>,
    out: (u32, u32),
    free: Option<effectcraft_engine::commands::screen_record::cap::FreeSpace>,
    min_free: u64,
    path: PathBuf,
) -> Result<effectcraft_export::record::MovieDone, String> {
    let mut end = 0u64;
    let mut started = false;
    let mut space_at = Instant::now();
    loop {
        match rx.recv_timeout(Duration::from_millis(10)) {
            Ok(Msg::Frame(i, pic)) => {
                if !started {
                    started = true;
                    // Sound from before the first picture isn't part of the movie.
                    mixer.pull(false, &sh);
                }
                let rgba = scale_bgra(&pic.bgra, pic.width, pic.height, out.0, out.1);
                drop(pic);
                if let Err(e) = writer.write_frame(rgba, i) {
                    sh.fail(format!("The video encoder failed, so the recording stopped: {e}"));
                }
                end = i + 1;
                let mut st = lock(&sh.status);
                st.frames = writer.frames();
                st.seconds = end as f64 / f64::from(st.fps.max(1));
            }
            Ok(Msg::End(n)) => {
                end = end.max(n);
                break;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        mixer.pull(started && sh.started.load(Ordering::Relaxed), &sh);
        let sound = mixer.take(false);
        if !sound.is_empty()
            && let Err(e) = writer.write_audio(&sound)
        {
            sh.fail(format!("The recording couldn't be written: {e}"));
        }
        lock(&sh.status).level = mixer.level;
        if space_at.elapsed() >= SPACE_EVERY {
            space_at = Instant::now();
            if let Some(f) = free.as_ref().and_then(|f| f(&path))
                && f < min_free
            {
                sh.fail(effectcraft_engine::commands::voice_record::rec::DISK_FULL);
            }
        }
    }
    mixer.pull(started, &sh);
    let mut sound = mixer.take(true);
    sound.extend(mixer.finish());
    mixer.stop();
    if !sound.is_empty() {
        let _ = writer.write_audio(&sound);
    }
    writer.finish(end).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------- the hosts

/// A moving test picture instead of the screen or a camera, and a tone instead of the computer's
/// sound (tests, demos: `EFFECTCRAFT_FAKE_SCREEN=1`).
#[derive(Clone, Debug)]
pub struct SyntheticCapture {
    pub width: u32,
    pub height: u32,
    /// The source ends with this error after so many pictures (a window closing).
    pub fail_after: Option<u64>,
}

impl Default for SyntheticCapture {
    fn default() -> Self {
        SyntheticCapture { width: 640, height: 360, fail_after: None }
    }
}

struct SynthSource {
    w: u32,
    h: u32,
    n: u64,
    fail_after: Option<u64>,
}

impl VideoSource for SynthSource {
    fn size(&self) -> (u32, u32) {
        (self.w, self.h)
    }
    fn grab(&mut self) -> Result<Option<Picture>, String> {
        if self.fail_after.is_some_and(|f| self.n >= f) {
            return Err("The window being recorded was closed, so the recording stopped.".into());
        }
        let bar = (self.n as u32 * 8) % self.w.max(1);
        self.n += 1;
        let mut bgra = Vec::with_capacity((self.w * self.h * 4) as usize);
        for _ in 0..self.h {
            for x in 0..self.w {
                bgra.extend_from_slice(if x >= bar && x < bar + self.w / 10 { &[230, 230, 230, 255] } else { &[90, 40, 20, 255] });
            }
        }
        Ok(Some(Picture { width: self.w, height: self.h, bgra }))
    }
}

struct SynthSound {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl SystemSound for SynthSound {
    fn rate(&self) -> u32 {
        RATE
    }
    fn channels(&self) -> u16 {
        2
    }
    fn error(&self) -> Option<String> {
        None
    }
}

impl Drop for SynthSound {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn synth_sound(mut sink: Box<dyn FnMut(&[f32]) + Send>) -> Result<Box<dyn SystemSound>, String> {
    let stop = Arc::new(AtomicBool::new(false));
    let st = stop.clone();
    let thread = std::thread::Builder::new()
        .name("hollistic-fake-sound".into())
        .spawn(move || {
            let t0 = Instant::now();
            let mut sent = 0u64;
            while !st.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(10));
                let due = (t0.elapsed().as_secs_f64() * f64::from(RATE)) as u64;
                let buf: Vec<f32> = (sent..due)
                    .flat_map(|i| {
                        let v = ((i as f64) * 660.0 * std::f64::consts::TAU / f64::from(RATE)).sin() as f32 * 0.2;
                        [v, v]
                    })
                    .collect();
                sent = due;
                sink(&buf);
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(Box::new(SynthSound { stop, thread: Some(thread) }))
}

impl CaptureHost for SyntheticCapture {
    fn sources(&self) -> Sources {
        let one = |id: &str, name: &str| Source { id: id.into(), name: name.into(), width: self.width, height: self.height, primary: true, note: None };
        Sources {
            screens: vec![one("test-screen", "Test screen (no capture)")],
            windows: vec![Source { primary: false, ..one("test-window", "Test window") }],
            cameras: vec![one("test-camera", "Test camera")],
            system_audio: true,
            screen_error: None,
            camera_error: None,
        }
    }
    fn start(&self, req: Request) -> Result<Box<dyn Recording>, String> {
        let (w, h, fail_after) = (self.width, self.height, self.fail_after);
        let open: Opener = Box::new(move || Ok(Box::new(SynthSource { w, h, n: 0, fail_after }) as Box<dyn VideoSource>));
        start(open, Some(Box::new(synth_sound)), req)
    }
}

/// The desktop's capture: Windows.Graphics.Capture, Media Foundation and WASAPI loopback
/// through `native/wincapture` ("not supported" elsewhere).
pub struct DesktopCapture;

struct ScreenSource(effectcraft_wincapture::ScreenCapture);
struct CameraSource(effectcraft_wincapture::CameraCapture);

fn picture(f: effectcraft_wincapture::Frame) -> Picture {
    Picture { width: f.width, height: f.height, bgra: f.data }
}

impl VideoSource for ScreenSource {
    fn size(&self) -> (u32, u32) {
        self.0.size()
    }
    fn grab(&mut self) -> Result<Option<Picture>, String> {
        self.0.grab().map(|f| f.map(picture)).map_err(|e| e.0)
    }
}

impl VideoSource for CameraSource {
    fn size(&self) -> (u32, u32) {
        self.0.size()
    }
    fn grab(&mut self) -> Result<Option<Picture>, String> {
        self.0.grab().map(|f| f.map(picture)).map_err(|e| e.0)
    }
}

struct Loop(effectcraft_wincapture::Loopback);

impl SystemSound for Loop {
    fn rate(&self) -> u32 {
        self.0.rate()
    }
    fn channels(&self) -> u16 {
        self.0.channels()
    }
    fn error(&self) -> Option<String> {
        self.0.error()
    }
}

impl CaptureHost for DesktopCapture {
    fn sources(&self) -> Sources {
        use effectcraft_wincapture as wc;
        let mut out = Sources::default();
        if wc::supported() {
            match wc::displays() {
                Ok(d) => {
                    out.screens =
                        d.into_iter().map(|d| Source { id: d.id, name: d.name, width: d.width, height: d.height, primary: d.primary, note: None }).collect()
                }
                Err(e) => out.screen_error = Some(e.0),
            }
            if let Ok(w) = wc::windows() {
                out.windows = w
                    .into_iter()
                    .filter(|w| !w.own)
                    .map(|w| Source {
                        id: w.id,
                        note: w.minimized.then(|| "minimized: restore it to record it".to_string()),
                        name: w.title,
                        width: w.width,
                        height: w.height,
                        primary: false,
                    })
                    .collect();
            }
            out.system_audio = cfg!(windows);
        } else {
            out.screen_error = Some(wc::NOT_SUPPORTED.into());
        }
        match wc::cameras() {
            Ok(c) => out.cameras = c.into_iter().map(|c| Source { id: c.id, name: c.name, ..Source::default() }).collect(),
            Err(e) => out.camera_error = Some(e.0),
        }
        out
    }

    fn start(&self, req: Request) -> Result<Box<dyn Recording>, String> {
        use effectcraft_wincapture as wc;
        let (kind, source, cursor, max_h) = (req.kind, req.source.clone(), req.cursor, req.max_height);
        let open: Opener = Box::new(move || match kind {
            Kind::Screen => {
                wc::ScreenCapture::open(&wc::Target::Display(source), cursor).map(|c| Box::new(ScreenSource(c)) as Box<dyn VideoSource>).map_err(|e| e.0)
            }
            Kind::Window => {
                wc::ScreenCapture::open(&wc::Target::Window(source), cursor).map(|c| Box::new(ScreenSource(c)) as Box<dyn VideoSource>).map_err(|e| e.0)
            }
            Kind::Webcam => wc::CameraCapture::open(&source, max_h).map(|c| Box::new(CameraSource(c)) as Box<dyn VideoSource>).map_err(|e| e.0),
        });
        let sound: SoundOpener = Box::new(|sink| wc::Loopback::start(sink).map(|l| Box::new(Loop(l)) as Box<dyn SystemSound>).map_err(|e| e.0));
        start(open, Some(sound), req)
    }

    fn hide_own_windows(&self, hide: bool) -> usize {
        effectcraft_wincapture::hide_own_windows(hide)
    }
}

/// The capture host the desktop app registers: the real one, or a [`SyntheticCapture`] with
/// `EFFECTCRAFT_FAKE_SCREEN=1`.
pub fn host() -> Arc<dyn CaptureHost> {
    if std::env::var("EFFECTCRAFT_FAKE_SCREEN").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) {
        return Arc::new(SyntheticCapture::default());
    }
    Arc::new(DesktopCapture)
}

#[cfg(test)]
#[path = "recorder_tests.rs"]
mod tests;
