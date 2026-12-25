//! Audio preview output through cpal (the device and channel mapping chosen in Settings ▸ Audio;
//! the default output device when none is set or it is gone).
//!
//! cpal streams are not `Send` on every platform, so each preview runs its stream on a small
//! dedicated thread that owns it until stopped. The callback pulls interleaved stereo from the
//! frontend's [`AudioFeed`] and maps it onto the device's channels (mono: L+R average; extra
//! channels: silence), converting to the device's sample format.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SizedSample};
use effectcraft_ui_egui::audio::{AudioDevice, AudioFeed, AudioOutput};

/// Device callback period: about 10 ms, clamped so Pulse/PipeWire/ALSA does not open a
/// multi-hundred-millisecond default buffer that plays as silence at the start of preview.
fn preferred_buffer_frames(rate: u32) -> u32 {
    (rate / 100).clamp(256, 2048)
}

/// The callback's stereo buffer, in frames: the fixed period when one is set, else
/// 8192 (WASAPI's shared-mode period is 480 at 48 kHz; a default buffer is rarely above 4096).
fn prealloc_frames(cfg: &cpal::StreamConfig) -> usize {
    match cfg.buffer_size {
        cpal::BufferSize::Fixed(n) => (n as usize).max(PREALLOC_FRAMES),
        cpal::BufferSize::Default => PREALLOC_FRAMES,
    }
}

const PREALLOC_FRAMES: usize = 8192;

/// The callbacks of a Play's first [`LEAD_IN_SECONDS`] kept for the
/// lead-in summary (at most this many: about 2.5 s of 10 ms periods).
const LEAD_IN_CALLBACKS: usize = 256;
/// How much of each Play's sound the lead-in summary covers.
const LEAD_IN_SECONDS: f64 = 1.0;

/// When the last preview stream stopped (how long the device sat idle
/// before the next Play).
static LAST_STOP: Mutex<Option<Instant>> = Mutex::new(None);
/// The last Play's lead-in summary and how long after the stream started
/// its first callback ran (ms; the ignored `measure_the_lead_in` reads it).
static LAST_LEAD_IN: Mutex<Option<(LeadIn, f64)>> = Mutex::new(None);

/// One device callback of a Play's first second: its callback and playback
/// instants (seconds from the first callback's callback instant, as the device reports them) and
/// the frames it pulled.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Callback {
    at: f64,
    play: f64,
    frames: u32,
}

/// What a Play's first callbacks say about the start of its sound.
#[derive(Clone, Copy, Debug, PartialEq)]
struct LeadIn {
    callbacks: usize,
    /// The first callback's device latency (its playback instant minus its callback instant), ms.
    first_latency_ms: f64,
    /// The median device latency of the later half of the callbacks, ms.
    steady_latency_ms: f64,
    /// The longest the device's playback timeline ran ahead of the frames handed to it (each
    /// callback's playback instant against the first one's plus the frames pulled before it): a
    /// gap the device played (or reported) that the frames don't account for, ms; 0 without one.
    unheard_ms: f64,
    /// The longest time between two callbacks, ms.
    max_gap_ms: f64,
}

/// The lead-in summary of `cbs` at `rate` (`None` without callbacks).
fn lead_in(cbs: &[Callback], rate: u32) -> Option<LeadIn> {
    let first = cbs.first()?;
    let rate = f64::from(rate.max(1));
    let (mut pulled, mut unheard, mut gap) = (0.0f64, 0.0f64, 0.0f64);
    for (k, c) in cbs.iter().enumerate() {
        unheard = unheard.max(c.play - first.play - pulled / rate);
        if let Some(prev) = k.checked_sub(1).and_then(|p| cbs.get(p)) {
            gap = gap.max(c.at - prev.at);
        }
        pulled += f64::from(c.frames);
    }
    let mut late: Vec<f64> = cbs.iter().skip(cbs.len() / 2).map(|c| c.play - c.at).collect();
    late.sort_by(f64::total_cmp);
    let steady = late.get(late.len() / 2).copied().unwrap_or(first.play - first.at);
    Some(LeadIn {
        callbacks: cbs.len(),
        first_latency_ms: (first.play - first.at) * 1000.0,
        steady_latency_ms: steady * 1000.0,
        unheard_ms: unheard * 1000.0,
        max_gap_ms: gap * 1000.0,
    })
}

/// What the callback hands the stream's thread once the first second is
/// pulled: its callbacks and when the first one ran.
struct LeadInLog {
    callbacks: Vec<Callback>,
    first_at: Option<Instant>,
}

/// Log a Play's lead-in: one line at info, every callback at debug.
fn log_lead_in(l: &LeadInLog, rate: u32, played_at: Instant, idle: Option<Duration>) {
    let Some(s) = lead_in(&l.callbacks, rate) else { return };
    let first = l.first_at.map_or(f64::NAN, |t| t.saturating_duration_since(played_at).as_secs_f64() * 1000.0);
    let idle = idle.map_or("the first stream of this run".to_string(), |d| format!("{:.1} s after the last stream stopped", d.as_secs_f64()));
    log::info!(
        "audio output: Play's first second: {} callbacks, the first {first:.1} ms after the stream started; device latency {:.1} ms at the start, {:.1} ms later; unheard lead-in {:.1} ms; longest callback gap {:.1} ms ({idle})",
        s.callbacks,
        s.first_latency_ms,
        s.steady_latency_ms,
        s.unheard_ms,
        s.max_gap_ms,
    );
    if let Ok(mut g) = LAST_LEAD_IN.lock() {
        *g = Some((s, first));
    }
    let mut pulled = 0u64;
    for c in &l.callbacks {
        log::debug!("audio output: callback at {:.2} ms, playback at {:.2} ms, {} frames ({pulled} pulled before)", c.at * 1000.0, c.play * 1000.0, c.frames);
        pulled += u64::from(c.frames);
    }
}

/// Wait until the feeder has mixed a block, or until preview is stopped. Starting the stream
/// before that fills the device with silence, so the first real samples are heard late.
fn wait_to_play(feed: &AudioFeed, stop: &mpsc::Receiver<()>) -> bool {
    loop {
        if feed.queued_frames() > 0 {
            return true;
        }
        match stop.recv_timeout(Duration::from_millis(2)) {
            Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => return false,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}

pub struct CpalOut {
    out: AudioOutput,
    rate: u32,
    latency: Arc<AtomicU64>,
    /// Why the stream stopped for good ([`AudioDevice::failed`]).
    failed: Failed,
    stop: Option<mpsc::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

/// Names of the output devices (Settings ▸ Audio).
pub fn devices() -> Vec<String> {
    let host = cpal::default_host();
    #[allow(deprecated)]
    host.output_devices().map(|d| d.filter_map(|d| d.name().ok()).collect()).unwrap_or_default()
}

/// The named output device, or the default one.
fn device(name: &str) -> Option<cpal::Device> {
    let host = cpal::default_host();
    if !name.is_empty() {
        #[allow(deprecated)]
        let found = host.output_devices().ok().and_then(|mut d| d.find(|d| d.name().ok().as_deref() == Some(name)));
        if found.is_some() {
            return found;
        }
    }
    host.default_output_device()
}

/// Open the output device (`None` without one).
pub fn open(out: &AudioOutput) -> Option<Box<dyn AudioDevice>> {
    let dev = device(&out.device)?;
    let cfg = dev.default_output_config().ok()?;
    // Settings ▸ Audio ▸ Preview Sample Rate: open the device at that rate when it supports it
    // (otherwise the preview is mixed at that rate and resampled to the device's).
    let supports = |r: u32| {
        dev.supported_output_configs()
            .map(|mut c| c.any(|c| c.channels() == cfg.channels() && c.min_sample_rate().0 <= r && r <= c.max_sample_rate().0))
            .unwrap_or(false)
    };
    let rate = if out.rate > 0 && supports(out.rate) { out.rate } else { cfg.sample_rate().0 };
    Some(Box::new(CpalOut { out: out.clone(), rate, latency: Arc::new(AtomicU64::new(0)), failed: Failed::default(), stop: None, thread: None }))
}

fn run<T: SizedSample + FromSample<f32>>(
    dev: &cpal::Device,
    cfg: &cpal::StreamConfig,
    feed: Arc<AudioFeed>,
    latency: Arc<AtomicU64>,
    map: (usize, usize),
    lead: mpsc::SyncSender<LeadInLog>,
    failed: Failed,
) -> Result<cpal::Stream, String> {
    let ch = cfg.channels as usize;
    // Output mapping: device channels (0-based) for left and right; out of range → 1 and 2.
    let (left, right) = if map.0 < ch && map.1 < ch { map } else { (0, 1) };
    let rate = cfg.sample_rate.0 as f64;
    // Sized before the stream starts: the callback allocates only if the device asks
    // for more than this (logged once).
    let mut stereo: Vec<f32> = vec![0.0; 2 * prealloc_frames(cfg)];
    let mut grew = false;
    // The first second's callbacks, sized before the stream starts.
    let mut lead_in = LeadInLog { callbacks: Vec::with_capacity(LEAD_IN_CALLBACKS), first_at: None };
    let (mut base, mut pulled, mut lead_done) = (None::<cpal::StreamInstant>, 0u64, false);
    // The device's name for the status line when it goes away.
    #[allow(deprecated)]
    let shown = dev.name().unwrap_or_default();
    dev.build_output_stream(
        cfg,
        move |out: &mut [T], info: &cpal::OutputCallbackInfo| {
            let frames = out.len() / ch.max(1);
            if stereo.len() < frames * 2 {
                if !grew {
                    grew = true;
                    log::warn!("audio output: the device asked for {frames} frames at once; resizing the buffer in the callback");
                }
                stereo.resize(frames * 2, 0.0);
            }
            let stereo = stereo.get_mut(..frames * 2).unwrap_or_default();
            feed.pull(stereo);
            for (f, s) in out.chunks_mut(ch.max(1)).zip(stereo.as_chunks::<2>().0.iter()) {
                for (c, o) in f.iter_mut().enumerate() {
                    // Mono devices, or left and right mapped to the same channel, get the mix.
                    let v = if ch == 1 || (c == left && c == right) {
                        (s[0] + s[1]) * 0.5
                    } else if c == left {
                        s[0]
                    } else if c == right {
                        s[1]
                    } else {
                        0.0
                    };
                    *o = T::from_sample(v.clamp(-1.0, 1.0));
                }
            }
            // Frames between "handed over" and "audible": device latency plus this buffer.
            let ts = info.timestamp();
            let dev_lat = ts.playback.duration_since(&ts.callback).map(|d| d.as_secs_f64()).unwrap_or(0.0);
            latency.store((dev_lat * rate) as u64 + frames as u64, Ordering::Relaxed);
            // The first second's callbacks, handed over once (no logging or
            // allocation here: the buffer was sized above).
            if !lead_done {
                let b = *base.get_or_insert(ts.callback);
                if lead_in.first_at.is_none() {
                    lead_in.first_at = Some(Instant::now());
                }
                let since = |t: &cpal::StreamInstant| t.duration_since(&b).map_or(0.0, |d| d.as_secs_f64());
                if lead_in.callbacks.len() < LEAD_IN_CALLBACKS {
                    lead_in.callbacks.push(Callback { at: since(&ts.callback), play: since(&ts.playback), frames: frames as u32 });
                }
                pulled += frames as u64;
                if pulled as f64 >= rate * LEAD_IN_SECONDS || lead_in.callbacks.len() >= LEAD_IN_CALLBACKS {
                    lead_done = true;
                    let _ = lead.try_send(std::mem::replace(&mut lead_in, LeadInLog { callbacks: Vec::new(), first_at: None }));
                }
            }
        },
        // The stream ends after an error (cpal on WASAPI): `failed` tells the preview.
        move |e| {
            log::warn!("audio output: {e}");
            note_failure(&failed, &shown, &e);
        },
        None,
    )
    .map_err(|e| e.to_string())
}

impl AudioDevice for CpalOut {
    fn sample_rate(&self) -> u32 {
        self.rate
    }

    fn start(&mut self, feed: Arc<AudioFeed>) -> Result<(), String> {
        self.stop();
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
        let latency = self.latency.clone();
        let failed = self.failed.clone();
        if let Ok(mut f) = failed.lock() {
            *f = None;
        }
        let rate = self.rate;
        let name = self.out.device.clone();
        let map = ((self.out.left.max(1) - 1) as usize, (self.out.right.max(1) - 1) as usize);
        let (lead_tx, lead_rx) = mpsc::sync_channel::<LeadInLog>(1);
        let thread = std::thread::Builder::new()
            .name("ec-audio-out".into())
            .spawn(move || {
                let Some(dev) = device(&name) else {
                    let _ = ready_tx.send(Err("no audio output device".into()));
                    return;
                };
                let sup = match dev.default_output_config() {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.to_string()));
                        return;
                    }
                };
                let mut cfg: cpal::StreamConfig = sup.config();
                cfg.sample_rate = cpal::SampleRate(rate);
                // A short period only where the default one is long (ALSA/PulseAudio on Linux),
                // and only within what the device reports it takes.
                if cfg!(target_os = "linux") {
                    let want = preferred_buffer_frames(rate);
                    cfg.buffer_size = match sup.buffer_size() {
                        cpal::SupportedBufferSize::Range { min, max } if *min <= *max => cpal::BufferSize::Fixed(want.clamp(*min, *max)),
                        _ => cpal::BufferSize::Default,
                    };
                }
                let build = |cfg: &cpal::StreamConfig| match sup.sample_format() {
                    cpal::SampleFormat::F32 => run::<f32>(&dev, cfg, feed.clone(), latency.clone(), map, lead_tx.clone(), failed.clone()),
                    cpal::SampleFormat::I16 => run::<i16>(&dev, cfg, feed.clone(), latency.clone(), map, lead_tx.clone(), failed.clone()),
                    cpal::SampleFormat::U16 => run::<u16>(&dev, cfg, feed.clone(), latency.clone(), map, lead_tx.clone(), failed.clone()),
                    cpal::SampleFormat::I32 => run::<i32>(&dev, cfg, feed.clone(), latency.clone(), map, lead_tx.clone(), failed.clone()),
                    f => Err(format!("unsupported sample format {f:?}")),
                };
                let stream = match build(&cfg) {
                    Ok(s) => s,
                    Err(_) => {
                        // Some hosts reject a fixed period; a large default still plays, just later.
                        cfg.buffer_size = cpal::BufferSize::Default;
                        match build(&cfg) {
                            Ok(s) => s,
                            Err(e) => {
                                let _ = ready_tx.send(Err(e));
                                return;
                            }
                        }
                    }
                };
                let _ = ready_tx.send(Ok(()));
                if !wait_to_play(&feed, &stop_rx) {
                    return;
                }
                // How long the device sat idle since the last stream.
                let idle = LAST_STOP.lock().ok().and_then(|g| *g).map(|t| t.elapsed());
                let played_at = Instant::now();
                if let Err(e) = stream.play() {
                    log::warn!("audio output: {e}");
                    note_play_failure(&failed, &dev, e);
                    return;
                }
                // The first second's lead-in, logged here (off the device's
                // callback) while waiting for Stop.
                let mut logged = false;
                loop {
                    match stop_rx.recv_timeout(Duration::from_millis(50)) {
                        Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                    }
                    if !logged && let Ok(l) = lead_rx.try_recv() {
                        logged = true;
                        log_lead_in(&l, rate, played_at, idle);
                    }
                }
                drop(stream);
                if let Ok(mut g) = LAST_STOP.lock() {
                    *g = Some(Instant::now());
                }
            })
            .map_err(|e| e.to_string())?;
        self.stop = Some(stop_tx);
        self.thread = Some(thread);
        ready_rx.recv().map_err(|e| e.to_string())?
    }

    fn stop(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }

    fn latency_frames(&self) -> u64 {
        self.latency.load(Ordering::Relaxed)
    }

    /// The stream's error, once it reported one (it has ended then).
    fn failed(&self) -> Option<String> {
        self.failed.lock().ok().and_then(|f| f.clone())
    }
}

/// Why a stream stopped for good (its first error), for [`AudioDevice::failed`].
type Failed = Arc<Mutex<Option<String>>>;

/// Keep the first error of the stream on device `name` in `failed`, in words for
/// the status line.
fn note_failure(failed: &Failed, name: &str, e: &cpal::StreamError) {
    let name = if name.is_empty() { "the audio output".to_string() } else { format!("the audio output \"{name}\"") };
    let why = match e {
        cpal::StreamError::DeviceNotAvailable => format!("{name} is no longer available (unplugged or switched off)"),
        cpal::StreamError::BackendSpecific { err } => format!("{name} stopped ({})", err.description),
    };
    if let Ok(mut f) = failed.lock()
        && f.is_none()
    {
        *f = Some(why);
    }
}

/// A stream that wouldn't start (the device went between opening and
/// playing): it never pulls, so the preview's no-pull watchdog (which counts from the first
/// pull) never saw it and the playhead froze at the start.
fn note_play_failure(failed: &Failed, dev: &cpal::Device, e: cpal::PlayStreamError) {
    #[allow(deprecated)]
    let name = dev.name().unwrap_or_default();
    note_failure(failed, &name, &play_error(e));
}

/// A [`cpal::PlayStreamError`] as the stream error it amounts to.
fn play_error(e: cpal::PlayStreamError) -> cpal::StreamError {
    match e {
        cpal::PlayStreamError::DeviceNotAvailable => cpal::StreamError::DeviceNotAvailable,
        cpal::PlayStreamError::BackendSpecific { err } => cpal::StreamError::BackendSpecific { err },
    }
}

impl Drop for CpalOut {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preferred_buffer_is_about_ten_milliseconds() {
        assert_eq!(preferred_buffer_frames(48_000), 480);
        assert_eq!(preferred_buffer_frames(8_000), 256);
        assert_eq!(preferred_buffer_frames(192_000), 1920);
    }

    /// The callback's buffer is sized before the stream starts.
    #[test]
    fn the_stereo_buffer_covers_the_period_before_the_stream_starts() {
        let cfg = |b| cpal::StreamConfig { channels: 2, sample_rate: cpal::SampleRate(48_000), buffer_size: b };
        assert_eq!(prealloc_frames(&cfg(cpal::BufferSize::Default)), 8192);
        assert_eq!(prealloc_frames(&cfg(cpal::BufferSize::Fixed(480))), 8192);
        assert_eq!(prealloc_frames(&cfg(cpal::BufferSize::Fixed(16_384))), 16_384);
    }

    /// The lead-in summary: a device that plays every frame it is handed
    /// right after the previous one reports no unheard lead-in; one whose playback instants jump
    /// 120 ms past the frames handed over (a wake-up gap) reports it, with the latencies and the
    /// longest gap between callbacks.
    #[test]
    fn the_lead_in_summary_reports_an_unheard_gap_from_the_device_instants() {
        assert_eq!(lead_in(&[], 48_000), None);
        // 10 ms callbacks of 480 frames at 48 kHz, each played 20 ms after its callback.
        let steady: Vec<Callback> = (0..100).map(|k| Callback { at: k as f64 * 0.01, play: k as f64 * 0.01 + 0.02, frames: 480 }).collect();
        let s = lead_in(&steady, 48_000).unwrap();
        assert_eq!(s.callbacks, 100);
        assert!(s.unheard_ms.abs() < 1e-6, "{s:?}");
        assert!((s.first_latency_ms - 20.0).abs() < 1e-6 && (s.steady_latency_ms - 20.0).abs() < 1e-6, "{s:?}");
        assert!((s.max_gap_ms - 10.0).abs() < 1e-6, "{s:?}");
        // From the fourth callback on, the device plays 120 ms later than the frames say.
        let gap: Vec<Callback> = steady.iter().enumerate().map(|(k, c)| Callback { play: c.play + if k >= 3 { 0.12 } else { 0.0 }, ..*c }).collect();
        let s = lead_in(&gap, 48_000).unwrap();
        assert!((s.unheard_ms - 120.0).abs() < 1e-6, "{s:?}");
        assert!((s.first_latency_ms - 20.0).abs() < 1e-6 && (s.steady_latency_ms - 140.0).abs() < 1e-6, "{s:?}");
        // A device that takes a burst up front (its buffer filled at once) leaves nothing unheard.
        let burst: Vec<Callback> = (0..10)
            .map(|k| Callback { at: k as f64 * 0.001, play: 0.02 + if k < 5 { k as f64 * 0.01 } else { 0.05 + (k - 5) as f64 * 0.01 }, frames: 480 })
            .collect();
        let s = lead_in(&burst, 48_000).unwrap();
        assert!(s.unheard_ms <= 1e-6, "{s:?}");
    }

    /// A stream error (the stream has ended then) is kept for the preview, naming
    /// the device; the first one stays.
    #[test]
    fn a_stream_error_is_kept_for_the_preview_and_names_the_device() {
        let failed = Failed::default();
        note_failure(&failed, "Headphones (USB)", &cpal::StreamError::DeviceNotAvailable);
        let why = failed.lock().unwrap().clone().unwrap();
        assert!(why.contains("\"Headphones (USB)\"") && why.contains("no longer available"), "{why}");
        let later = cpal::StreamError::BackendSpecific { err: cpal::BackendSpecificError { description: "later".into() } };
        note_failure(&failed, "Headphones (USB)", &later);
        assert_eq!(failed.lock().unwrap().as_deref(), Some(why.as_str()), "the first error stays");
        let other = Failed::default();
        note_failure(&other, "", &later);
        assert_eq!(other.lock().unwrap().as_deref(), Some("the audio output stopped (later)"));
    }

    /// A stream that wouldn't start is kept as a failure in the same words
    /// (the preview's watchdog counts from a first pull, which never came).
    #[test]
    fn a_stream_that_wont_play_is_kept_as_a_failure() {
        let failed = Failed::default();
        note_failure(&failed, "Speakers", &play_error(cpal::PlayStreamError::DeviceNotAvailable));
        assert_eq!(failed.lock().unwrap().as_deref(), Some("the audio output \"Speakers\" is no longer available (unplugged or switched off)"));
        let other = Failed::default();
        let err = cpal::BackendSpecificError { description: "AUDCLNT_E_DEVICE_IN_USE".into() };
        note_failure(&other, "", &play_error(cpal::PlayStreamError::BackendSpecific { err }));
        assert_eq!(other.lock().unwrap().as_deref(), Some("the audio output stopped (AUDCLNT_E_DEVICE_IN_USE)"));
    }

    #[test]
    fn wait_to_play_returns_once_the_feeder_has_samples() {
        let feed = Arc::new(AudioFeed::default());
        let (_tx, rx) = mpsc::channel();
        let f = feed.clone();
        let h = std::thread::spawn(move || wait_to_play(&f, &rx));
        assert_eq!(feed.queued_frames(), 0);
        std::thread::sleep(Duration::from_millis(20));
        feed.push(&[0.1, 0.2]);
        assert!(h.join().unwrap());
        assert_eq!(feed.queued_frames(), 1);
    }

    #[test]
    fn wait_to_play_stops_without_samples() {
        let feed = AudioFeed::default();
        let (tx, rx) = mpsc::channel();
        let h = std::thread::spawn(move || wait_to_play(&feed, &rx));
        tx.send(()).unwrap();
        assert!(!h.join().unwrap());
    }

    /// The real output device's lead-in (the default one, or
    /// `EFFECTCRAFT_PROBE_DEVICE`): a 2 s Play of silence after the device sat idle for
    /// `EFFECTCRAFT_PROBE_IDLE_S` seconds (default 30), then three Plays right after one another.
    /// Prints each Play's summary. `cargo test -p effectcraft --profile gate --bin effectcraft
    /// measure_the_lead_in -- --ignored --nocapture`.
    #[test]
    #[ignore = "measurement: prints numbers, run with --ignored --nocapture"]
    fn measure_the_lead_in() {
        let name = std::env::var("EFFECTCRAFT_PROBE_DEVICE").unwrap_or_default();
        let idle: u64 = std::env::var("EFFECTCRAFT_PROBE_IDLE_S").ok().and_then(|s| s.parse().ok()).unwrap_or(30);
        let out = AudioOutput { device: name.clone(), left: 1, right: 2, rate: 48_000 };
        let mut dev = open(&out).expect("an output device");
        let rate = dev.sample_rate();
        std::thread::sleep(Duration::from_secs(idle));
        for k in 0..4 {
            *LAST_LEAD_IN.lock().unwrap() = None;
            let feed = Arc::new(AudioFeed::for_rate(rate));
            feed.push(&vec![0.0; 2 * rate as usize]);
            dev.start(feed.clone()).expect("the stream starts");
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(2) {
                if feed.queued_frames() < rate as usize / 2 {
                    feed.push(&vec![0.0; rate as usize]);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            dev.stop();
            let after = if k == 0 { format!("after {idle} s idle") } else { "right after the last Play".into() };
            eprintln!("device {name:?} at {rate} Hz, Play {k} ({after}): {:?}", LAST_LEAD_IN.lock().unwrap().take());
        }
    }

    /// The real output device (Settings ▸ Audio's, from `EFFECTCRAFT_PROBE_DEVICE`;
    /// empty: the system default) playing 5 s of silence: the callback sizes and intervals, the
    /// latency it reports per callback, the underruns, and the priorities of this process's threads
    /// while it plays (cpal's WASAPI thread asks for TIME_CRITICAL, base priority 15). Changes no
    /// setting. `cargo test -p effectcraft --profile gate --bin effectcraft measure_the_output_device
    /// -- --ignored --nocapture`.
    #[test]
    #[ignore = "measurement: prints numbers, run with --ignored --nocapture"]
    fn measure_the_output_device() {
        use std::collections::BTreeMap;
        let name = std::env::var("EFFECTCRAFT_PROBE_DEVICE").unwrap_or_default();
        let out = AudioOutput { device: name.clone(), left: 1, right: 2, rate: 48_000 };
        let mut dev = open(&out).expect("an output device");
        let rate = dev.sample_rate();
        let feed = Arc::new(AudioFeed::for_rate(rate));
        feed.push(&vec![0.0; rate as usize]);
        dev.start(feed.clone()).expect("the stream starts");
        let (mut sizes, mut latencies, mut gaps) = (BTreeMap::new(), BTreeMap::new(), vec![]);
        let mut last = None;
        let mut short = vec![];
        // The thread list is read on its own thread: PowerShell takes about a second, which would
        // run the queue dry.
        let pid = std::process::id();
        let lister = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(2500));
            let ps = format!(
                "(Get-Process -Id {pid}).Threads | ForEach-Object {{ \"$($_.Id) base=$($_.BasePriority) now=$($_.CurrentPriority) $($_.PriorityLevel)\" }}"
            );
            std::process::Command::new("powershell.exe")
                .args(["-NoProfile", "-Command", &ps])
                .output()
                .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                .unwrap_or_else(|e| format!("powershell: {e}"))
        });
        let t0 = std::time::Instant::now();
        while t0.elapsed() < Duration::from_secs(5) {
            if feed.queued_frames() < rate as usize / 2 {
                feed.push(&vec![0.0; rate as usize / 2]);
            }
            if let Some(st) = feed.stamp().filter(|st| Some(st.at_ns) != last) {
                last = Some(st.at_ns);
                *sizes.entry(st.frames).or_insert(0u32) += 1;
                if st.real < st.frames {
                    short.push((st.real, st.frames, feed.queued_frames()));
                }
                *latencies.entry(dev.latency_frames()).or_insert(0u32) += 1;
                if st.interval_ns > 0 {
                    gaps.push(st.interval_ns as f64 / 1e6);
                }
            }
            std::thread::sleep(Duration::from_micros(500));
        }
        dev.stop();
        let threads = lister.join().unwrap_or_default();
        gaps.sort_by(f64::total_cmp);
        let pct = |p: f64| gaps.get(((gaps.len().saturating_sub(1)) as f64 * p) as usize).copied().unwrap_or(0.0);
        eprintln!("device {name:?} at {rate} Hz");
        eprintln!("callback frames: {sizes:?}");
        eprintln!("reported latency (frames): {latencies:?}");
        eprintln!("callback interval ms: p5 {:.2}, median {:.2}, p95 {:.2}, max {:.2}", pct(0.05), pct(0.5), pct(0.95), pct(1.0));
        eprintln!("underruns: {} (short pulls seen, real / asked / queued after: {:?})", feed.underruns(), short.iter().take(8).collect::<Vec<_>>());
        eprintln!(
            "threads while playing:
{threads}"
        );
    }
}
