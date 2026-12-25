//! Real-time audio preview.
//!
//! The frontend owns no audio API: the native app supplies an [`AudioDevice`] (cpal) through
//! [`crate::Hooks::audio_device`], the web app one on Web Audio. During preview playback an
//! [`AudioPlayback`] runs a feeder thread (wasm32: [`AudioPlayback::pump`] every UI frame) that
//! mixes the composition ahead of the device with the same mixdown export uses
//! (`effectcraft_render::audio::mix_comp`: Audio switch, solo, Audio Levels, audio effects) and
//! pushes it into an [`AudioFeed`]; the device callback pulls from the feed.
//!
//! **A/V sync:** while audio plays, the audio clock drives playback. The clock is the number of
//! sample frames the device has actually consumed (underruns do not advance it) minus the
//! device's output latency, mapped through the work-area loop ([`clock_sample`]); the viewer
//! shows the comp frame at that time ([`AudioPlayback::clock_time`]), dropping video frames rather
//! than drifting.
//!
//! The feed also tracks per-channel peaks for the Audio panel's VU meters ([`Meter`]).
//!
//! **Scrubbing:** Ctrl/Cmd-dragging the current-time indicator plays a short snippet of the mix
//! at each new frame ([`AudioScrub`], `playback.scrubAudio`), as in After Effects.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use effectcraft_engine::effects::loudness::{LoudnessMeter, Snapshot};
use effectcraft_engine::project::ItemId;
use effectcraft_engine::project::{GroupKind, ItemKind, Layer, LayerSource, Project, PropGroup}; // 9400
use effectcraft_engine::render::audio::{AudioChunks, Taps};
use effectcraft_engine::time::{FrameRate, Tick};

use crate::audio_ring::AudioRing;
use crate::frames::RenderSource;

// The preview's resampling, continuous across blocks.
mod block_resample;
use block_resample::BlockResampler;

/// An audio output (implemented by the native app with cpal).
pub trait AudioDevice: Send {
    /// Device sample rate in Hz.
    fn sample_rate(&self) -> u32;
    /// Start pulling interleaved stereo frames from `feed` (see [`AudioFeed::pull`]).
    fn start(&mut self, feed: Arc<AudioFeed>) -> Result<(), String>;
    fn stop(&mut self);
    /// Output latency in sample frames (device buffering), for A/V sync.
    fn latency_frames(&self) -> u64 {
        0
    }
    /// Called every UI frame while playing: devices without an audio thread of their own (Web
    /// Audio) move queued samples to the output here.
    fn pump(&mut self) {}
    /// Why the output stopped for good (unplugged, invalidated), naming the
    /// device; `None` while it plays. The preview then plays on without sound.
    fn failed(&self) -> Option<String> {
        None
    }
}

/// Opens the default output device (`None` when there is none).
pub type AudioDeviceFactory = Box<dyn Fn(&AudioOutput) -> Option<Box<dyn AudioDevice>>>;

/// Which output to open (Settings ▸ Audio): device name (empty = the system default) and the
/// 1-based device channels for left and right.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioOutput {
    pub device: String,
    pub left: u32,
    pub right: u32,
    /// Preview Sample Rate: devices that support it are opened at this rate.
    pub rate: u32,
}

impl AudioOutput {
    pub fn from_prefs(p: &effectcraft_engine::prefs::Prefs) -> AudioOutput {
        AudioOutput { device: p.audio.output_device.clone(), left: p.audio.output_left, right: p.audio.output_right, rate: p.audio.preview_sample_rate }
    }
}

/// The sample queue between the feeder thread and the device callback.
/// A lock-free ring ([`AudioRing`]; was a `Mutex<VecDeque<f32>>` the callback
/// locked against the feeder's pushes and polls). The callback ([`AudioFeed::pull`]) takes no lock
/// and allocates nothing.
pub struct AudioFeed {
    queue: AudioRing,
    /// When the device last pulled ([`AudioFeed::heard_at`]: the smoothed clock).
    stamp: PullStamp,
    /// The first sound waits for a whole device period ([`AudioFeed::start_whole`]).
    start_whole: AtomicBool,
    /// A push didn't fit (logged once).
    overflowed: AtomicBool,
    /// Sample frames handed to the device (real audio only: underruns do not count).
    consumed: AtomicU64,
    /// Peak |sample| per channel since the last [`AudioFeed::take_peaks`] (f32 bits).
    peak: [AtomicU32; 2],
    /// The feeder reached the end of a non-looping span.
    finished: AtomicBool,
    /// The loudness of what the feeder pushed, keyed by frames pushed.
    loudness: Mutex<LoudnessRing>,
    /// The Audio Mixer is on screen: the feeder renders with per-track taps.
    taps_wanted: AtomicBool,
    /// The taps of the blocks pushed, keyed by frames pushed.
    taps: Mutex<TapRing>,
    /// The feeder's mixing time (ns) and the device frames it mixed
    /// ([`AudioFeed::mix_stats`]).
    mix_ns: AtomicU64,
    mixed: AtomicU64,
    /// Device pulls that found the queue short ([`AudioFeed::underruns`]).
    underruns: AtomicU64,
    /// The feeder's mix-rate → device-rate stream, kept across its blocks.
    stream: Mutex<BlockResampler>,
}

impl Default for AudioFeed {
    /// A feed for a 48 kHz device ([`AudioFeed::for_rate`]).
    fn default() -> AudioFeed {
        AudioFeed::for_rate(48_000)
    }
}

/// The most audio a preview keeps queued (after an underrun, [`grown_target`]).
const MAX_QUEUE_SECONDS: usize = 1;

/// The instant every feed's pull stamps are measured from.
fn epoch() -> web_time::Instant {
    static EPOCH: std::sync::OnceLock<web_time::Instant> = std::sync::OnceLock::new();
    *EPOCH.get_or_init(web_time::Instant::now)
}

/// Nanoseconds from [`epoch`] to `at` (0 before it).
fn epoch_ns(at: web_time::Instant) -> u64 {
    at.checked_duration_since(epoch()).map_or(0, |d| d.as_nanos().min(u128::from(u64::MAX)) as u64)
}

/// The log line of a full output queue (`capacity` samples), with the milliseconds since
/// the device's last pull (`None`: it never pulled): past [`STALLED_MS`] the device stopped calling
/// back, and the queue filling is only its symptom (scrub snippets keep adding to it).
#[doc(hidden)]
pub fn queue_full_message(capacity: usize, idle_ms: Option<u64>) -> String {
    match idle_ms {
        Some(ms) if ms < STALLED_MS => format!("audio: the output queue is full ({capacity} samples): samples dropped"),
        Some(ms) => format!(
            "audio: the audio device stopped calling back ({ms} ms since its last pull): the output queue is full ({capacity} samples), samples dropped"
        ),
        None => format!("audio: the audio device stopped calling back (it never pulled): the output queue is full ({capacity} samples), samples dropped"),
    }
}

/// A device that hasn't pulled for this long (ms: twenty 10 ms periods) has stopped.
const STALLED_MS: u64 = 200;

/// A preview's device that hasn't pulled for this long (ms) is taken as gone
/// ([`AudioPlayback::failed`]): well past [`STALLED_MS`], so a loaded machine's late callbacks
/// don't silence a preview that would have gone on.
pub const DEVICE_LOST_MS: u64 = 1_000;

/// `feed`'s device hasn't pulled for [`DEVICE_LOST_MS`] at `at` (after a first
/// pull), in words for the status line; shared by the preview and Speech Studio's clip player.
pub fn no_pull_for(feed: &AudioFeed, at: web_time::Instant) -> Option<String> {
    let idle_ms = feed.stamp().map(|s| epoch_ns(at).saturating_sub(s.at_ns) / 1_000_000)?;
    (idle_ms >= DEVICE_LOST_MS).then(|| format!("the audio output stopped responding ({:.1} s without a request for sound)", idle_ms as f64 / 1000.0))
}

/// What the device's latest pull did, for the smoothed clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stamp {
    /// [`AudioFeed::consumed`] after the pull.
    pub consumed: u64,
    /// When it pulled (ns since the process's audio epoch).
    pub at_ns: u64,
    /// Frames of real audio it got, and frames it asked for.
    pub real: u64,
    pub frames: u64,
    /// Time since the pull before it (ns; 0 for the first pull).
    pub interval_ns: u64,
}

impl Stamp {
    /// The device frames played after `consumed - latency`, `now_ns` into the period: the time
    /// since the pull at `rate`, at most the real audio it got and at most the time between the
    /// last two pulls, doubled for the callbacks' jitter (a device that pulls a whole second at once
    /// doesn't play it in one period; the UI tests pull by hand).
    /// Signed: negative while the first sound is still in the device's buffer.
    pub fn heard(&self, now_ns: u64, rate: u32, latency: u64) -> i64 {
        let frames = |ns: u64| (u128::from(ns) * u128::from(rate) / 1_000_000_000).min(u128::from(u64::MAX)) as u64;
        let ahead = frames(now_ns.saturating_sub(self.at_ns)).min(self.real).min(frames(self.interval_ns.saturating_mul(2)));
        (self.consumed.saturating_add(ahead)).min(i64::MAX as u64) as i64 - latency.min(i64::MAX as u64) as i64
    }

    /// The pull was all real audio: the sound is flowing.
    pub fn flowing(&self) -> bool {
        self.real > 0 && self.real == self.frames
    }
}

/// A [`Stamp`] behind a sequence lock: the device callback (one writer) stores it
/// without waiting, readers retry while it is half written. All atomics, no `unsafe`.
#[derive(Default)]
struct PullStamp {
    seq: AtomicU64,
    consumed: AtomicU64,
    at_ns: AtomicU64,
    real: AtomicU64,
    frames: AtomicU64,
    interval_ns: AtomicU64,
}

impl PullStamp {
    fn store(&self, consumed: u64, at_ns: u64, real: u64, frames: u64) {
        let prev = self.at_ns.load(Ordering::Relaxed);
        let interval = if self.seq.load(Ordering::Relaxed) == 0 { 0 } else { at_ns.saturating_sub(prev) };
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        self.consumed.store(consumed, Ordering::Relaxed);
        self.at_ns.store(at_ns, Ordering::Relaxed);
        self.real.store(real, Ordering::Relaxed);
        self.frames.store(frames, Ordering::Relaxed);
        self.interval_ns.store(interval, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// The latest stamp (`None` before the first pull, or while the writer keeps it busy).
    fn load(&self) -> Option<Stamp> {
        for _ in 0..64 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 == 0 {
                return None;
            }
            if s1 % 2 == 1 {
                std::hint::spin_loop();
                continue;
            }
            let st = Stamp {
                consumed: self.consumed.load(Ordering::Relaxed),
                at_ns: self.at_ns.load(Ordering::Relaxed),
                real: self.real.load(Ordering::Relaxed),
                frames: self.frames.load(Ordering::Relaxed),
                interval_ns: self.interval_ns.load(Ordering::Relaxed),
            };
            std::sync::atomic::fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == s1 {
                return Some(st);
            }
        }
        None
    }
}

/// About 2 s of taps are kept.
const TAPS_KEEP_SECONDS: u64 = 2;

/// The per-track peak / RMS of the blocks the feeder pushed. Each entry is
/// `(frames pushed so far, the taps of the block that ended there)`; the count is cumulative within
/// one playback (a loop wrap keeps counting), so it lines up with [`AudioFeed::consumed`] minus the
/// device latency, as the loudness ring's does. The count advances for every block, tapped or not.
#[derive(Default)]
struct TapRing {
    pushed: u64,
    entries: VecDeque<(u64, Taps)>,
}

/// Snapshots kept: about 10 s of them, one per 100 ms of audio pushed.
const LOUDNESS_KEEP: usize = 100;

/// The preview's loudness meter and its snapshots. The meter sees exactly the
/// frames the feeder pushes to the device (at the device rate, after any resampling), so what it
/// measures is what is heard and does not depend on how the blocks were cut. Each entry is
/// `(frames pushed so far, snapshot after them)`. The count is cumulative within one playback
/// (a loop wrap keeps counting; Reset does not rewind it), so it lines up with
/// [`AudioFeed::consumed`] minus the device latency, which is monotonic too.
#[derive(Default)]
struct LoudnessRing {
    meter: Option<LoudnessMeter>,
    pushed: u64,
    /// `pushed` when the newest entry was stored.
    stored_at: u64,
    entries: VecDeque<(u64, Snapshot)>,
}

impl AudioFeed {
    /// Fill `out` (interleaved stereo) from the queue; silence where the queue runs dry.
    pub fn pull(&self, out: &mut [f32]) {
        self.pull_at(out, web_time::Instant::now());
    }

    /// [`AudioFeed::pull`] at `at` (tests pass their own times). Lock- and
    /// allocation-free: the device callback calls it.
    #[doc(hidden)]
    pub fn pull_at(&self, out: &mut [f32], at: web_time::Instant) {
        let mut pk = [0.0f32; 2];
        // The first sound starts with a whole period, not a few samples and then
        // silence until the next block (a click); a span that ends sooner plays what there is.
        // At most an eighth of the ring (a quarter second in a
        // `for_rate` feed, below the feeder's target): a device asking for more than the feeder
        // ever queues would otherwise wait for good.
        let waiting = self.start_whole.load(Ordering::Relaxed)
            && self.consumed.load(Ordering::Relaxed) == 0
            && self.queue.len() < out.len().min(self.queue.capacity() / 8)
            && !self.finished.load(Ordering::Relaxed);
        let real = if waiting { 0 } else { self.queue.pop_into(out, 2) };
        for (i, s) in out.iter().take(real).enumerate() {
            pk[i & 1] = pk[i & 1].max(s.abs());
        }
        out.iter_mut().skip(real).for_each(|o| *o = 0.0);
        let before = self.consumed.fetch_add((real / 2) as u64, Ordering::Relaxed);
        self.stamp.store(before + (real / 2) as u64, epoch_ns(at), (real / 2) as u64, (out.len() / 2) as u64);
        // One relaxed add when the queue ran short (`playback_stats::underrun`).
        if crate::playback_stats::underrun(before > 0, (real / 2) as u64, (out.len() / 2) as u64, self.finished.load(Ordering::Relaxed)) {
            self.underruns.fetch_add(1, Ordering::Relaxed);
        }
        for (c, v) in pk.into_iter().enumerate() {
            // Rust 1.99 renamed `fetch_update` to `try_update`; keep the old name while the
            // workspace supports Rust 1.95 (`rust-version`).
            #[allow(deprecated)]
            let _ = self.peak[c].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |old| (v > f32::from_bits(old)).then_some(v.to_bits()));
        }
    }

    /// upstream's on the fork's ring: drop what is queued (a skip the device
    /// callback makes at its next read; the caller holds the lock every feeder push holds) and
    /// return the sample to resume at: the first one the device has not taken (the exclusive end
    /// once a non-looping span was played through). The loudness and tap rings follow.
    fn discard_pending(&self, span: &PlaySpan) -> i64 {
        self.queue.clear();
        // The ring's skip applies at the device's next read: a callback
        // already reading pops old samples after this snapshot, so the feed resumes up to one
        // device period (10–20 ms) behind the clock until the next audible edit (upstream did
        // this under its queue's lock; the fork's lock-free ring has none). Accepted: an edit's
        // sound changes within a period either way.
        let consumed = self.consumed();
        if let Ok(mut r) = self.loudness.lock() {
            r.pushed = consumed;
            r.stored_at = r.stored_at.min(consumed);
            r.entries.retain(|(k, _)| *k <= consumed);
        }
        if let Ok(mut t) = self.taps.lock() {
            t.pushed = consumed;
            t.entries.retain(|(k, _)| *k <= consumed);
        }
        self.finished.store(false, Ordering::Relaxed);
        let next = i128::from(span.start) + i128::from(consumed);
        if !span.looping && next >= i128::from(span.wb) { span.wb } else { clock_sample(span, consumed, 0) }
    }

    /// Drop what is still queued (scrubbing replaces the snippet still playing).
    /// A skip on the callback's side: the caller never waits for it.
    pub fn clear(&self) {
        self.queue.clear();
    }

    /// Never waits; a full queue keeps what fits (the feeder keeps it well below
    /// its capacity, [`AudioFeed::for_rate`]), logged once.
    pub fn push(&self, samples: &[f32]) {
        if self.queue.push(samples) < samples.len() && !self.overflowed.swap(true, Ordering::Relaxed) {
            // A queue that fills is usually a device that stopped pulling (unplugged,
            // stalled): say so.
            let idle_ms = self.stamp().map(|s| epoch_ns(web_time::Instant::now()).saturating_sub(s.at_ns) / 1_000_000);
            log::warn!("{}", queue_full_message(self.queue.capacity(), idle_ms));
        }
    }

    /// Sample frames waiting in the queue.
    pub fn queued_frames(&self) -> usize {
        self.queue.len() / 2
    }

    /// A feed for a preview on a device at `rate` Hz: room for twice the longest
    /// queue the feeder keeps ([`grown_target`]) plus a block.
    pub fn for_rate(rate: u32) -> AudioFeed {
        AudioFeed::with_capacity(2 * MAX_QUEUE_SECONDS * rate.max(8000) as usize + BLOCK)
    }

    /// A feed holding up to `frames` stereo frames (the Speech Studio player queues
    /// a whole clip).
    pub fn with_capacity(frames: usize) -> AudioFeed {
        AudioFeed {
            queue: AudioRing::new(frames.saturating_mul(2)),
            stamp: PullStamp::default(),
            start_whole: AtomicBool::new(false),
            overflowed: AtomicBool::new(false),
            consumed: AtomicU64::new(0),
            peak: Default::default(),
            finished: AtomicBool::new(false),
            loudness: Mutex::default(),
            taps_wanted: AtomicBool::new(false),
            taps: Mutex::default(),
            mix_ns: AtomicU64::new(0),
            mixed: AtomicU64::new(0),
            underruns: AtomicU64::new(0),
            stream: Mutex::default(),
        }
    }

    /// The first sound waits until the queue holds a whole device period (a
    /// preview's feed; scrub snippets and clips start with what there is).
    pub fn start_whole(&self, on: bool) {
        self.start_whole.store(on, Ordering::Relaxed);
    }

    /// The device's latest pull (`None` before the first).
    pub fn stamp(&self) -> Option<Stamp> {
        self.stamp.load()
    }

    /// The device frames heard at `at` (signed: negative while the first sound is
    /// still in the device's buffer): what was consumed, plus the time since the latest pull
    /// (within that pull's real audio), minus the device's `latency`. Not monotonic by itself
    /// ([`SmoothClock`]).
    pub fn heard_at(&self, at: web_time::Instant, rate: u32, latency: u64) -> i64 {
        match self.stamp.load() {
            Some(st) => st.heard(epoch_ns(at), rate, latency),
            None => self.consumed().min(i64::MAX as u64) as i64 - latency.min(i64::MAX as u64) as i64,
        }
    }

    pub fn consumed(&self) -> u64 {
        self.consumed.load(Ordering::Relaxed)
    }

    /// Device pulls that found the queue short after the sound started, not at
    /// the end of a non-looping span (the perf harness's `underruns`).
    pub fn underruns(&self) -> u64 {
        self.underruns.load(Ordering::Relaxed)
    }

    /// Peak |sample| per channel since the last call (resets them).
    pub fn take_peaks(&self) -> [f32; 2] {
        [f32::from_bits(self.peak[0].swap(0, Ordering::Relaxed)), f32::from_bits(self.peak[1].swap(0, Ordering::Relaxed))]
    }

    pub fn finished(&self) -> bool {
        self.finished.load(Ordering::Relaxed) && self.queued_frames() == 0
    }

    /// Measure `block` (interleaved stereo at `rate`, just pushed to the queue).
    fn meter_block(&self, rate: u32, block: &[f32]) {
        let Ok(mut ring) = self.loudness.lock() else { return };
        let LoudnessRing { meter, pushed, stored_at, entries } = &mut *ring;
        if meter.is_none() {
            // The mix is stereo: two channels, no dual-mono weight.
            *meter = LoudnessMeter::new(rate, 2, false).ok();
        }
        let Some(meter) = meter else { return };
        meter.push(block);
        *pushed += (block.len() / 2) as u64;
        if *pushed - *stored_at >= u64::from(rate / 10) {
            entries.push_back((*pushed, meter.snapshot()));
            *stored_at = *pushed;
            while entries.len() > LOUDNESS_KEEP {
                entries.pop_front();
            }
        }
    }

    /// The newest snapshot taken after at most `heard` frames pushed (`None`
    /// before the first 100 ms, or just after a reset).
    pub fn loudness_at(&self, heard: u64) -> Option<Snapshot> {
        let ring = self.loudness.lock().ok()?;
        ring.entries.iter().rev().find(|(key, _)| *key <= heard).map(|(_, snapshot)| *snapshot)
    }

    /// Render the next blocks with per-track taps (the Audio Mixer is open) or not.
    pub fn set_taps_wanted(&self, on: bool) {
        self.taps_wanted.store(on, Ordering::Relaxed);
    }

    /// A block of `frames` device frames was pushed; `taps` are its stats (none when
    /// nobody asked for them). Keeps about [`TAPS_KEEP_SECONDS`] of entries.
    fn note_taps(&self, rate: u32, frames: usize, taps: Option<Taps>) {
        let Ok(mut ring) = self.taps.lock() else { return };
        ring.pushed = ring.pushed.saturating_add(frames as u64);
        let key = ring.pushed;
        if let Some(t) = taps {
            ring.entries.push_back((key, t));
        }
        let keep = u64::from(rate) * TAPS_KEEP_SECONDS;
        while ring.entries.front().is_some_and(|(k, _)| k.saturating_add(keep) < key) {
            ring.entries.pop_front();
        }
    }

    /// The newest taps of a block that ended at or before `heard` frames pushed
    /// (never a block still to be heard, across loop wraps too: the count never goes back).
    pub fn taps_at(&self, heard: u64) -> Option<Taps> {
        let ring = self.taps.lock().ok()?;
        ring.entries.iter().rev().find(|(key, _)| *key <= heard).map(|(_, t)| t.clone())
    }

    /// The feeder's wall time spent mixing (ns) and the device frames it mixed, for
    /// `effectcraft-regress perf` (its real-time factor). Nothing in the app reads it.
    #[doc(hidden)]
    pub fn mix_stats(&self) -> (u64, u64) {
        (self.mix_ns.load(Ordering::Relaxed), self.mixed.load(Ordering::Relaxed))
    }

    /// Forget what was measured (integrated loudness, range and peaks start over).
    pub fn reset_loudness(&self) {
        if let Ok(mut ring) = self.loudness.lock() {
            if let Some(meter) = ring.meter.as_mut() {
                meter.reset();
            }
            ring.entries.clear();
            ring.stored_at = ring.pushed;
        }
    }
}

/// What a preview plays, in output sample coordinates on its playback timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaySpan {
    pub start: i64,
    /// Work area [wa, wb).
    pub wa: i64,
    pub wb: i64,
    pub looping: bool,
}

impl PlaySpan {
    /// Span for comp times: start, work area [wa, wb).
    pub fn new(start: Tick, wa: Tick, wb: Tick, looping: bool, rate: u32) -> PlaySpan {
        let r = rate as i64;
        PlaySpan { start: start.to_units_floor(r), wa: wa.to_units_floor(r), wb: wb.to_units_floor(r).max(wa.to_units_floor(r) + 1), looping }
    }
}

/// The output sample coordinate audible now: `consumed` frames played by the device minus its
/// `latency`, from the span start, wrapped into the work area when looping (clamped at its end
/// otherwise).
pub fn clock_sample(span: &PlaySpan, consumed: u64, latency: u64) -> i64 {
    // Slow previews can span more output samples than fit in a signed difference. Keep the
    // elapsed count and loop width wide until the result is back inside the span.
    let s = i128::from(span.start) + i128::from(consumed.saturating_sub(latency));
    if s < i128::from(span.wb) {
        return s as i64;
    }
    if span.looping {
        let width = (i128::from(span.wb) - i128::from(span.wa)).max(1);
        let wrapped = i128::from(span.wa) + (s - i128::from(span.wb)).rem_euclid(width);
        wrapped.clamp(i64::MIN as i128, i64::MAX as i128) as i64
    } else {
        span.wb.saturating_sub(1)
    }
}

/// How long the display lead takes to grow in after the first sound.
pub const LEAD_RAMP_SECONDS: f64 = 0.5;

/// The smoothed A/V clock. The device's frames heard, from its latest pull plus the
/// time since ([`AudioFeed::heard_at`]: was the frames handed over, which stepped once a device
/// period), kept monotonic: a later reading never goes back (the device's latency estimate moves
/// a little from pull to pull). [`SmoothClock::target`] is the same clock `lead` seconds ahead:
/// what will be heard when the UI frame being drawn reaches the screen.
#[derive(Debug, Default)]
pub struct SmoothClock {
    heard: AtomicU64,
    target: AtomicU64,
}

impl SmoothClock {
    /// Device frames heard at `at` (from the playback's start).
    pub fn heard(&self, feed: &AudioFeed, at: web_time::Instant, rate: u32, latency: u64) -> u64 {
        let h = feed.heard_at(at, rate, latency).max(0) as u64;
        self.heard.fetch_max(h, Ordering::Relaxed).max(h)
    }

    /// Device frames that will be heard `lead` seconds after `at`. While the sound isn't flowing
    /// (before the first sound, in an underrun) it doesn't run ahead of what is heard: the clock
    /// waits with the sound. The lead grows in over the first [`LEAD_RAMP_SECONDS`] of sound (the
    /// picture catches up by ~3 %), so the frames after the first get the render time they had
    /// before: aimed a vsync ahead from the first sample, the second frame of a 4K sequence was
    /// asked for before it was ready (a hold at the start). Never behind [`SmoothClock::heard`],
    /// never back.
    pub fn target(&self, feed: &AudioFeed, at: web_time::Instant, rate: u32, latency: u64, lead: f64) -> u64 {
        let heard = self.heard(feed, at, rate, latency);
        let flowing = feed.stamp().is_some_and(|s| s.flowing());
        let ramp = (heard as f64 / (f64::from(rate.max(1)) * LEAD_RAMP_SECONDS)).min(1.0);
        let ahead = if flowing { (lead.clamp(0.0, 1.0) * f64::from(rate) * ramp) as i64 } else { 0 };
        let t = (feed.heard_at(at, rate, latency) + ahead).max(0) as u64;
        let t = t.max(heard);
        self.target.fetch_max(t, Ordering::Relaxed).max(t)
    }
}

/// Comp time of sample index `s` at `rate` Hz.
pub fn sample_time(s: i64, rate: u32) -> Tick {
    Tick::from_units(s, rate.max(1) as i64)
}

/// The comp frame showing sample `s` (the frame whose interval contains it).
pub fn frame_of_sample(s: i64, rate: u32, fps: FrameRate) -> i64 {
    fps.frame_at(sample_time(s, rate))
}

/// Block size the feeder mixes at a time.
const BLOCK: usize = 1024;

/// upstream's on the fork's feeder: what it mixes from. An edit that
/// changes the sound ([`AudioPlayback::set_project`]) replaces the project, drops what is queued
/// and bumps `generation`; the feeder then resumes at `resume` (the first sample the device has
/// not taken) and never pushes a block it mixed for an older generation.
struct Live {
    src: RenderSource,
    generation: u64,
    resume: i64,
}

/// A running audio preview: device + feeder thread.
pub struct AudioPlayback {
    pub feed: Arc<AudioFeed>,
    device: Box<dyn AudioDevice>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    /// wasm32 (no threads): what the feeder thread would own, run by [`AudioPlayback::pump`].
    feeder: Option<(RenderSource, ItemId, i64, u32)>,
    /// This playback's processed-audio chunks (effects without per-block pre-roll).
    chunks: AudioChunks,
    pub rate: u32,
    pub span: PlaySpan,
    /// The smoothed clock, and how far ahead the picture is aimed (s: the time
    /// until the UI frame being drawn is on screen, [`AudioPlayback::set_display_lead`]).
    smooth: SmoothClock,
    lead: f64,
    /// 9400 — what the feeder thread mixes from (`None` on wasm32: `feeder`).
    live: Option<Arc<Mutex<Live>>>,
    comp: ItemId,
}

/// Audio kept queued ahead of the device: ~500 ms (a feeder thread tops it up continuously);
/// wasm32 tops it up once per UI frame, so it keeps ~350 ms to ride out slow frames.
/// Was 200 ms, which a feeder competing with the frame workers for the CPU (and for
/// footage reads) let run dry while a sequence's frames rendered: the sound dropped out. The
/// clock counts what the device consumed, so more queued doesn't move the picture against the
/// sound; it only delays hearing an edit made while the preview plays.
fn queue_target(rate: u32) -> usize {
    if cfg!(target_arch = "wasm32") { rate as usize * 7 / 20 } else { rate as usize / 2 }
}

/// The queue after an underrun, for the rest of that playback: 1 s.
fn grown_target(rate: u32) -> usize {
    rate as usize * MAX_QUEUE_SECONDS
}

/// The first block the feeder mixes (then 512, then [`BLOCK`]): the first sound
/// needs one device period (480 frames at 48 kHz), not a whole 1024-frame block.
const FIRST_BLOCK: usize = 256;

/// The block after one of `n` frames: doubling up to [`BLOCK`].
fn next_block(n: usize) -> usize {
    n.saturating_mul(2).clamp(FIRST_BLOCK, BLOCK)
}

/// A block mixed ahead of its turn: the first block after a loop's wrap, mixed
/// while the queue still holds enough that the wrap's new chunks don't run it dry.
struct Mixed {
    at: i64,
    n: usize,
    block: Vec<f32>,
    taps: Option<Taps>,
}

/// Mix the wrap's first block early: looping, not mixed yet, the queue holds at
/// least 250 ms (the rest of it first), and the wrap lies within the queue's horizon.
fn wrap_due(span: &PlaySpan, cursor: i64, queued: usize, target: usize, rate: u32, ready: bool) -> bool {
    span.looping && !ready && queued >= rate as usize / 4 && span.wb.saturating_sub(cursor) <= target as i64
}

/// The feeder thread's loop: keep `target` frames queued (grown after an
/// underrun), blocks ramping up from [`FIRST_BLOCK`], the wrap's block mixed early.
#[allow(clippy::too_many_arguments)]
fn feeder(live: &Mutex<Live>, comp: ItemId, feed: &AudioFeed, span: &PlaySpan, rate: u32, mix: u32, chunks: &AudioChunks, stop: &AtomicBool) {
    let mut cursor = span.start;
    let mut target = queue_target(rate);
    let mut block = FIRST_BLOCK;
    let mut wrap: Option<Mixed> = None;
    let mut generation = 0; // 9400
    while !stop.load(Ordering::Relaxed) {
        // 9400 — the project as of now; after an edit, resume where the device is.
        let Ok((src, now, resume)) = live.lock().map(|l| (l.src.clone(), l.generation, l.resume)) else {
            feed.finished.store(true, Ordering::Relaxed);
            return;
        };
        if now != generation {
            (generation, cursor, wrap, block) = (now, resume, None, FIRST_BLOCK);
        }
        let (src, gate) = (&src, Some((live, generation)));
        if target < grown_target(rate) && feed.underruns() > 0 {
            target = grown_target(rate);
            log::info!("audio preview: the sound ran short ({} underruns); keeping 1 s queued for the rest of this playback", feed.underruns());
        }
        let queued = feed.queued_frames();
        if queued < target && !feed.finished.load(Ordering::Relaxed) {
            cursor = feed_block_sized(src, comp, feed, span, cursor, rate, mix, chunks, block, &mut wrap, gate);
            block = next_block(block);
        } else if wrap_due(span, cursor, queued, target, rate, wrap.is_some()) && !feed.finished.load(Ordering::Relaxed) {
            let n = ((span.wb - span.wa).max(1) as usize).min(BLOCK);
            let (block, taps) = render_block(src, comp, feed, span.wa, n, rate, mix, chunks);
            wrap = Some(Mixed { at: span.wa, n, block, taps });
        } else {
            std::thread::sleep(std::time::Duration::from_millis(4));
        }
    }
}

impl AudioPlayback {
    /// Start mixing `comp` over `span` into `device`.
    /// `mix_rate`: Settings ▸ Audio ▸ Preview Sample Rate, the rate the comp's audio is mixed
    /// at (resampled to the device's rate when they differ; 0 = the device's rate).
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        device: Box<dyn AudioDevice>,
        src: RenderSource,
        comp: ItemId,
        start: Tick,
        wa: Tick,
        wb: Tick,
        looping: bool,
        mix_rate: u32,
        speed: f64,
    ) -> Result<AudioPlayback, String> {
        // Upstream's preview speed isn't on the fork's feeder: the
        // sound plays at 1x (the app keeps a preview at another frame rate silent, `audio_plays`).
        let _ = speed;
        AudioPlayback::start_with_chunks(device, src, comp, start, wa, wb, looping, mix_rate, AudioChunks::default())
    }

    /// [`AudioPlayback::start`] mixing through `chunks`, a cache that outlives the
    /// playback (the app's: a replay of the same span starts its sound from memory).
    #[allow(clippy::too_many_arguments)]
    pub fn start_with_chunks(
        device: Box<dyn AudioDevice>,
        src: RenderSource,
        comp: ItemId,
        start: Tick,
        wa: Tick,
        wb: Tick,
        looping: bool,
        mix_rate: u32,
        chunks: AudioChunks,
    ) -> Result<AudioPlayback, String> {
        let rate = device.sample_rate().max(8000);
        let mix = if mix_rate == 0 { rate } else { mix_rate.clamp(8000, 192_000) };
        let span = PlaySpan::new(start, wa, wb, looping, rate);
        let feed = Arc::new(AudioFeed::for_rate(rate));
        feed.start_whole(true);
        let stop = Arc::new(AtomicBool::new(false));
        if cfg!(target_arch = "wasm32") {
            // The device takes samples only in `pump`, which fills the queue first.
            let mut p = AudioPlayback {
                feed: feed.clone(),
                device,
                stop,
                thread: None,
                feeder: Some((src, comp, span.start, mix)),
                chunks,
                rate,
                span,
                smooth: SmoothClock::default(),
                lead: 0.0,
                live: None,
                comp,
            };
            p.device.start(feed)?;
            p.pump();
            return Ok(p);
        }
        // The feeder, then the device (`PrimedAudio`).
        PrimedAudio::spawn(device, src, comp, feed, stop, span, rate, mix, chunks)?.play()
    }

    /// [`AudioPlayback::start_with_chunks`] without starting `device`: the feeder
    /// mixes from `start` into the feed (up to its queue target) and opens the footage it reads,
    /// while the preview holds its first frame; [`PrimedAudio::play`] then starts the output with
    /// the first blocks ready. Not on wasm32 (no threads there: an error, and the caller starts
    /// the sound as before).
    #[allow(clippy::too_many_arguments)]
    pub fn prime(
        device: Box<dyn AudioDevice>,
        src: RenderSource,
        comp: ItemId,
        start: Tick,
        wa: Tick,
        wb: Tick,
        looping: bool,
        mix_rate: u32,
        chunks: AudioChunks,
    ) -> Result<PrimedAudio, String> {
        let rate = device.sample_rate().max(8000);
        let mix = if mix_rate == 0 { rate } else { mix_rate.clamp(8000, 192_000) };
        let span = PlaySpan::new(start, wa, wb, looping, rate);
        let feed = Arc::new(AudioFeed::for_rate(rate));
        feed.start_whole(true);
        PrimedAudio::spawn(device, src, comp, feed, Arc::new(AtomicBool::new(false)), span, rate, mix, chunks)
    }

    /// Every UI frame while playing: on wasm32 mix ahead into the feed (what the feeder thread
    /// does elsewhere), then let the device take what it needs.
    pub fn pump(&mut self) {
        if let Some((src, comp, cursor, mix)) = &mut self.feeder {
            let target = queue_target(self.rate);
            while self.feed.queued_frames() < target && !self.feed.finished.load(Ordering::Relaxed) {
                *cursor = feed_block(src, *comp, &self.feed, &self.span, *cursor, self.rate, *mix, &self.chunks);
            }
        }
        self.device.pump();
    }

    /// The project the sound is mixed from.
    pub fn project(&self) -> Option<Arc<Project>> {
        self.live.as_ref()?.lock().ok().map(|l| l.src.project.clone())
    }

    /// Mix from `project` from now on (the project was edited while playing, e.g. a layer's Audio
    /// switch): what is queued came from the old project, so it is dropped and mixing
    /// resumes at the first sample the device has not taken yet (also when the feeder had
    /// already mixed up to the end of a non-looping span). on the fork's ring: the
    /// queue is dropped under the live state's lock, which every push of the feeder holds.
    pub fn set_project(&mut self, project: Arc<Project>) {
        let Some(live) = &self.live else { return };
        let Ok(mut l) = live.lock() else { return };
        l.src.project = project;
        l.generation = l.generation.wrapping_add(1);
        l.resume = self.feed.discard_pending(&self.span);
    }

    /// Follow an edited `project`: mixing continues from it, and the queued sound is dropped only
    /// when the edit changed what is heard ([`audio_changed`]); a transform or colour edit leaves
    /// the queue alone, so playback does not drop out.
    pub fn follow_project(&mut self, project: Arc<Project>) {
        let Some(old) = self.project() else { return };
        if audio_changed(&old, &project, self.comp) {
            self.set_project(project);
        } else if let Some(Ok(mut l)) = self.live.as_ref().map(|l| l.lock()) {
            l.src.project = project;
        }
    }

    /// Composition time under the sound when the frame being drawn is on screen (upstream's
    /// `clock_time`; [`AudioPlayback::target_clock`]'s).
    pub fn clock_time(&self) -> Tick {
        sample_time(self.target_clock(), self.rate)
    }

    /// The comp sample index audible now.
    /// Smoothed between the device's pulls, monotonic ([`SmoothClock`]).
    pub fn clock(&self) -> i64 {
        clock_sample(&self.span, self.smooth.heard(&self.feed, web_time::Instant::now(), self.rate, self.device.latency_frames()), 0)
    }

    /// The comp sample that will be audible when the UI frame being drawn reaches
    /// the screen ([`AudioPlayback::set_display_lead`] ahead of [`AudioPlayback::clock`]): the frame
    /// the viewer shows, and the one the Playback Stats and the perf harness count against.
    pub fn target_clock(&self) -> i64 {
        let at = web_time::Instant::now();
        clock_sample(&self.span, self.smooth.target(&self.feed, at, self.rate, self.device.latency_frames(), self.lead), 0)
    }

    /// The time from now until the frame being drawn is on screen (egui's
    /// `predicted_dt`: the next vsync; eframe leaves it at 1/60 s). At most 50 ms: a test harness's
    /// long step (kittest: 1/4 s) isn't a display.
    pub fn set_display_lead(&mut self, seconds: f32) {
        self.lead = f64::from(seconds).clamp(0.0, 0.05);
    }

    /// The loudness of what is audible now (what the device has played, minus its
    /// latency). `None` until the first 100 ms have been heard.
    pub fn loudness(&self) -> Option<Snapshot> {
        self.feed.loudness_at(self.feed.consumed().saturating_sub(self.device.latency_frames()))
    }

    /// Reset on the loudness meter (a new playback starts from zero anyway).
    pub fn reset_loudness(&self) {
        self.feed.reset_loudness();
    }

    /// The per-track and master peak / RMS of what is audible now (what the device
    /// has played minus its latency). `None` until a tapped block has been heard.
    pub fn taps(&self) -> Option<Taps> {
        self.feed.taps_at(self.feed.consumed().saturating_sub(self.device.latency_frames()))
    }

    /// The Audio Mixer is on screen (taps are rendered) or not.
    pub fn set_taps_wanted(&self, on: bool) {
        self.feed.set_taps_wanted(on);
    }

    pub fn finished(&self) -> bool {
        self.feed.finished()
    }

    /// The output is gone: it said so ([`AudioDevice::failed`]), or it stopped
    /// pulling for [`DEVICE_LOST_MS`] (a device that never signals: cpal waits for it forever).
    /// The clock follows the device's pulls, so without this the preview froze until Stop.
    pub fn failed(&self) -> Option<String> {
        self.failed_at(web_time::Instant::now())
    }

    /// [`AudioPlayback::failed`] at `at` (tests pass their own times).
    pub fn failed_at(&self, at: web_time::Instant) -> Option<String> {
        if let Some(why) = self.device.failed() {
            return Some(why);
        }
        if self.feed.finished() {
            return None;
        }
        no_pull_for(&self.feed, at)
    }

    pub fn stop(&mut self) {
        self.device.stop();
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            // The feeder checks `stop` between blocks, and its first block can be opening
            // a long FLAC / MP3 (decoded whole, seconds). Joining then froze the UI until the
            // decode ended (#408 moved that freeze from Play to Stop). Wait briefly, then let it
            // finish on its own: it only writes to its own feed, which nothing reads any more.
            let until = std::time::Instant::now() + std::time::Duration::from_millis(50);
            while !t.is_finished() && std::time::Instant::now() < until {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if t.is_finished() {
                let _ = t.join();
            }
        }
    }
}

/// What a [`PrimedAudio`] was primed for: it plays only for the same start, range,
/// mix rate, project and settings (an edit or a settings change during the hold mixes afresh).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrimeKey {
    pub comp: u64,
    pub start: Tick,
    /// The preview's range (comp frames).
    pub range: (i64, i64),
    pub looping: bool,
    pub mix: u32,
    pub revision: u64,
    pub prefs: u64,
}

/// A preview's sound whose feeder runs but whose output hasn't started
/// ([`AudioPlayback::prime`]): Play mixes its first blocks (and opens the footage's audio, a cold
/// Matroska track included) while the picture holds its first frame, so the sound is ready the
/// moment the hold ends instead of being mixed only then. Dropped unplayed, the feeder stops.
pub struct PrimedAudio {
    device: Option<Box<dyn AudioDevice>>,
    feed: Arc<AudioFeed>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    chunks: AudioChunks,
    rate: u32,
    pub span: PlaySpan,
    live: Arc<Mutex<Live>>, // 9400
    comp: ItemId,
}

impl PrimedAudio {
    /// Start the feeder thread on `feed` (the output not yet).
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        device: Box<dyn AudioDevice>,
        src: RenderSource,
        comp: ItemId,
        feed: Arc<AudioFeed>,
        stop: Arc<AtomicBool>,
        span: PlaySpan,
        rate: u32,
        mix: u32,
        chunks: AudioChunks,
    ) -> Result<PrimedAudio, String> {
        // All mixing happens on the feeder thread, the first block too: reading footage for the
        // first time opens it (a FLAC or MP3 file decodes whole), which froze the UI for as long
        // as that took. The device plays silence until the first block arrives, and the
        // clock doesn't count it.
        let live = Arc::new(Mutex::new(Live { src, generation: 0, resume: span.start }));
        let thread = {
            let (feed, stop, chunks, live) = (feed.clone(), stop.clone(), chunks.clone(), live.clone());
            std::thread::Builder::new()
                .name("ec-audio-feed".into())
                .spawn(move || feeder(&live, comp, &feed, &span, rate, mix, &chunks, &stop))
                .map_err(|e| e.to_string())?
        };
        Ok(PrimedAudio { device: Some(device), feed, stop, thread: Some(thread), chunks, rate, span, live, comp })
    }

    /// The feed the feeder mixes into (the output's, once it plays).
    pub fn feed(&self) -> &Arc<AudioFeed> {
        &self.feed
    }

    /// Start the output: the sound plays from the span's start, with what the feeder mixed so far.
    pub fn play(mut self) -> Result<AudioPlayback, String> {
        let Some(mut device) = self.device.take() else { return Err("audio preview: the output was already started".into()) };
        // A device that fails to start (unplugged, in exclusive use) left the feeder
        // running for good, topping up a feed nothing reads and holding the project.
        if let Err(e) = device.start(self.feed.clone()) {
            self.stop.store(true, Ordering::Relaxed);
            return Err(e);
        }
        let thread = self.thread.take();
        Ok(AudioPlayback {
            feed: self.feed.clone(),
            device,
            stop: self.stop.clone(),
            thread,
            feeder: None,
            chunks: self.chunks.clone(),
            rate: self.rate,
            span: self.span,
            smooth: SmoothClock::default(),
            lead: 0.0,
            live: Some(self.live.clone()),
            comp: self.comp,
        })
    }
}

impl Drop for PrimedAudio {
    fn drop(&mut self) {
        // Played: the playback owns the feeder now.
        if self.device.is_some() {
            // The feeder checks `stop` between blocks and ends on its own (its first block may be
            // opening a long file, `AudioPlayback::stop`): not waited for.
            self.stop.store(true, Ordering::Relaxed);
        }
    }
}

impl Drop for AudioPlayback {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Mix one block at `cursor` into the feed; returns the next cursor (wrapping or finishing at
/// the work-area end).
#[allow(clippy::too_many_arguments)]
fn feed_block(src: &RenderSource, comp: ItemId, feed: &AudioFeed, span: &PlaySpan, cursor: i64, rate: u32, mix: u32, chunks: &AudioChunks) -> i64 {
    feed_block_sized(src, comp, feed, span, cursor, rate, mix, chunks, BLOCK, &mut None, None)
}

/// [`feed_block`] with a block of up to `size` frames; at a loop's wrap it pushes
/// the block mixed early (`wrap`) when it starts there.
#[allow(clippy::too_many_arguments)]
fn feed_block_sized(
    src: &RenderSource,
    comp: ItemId,
    feed: &AudioFeed,
    span: &PlaySpan,
    cursor: i64,
    rate: u32,
    mix: u32,
    chunks: &AudioChunks,
    size: usize,
    wrap: &mut Option<Mixed>,
    gate: Option<(&Mutex<Live>, u64)>,
) -> i64 {
    let start = cursor;
    let mut cursor = cursor;
    if cursor >= span.wb {
        if !span.looping {
            feed.finished.store(true, Ordering::Relaxed);
            return cursor;
        }
        cursor = span.wa;
    }
    // The early block is kept until the cursor reaches it.
    let early = if wrap.as_ref().is_some_and(|w| w.at == cursor) { wrap.take() } else { None };
    let (n, block, taps) = match early {
        Some(w) => (w.n, w.block, w.taps),
        _ => {
            let n = ((span.wb - cursor) as usize).min(size.max(1));
            let (block, taps) = render_block(src, comp, feed, cursor, n, rate, mix, chunks);
            (n, block, taps)
        }
    };
    // 9400 — a block mixed for an older project is never pushed (the push holds the
    // live state's lock, as an edit does when it drops the queue).
    let held = match gate {
        Some((live, generation)) => match live.lock() {
            Ok(l) if l.generation == generation => Some(l),
            _ => return start,
        },
        None => None,
    };
    feed.push(&block);
    drop(held);
    feed.meter_block(rate, &block); // Meter what is pushed, not the mix-rate render
    feed.note_taps(rate, block.len() / 2, taps);
    cursor + n as i64
}

/// Whether `new` sounds different from `old` for `comp`: a layer's timing, source, Audio / Solo /
/// Effects switch, Audio Levels or effects, or the same for a nested comp. Other edits (video
/// properties, names, labels) do not change the mix unless an audio expression can read them.
fn audio_changed(old: &Project, new: &Project, comp: ItemId) -> bool {
    audio_changed_inner(old, new, comp, &mut HashSet::new())
}

/// Each shared precomp is compared once per depth. A depth limit alone still visits an
/// exponentially large number of paths in a small graph of reused precomps, blocking the UI.
fn audio_changed_inner(old: &Project, new: &Project, comp: ItemId, seen: &mut HashSet<(ItemId, usize)>) -> bool {
    /// Compare one comp and its reachable audio sources, without revisiting a shared path depth.
    fn comps_differ(old: &Project, new: &Project, comp: ItemId, depth: usize, seen: &mut HashSet<(ItemId, usize)>) -> bool {
        if depth >= 16 || !seen.insert((comp, depth)) {
            return false;
        }
        let (Some(a), Some(b)) = (old.comp(comp), new.comp(comp)) else { return old.comp(comp).is_some() != new.comp(comp).is_some() };
        // And the fork's comp-level Edit tracks (mute / solo / gain) and buses.
        a.edit != b.edit
            || a.layers.len() != b.layers.len()
            || a.layers.iter().zip(&b.layers).any(|(x, y)| {
                x.id != y.id
                    || x.source != y.source
                    || x.start_time != y.start_time
                    || x.in_point != y.in_point
                    || x.out_point != y.out_point
                    || x.stretch != y.stretch
                    || x.switches.audio != y.switches.audio
                    || x.switches.solo != y.switches.solo
                    || x.switches.effects != y.switches.effects
                    || x.audio_bus != y.audio_bus
                    || x.props.sub("audio") != y.props.sub("audio")
                    || audio_effects(x) != audio_effects(y)
                    || audio_has_expression(x)
                    || audio_has_expression(y)
                    || match &x.source {
                        LayerSource::Footage { item } => footage_differs(old, new, *item),
                        LayerSource::Comp { item } => comps_differ(old, new, *item, depth + 1, seen),
                        _ => false,
                    }
            })
    }
    /// The layer's audio effects (Effect > Audio), the only effects the mixer applies; a video effect
    /// edit leaves them as they were.
    fn audio_effects(l: &Layer) -> Vec<&PropGroup> {
        let is_audio = |g: &&PropGroup| matches!(&g.kind, GroupKind::Effect { effect } if effectcraft_engine::effects::audio_fx::is_audio_effect(effect));
        l.effects().into_iter().flat_map(|fx| fx.groups()).filter(is_audio).collect()
    }
    /// Audio expressions can read any property in any comp (including video-only effects and
    /// names). Without a complete dependency graph, keeping the old mix would be stale.
    fn audio_has_expression(l: &Layer) -> bool {
        l.switches.audio
            && (l.props.sub("audio").and_then(|g| g.get("levels")).is_some_and(|p| p.has_expression())
                || (l.switches.effects && audio_effects(l).iter().any(|g| g.enabled && g.props().any(|p| p.has_expression()))))
    }
    /// The footage item's audio availability changed (relinked, missing, no audio).
    fn footage_differs(old: &Project, new: &Project, item: ItemId) -> bool {
        let f = |p: &Project| match p.item(item).map(|i| &i.kind) {
            Some(ItemKind::Footage(f)) => Some((f.has_audio, f.missing, f.path.clone())),
            _ => None,
        };
        f(old) != f(new)
    }
    comps_differ(old, new, comp, 0, seen)
}

/// Mix `n` frames at `cursor` (split out of [`feed_block`]), timed for `mix_stats`.
#[allow(clippy::too_many_arguments)]
fn render_block(
    src: &RenderSource,
    comp: ItemId,
    feed: &AudioFeed,
    cursor: i64,
    n: usize,
    rate: u32,
    mix: u32,
    chunks: &AudioChunks,
) -> (Vec<f32>, Option<Taps>) {
    let t0 = web_time::Instant::now();
    // With the Audio Mixer open the same samples come out of the tapped mix.
    // Through the feed's stream (continuous across blocks).
    let mut stream = feed.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = if feed.taps_wanted.load(Ordering::Relaxed) {
        let (block, taps) = mix_block_tapped(src, comp, sample_time(cursor, rate), n, rate, mix, chunks, &mut stream);
        (block, Some(taps))
    } else {
        (mix_block(src, comp, sample_time(cursor, rate), n, rate, mix, Some(chunks), &mut stream), None)
    };
    drop(stream);
    // The mix's time for `mix_stats`.
    feed.mix_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    feed.mixed.fetch_add(n as u64, Ordering::Relaxed);
    out
}

/// `n` stereo frames of `comp`'s mix from comp time `t` at the device `rate`, mixed at `mix` Hz
/// (resampled when they differ). through the playback's chunk cache.
/// Resampled through `stream` (continuous across blocks, band-limited).
#[allow(clippy::too_many_arguments)]
fn mix_block(src: &RenderSource, comp: ItemId, t: Tick, n: usize, rate: u32, mix: u32, chunks: Option<&AudioChunks>, stream: &mut BlockResampler) -> Vec<f32> {
    let render = |t: Tick, frames: usize, at: u32| match chunks {
        Some(c) => effectcraft_engine::render::audio::mix_comp_cached(&src.project, src.footage.as_ref(), src.expr.as_deref(), comp, t, frames, at, c),
        None => effectcraft_engine::render::audio::mix_comp(&src.project, src.footage.as_ref(), src.expr.as_deref(), comp, t, frames, at),
    };
    if mix == rate {
        return render(t, n, rate);
    }
    stream.block(mix, rate, block_resample::device_sample(t, rate), n, |k, m| render(block_resample::mix_time(k, mix), m, mix))
}

/// [`mix_block`] reading `chunks` where they hold the span, never building one (a
/// scrub snippet: a chunk would cost more than the snippet).
#[allow(clippy::too_many_arguments)]
fn mix_block_peek(src: &RenderSource, comp: ItemId, t: Tick, n: usize, rate: u32, mix: u32, chunks: &AudioChunks, stream: &mut BlockResampler) -> Vec<f32> {
    let render = |t: Tick, frames: usize, at: u32| {
        effectcraft_engine::render::audio::mix_comp_peek(&src.project, src.footage.as_ref(), src.expr.as_deref(), comp, t, frames, at, chunks)
    };
    if mix == rate {
        return render(t, n, rate);
    }
    stream.block(mix, rate, block_resample::device_sample(t, rate), n, |k, m| render(block_resample::mix_time(k, mix), m, mix))
}

/// [`mix_block`] with the per-track and master stats of the mix-rate block (the same
/// samples: `mix_comp_tapped` is bit-identical to `mix_comp`). With resampling the stats are those
/// of the block before it, fine for peak / RMS display.
#[allow(clippy::too_many_arguments)]
fn mix_block_tapped(
    src: &RenderSource,
    comp: ItemId,
    t: Tick,
    n: usize,
    rate: u32,
    mix: u32,
    chunks: &AudioChunks,
    stream: &mut BlockResampler,
) -> (Vec<f32>, Taps) {
    let mut taps = Taps::default();
    let mut render = |t: Tick, frames: usize, at: u32| {
        effectcraft_engine::render::audio::mix_comp_tapped_cached(
            &src.project,
            src.footage.as_ref(),
            src.expr.as_deref(),
            comp,
            t,
            frames,
            at,
            &mut taps,
            chunks,
        )
    };
    let block = if mix == rate {
        render(t, n, rate)
    } else {
        stream.block(mix, rate, block_resample::device_sample(t, rate), n, |k, m| render(block_resample::mix_time(k, mix), m, mix))
    };
    (block, taps)
}

/// Audio scrubbing: an open output that plays a short, faded snippet of the comp's mix each time
/// the current time moves to another frame (each snippet replaces what is still queued, so the
/// sound follows the pointer without lagging behind).
/// The snippet is mixed on a small worker thread ([`AudioScrub::play`] only posts a
/// request and returns): the first read of a long compressed file decodes all of it, which froze
/// the UI (the same freeze the playback feeder fixed in #408). Only the newest request counts.
pub struct AudioScrub {
    pub feed: Arc<AudioFeed>,
    device: Box<dyn AudioDevice>,
    pub rate: u32,
    /// The comp and frame last played (holding still repeats nothing).
    last: Option<(ItemId, i64)>,
    /// When it last played (UI seconds): an idle scrub closes the device.
    pub last_used: f64,
    /// The request the worker mixes next (None: no worker could start, `play` mixes
    /// inline as it did before).
    worker: Option<Arc<ScrubSlot>>,
    /// The playback's chunks, read (never built) by the snippets.
    chunks: Option<AudioChunks>,
}

/// One snippet to mix.
struct ScrubRequest {
    src: RenderSource,
    comp: ItemId,
    /// Comp time of the frame.
    t: Tick,
    /// Snippet length in device frames.
    n: usize,
    mix: u32,
    /// [`AudioScrub::with_chunks`].
    chunks: Option<AudioChunks>,
}

/// The latest-request slot between the UI thread and the scrub worker.
#[derive(Default)]
struct ScrubSlot {
    request: Mutex<Option<ScrubRequest>>,
    wake: Condvar,
    stop: AtomicBool,
}

impl ScrubSlot {
    fn post(&self, r: ScrubRequest) {
        *self.request.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(r);
        self.wake.notify_one();
    }

    /// The next request, waiting for one; `None` once the scrub is closed.
    fn next(&self) -> Option<ScrubRequest> {
        let mut g = self.request.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if self.stop.load(Ordering::Relaxed) {
                return None;
            }
            if let Some(r) = g.take() {
                return Some(r);
            }
            g = self.wake.wait(g).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    fn pending(&self) -> bool {
        self.request.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some()
    }
}

/// The snippet of `r` at the device `rate`: the mix with 3 ms fades (no clicks where
/// snippets meet).
fn scrub_snippet(r: &ScrubRequest, rate: u32) -> Vec<f32> {
    // A snippet builds no chunks; it reads the playback's where they are.
    let stream = &mut BlockResampler::default(); // A snippet stands alone
    let mut buf = match &r.chunks {
        Some(c) => mix_block_peek(&r.src, r.comp, r.t, r.n, rate, r.mix, c, stream),
        None => mix_block(&r.src, r.comp, r.t, r.n, rate, r.mix, None, stream),
    };
    let fade = (rate as usize * 3 / 1000).clamp(1, r.n / 2 + 1);
    let frames = buf.len() / 2;
    for i in 0..frames {
        let g = (i.min(frames - 1 - i) as f32 / fade as f32).min(1.0);
        buf[2 * i] *= g;
        buf[2 * i + 1] *= g;
    }
    buf
}

impl AudioScrub {
    pub fn open(mut device: Box<dyn AudioDevice>, now: f64) -> Result<AudioScrub, String> {
        let rate = device.sample_rate().max(8000);
        let feed = Arc::new(AudioFeed::for_rate(rate));
        device.start(feed.clone())?;
        // The worker mixes; it replaces the feed's queue with the newest snippet and
        // drops one that a newer request overtook while it was mixing.
        let slot = Arc::new(ScrubSlot::default());
        let worker = {
            let (slot, feed) = (slot.clone(), feed.clone());
            std::thread::Builder::new().name("ec-audio-scrub".into()).spawn(move || {
                while let Some(r) = slot.next() {
                    let buf = scrub_snippet(&r, rate);
                    drop(r);
                    if slot.stop.load(Ordering::Relaxed) {
                        return;
                    }
                    if slot.pending() {
                        continue;
                    }
                    feed.clear();
                    feed.push(&buf);
                }
            })
        };
        let worker = match worker {
            Ok(_) => Some(slot),
            Err(e) => {
                log::warn!("audio scrubbing: no worker thread ({e}): mixing on the UI thread");
                None
            }
        };
        Ok(AudioScrub { feed, device, rate, last: None, last_used: now, worker, chunks: None })
    }

    /// Snippets read `chunks` (the playback's) where they hold the span.
    pub fn with_chunks(mut self, chunks: AudioChunks) -> AudioScrub {
        self.chunks = Some(chunks);
        self
    }

    /// Play the frame of `comp` at `t` (one frame long, 30–100 ms) unless it was the last one
    /// played. Returns whether a snippet was requested (it is mixed on the worker
    /// and queued a moment later; a request still waiting when a newer one comes is dropped).
    pub fn play(&mut self, src: &RenderSource, comp: ItemId, t: Tick, mix_rate: u32, now: f64) -> bool {
        self.last_used = now;
        let Some(c) = src.project.comp(comp) else { return false };
        let frame = c.frame_rate.frame_at(t);
        if self.last == Some((comp, frame)) {
            return false;
        }
        self.last = Some((comp, frame));
        let rate = self.rate;
        let mix = if mix_rate == 0 { rate } else { mix_rate.clamp(8000, 192_000) };
        let n = (c.frame_duration().seconds().clamp(0.03, 0.1) * rate as f64) as usize;
        let request = ScrubRequest { src: src.clone(), comp, t: c.frame_rate.tick_of(frame), n, mix, chunks: self.chunks.clone() }; // chunks
        match &self.worker {
            Some(slot) => slot.post(request),
            None => {
                let buf = scrub_snippet(&request, rate);
                self.feed.clear();
                self.feed.push(&buf);
            }
        }
        true
    }

    /// Every UI frame while open (Web Audio moves queued samples to the output here).
    pub fn pump(&mut self) {
        self.device.pump();
    }
}

impl Drop for AudioScrub {
    fn drop(&mut self) {
        // The worker may be inside a long read; it ends once that returns (it only
        // writes to its own feed), nothing waits for it.
        if let Some(slot) = &self.worker {
            slot.stop.store(true, Ordering::Relaxed);
            slot.wake.notify_one();
        }
        self.device.stop();
    }
}

/// Linear resampling of interleaved stereo from `from` Hz to `n` frames at `to` Hz.
pub fn resample_stereo(src: &[f32], from: u32, to: u32, n: usize) -> Vec<f32> {
    let frames = src.len() / 2;
    let mut out = Vec::with_capacity(n * 2);
    if frames == 0 {
        out.resize(n * 2, 0.0);
        return out;
    }
    let step = from as f64 / to as f64;
    for i in 0..n {
        let x = i as f64 * step;
        let a = (x.floor() as usize).min(frames - 1);
        let b = (a + 1).min(frames - 1);
        let f = (x - a as f64) as f32;
        for c in 0..2 {
            out.push(src[a * 2 + c] * (1.0 - f) + src[b * 2 + c] * f);
        }
    }
    out
}

/// VU meter state for the Audio panel: smoothed level with a falling decay and peak hold, in
/// dBFS per channel.
#[derive(Clone, Copy, Debug)]
pub struct Meter {
    pub level_db: [f32; 2],
    pub peak_db: [f32; 2],
    peak_at: [f64; 2],
    /// Clip indicators (latched until clicked / playback restarts).
    pub clipped: [bool; 2],
    last: f64,
}

impl Default for Meter {
    fn default() -> Self {
        Meter { level_db: [METER_FLOOR; 2], peak_db: [METER_FLOOR; 2], peak_at: [0.0; 2], clipped: [false; 2], last: 0.0 }
    }
}

/// Bottom of the meter scale (dB).
pub const METER_FLOOR: f32 = -48.0;
/// How long the peak marker holds (s) and how fast levels fall (dB/s).
const PEAK_HOLD: f64 = 1.5;
const FALL_DB_PER_S: f32 = 30.0;

pub fn to_db(v: f32) -> f32 {
    if v <= 1e-6 { METER_FLOOR } else { (20.0 * v.log10()).max(METER_FLOOR) }
}

impl Meter {
    /// Feed the peaks measured since the last update at wall time `now` (seconds).
    pub fn update(&mut self, peaks: [f32; 2], now: f64) {
        let dt = if self.last > 0.0 { (now - self.last).clamp(0.0, 0.5) as f32 } else { 0.0 };
        self.last = now;
        for c in 0..2 {
            let db = to_db(peaks[c]);
            self.level_db[c] = db.max(self.level_db[c] - FALL_DB_PER_S * dt);
            if db >= self.peak_db[c] || now - self.peak_at[c] > PEAK_HOLD {
                self.peak_db[c] = db.max(self.level_db[c]);
                self.peak_at[c] = now;
            }
            if peaks[c] >= 1.0 {
                self.clipped[c] = true;
            }
        }
    }

    /// Anything to animate (levels still falling)?
    pub fn active(&self) -> bool {
        self.level_db.iter().chain(self.peak_db.iter()).any(|d| *d > METER_FLOOR)
    }
}

// The device path's tests.
#[cfg(test)]
mod tests_device;

// The preview's resampling across blocks.
#[cfg(test)]
mod tests_resample;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_follows_consumed_frames_and_loops() {
        let span = PlaySpan { start: 4800, wa: 0, wb: 48000, looping: true };
        assert_eq!(clock_sample(&span, 0, 0), 4800);
        // Latency holds the clock back until the device has played through its buffer.
        assert_eq!(clock_sample(&span, 512, 1024), 4800);
        assert_eq!(clock_sample(&span, 2048, 1024), 4800 + 1024);
        // Wrap at the work-area end.
        assert_eq!(clock_sample(&span, 48000 - 4800 + 100, 0), 100);
        let once = PlaySpan { looping: false, ..span };
        assert_eq!(clock_sample(&once, 100_000, 0), 47999);
    }

    /// A device that starves once counts one underrun; the wait for the first
    /// block and the end of a non-looping span don't count.
    #[test]
    fn a_starved_pull_counts_one_underrun() {
        let feed = AudioFeed::default();
        let mut out = vec![0.0f32; 960];
        feed.pull(&mut out);
        assert_eq!(feed.underruns(), 0, "nothing played yet: not an underrun");
        feed.push(&[0.5; 960 * 2]);
        feed.pull(&mut out);
        feed.pull(&mut out);
        assert_eq!(feed.underruns(), 0);
        feed.push(&[0.5; 100]);
        feed.pull(&mut out);
        assert_eq!(feed.underruns(), 1, "the queue ran short once");
        feed.finished.store(true, Ordering::Relaxed);
        feed.pull(&mut out);
        assert_eq!(feed.underruns(), 1, "silence after the end isn't an underrun");
    }

    #[test]
    fn slow_preview_clocks_do_not_overflow_a_wide_output_span() {
        let span = PlaySpan { start: 0, wa: i64::MIN, wb: i64::MAX, looping: true };
        assert_eq!(clock_sample(&span, u64::MAX, 0), 0);
        assert_eq!(clock_sample(&PlaySpan { looping: false, ..span }, u64::MAX, 0), i64::MAX - 1);
    }

    #[test]
    fn frame_mapping_matches_comp_frames() {
        let fps = FrameRate::new(30, 1);
        // 48 kHz at 30 fps: 1600 samples per frame.
        assert_eq!(frame_of_sample(0, 48000, fps), 0);
        assert_eq!(frame_of_sample(1599, 48000, fps), 0);
        assert_eq!(frame_of_sample(1600, 48000, fps), 1);
        assert_eq!(frame_of_sample(48000 * 2, 48000, fps), 60);
        let span = PlaySpan::new(Tick::from_seconds_f64(1.0), Tick::ZERO, Tick::from_seconds_f64(2.0), true, 48000);
        assert_eq!((span.start, span.wa, span.wb), (48000, 0, 96000));
        // 29.97: frame boundaries are fractional in samples.
        let ntsc = FrameRate::new(30000, 1001);
        assert_eq!(frame_of_sample(1601, 48000, ntsc), 0);
        assert_eq!(frame_of_sample(1602, 48000, ntsc), 1);
    }

    #[test]
    fn feed_counts_real_frames_and_peaks() {
        let f = AudioFeed::default();
        f.push(&[0.5, -0.25, 0.1, 0.9]);
        let mut out = [1.0f32; 8];
        f.pull(&mut out);
        assert_eq!(out, [0.5, -0.25, 0.1, 0.9, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(f.consumed(), 2);
        assert_eq!(f.take_peaks(), [0.5, 0.9]);
        assert_eq!(f.take_peaks(), [0.0, 0.0]);
    }

    /// Rendering with the Audio Mixer's taps pushes the same samples as without,
    /// with and without resampling to the device rate; only the tapped run keeps entries.
    #[test]
    fn taps_do_not_change_the_pushed_samples() {
        let (src, cid) = sine_comp();
        let span = PlaySpan::new(Tick::ZERO, Tick::ZERO, Tick::from_seconds_f64(2.0), true, 48_000);
        let run = |tapped: bool, mix: u32| {
            let feed = AudioFeed::default();
            feed.set_taps_wanted(tapped);
            let mut cursor = span.start;
            for _ in 0..8 {
                cursor = feed_block(&src, cid, &feed, &span, cursor, 48_000, mix, &AudioChunks::default());
            }
            let heard = feed.queued_frames() as u64;
            let taps = feed.taps_at(heard);
            let bits: Vec<u32> = drain(&feed).iter().map(|v| v.to_bits()).collect();
            (bits, taps)
        };
        for mix in [48_000, 44_100] {
            let (plain, none) = run(false, mix);
            let (tapped, some) = run(true, mix);
            assert_eq!(plain, tapped, "mix rate {mix}: the same samples");
            assert!(none.is_none(), "nothing is measured unless asked for");
            let some = some.expect("taps of the pushed blocks");
            assert!(some.master.peak[0] > 0.0 && some.tracks.is_empty(), "a plain comp has the master only: {some:?}");
        }
    }

    /// `taps_at` returns the newest block that ended at or before the frames heard,
    /// never a later one, also when the loop wrapped (the count keeps going up).
    #[test]
    fn taps_at_never_returns_a_block_still_to_be_heard() {
        let feed = AudioFeed::default();
        assert!(feed.taps_at(u64::MAX).is_none());
        let mut pushed = 0u64;
        for _ in 0..40 {
            pushed += 700;
            let mut t = Taps::default();
            t.master.peak[0] = pushed as f32;
            feed.note_taps(48_000, 700, Some(t));
        }
        assert!(feed.taps_at(699).is_none(), "the first block has not been heard");
        for heard in [700u64, 701, 1399, 1400, 5000, 28_000] {
            let key = feed.taps_at(heard).expect("an entry").master.peak[0] as u64;
            assert!(key <= heard && heard - key < 700, "heard {heard}: the block that ended at {key}");
        }
        // Past everything pushed (28 000 frames): the newest block.
        assert_eq!(feed.taps_at(99_999).map(|t| t.master.peak[0] as u64), Some(28_000));
        // Through a loop wrap the entries' keys keep rising and end at the frames pushed.
        let (src, cid) = sine_comp();
        let span = PlaySpan { start: 0, wa: 0, wb: 1500, looping: true };
        let feed = AudioFeed::default();
        feed.set_taps_wanted(true);
        let mut cursor = span.start;
        for _ in 0..10 {
            cursor = feed_block(&src, cid, &feed, &span, cursor, 48_000, 48_000, &AudioChunks::default());
        }
        let ring = feed.taps.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(ring.entries.len() == 10 && ring.entries.iter().zip(ring.entries.iter().skip(1)).all(|(a, b)| a.0 < b.0), "keys rise across wraps");
        assert_eq!(ring.entries.back().map(|e| e.0), Some(feed.queued_frames() as u64));
    }

    /// Starting a preview with sound returns at once even when reading the footage takes
    /// long (the first read of a long FLAC decodes all of it): the first block was mixed on the
    /// calling (UI) thread. The sound arrives from the feeder thread, and the clock waits for it.
    #[test]
    fn starting_audio_does_not_wait_for_slow_footage() {
        use effectcraft_engine::color::Label;
        use effectcraft_engine::project::{Comp, Footage, FootageKind, ItemKind, LayerSource, Project, build};
        use effectcraft_engine::render::FootageSource;
        use effectcraft_engine::render::cache::LayerCache;
        use std::time::{Duration, Instant};

        /// Footage audio that takes `delay` to read the first time (then a constant 0.5).
        struct Slow {
            delay: Duration,
            opened: Mutex<bool>,
        }
        impl FootageSource for Slow {
            fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<effectcraft_engine::raster::Image>> {
                None
            }
            fn audio(&self, _: ItemId, _: &Footage, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
                let mut opened = self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if !*opened {
                    std::thread::sleep(self.delay);
                    *opened = true;
                }
                Some(vec![0.5; frames * 2])
            }
        }
        /// An output that only takes the feed.
        struct Device;
        impl AudioDevice for Device {
            fn sample_rate(&self) -> u32 {
                48000
            }
            fn start(&mut self, _: Arc<AudioFeed>) -> Result<(), String> {
                Ok(())
            }
            fn stop(&mut self) {}
        }

        let mut p = Project::default();
        let footage =
            Footage { path: "long.flac".into(), kind: FootageKind::Audio, duration: Tick::from_seconds_f64(600.0), has_audio: true, ..Default::default() };
        let item = p.add_item("long.flac", Label::SeaFoam, None, ItemKind::Footage(footage));
        let mut comp = Comp::new(64, 36, FrameRate::new(30, 1), Tick::from_seconds_f64(10.0));
        let layer = build::layer(&mut p, &comp, "long.flac", LayerSource::Footage { item }, (0, 0), None);
        comp.layers = vec![layer].into();
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
        let src = RenderSource {
            project: Arc::new(p),
            footage: Arc::new(Slow { delay: Duration::from_secs(2), opened: Mutex::new(false) }),
            expr: None,
            layer_cache: Arc::new(LayerCache::default()),
            gpu: None,
            gpu_display: false,
            disk: None,
        };
        let t = Instant::now();
        let mut playback =
            AudioPlayback::start(Box::new(Device), src, cid, Tick::ZERO, Tick::ZERO, Tick::from_seconds_f64(10.0), true, 0, 1.0).expect("the preview starts");
        assert!(t.elapsed() < Duration::from_secs(1), "start waited {:?} for the footage", t.elapsed());
        assert_eq!(playback.clock(), 0, "the clock waits for the sound");
        // The feeder thread delivers it once the footage is open.
        while playback.feed.queued_frames() == 0 {
            assert!(t.elapsed() < Duration::from_secs(30), "the feeder never delivered");
            std::thread::sleep(Duration::from_millis(10));
        }
        let mut out = [0.0f32; 8];
        playback.feed.pull(&mut out);
        assert_eq!(out, [0.5; 8]);
        playback.stop();
    }

    /// Stopping a preview while the feeder is still opening slow footage (a long FLAC
    /// decoding whole) returns at once instead of waiting for the decode.
    #[test]
    fn stopping_audio_does_not_wait_for_slow_footage() {
        use effectcraft_engine::color::Label;
        use effectcraft_engine::project::{Comp, Footage, FootageKind, ItemKind, LayerSource, Project, build};
        use effectcraft_engine::render::FootageSource;
        use effectcraft_engine::render::cache::LayerCache;
        use std::time::{Duration, Instant};

        struct Slow;
        impl FootageSource for Slow {
            fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<effectcraft_engine::raster::Image>> {
                None
            }
            fn audio(&self, _: ItemId, _: &Footage, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
                std::thread::sleep(Duration::from_secs(3));
                Some(vec![0.5; frames * 2])
            }
        }
        struct Device;
        impl AudioDevice for Device {
            fn sample_rate(&self) -> u32 {
                48000
            }
            fn start(&mut self, _: Arc<AudioFeed>) -> Result<(), String> {
                Ok(())
            }
            fn stop(&mut self) {}
        }
        let mut p = Project::default();
        let footage =
            Footage { path: "long.flac".into(), kind: FootageKind::Audio, duration: Tick::from_seconds_f64(600.0), has_audio: true, ..Default::default() };
        let item = p.add_item("long.flac", Label::SeaFoam, None, ItemKind::Footage(footage));
        let mut comp = Comp::new(64, 36, FrameRate::new(30, 1), Tick::from_seconds_f64(10.0));
        comp.layers = vec![build::layer(&mut p, &comp, "long.flac", LayerSource::Footage { item }, (0, 0), None)].into();
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
        let src = RenderSource {
            project: Arc::new(p),
            footage: Arc::new(Slow),
            expr: None,
            layer_cache: Arc::new(LayerCache::default()),
            gpu: None,
            gpu_display: false,
            disk: None,
        };
        let mut playback =
            AudioPlayback::start(Box::new(Device), src, cid, Tick::ZERO, Tick::ZERO, Tick::from_seconds_f64(10.0), true, 0, 1.0).expect("the preview starts");
        std::thread::sleep(Duration::from_millis(100));
        let t = Instant::now();
        playback.stop();
        assert!(t.elapsed() < Duration::from_secs(1), "stop waited {:?} for the footage", t.elapsed());
    }

    /// When the output device fails to start, the feeder thread ends (it used to
    /// keep mixing into a feed nothing reads, holding the project, for the rest of the session).
    #[test]
    fn a_device_that_fails_to_start_leaves_no_feeder_running() {
        use effectcraft_engine::color::Label;
        use effectcraft_engine::project::{Comp, Footage, FootageKind, ItemKind, LayerSource, Project, build};
        use effectcraft_engine::render::FootageSource;
        use effectcraft_engine::render::cache::LayerCache;
        use std::time::{Duration, Instant};

        struct Tone;
        impl FootageSource for Tone {
            fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<effectcraft_engine::raster::Image>> {
                None
            }
            fn audio(&self, _: ItemId, _: &Footage, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
                Some(vec![0.5; frames * 2])
            }
        }
        struct Unplugged;
        impl AudioDevice for Unplugged {
            fn sample_rate(&self) -> u32 {
                48000
            }
            fn start(&mut self, _: Arc<AudioFeed>) -> Result<(), String> {
                Err("the device is gone".into())
            }
            fn stop(&mut self) {}
        }
        let mut p = Project::default();
        let footage =
            Footage { path: "tone.wav".into(), kind: FootageKind::Audio, duration: Tick::from_seconds_f64(60.0), has_audio: true, ..Default::default() };
        let item = p.add_item("tone.wav", Label::SeaFoam, None, ItemKind::Footage(footage));
        let mut comp = Comp::new(64, 36, FrameRate::new(30, 1), Tick::from_seconds_f64(10.0));
        comp.layers = vec![build::layer(&mut p, &comp, "tone.wav", LayerSource::Footage { item }, (0, 0), None)].into();
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
        let project = Arc::new(p);
        let src = RenderSource {
            project: project.clone(),
            footage: Arc::new(Tone),
            expr: None,
            layer_cache: Arc::new(LayerCache::default()),
            gpu: None,
            gpu_display: false,
            disk: None,
        };
        let r = AudioPlayback::start(Box::new(Unplugged), src, cid, Tick::ZERO, Tick::ZERO, Tick::from_seconds_f64(10.0), true, 0, 1.0);
        assert!(r.is_err());
        // The feeder ends and lets go of the project.
        let t = Instant::now();
        while Arc::strong_count(&project) > 1 {
            assert!(t.elapsed() < Duration::from_secs(5), "the feeder thread is still running");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Muting a layer while the preview plays silences it: the queued sound is dropped
    /// and everything mixed afterwards comes from the edited project.
    #[test]
    fn muting_a_layer_while_playing_silences_the_preview() {
        use effectcraft_engine::color::Label;
        use effectcraft_engine::project::{Comp, Footage, FootageKind, ItemKind, LayerSource, build};
        use effectcraft_engine::render::FootageSource;
        use effectcraft_engine::render::cache::LayerCache;
        use std::time::{Duration, Instant};

        /// Footage audio that is a constant 0.5.
        struct Steady;
        impl FootageSource for Steady {
            fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<effectcraft_engine::raster::Image>> {
                None
            }
            fn audio(&self, _: ItemId, _: &Footage, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
                Some(vec![0.5; frames * 2])
            }
        }
        struct Device;
        impl AudioDevice for Device {
            fn sample_rate(&self) -> u32 {
                48000
            }
            fn start(&mut self, _: Arc<AudioFeed>) -> Result<(), String> {
                Ok(())
            }
            fn stop(&mut self) {}
        }

        let mut p = Project::default();
        let footage =
            Footage { path: "tone.flac".into(), kind: FootageKind::Audio, duration: Tick::from_seconds_f64(60.0), has_audio: true, ..Default::default() };
        let item = p.add_item("tone.flac", Label::SeaFoam, None, ItemKind::Footage(footage));
        let mut comp = Comp::new(64, 36, FrameRate::new(30, 1), Tick::from_seconds_f64(10.0));
        let layer = build::layer(&mut p, &comp, "tone.flac", LayerSource::Footage { item }, (0, 0), None);
        comp.layers = vec![layer].into();
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
        let mut project = Arc::new(p);
        let src = RenderSource {
            project: project.clone(),
            footage: Arc::new(Steady),
            expr: None,
            layer_cache: Arc::new(LayerCache::default()),
            gpu: None,
            gpu_display: false,
            disk: None,
        };
        let mut playback =
            AudioPlayback::start(Box::new(Device), src, cid, Tick::ZERO, Tick::ZERO, Tick::from_seconds_f64(10.0), true, 0, 1.0).expect("the preview starts");
        let t = Instant::now();
        while playback.feed.queued_frames() == 0 {
            assert!(t.elapsed() < Duration::from_secs(30), "the feeder never delivered");
            std::thread::sleep(Duration::from_millis(10));
        }
        // Mute the layer while the sound plays.
        if let Some(c) = Arc::make_mut(&mut project).comp_mut(cid) {
            c.layers[0].switches.audio = false;
        }
        playback.set_project(project.clone());
        assert!(playback.project().is_some_and(|p| Arc::ptr_eq(&p, &project)));
        // The feeder tops the queue up again, now from the muted project.
        while playback.feed.queued_frames() == 0 {
            assert!(t.elapsed() < Duration::from_secs(30), "the feeder never delivered");
            std::thread::sleep(Duration::from_millis(10));
        }
        let mut out = vec![1.0f32; playback.feed.queued_frames() * 2];
        playback.feed.pull(&mut out);
        assert!(out.iter().all(|v| *v == 0.0), "the muted layer still plays");
        playback.stop();
    }

    /// Only edits that change the mix drop the queued sound.
    #[test]
    fn only_audible_edits_change_the_audio() {
        use effectcraft_engine::color::Label;
        use effectcraft_engine::project::{Comp, Footage, FootageKind, build};

        let mut p = Project::default();
        let footage =
            Footage { path: "tone.flac".into(), kind: FootageKind::Audio, duration: Tick::from_seconds_f64(60.0), has_audio: true, ..Default::default() };
        let item = p.add_item("tone.flac", Label::SeaFoam, None, ItemKind::Footage(footage));
        let mut comp = Comp::new(64, 36, FrameRate::new(30, 1), Tick::from_seconds_f64(10.0));
        let layer = build::layer(&mut p, &comp, "tone.flac", LayerSource::Footage { item }, (0, 0), None);
        comp.layers = vec![layer].into();
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
        let old = p;
        // A video-only edit: the layer is hidden, its name and label change.
        let mut video = old.clone();
        if let Some(l) = video.comp_mut(cid).and_then(|c| c.layers.first_mut()) {
            l.switches.video = false;
            l.name = "renamed".into();
        }
        assert!(!audio_changed(&old, &video, cid), "a video edit must not drop the sound");
        // Muting, solo and a moved in point do change it.
        for edit in 0..3 {
            let mut edited = old.clone();
            if let Some(l) = edited.comp_mut(cid).and_then(|c| c.layers.first_mut()) {
                match edit {
                    0 => l.switches.audio = false,
                    1 => l.switches.solo = true,
                    _ => l.in_point = Tick::from_seconds_f64(1.0),
                }
            }
            assert!(audio_changed(&old, &edited, cid), "audible edit {edit} must be followed");
        }
    }

    /// A video effect edit leaves the mix alone, an audio effect changes it.
    #[test]
    fn only_audio_effects_change_the_audio() {
        use effectcraft_engine::color::Label;
        use effectcraft_engine::project::build::{self, Ids};
        use effectcraft_engine::project::{Comp, Footage, FootageKind};

        let mut p = Project::default();
        let footage =
            Footage { path: "tone.flac".into(), kind: FootageKind::Audio, duration: Tick::from_seconds_f64(60.0), has_audio: true, ..Default::default() };
        let item = p.add_item("tone.flac", Label::SeaFoam, None, ItemKind::Footage(footage));
        let mut comp = Comp::new(64, 36, FrameRate::new(30, 1), Tick::from_seconds_f64(10.0));
        let layer = build::layer(&mut p, &comp, "tone.flac", LayerSource::Footage { item }, (0, 0), None);
        comp.layers = vec![layer].into();
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
        let with_effect = |id: &str| {
            let mut edited = p.clone();
            let spec = effectcraft_engine::effects::find(id).expect("the effect exists");
            let mut next = edited.next_id;
            let g = effectcraft_engine::effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 36.0]);
            edited.next_id = next;
            if let Some(fx) = edited.comp_mut(cid).and_then(|c| c.layers.first_mut()).and_then(|l| l.props.sub_mut("effects")) {
                fx.children.push(g.into());
            }
            edited
        };
        assert!(!audio_changed(&p, &with_effect("ec.blur.gaussian"), cid), "a video effect must not drop the sound");
        assert!(audio_changed(&p, &with_effect("ec.audio.backwards"), cid), "an audio effect must be followed");
    }

    #[test]
    fn meter_decays_and_holds_peaks() {
        let mut m = Meter::default();
        m.update([1.0, 0.5], 1.0);
        assert!((m.level_db[0] - 0.0).abs() < 1e-4 && (m.level_db[1] + 6.0206).abs() < 1e-3);
        assert!(m.clipped[0] && !m.clipped[1]);
        m.update([0.0, 0.0], 1.1);
        assert!((m.level_db[0] + 3.0).abs() < 1e-3, "{}", m.level_db[0]);
        assert_eq!(m.peak_db[0], 0.0, "peak holds");
        // After the hold time the peak marker follows the falling level.
        m.update([0.0, 0.0], 3.0);
        assert!(m.peak_db[0] < -10.0, "{}", m.peak_db[0]);
    }

    // ---- the preview loudness meter ----

    use effectcraft_engine::color::Label;
    use effectcraft_engine::project::{Comp, Footage, FootageKind, ItemKind, LayerSource, Project, build};
    use effectcraft_engine::render::FootageSource;
    use effectcraft_engine::render::cache::LayerCache;

    /// A 997 Hz stereo sine (left 0.1, right 0.05) whose phase follows the source time.
    struct Sine;
    impl FootageSource for Sine {
        fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<effectcraft_engine::raster::Image>> {
            None
        }
        fn audio(&self, _: ItemId, _: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
            let t0 = t.seconds();
            Some(
                (0..frames)
                    .flat_map(|i| {
                        let v = (std::f64::consts::TAU * 997.0 * (t0 + i as f64 / f64::from(rate))).sin() as f32;
                        [0.1 * v, 0.05 * v]
                    })
                    .collect(),
            )
        }
    }

    /// A comp with one layer playing [`Sine`].
    pub(super) fn sine_comp() -> (RenderSource, ItemId) {
        let mut p = Project::default();
        let footage =
            Footage { path: "sine.wav".into(), kind: FootageKind::Audio, duration: Tick::from_seconds_f64(60.0), has_audio: true, ..Default::default() };
        let item = p.add_item("sine.wav", Label::SeaFoam, None, ItemKind::Footage(footage));
        let mut comp = Comp::new(64, 36, FrameRate::new(30, 1), Tick::from_seconds_f64(20.0));
        comp.layers = vec![build::layer(&mut p, &comp, "sine.wav", LayerSource::Footage { item }, (0, 0), None)].into();
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
        let src = RenderSource {
            project: Arc::new(p),
            footage: Arc::new(Sine),
            expr: None,
            layer_cache: Arc::new(LayerCache::default()),
            gpu: None,
            gpu_display: false,
            disk: None,
        };
        (src, cid)
    }

    /// Everything queued in `feed`, taken the way the device takes it.
    fn drain(feed: &AudioFeed) -> Vec<f32> {
        let mut all = Vec::new();
        let mut buf = vec![0.0f32; 2048];
        loop {
            let n = feed.queued_frames().min(1024);
            if n == 0 {
                return all;
            }
            feed.pull(&mut buf[..n * 2]);
            all.extend_from_slice(&buf[..n * 2]);
        }
    }

    /// A direct meter fed the first `frames` frames of `audio`.
    fn direct(audio: &[f32], frames: usize, rate: u32) -> Snapshot {
        let mut m = LoudnessMeter::new(rate, 2, false).expect("a stereo meter");
        m.push(&audio[..frames * 2]);
        m.snapshot()
    }

    /// The snapshot a heard count maps to measured exactly the frames pushed up to its key.
    #[test]
    fn loudness_matches_a_direct_meter() {
        let (src, cid) = sine_comp();
        let feed = AudioFeed::with_capacity(1 << 20); // The whole mix, undrained
        let span = PlaySpan { start: 0, wa: 0, wb: 48_000 * 3, looping: false };
        let mut cursor = 0;
        while cursor < span.wb {
            cursor = feed_block(&src, cid, &feed, &span, cursor, 48_000, 48_000, &AudioChunks::default());
        }
        assert_eq!(feed.queued_frames(), 144_000);
        assert!(feed.loudness_at(1_000).is_none(), "nothing is known before the first 100 ms");
        let audio = drain(&feed);
        assert_eq!(feed.consumed(), 144_000);
        // The device has played 2 s: the newest snapshot at or before that.
        let snap = feed.loudness_at(96_000).expect("a snapshot by 2 s");
        let frames = (snap.seconds * 48_000.0).round() as usize;
        assert!(frames <= 96_000 && frames + 6_000 > 96_000, "the entry is the newest one at or before 2 s: {frames}");
        assert_eq!(direct(&audio, frames, 48_000), snap, "the meter saw exactly the pushed frames");
        assert!(snap.integrated.is_some_and(|i| (-24.0..-21.0).contains(&i)), "{snap:?}");
        // The newest of all covers (nearly) everything pushed.
        let last = feed.loudness_at(u64::MAX).expect("a last snapshot");
        let frames = (last.seconds * 48_000.0).round() as usize;
        assert!(frames <= 144_000 && frames + 6_000 > 144_000, "{frames}");
        assert_eq!(direct(&audio, frames, 48_000), last);
    }

    /// A loop wrap keeps accumulating, and a heard count never reads a snapshot from after it.
    #[test]
    fn loudness_survives_a_loop_wrap() {
        let (src, cid) = sine_comp();
        let feed = AudioFeed::with_capacity(1 << 20); // The whole mix, undrained
        // A work area of 1 s, played 3 times.
        let span = PlaySpan { start: 0, wa: 0, wb: 48_000, looping: true };
        let mut cursor = 0;
        while feed.queued_frames() < 144_000 {
            cursor = feed_block(&src, cid, &feed, &span, cursor, 48_000, 48_000, &AudioChunks::default());
        }
        let pushed = feed.queued_frames() as u64;
        let mut previous = 0.0;
        for heard in (0..=pushed).step_by(2_400) {
            let Some(s) = feed.loudness_at(heard) else { continue };
            assert!(s.seconds * 48_000.0 <= heard as f64 + 0.5, "heard {heard}: a snapshot from the future ({} s)", s.seconds);
            assert!(s.seconds >= previous, "the measured time went back at {heard}: {} after {previous}", s.seconds);
            previous = s.seconds;
        }
        assert!(previous > 2.8, "three passes of the loop were measured: {previous} s");
        let last = feed.loudness_at(u64::MAX).expect("a last snapshot");
        assert!(last.seconds > 2.8 && last.integrated.is_some(), "{last:?}");
    }

    /// Mix rate 44.1 kHz, device 48 kHz: the meter counts the pushed 48 kHz frames, not the
    /// mix-rate render (whose blocks overlap by a sample).
    #[test]
    fn loudness_differs_from_mix_rate_render_not() {
        let (src, cid) = sine_comp();
        let feed = AudioFeed::with_capacity(1 << 20); // The whole mix, undrained
        let span = PlaySpan { start: 0, wa: 0, wb: 96_000, looping: false };
        let mut cursor = 0;
        while cursor < span.wb {
            cursor = feed_block(&src, cid, &feed, &span, cursor, 48_000, 44_100, &AudioChunks::default());
        }
        assert_eq!(feed.queued_frames(), 96_000);
        let audio = drain(&feed);
        let last = feed.loudness_at(u64::MAX).expect("a snapshot");
        let frames = (last.seconds * 48_000.0).round() as usize;
        assert!((last.seconds * 48_000.0 - frames as f64).abs() < 1e-6, "whole pushed frames only: {}", last.seconds);
        assert!(frames <= 96_000 && frames + 6_000 > 96_000, "{frames}");
        assert_eq!(direct(&audio, frames, 48_000), last, "equal to a meter over the samples that were pushed");
    }

    #[test]
    fn reset_clears_integrated() {
        let feed = AudioFeed::with_capacity(1 << 20); // The whole mix, undrained
        let tone = |frames: usize| -> Vec<f32> {
            (0..frames)
                .flat_map(|i| {
                    let v = 0.1 * (std::f64::consts::TAU * 997.0 * i as f64 / 48_000.0).sin() as f32;
                    [v, v]
                })
                .collect()
        };
        for _ in 0..4 {
            feed.meter_block(48_000, &tone(24_000)); // 2 s in all
        }
        assert!(feed.loudness_at(u64::MAX).is_some_and(|s| s.integrated.is_some()));
        feed.reset_loudness();
        assert!(feed.loudness_at(u64::MAX).is_none(), "the snapshots are gone");
        feed.meter_block(48_000, &tone(14_400)); // 300 ms
        let s = feed.loudness_at(u64::MAX).expect("a snapshot after 300 ms");
        assert!((s.seconds - 0.3).abs() < 1e-9, "the measurement started over: {} s", s.seconds);
        assert!(s.integrated.is_none() && s.momentary.is_none(), "needs 400 ms: {s:?}");
        feed.meter_block(48_000, &tone(14_400)); // 600 ms
        assert!(feed.loudness_at(u64::MAX).is_some_and(|s| s.integrated.is_some()), "integrated returns after 400 ms");
    }

    /// `AudioPlayback::loudness` is the snapshot at the frames the device played minus its latency.
    #[test]
    fn playback_loudness_follows_the_device_clock() {
        use std::time::{Duration, Instant};
        struct Device;
        impl AudioDevice for Device {
            fn sample_rate(&self) -> u32 {
                48_000
            }
            fn start(&mut self, _: Arc<AudioFeed>) -> Result<(), String> {
                Ok(())
            }
            fn stop(&mut self) {}
            fn latency_frames(&self) -> u64 {
                2_400
            }
        }
        let (src, cid) = sine_comp();
        let mut playback =
            AudioPlayback::start(Box::new(Device), src, cid, Tick::ZERO, Tick::ZERO, Tick::from_seconds_f64(10.0), true, 0, 1.0).expect("the preview starts");
        assert!(playback.loudness().is_none(), "nothing has been heard yet");
        let t = Instant::now();
        while playback.feed.queued_frames() < 24_000 {
            assert!(t.elapsed() < Duration::from_secs(30), "the feeder never delivered");
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut out = vec![0.0f32; 48_000];
        playback.feed.pull(&mut out); // 24 000 frames
        assert_eq!(playback.feed.consumed(), 24_000);
        let heard = playback.loudness().expect("a snapshot after 0.5 s");
        assert!(heard.seconds * 48_000.0 <= 24_000.0 - 2_400.0 + 0.5, "{} s is later than the device latency allows", heard.seconds);
        assert_eq!(Some(heard), playback.feed.loudness_at(21_600));
        playback.stop();
    }

    /// A one-layer comp (30 fps) over footage whose audio reads as its source time in
    /// seconds, the first read taking `delay`; a device that takes the feed.
    fn scrub_fixture(delay: std::time::Duration) -> (RenderSource, ItemId) {
        use effectcraft_engine::color::Label;
        use effectcraft_engine::project::{Comp, Footage, FootageKind, ItemKind, LayerSource, Project, build};
        use effectcraft_engine::render::FootageSource;
        use effectcraft_engine::render::cache::LayerCache;

        /// The first read sleeps; every sample is a tenth of the snippet's first sample time in seconds.
        struct Probe {
            delay: std::time::Duration,
            first: Mutex<bool>,
        }
        impl FootageSource for Probe {
            fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<effectcraft_engine::raster::Image>> {
                None
            }
            fn audio(&self, _: ItemId, _: &Footage, t: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
                let first = std::mem::replace(&mut *self.first.lock().unwrap_or_else(std::sync::PoisonError::into_inner), false);
                if first {
                    std::thread::sleep(self.delay);
                }
                Some(vec![t.seconds() as f32 / 10.0; frames * 2])
            }
        }
        let mut p = Project::default();
        let footage =
            Footage { path: "a.flac".into(), kind: FootageKind::Audio, duration: Tick::from_seconds_f64(600.0), has_audio: true, ..Default::default() };
        let item = p.add_item("a.flac", Label::SeaFoam, None, ItemKind::Footage(footage));
        let mut comp = Comp::new(64, 36, FrameRate::new(30, 1), Tick::from_seconds_f64(10.0));
        comp.layers = vec![build::layer(&mut p, &comp, "a.flac", LayerSource::Footage { item }, (0, 0), None)].into();
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
        let src = RenderSource {
            project: Arc::new(p),
            footage: Arc::new(Probe { delay, first: Mutex::new(true) }),
            expr: None,
            layer_cache: Arc::new(LayerCache::default()),
            gpu: None,
            gpu_display: false,
            disk: None,
        };
        (src, cid)
    }

    /// An output that only takes the feed.
    struct NullDevice;
    impl AudioDevice for NullDevice {
        fn sample_rate(&self) -> u32 {
            48000
        }
        fn start(&mut self, _: Arc<AudioFeed>) -> Result<(), String> {
            Ok(())
        }
        fn stop(&mut self) {}
    }

    /// The first read of the footage takes 500 ms (a long compressed file decoding
    /// whole): `play` returns at once, and the snippet arrives from the worker.
    #[test]
    fn scrub_never_blocks_the_caller() {
        use std::time::{Duration, Instant};
        let (src, cid) = scrub_fixture(Duration::from_millis(500));
        let mut scrub = AudioScrub::open(Box::new(NullDevice), 0.0).expect("opens");
        let t = Instant::now();
        assert!(scrub.play(&src, cid, Tick::from_seconds_f64(1.0), 0, 0.0));
        assert!(t.elapsed() < Duration::from_millis(20), "play waited {:?}", t.elapsed());
        assert_eq!(scrub.feed.queued_frames(), 0, "nothing yet: the worker is still reading");
        while scrub.feed.queued_frames() == 0 {
            assert!(t.elapsed() < Duration::from_secs(20), "the worker never delivered");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(scrub.feed.queued_frames(), 1600);
    }

    /// Three requests while the first is still being mixed: the second is replaced by
    /// the third before it is mixed and the first is dropped when it finishes, so one snippet is
    /// queued, for the third frame.
    #[test]
    fn scrub_plays_the_newest_frame() {
        use std::time::{Duration, Instant};
        let (src, cid) = scrub_fixture(Duration::from_millis(300));
        let mut scrub = AudioScrub::open(Box::new(NullDevice), 0.0).expect("opens");
        let t = Instant::now();
        for secs in [1.0, 2.0, 3.0] {
            assert!(scrub.play(&src, cid, Tick::from_seconds_f64(secs), 0, secs));
            std::thread::sleep(Duration::from_millis(20));
        }
        while scrub.feed.queued_frames() == 0 {
            assert!(t.elapsed() < Duration::from_secs(20), "the worker never delivered");
            std::thread::sleep(Duration::from_millis(5));
        }
        // Let anything stale arrive too: there is still just the one snippet.
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(scrub.feed.queued_frames(), 1600);
        let mut out = vec![0.0f32; 3200];
        scrub.feed.pull(&mut out);
        let peak = out.iter().fold(0.0f32, |m, v| m.max(*v));
        assert!((peak - 0.3).abs() < 0.01, "the snippet is for the third frame (3 s, a tenth): {peak}");
    }
}
