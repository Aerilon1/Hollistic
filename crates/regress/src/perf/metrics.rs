//! The playback metrics of `perf`, worked out after a run from what it recorded
//! ([`Trace`]): every period the fake audio device pulled, every fake vsync (what the viewer drew,
//! the frame the audio clock asked for, the UI thread's time) and the events (a Resolution change,
//! an edit). Pure code over the recorded events, so it is tested against scripted traces without
//! timing anything.
//!
//! **The audio model.** The fake device pulls one period every `period` seconds and the samples of
//! a pull are heard `device_delay` seconds later (a device latency of one period, as Windows'
//! shared mode). The comp sample heard at any instant follows from the pulls ([`Trace::audible`]),
//! so the A/V offset compares the frame on screen with the sound actually heard, not with the
//! app's own clock (smoothed between pulls and aimed at the next vsync; it stepped
//! once per device period and left out the display's latency before).
//!
//! **The display model.** A step's picture is presented at the first vsync after the step ends
//! ([`Vsync::present`]).
//!
//! The vsync metrics (the UI thread's included) cover the *steady* part of the run (Play to the
//! first event); the events have their own metrics, counted up to the run's planned end (not the
//! grace an edit gets to show, whose length varies). No metric has a pass mark (the user set no millisecond targets): runs
//! are compared with each other (`--compare`).

use std::collections::{BTreeMap, BTreeSet};

use effectcraft_engine::time::FrameRate;
use effectcraft_ui_egui::audio::{PlaySpan, clock_sample};
// The definitions the viewer's Playback Stats overlay counts with, so a user's report
// and a harness run mean the same thing.
use effectcraft_ui_egui::playback_stats::{self as live, MAX_FILL};

/// One period the fake device pulled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pull {
    /// When (seconds on the run's clock).
    pub at: f64,
    /// Which feed (index into [`Trace::feeds`]).
    pub feed: usize,
    /// The feed's consumed frames before this pull.
    pub before: u64,
    /// Frames of real audio it got (the rest of the period was silence).
    pub real: u32,
    /// The period in frames.
    pub frames: u32,
    /// The feed had reached the end of a non-looping span (silence there isn't an underrun).
    pub finished: bool,
    /// The first of its real frames louder than [`LOUD`] (`None`: all quieter).
    pub loud: Option<u32>,
}

/// A heard frame quieter than this on both channels is near-silence (-80 dBFS):
/// `start_quiet_ms` ([`Trace::start_gap`]).
pub const LOUD: f32 = 1e-4;

/// The first of the first `real` stereo frames of `buf` (interleaved) louder than
/// [`LOUD`].
pub fn first_loud(buf: &[f32], real: usize) -> Option<u32> {
    buf.as_chunks::<2>().0.iter().take(real).position(|f| f[0].abs().max(f[1].abs()) > LOUD).and_then(|i| u32::try_from(i).ok())
}

/// One feed the app handed the device (one per start of the sound).
#[derive(Clone, Debug, PartialEq)]
pub struct Feed {
    pub started: f64,
    /// What it plays, as read from the app (`None` until the run saw it).
    pub span: Option<PlaySpan>,
}

/// The frame the viewer drew in a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shown {
    pub frame: i64,
    /// Render scale (‰).
    pub scale: u32,
    /// Its content isn't the project's current content (drawn from before an edit).
    pub stale: bool,
}

/// One fake vsync: a UI step and the picture it presented.
#[derive(Clone, Debug, PartialEq)]
pub struct Vsync {
    pub start: f64,
    pub end: f64,
    /// When the picture reached the screen (the first vsync after `end`).
    pub present: f64,
    /// The UI thread's time for the step (the app's frame and its tessellation).
    pub ui_ms: f64,
    pub shown: Option<Shown>,
    /// The frame the app's audio clock asked for at the step's start and end (`None` while no
    /// sound plays: the app then runs on the wall clock and shows every frame as it renders).
    pub want: Option<(i64, i64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    /// A Resolution (render scale) change: time to a sharp frame.
    Scale,
    /// An edit: the UI frame after it, and time to a frame of the new content.
    Edit,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub at: f64,
    pub kind: EventKind,
    /// The metric's name stem (`res_full`, `res_auto`, `edit`).
    pub name: &'static str,
    /// A scale change's render scale (‰) once sharp; `None`: the steady part's scale (back to
    /// Auto).
    pub target: Option<u32>,
}

/// What one playback recorded.
#[derive(Clone, Debug)]
pub struct Trace {
    /// When Play was pressed.
    pub play_at: f64,
    /// The display interval (1/60 s).
    pub vsync: f64,
    pub fps: FrameRate,
    /// The device's sample rate.
    pub rate: u32,
    /// Seconds from a pull until its first sample is heard.
    pub device_delay: f64,
    /// The end of the steady part (the first event, or the end of the run).
    pub steady_until: f64,
    /// The run's planned end. The run can go on past it (up to 15 s) until
    /// an edit's new content shows; counts stop here so that grace doesn't change them.
    pub run_until: f64,
    /// The frame on screen when Play was pressed.
    pub start_frame: i64,
    /// The preview's first frame (its plan's `first`): `start_frame`, unless Play
    /// was pressed right after a seek (the play-start workloads).
    pub first: i64,
    pub pulls: Vec<Pull>,
    pub feeds: Vec<Feed>,
    pub vsyncs: Vec<Vsync>,
    pub events: Vec<Event>,
}

/// The metrics (name, unit, what it counts), in print order. `perf --help` lists them.
pub const METRICS: &[(&str, &str, &str)] = &[
    ("first_frame_ms", "ms", "Play to the first new frame on screen"),
    ("first_sound_ms", "ms", "Play to the first sample heard"),
    ("start_gap_ms", "ms", "comp time from the start of the first frame to the first sample heard (the opening not played)"),
    ("start_quiet_ms", "ms", "heard near-silence (under -80 dBFS) from the first sample heard to the first louder one"),
    ("underruns", "", "device periods that found the queue short after the sound started (not at its end)"),
    ("longest_silence_ms", "ms", "the longest run of silence inside the sound (underruns)"),
    ("audio_restarts", "", "times the sound stopped and started again while playing"),
    ("silent_ms", "ms", "time without sound after the first sound (restarts, underruns)"),
    ("late_frames", "", "frames first shown at a later vsync than the one the clock asked for them at (the audio clock, or a silent preview's own)"),
    ("dropped_frames", "", "frames the clock asked for that were never shown (per loop pass)"),
    ("loop_passes", "", "passes of the preview's range in the steady part (a looping preview's wraps + 1)"),
    ("holds", "", "times the picture stayed behind the clock"),
    ("longest_hold_ms", "ms", "the longest time the picture stayed behind the clock"),
    ("wrong_time_pct", "%", "vsyncs whose frame wasn't the one the clock asked for"),
    ("av_mean_ms", "ms", "mean A/V offset (picture minus heard sound, beyond the frame's own span; + = picture ahead)"),
    ("av_p99_ms", "ms", "99th percentile of |A/V offset|"),
    ("stale_vsyncs", "", "vsyncs showing content from before an edit"),
    ("shown_fps", "fps", "new frames shown per second (the comp's rate when keeping up)"),
    ("ui_p99_ms", "ms", "99th percentile UI-thread frame time in the steady part (the first after Play left out)"),
    ("ui_max_ms", "ms", "the longest UI-thread frame in the steady part (the first after Play left out)"),
    ("ui_hitches", "", "UI frames longer than one display interval (--display-hz) in the steady part (the first after Play left out)"),
    ("missed_vsyncs", "", "display intervals no frame was presented in (steady part)"),
    ("sharp_after_res_full_ms", "ms", "Resolution Auto -> Full: time to a sharp frame at the new scale"),
    ("sharp_after_res_auto_ms", "ms", "Resolution Full -> Auto: time to a sharp frame at the new scale"),
    ("still_after_res_full_ms", "ms", "Resolution Auto -> Full: time the picture stood still (until another frame of the current content shows, at any scale)"),
    ("still_after_res_auto_ms", "ms", "Resolution Full -> Auto: time the picture stood still (until another frame of the current content shows, at any scale)"),
    ("edit_ui_ms", "ms", "the UI frame right after an edit during playback"),
    ("edit_fresh_ms", "ms", "an edit during playback to the first frame of the new content"),
    ("kept_after_edit_pct", "%", "an edit during playback: the shown series' cached frames right after it, of those right before it"),
    ("event_underruns", "", "underruns after the first event (scale changes, edits), to the run's planned end"),
    ("event_ui_max_ms", "ms", "the longest UI-thread frame after the first event, to the run's planned end"),
    (
        "ui_slow_frames",
        "",
        "UI frames longer than one display interval while playing (the first after Play left out, the events included, to the planned end); --ui-check fails a run on any",
    ),
    // Preview Resolution ▸ Adaptive (`playback_adaptive`), steady part.
    ("adaptive_scale", "‰", "Adaptive: the scale it renders at when the steady part ends (‰; none: the preview isn't at Adaptive)"),
    ("adaptive_steps", "", "Adaptive: changes of the scale it renders at in the steady part"),
    ("adaptive_flaps", "", "Adaptive: changes that reverse the one before within 4 s (up then down, or down then up)"),
    ("adaptive_settle_ms", "ms", "Adaptive: Resolution Auto -> Full during playback to the last change of the playing scale before the next event (0: none)"),
    ("paused_any_after_res_full_ms", "ms", "paused, Resolution Auto -> Full: time to any frame of the right time and content (any scale: the stand-in counts)"),
    ("paused_sharp_after_res_full_ms", "ms", "paused, Resolution Auto -> Full: time to the sharp frame at the new scale"),
    (
        "paused_any_after_zoom_ms",
        "ms",
        "paused, Zoom In twice at Resolution Auto: time to any frame of the right time and content (any scale: the stand-in counts)",
    ),
    ("paused_sharp_after_zoom_ms", "ms", "paused, Zoom In twice at Resolution Auto: time to the sharp frame at the new scale"),
    ("feeder_rtf", "x", "the audio feeder's mixing time per second of audio (1 = can't keep up)"),
    ("frame_render_ms", "ms", "the viewer's mean frame render time (Frames::avg_ms at the end)"),
    ("decoded_frames", "", "frames the footage source decoded during playback"),
    ("decode_s", "s", "seconds spent decoding during playback (summed over threads)"),
    // Preview playback speed (`cuts`).
    ("nvdec_frames", "", "of decoded_frames and thumbnails: frames the hardware decoder (NVDEC) decoded during playback (--gpu)"),
    ("files_opened", "", "movie and audio files the footage source opened during playback"),
    ("ahead_hits", "", "frame reads during playback that found a frame decoded ahead"),
    ("renders", "", "frames the viewer's frame threads rendered during playback"),
    ("rerenders", "", "of renders: frames rendered again with a key already rendered in this play"),
    ("decode_ms_per_frame", "ms", "decode_s per decoded frame (summed over threads: waits inside a decoder count)"),
    ("cut_wait_max_ms", "ms", "cuts: the longest wait from the clock reaching a clip's first frame to a frame at or past it on screen"),
    ("cut_wait_mean_ms", "ms", "cuts: the mean of those waits"),
    ("cuts_late", "", "cuts whose first frame came at least one display interval late"),
    ("seek_ms", "ms", "paused: the playhead moved past the played part (6 places) to its frame on screen, any scale (median)"),
    ("seek_max_ms", "ms", "paused: the slowest of those seeks"),
    ("gpu_readbacks", "", "GPU -> CPU readbacks during playback (--gpu)"),
    ("gpu_uploads", "", "CPU -> GPU uploads during playback (--gpu)"),
    ("gpu_readbacks_demoted", "", "of gpu_readbacks: GPU frames past the GPU frame budget read back into CPU frames (--gpu)"),
    ("ui_submit_max_ms", "ms", "the longest per-step queue submit (--gpu: eframe's per-frame write_buffer + submit; off with --no-submit)"),
    ("ui_submit_slow", "", "per-step queue submits longer than one display interval (--gpu; off with --no-submit)"),
    ("gpu_upload_write_max_ms", "ms", "the frame threads' longest layer upload (`queue.write_texture`) during playback (--gpu)"),
    ("device_late_max_ms", "ms", "harness check: the fake device's worst lateness against its schedule"),
    ("device_missed_periods", "", "harness check: periods the fake device thread woke too late to pull (silence, not counted as underruns)"),
    // Cache Frames When Idle (`perf::prefill_run`).
    (
        "prefill_playable_s",
        "s",
        "Cache Frames When Idle at Resolution Full on a 1 s work area: idle start until every frame of it plays (cached, or a stand-in / proxy)",
    ),
    ("prefill_sharp_s", "s", "Cache Frames When Idle at Resolution Full on a 1 s work area: idle start until every frame of it is cached at Full"),
    ("prefill_holds", "", "Play pressed as soon as the work area plays everywhere: holds"),
    ("prefill_longest_hold_ms", "ms", "Play pressed as soon as the work area plays everywhere: the longest hold"),
    ("prefill_dropped_frames", "", "Play pressed as soon as the work area plays everywhere: dropped frames"),
    ("prefill_first_sound_ms", "ms", "Play pressed as soon as the work area plays everywhere: Play to the first sample heard"),
    ("prefill_silent_ms", "ms", "Play pressed as soon as the work area plays everywhere: time without sound after the first sound"),
    (
        "prefill_device_missed_periods",
        "",
        "harness check, Play as soon as the work area plays everywhere: periods the fake device thread woke too late to pull",
    ),
    ("prefill_underruns", "", "Play pressed as soon as the work area plays everywhere: underruns"),
    ("prefill_audio_restarts", "", "Play pressed as soon as the work area plays everywhere: times the sound stopped and started again"),
    ("prefill_wrong_time_pct", "%", "Play pressed as soon as the work area plays everywhere: vsyncs whose frame wasn't the one the clock asked for"),
    ("export_fps", "fps", "export frames per second (H.264, software encoder, to memory)"),
    ("export_wall_s", "s", "export wall time"),
    ("export_render_pct", "%", "render share of the export's wall time (per render thread)"),
    ("export_pixels_pct", "%", "pixel conversion share (per render thread)"),
    ("export_encode_pct", "%", "video encode share"),
    ("export_encoderIdle_pct", "%", "share the encoder waited for frames"),
    ("export_audioMix_pct", "%", "audio mix share"),
    ("export_audioEncode_pct", "%", "audio encode share"),
    ("export_mux_pct", "%", "mux share"),
    ("export_decodeWait_pct", "%", "share the renders waited inside frame reads (decode, read-ahead waits, hits; per render thread)"),
    // The import workloads (`perf::import`).
    ("import_cmd_ms", "ms", "import: the file.import call on the UI thread (the drop's frame: paths, settings, folders, the job's start)"),
    ("import_items_ms", "ms", "import: the drop to the frame the items are in the Project panel"),
    ("import_job_ms", "ms", "import: the background job's own time (probing, to its apply)"),
    ("import_apply_ms", "ms", "import: the UI frame that adds the probed files to the project"),
    ("import_thumb_ms", "ms", "import: the drop to the first selected item's Project panel thumbnail"),
    ("import_ui_max_ms", "ms", "import: the longest UI frame from the drop to the thumbnail (the drop's frame with its file.import call)"),
    ("import_ui_p99_ms", "ms", "import: 99th percentile UI frame from the drop to the thumbnail"),
    ("import_ui_hitches", "", "import: UI frames over one display interval from the drop to the thumbnail"),
    ("import_probe_ms", "ms", "import: the files probed alone, one after another (effectcraft_media::probe)"),
    ("import_probe_pct", "%", "import: import_probe_ms of import_items_ms"),
    ("import_opens", "", "import: files opened per imported file, the drop to the thumbnail"),
    ("import_indexes", "", "import: container indexes built (demuxer opens) per imported file, the drop to the thumbnail"),
    ("import_header_parses", "", "import: ISO-BMFF headers parsed beside the demuxer's per imported file, the drop to the thumbnail"),
    ("import_track_scans", "", "import: audio-track scans per imported file, the drop to the thumbnail"),
    ("probe_opens", "", "import: files opened by one probe (per file)"),
    ("probe_indexes", "", "import: container indexes built by one probe (per file)"),
    ("probe_header_parses", "", "import: ISO-BMFF headers parsed by one probe beside the demuxer's (per file)"),
    ("probe_track_scans", "", "import: audio-track scans by one probe (per file)"),
    ("browse_thumbs", "", "Media Browser: thumbnails settled (the files in view)"),
    ("browse_thumbs_ms", "ms", "Media Browser: opening the folder to the last thumbnail settled"),
    ("browse_ui_max_ms", "ms", "Media Browser: the longest UI frame until the thumbnails settle"),
    ("browse_ui_p99_ms", "ms", "Media Browser: 99th percentile UI frame until the thumbnails settle"),
    ("browse_ui_hitches", "", "Media Browser: UI frames over one display interval until the thumbnails settle"),
    ("browse_opens", "", "Media Browser: files opened per thumbnail"),
    ("browse_indexes", "", "Media Browser: container indexes built per thumbnail"),
    ("browse_header_parses", "", "Media Browser: ISO-BMFF headers parsed per thumbnail"),
    ("browse_track_scans", "", "Media Browser: audio-track scans per thumbnail"),
];

/// The unit of metric `name` (empty for counts).
pub fn unit(name: &str) -> &'static str {
    METRICS.iter().find(|m| m.0 == name).map_or("", |m| m.1)
}

/// Adaptive's `changes` (time, scale ‰; the first entry the start) up to `until`:
/// the scale then, the changes and the flaps (a change reversing the one before within
/// [`FLAP_S`]).
pub fn adaptive_counts(changes: &[(f64, u32)], until: f64) -> Option<(u32, usize, usize)> {
    let seen: Vec<(f64, u32)> = changes.iter().copied().filter(|c| c.0 <= until).collect();
    let scale = seen.last().or(changes.first())?.1;
    let steps = seen.len().saturating_sub(1);
    let flaps = seen
        .windows(3)
        .filter(|w| {
            let up = |a: u32, b: u32| b > a;
            let (d1, d2) = (up(w[0].1, w[1].1), up(w[1].1, w[2].1));
            d1 != d2 && w[2].0 - w[1].0 < FLAP_S
        })
        .count();
    Some((scale, steps, flaps))
}

/// A change reversing the one before within this many seconds is a flap.
pub const FLAP_S: f64 = 4.0;

/// Adaptive's `changes` (time, scale ‰) after a Resolution change at `at`: ms from
/// it to the last change of the playing scale before `until` (0: the scale didn't change).
pub fn adaptive_settle_ms(changes: &[(f64, u32)], at: f64, until: f64) -> f64 {
    changes.iter().map(|c| c.0).filter(|t| *t >= at && *t < until).reduce(f64::max).map_or(0.0, |t| (t - at) * 1000.0)
}

/// One pass's late and dropped frames (the frames the clock asked for, by the
/// step it first asked at; the frames shown, by the step first shown in): late = shown after the
/// step it was asked for; dropped = below the newest frame shown and never shown.
fn pass_counts(first_wanted: &BTreeMap<i64, usize>, first_shown: &BTreeMap<i64, usize>) -> (usize, usize) {
    let last_shown = first_shown.keys().next_back().copied();
    let late = first_wanted.iter().filter(|(f, k)| first_shown.get(f).is_some_and(|s| s > k)).count();
    let dropped = first_wanted.keys().filter(|f| last_shown.is_some_and(|l| **f < l) && !first_shown.contains_key(f)).count();
    (late, dropped)
}

/// The value at quantile `q` (0..=1, nearest rank) of `v`.
pub fn quantile(v: &[f64], q: f64) -> Option<f64> {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return None;
    }
    s.sort_by(f64::total_cmp);
    let i = ((q.clamp(0.0, 1.0) * s.len() as f64).ceil() as usize).saturating_sub(1).min(s.len() - 1);
    s.get(i).copied()
}

fn mean(v: &[f64]) -> Option<f64> {
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

impl Trace {
    /// The comp sample heard at `t`, from the pulls (`None`: silence).
    pub fn audible(&self, t: f64) -> Option<i64> {
        let p = self.pulls.iter().rev().find(|p| p.at + self.device_delay <= t)?;
        let into = ((t - p.at - self.device_delay) * f64::from(self.rate)).floor();
        if !(0.0..f64::from(p.real.min(p.frames))).contains(&into) {
            return None;
        }
        let span = self.feeds.get(p.feed)?.span?;
        Some(clock_sample(&span, p.before + into as u64, 0))
    }

    /// The opening of the sound, in ms: the comp time from the start of the
    /// preview's first frame to the first sample heard (+: the opening was skipped), and the heard
    /// near-silence from there to the first louder sample (a source read that came back silent).
    /// `None` without sound.
    pub fn start_gap(&self) -> (Option<f64>, Option<f64>) {
        let mut heard = self.pulls.iter().filter(|p| p.at >= self.play_at && p.real > 0);
        let Some(p) = heard.next() else { return (None, None) };
        let ms = |frames: f64| frames * 1000.0 / f64::from(self.rate.max(1));
        let gap = self.feeds.get(p.feed).and_then(|f| f.span).map(|span| {
            let s = clock_sample(&span, p.before, 0);
            let first = self.fps.tick_of(self.first).to_units_floor(i64::from(self.rate.max(1)));
            ms((s - first) as f64)
        });
        let mut quiet = 0u64;
        for q in std::iter::once(p).chain(heard) {
            if let Some(i) = q.loud {
                quiet += u64::from(i);
                return (gap, Some(ms(quiet as f64)));
            }
            quiet += u64::from(q.real.min(q.frames));
        }
        (gap, Some(ms(quiet as f64)))
    }

    /// The A/V offset at `present` of frame `f` against the sound heard then, in ms: 0 while the
    /// heard sample lies inside the frame's span, else the distance to it (+ = picture ahead).
    pub fn av_offset_ms(&self, f: i64, present: f64) -> Option<f64> {
        let s = self.audible(present)?;
        Some(live::av_offset_ms(f, s, self.rate, self.fps))
    }

    /// The vsyncs of the steady part (presented after Play, before the first event).
    fn steady(&self) -> impl Iterator<Item = &Vsync> {
        self.vsyncs.iter().filter(move |v| v.start >= self.play_at && v.present <= self.steady_until)
    }

    /// Underruns and the longest silence inside the sound, over pulls in `[from, to)`.
    fn underruns(&self, from: f64, to: f64) -> (u32, f64) {
        let mut sounding: BTreeSet<usize> = BTreeSet::new();
        let (mut count, mut run, mut longest) = (0u32, 0u64, 0u64);
        for p in &self.pulls {
            let sounded = sounding.contains(&p.feed);
            if p.real > 0 {
                sounding.insert(p.feed);
            }
            if p.at < from || p.at >= to {
                continue;
            }
            // A pull's real audio comes first, then its silence: real audio ends the silence
            // before it (it was added to it).
            if p.real > 0 {
                run = 0;
            }
            if live::underrun(sounded, u64::from(p.real), u64::from(p.frames), p.finished) {
                count += 1;
                run += u64::from(p.frames - p.real);
                longest = longest.max(run);
            }
        }
        (count, longest as f64 * 1000.0 / f64::from(self.rate.max(1)))
    }

    /// All the playback metrics (`None`: didn't happen, e.g. no sound, no such event).
    pub fn metrics(&self) -> BTreeMap<&'static str, Option<f64>> {
        let mut m: BTreeMap<&'static str, Option<f64>> = BTreeMap::new();
        let after_play = |v: &&Vsync| v.start >= self.play_at;
        // Time to the first frame and sound.
        let first_frame = self.vsyncs.iter().filter(after_play).find(|v| v.shown.is_some_and(|s| s.frame != self.start_frame)).map(|v| v.present);
        m.insert("first_frame_ms", first_frame.map(|t| (t - self.play_at) * 1000.0));
        let first_sound = self.pulls.iter().find(|p| p.at >= self.play_at && p.real > 0).map(|p| p.at + self.device_delay);
        m.insert("first_sound_ms", first_sound.map(|t| (t - self.play_at) * 1000.0));
        // The opening of the sound.
        let (gap, quiet) = self.start_gap();
        m.insert("start_gap_ms", gap);
        m.insert("start_quiet_ms", quiet);
        // The sound.
        let (under, longest) = self.underruns(self.play_at, self.steady_until);
        m.insert("underruns", Some(f64::from(under)));
        m.insert("longest_silence_ms", Some(longest));
        let restarts = self.feeds.iter().filter(|f| f.started >= self.play_at && f.started < self.steady_until).count().saturating_sub(1);
        m.insert("audio_restarts", Some(restarts as f64));
        let steady: Vec<&Vsync> = self.steady().collect();
        let silent = first_sound.map(|t0| steady.iter().filter(|v| v.present >= t0 && self.audible(v.present).is_none()).count() as f64 * self.vsync * 1000.0);
        m.insert("silent_ms", silent);
        // The picture against the clock, while the sound plays (or the silent
        // preview's own clock runs).
        let mut first_wanted: BTreeMap<i64, usize> = BTreeMap::new();
        let mut first_shown: BTreeMap<i64, usize> = BTreeMap::new();
        let (mut wrong, mut clocked) = (0usize, 0usize);
        let (mut holds, mut hold_start, mut longest_hold, mut stale) = (0u32, None::<f64>, 0.0f64, 0u32);
        let mut av = vec![];
        // The clock at the previous clocked step's end.
        let mut prev_end: Option<i64> = None;
        // A looping preview's passes, each counted on its own as the overlay does
        // (`playback_stats::FrameTally::step`): late and dropped frames of the passes before.
        let (mut late, mut dropped, mut passes) = (0usize, 0usize, 1u32);
        let mut settling = false;
        for (k, v) in steady.iter().enumerate() {
            let Some(s) = v.shown else { continue };
            stale += u32::from(s.stale);
            // The clock went back (a loop's wrap): close the pass, start over.
            if let (Some((a, _)), Some(p)) = (v.want, prev_end)
                && a < p
            {
                let (l, d) = pass_counts(&first_wanted, &first_shown);
                (late, dropped, passes) = (late + l, dropped + d, passes + 1);
                first_wanted.clear();
                first_shown.clear();
                prev_end = None;
                if let Some(t0) = hold_start.take() {
                    longest_hold = longest_hold.max(v.present - t0);
                }
                settling = true;
            }
            // The picture still from before the wrap: wrong time, not counted in the new pass.
            if settling {
                match v.want {
                    Some((a, b)) if s.frame > a.max(b) => {
                        clocked += 1;
                        wrong += 1;
                        continue;
                    }
                    _ => settling = false,
                }
            }
            // The clock went back during the step, below the newest frame of
            // the pass (a wrap inside the UI step; a silent hold goes back to the frame on screen):
            // `a` closes the pass, `b` opens the next, as `FrameTally::step` does.
            if let Some((a, b)) = v.want
                && b < a
                && first_shown.keys().next_back().is_some_and(|m| b < *m)
            {
                if let Some(p) = prev_end.filter(|p| a > *p && a - *p <= MAX_FILL) {
                    for f in p + 1..a {
                        first_wanted.entry(f).or_insert(k);
                    }
                }
                first_wanted.entry(a).or_insert(k);
                // The picture still from before the wrap belongs to the old pass.
                let old = s.frame > b;
                if old {
                    first_shown.entry(s.frame).or_insert(k);
                }
                let (l, d) = pass_counts(&first_wanted, &first_shown);
                (late, dropped, passes) = (late + l, dropped + d, passes + 1);
                first_wanted.clear();
                first_shown.clear();
                if let Some(t0) = hold_start.take() {
                    longest_hold = longest_hold.max(v.present - t0);
                }
                first_wanted.entry(b).or_insert(k + 1);
                if !old {
                    first_shown.entry(s.frame).or_insert(k);
                }
                prev_end = Some(b);
                settling = old;
                clocked += 1;
                if let Some(off) = self.av_offset_ms(s.frame, v.present) {
                    av.push(off);
                }
                continue;
            }
            first_shown.entry(s.frame).or_insert(k);
            let behind = match v.want {
                Some((a, b)) => {
                    // `a` was asked for when the step began: due in this step. `b` only by its end
                    // (the clock moved on during the step): due in the next one.
                    // So are the frames the clock passed on the way: those
                    // it crossed during a long step (due in the next one) and between the last
                    // step's end and this one's start (due in this one). Left out, a frame skipped
                    // by a slow UI step was never "asked for", so never counted as dropped.
                    if let Some(p) = prev_end.filter(|p| a > *p && a - *p <= MAX_FILL) {
                        for f in p + 1..a {
                            first_wanted.entry(f).or_insert(k);
                        }
                    }
                    first_wanted.entry(a).or_insert(k);
                    if b > a && b - a <= MAX_FILL {
                        for f in a + 1..b {
                            first_wanted.entry(f).or_insert(k + 1);
                        }
                    }
                    first_wanted.entry(b).or_insert(k + 1);
                    prev_end = Some(b);
                    clocked += 1;
                    let (lo, hi) = (a.min(b), a.max(b));
                    if s.frame < lo || s.frame > hi {
                        wrong += 1;
                    }
                    if let Some(off) = self.av_offset_ms(s.frame, v.present) {
                        av.push(off);
                    }
                    // Behind: older than the clock's frame at the step's start, or (
                    // review) two or more frames older than the clock's at the step's end: a slow
                    // step presents its frame after the clock has left it, the picture is held.
                    live::behind(s.frame, (a, b))
                }
                None => false,
            };
            match (behind, hold_start) {
                (true, None) => {
                    holds += 1;
                    hold_start = Some(v.present);
                }
                (false, Some(t0)) => {
                    longest_hold = longest_hold.max(v.present - t0);
                    hold_start = None;
                }
                _ => {}
            }
        }
        if let (Some(t0), Some(last)) = (hold_start, steady.last()) {
            longest_hold = longest_hold.max(last.present + self.vsync - t0);
        }
        let (l, d) = pass_counts(&first_wanted, &first_shown);
        m.insert("late_frames", Some((late + l) as f64));
        m.insert("dropped_frames", Some((dropped + d) as f64));
        m.insert("loop_passes", Some(f64::from(passes)));
        m.insert("holds", Some(f64::from(holds)));
        m.insert("longest_hold_ms", Some(longest_hold * 1000.0));
        m.insert("wrong_time_pct", (clocked > 0).then(|| wrong as f64 * 100.0 / clocked as f64));
        m.insert("av_mean_ms", mean(&av));
        m.insert("av_p99_ms", quantile(&av.iter().map(|x| x.abs()).collect::<Vec<_>>(), 0.99));
        m.insert("stale_vsyncs", Some(f64::from(stale)));
        // New frames per second after the first one (the first new frame
        // starts the span, so it isn't counted in it; 30 fps read 30.2).
        let mut changes = 0usize;
        let mut prev = None;
        for v in &steady {
            if let Some(s) = v.shown {
                if prev.is_some_and(|p| p != s.frame) {
                    changes += 1;
                }
                prev = Some(s.frame);
            }
        }
        let changes = changes.saturating_sub(1);
        let span = first_frame.map(|t0| steady.last().map_or(0.0, |l| l.present) - t0).filter(|s| *s > 0.0);
        m.insert("shown_fps", span.map(|s| changes as f64 / s));
        // The UI thread in the steady part, the first step after Play left out.
        // review — it was the whole run: a scale change's or the edit's few slow frames then made
        // the p99 (captions-2h: ~600 ms over steady frames of ~30 ms), and the edit's grace added
        // a varying number of frames to the counts. The events' slowest is `event_ui_max_ms`.
        let ui: Vec<f64> = steady.iter().skip(1).map(|v| v.ui_ms).collect();
        m.insert("ui_p99_ms", quantile(&ui, 0.99));
        m.insert("ui_max_ms", ui.iter().copied().reduce(f64::max));
        m.insert("ui_hitches", Some(ui.iter().filter(|x| live::hitch(**x, self.vsync)).count() as f64));
        let presents: Vec<f64> = steady.iter().map(|v| v.present).collect();
        let missed: f64 = presents.windows(2).map(|w| ((w[1] - w[0]) / self.vsync).round().max(1.0) - 1.0).sum();
        m.insert("missed_vsyncs", Some(missed));
        // The events, each looked at until the next one (or the end of the run), so a slow edit
        // doesn't pass for a slow scale change.
        for (i, e) in self.events.iter().enumerate() {
            let until = self.events.get(i + 1).map_or(f64::INFINITY, |n| n.at);
            let window = || self.vsyncs.iter().filter(move |v| v.start >= e.at && v.start < until);
            match e.kind {
                EventKind::Scale => {
                    let key = if e.name == "res_full" { "sharp_after_res_full_ms" } else { "sharp_after_res_auto_ms" };
                    let target = e.target.or_else(|| steady.last().and_then(|v| v.shown).map(|s| s.scale));
                    let sharp =
                        window().find(|v| v.shown.is_some_and(|s| Some(s.scale) == target && !s.stale && v.want.is_none_or(|(a, b)| s.frame >= a.min(b))));
                    m.insert(key, sharp.map(|v| (v.present - e.at) * 1000.0));
                    // How long the picture stood still after the change: until a
                    // vsync shows another frame than the one on screen when it came (any scale).
                    let still = if e.name == "res_full" { "still_after_res_full_ms" } else { "still_after_res_auto_ms" };
                    let before = self.vsyncs.iter().rev().find(|v| v.start < e.at).and_then(|v| v.shown).map(|s| s.frame);
                    let moved = window().find(|v| v.shown.is_some_and(|s| !s.stale && Some(s.frame) != before));
                    m.insert(still, moved.map(|v| (v.present - e.at) * 1000.0));
                }
                EventKind::Edit => {
                    let after: Vec<&Vsync> = window().collect();
                    m.insert("edit_ui_ms", after.first().map(|v| v.ui_ms));
                    let fresh = after.iter().find(|v| v.shown.is_some_and(|s| !s.stale)).map(|v| (v.present - e.at) * 1000.0);
                    m.insert("edit_fresh_ms", fresh);
                }
            }
        }
        if let Some(e) = self.events.first() {
            m.insert("event_underruns", Some(f64::from(self.underruns(e.at, self.run_until).0)));
            let ui = self.vsyncs.iter().filter(|v| v.start >= e.at && v.start < self.run_until).map(|v| v.ui_ms);
            m.insert("event_ui_max_ms", ui.reduce(f64::max));
        }
        m.insert("ui_slow_frames", Some(self.slow_ui_frames().len() as f64));
        m
    }

    /// The UI frames longer than one display interval while playing: every step
    /// that starts after Play and before the planned end but the first, the steady part and the
    /// events alike (`--ui-check`, the plan's P0 check).
    pub fn slow_ui_frames(&self) -> Vec<SlowFrame> {
        self.vsyncs
            .iter()
            .filter(|v| v.start >= self.play_at && v.start < self.run_until)
            .enumerate()
            .skip(1)
            .filter(|(_, v)| live::hitch(v.ui_ms, self.vsync))
            .map(|(step, v)| SlowFrame {
                step,
                at: v.start - self.play_at,
                ui_ms: v.ui_ms,
                after: self.events.iter().rev().find(|e| e.at <= v.start).map(|e| e.name),
            })
            .collect()
    }
}

/// A UI frame longer than one display interval ([`Trace::slow_ui_frames`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SlowFrame {
    /// The UI step after Play (0 = the first).
    pub step: usize,
    /// Its start, seconds after Play.
    pub at: f64,
    pub ui_ms: f64,
    /// The last event before it (`res_full`, `res_auto`, `edit`), if any.
    pub after: Option<&'static str>,
}

impl std::fmt::Display for SlowFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "step {} at {:.2} s: {:.1} ms", self.step, self.at, self.ui_ms)?;
        match self.after {
            Some(e) => write!(f, " (after {e})"),
            None => Ok(()),
        }
    }
}

/// The statistics of one metric over the repetitions of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct Stat {
    /// One value per repetition (`None`: didn't happen in that repetition).
    pub values: Vec<Option<f64>>,
}

impl Stat {
    fn present(&self) -> Vec<f64> {
        self.values.iter().flatten().copied().filter(|v| v.is_finite()).collect()
    }

    pub fn median(&self) -> Option<f64> {
        crate::timing::median(&self.present())
    }

    pub fn min(&self) -> Option<f64> {
        self.present().into_iter().reduce(f64::min)
    }

    pub fn max(&self) -> Option<f64> {
        self.present().into_iter().reduce(f64::max)
    }

    /// The run-to-run spread (max - min): what counts as noise for this metric.
    pub fn spread(&self) -> Option<f64> {
        Some(self.max()? - self.min()?)
    }

    /// Repetitions where it didn't happen.
    pub fn missing(&self) -> usize {
        self.values.iter().filter(|v| v.is_none()).count()
    }
}

/// How a metric moved against a baseline.
#[derive(Clone, Debug, PartialEq)]
pub struct Delta {
    pub base: Option<f64>,
    pub new: Option<f64>,
    /// `new - base` of the medians.
    pub delta: Option<f64>,
    /// The difference is within the larger of the two runs' spreads (run-to-run noise).
    pub noise: bool,
    /// A side has fewer than [`MIN_RUNS`] values: its spread is 0 by construction,
    /// so the difference isn't flagged (`--runs 3` or more on both sides).
    pub few: bool,
}

/// The values a side needs before its spread says anything about the noise.
pub const MIN_RUNS: usize = 2;

/// `new` against `base`: the medians' difference, marked noise when it is within the larger
/// spread of the two (no fixed threshold: each metric's own run-to-run noise).
pub fn delta(base: &Stat, new: &Stat) -> Delta {
    let (b, n) = (base.median(), new.median());
    let d = match (b, n) {
        (Some(b), Some(n)) => Some(n - b),
        _ => None,
    };
    let spread = base.spread().unwrap_or(0.0).max(new.spread().unwrap_or(0.0));
    let few = base.present().len() < MIN_RUNS || new.present().len() < MIN_RUNS;
    Delta { base: b, new: n, delta: d, noise: d.is_some_and(|d| d.abs() <= spread), few }
}

#[cfg(test)]
mod tests {
    #[test]
    fn adaptive_counts_its_steps_and_flaps_in_the_steady_part() {
        use super::adaptive_counts;
        assert_eq!(adaptive_counts(&[], 5.0), None);
        assert_eq!(adaptive_counts(&[(1.0, 1000)], 5.0), Some((1000, 0, 0)));
        // Down twice, settles at Quarter.
        assert_eq!(adaptive_counts(&[(1.0, 1000), (1.6, 500), (2.5, 250)], 5.0), Some((250, 2, 0)));
        // Down, up 1 s later (a flap), down again 1 s later (another).
        let c = [(1.0, 1000), (2.0, 500), (3.0, 1000), (4.0, 500), (20.0, 1000)];
        assert_eq!(adaptive_counts(&c, 10.0), Some((500, 3, 2)), "the change after `until` doesn't count");
        // A reversal after a long hold isn't a flap.
        assert_eq!(adaptive_counts(&[(1.0, 1000), (2.0, 500), (12.0, 1000)], 20.0), Some((1000, 2, 0)));
    }

    use super::*;

    const VS: f64 = 1.0 / 60.0;
    const RATE: u32 = 48_000;
    const PERIOD: u32 = 480;

    /// A trace at 30 fps: Play at 0, a device delay of one period, steady until `until`.
    fn trace(until: f64) -> Trace {
        Trace {
            play_at: 0.0,
            vsync: VS,
            fps: FrameRate::FPS_30,
            rate: RATE,
            device_delay: f64::from(PERIOD) / f64::from(RATE),
            steady_until: until,
            run_until: until,
            start_frame: 0,
            first: 0,
            pulls: vec![],
            feeds: vec![Feed { started: 0.0, span: Some(PlaySpan { start: 0, wa: 0, wb: 480_000, looping: true }) }],
            vsyncs: vec![],
            events: vec![],
        }
    }

    /// Pulls every period from `from` for `n` periods; `real(k)` frames of each are audio.
    fn pulls(t: &mut Trace, from: f64, n: usize, real: impl Fn(usize) -> u32) {
        let mut before = t.pulls.last().map_or(0, |p| p.before + u64::from(p.real));
        for k in 0..n {
            let r = real(k);
            t.pulls.push(Pull {
                at: from + k as f64 * f64::from(PERIOD) / f64::from(RATE),
                feed: 0,
                before,
                real: r,
                frames: PERIOD,
                finished: false,
                loud: (r > 0).then_some(0),
            });
            before += u64::from(r);
        }
    }

    /// One vsync at slot `k` showing `frame`, the clock asking for `want`.
    fn vs(k: usize, frame: i64, want: Option<i64>) -> Vsync {
        let start = k as f64 * VS;
        Vsync { start, end: start + 0.002, present: start + VS, ui_ms: 2.0, shown: Some(Shown { frame, scale: 500, stale: false }), want: want.map(|w| (w, w)) }
    }

    /// The Playback Stats overlay's live counts of `t` (its steady vsyncs, one UI
    /// step each) agree with the harness's: dropped frames, holds, UI hitches and the mean A/V
    /// offset.
    fn assert_live_agrees(t: &Trace) {
        let mut tally = live::FrameTally::default();
        for v in t.steady() {
            let av = v.want.and(v.shown).and_then(|s| t.av_offset_ms(s.frame, v.present));
            tally.step(v.want, v.shown.map(|s| s.frame), Some(v.ui_ms), av);
        }
        let m = t.metrics();
        assert_eq!(Some(tally.dropped as f64), m["dropped_frames"], "dropped frames: {tally:?}");
        assert_eq!(Some(tally.holds as f64), m["holds"], "holds: {tally:?}");
        assert_eq!(Some(tally.hitches as f64), m["ui_hitches"], "UI hitches: {tally:?}");
        match (tally.av_mean(), m["av_mean_ms"]) {
            (Some(a), Some(b)) => assert!((a - b).abs() < 1e-9, "A/V mean {a} against {b}"),
            (a, b) => assert_eq!(a, b, "A/V mean"),
        }
    }

    /// The opening: the first sample heard against the preview's first frame, and
    /// the near-silence heard before the first louder sample.
    #[test]
    fn the_start_gap_is_the_opening_not_heard() {
        let mut t = trace(5.0);
        t.first = 90; // 3 s at 30 fps
        assert_eq!(t.start_gap(), (None, None), "no sound");
        // The sound starts at the first frame: no gap; loud from its first sample.
        t.feeds[0].span = Some(PlaySpan { start: 144_000, wa: 0, wb: 480_000, looping: false });
        pulls(&mut t, 0.1, 10, |_| PERIOD);
        assert_eq!(t.start_gap(), (Some(0.0), Some(0.0)));
        assert_eq!(t.metrics()["start_gap_ms"], Some(0.0));
        // It starts 0.75 s later (at the frame the clock had reached): 750 ms not played.
        t.feeds[0].span = Some(PlaySpan { start: 180_000, wa: 0, wb: 480_000, looping: false });
        assert_eq!(t.start_gap().0, Some(750.0));
        // Two quiet periods, then a loud sample 96 frames into the third: 21 ms of near-silence.
        for (k, p) in t.pulls.iter_mut().enumerate() {
            p.loud = match k {
                0 | 1 => None,
                _ => Some(96),
            };
        }
        assert_eq!(t.start_gap().1, Some((2.0 * 480.0 + 96.0) * 1000.0 / 48_000.0));
        // Pulls before Play and silent pulls don't count.
        t.play_at = 0.105;
        assert_eq!(t.start_gap().1, Some((480.0 + 96.0) * 1000.0 / 48_000.0));
        assert_eq!(first_loud(&[0.0, 0.0, 0.0, -0.001, 0.5, 0.5], 3), Some(1));
        assert_eq!(first_loud(&[0.0, 0.0, 0.0, 0.0, 0.5, 0.5], 2), None, "only real frames count");
    }

    /// The app's feed counts the underruns the harness finds in the same pulls.
    #[test]
    fn the_feeds_underrun_count_agrees_with_the_trace() {
        use effectcraft_ui_egui::audio::AudioFeed;
        let feed = AudioFeed::default();
        let mut t = trace(1.0);
        let mut buf = vec![0.0f32; PERIOD as usize * 2];
        let period = f64::from(PERIOD) / f64::from(RATE);
        for k in 0..40u32 {
            // Nothing before the first block (k = 0), nothing at 7 and 27, half a period at 17.
            match k {
                0 | 7 | 27 => {}
                17 => feed.push(&vec![0.1; PERIOD as usize]),
                _ => feed.push(&vec![0.1; PERIOD as usize * 2]),
            }
            let before = feed.consumed();
            feed.pull(&mut buf);
            let real = feed.consumed().saturating_sub(before).min(u64::from(PERIOD)) as u32;
            t.pulls.push(Pull { at: f64::from(k) * period, feed: 0, before, real, frames: PERIOD, finished: feed.finished(), loud: None });
        }
        assert_eq!(t.metrics()["underruns"], Some(3.0));
        assert_eq!(feed.underruns(), 3);
    }

    /// A picture that jumps ahead of the clock for one step and comes back:
    /// the harness drops no frame (they're all shown later), and the live tally agrees (it counted
    /// every frame the clock asked for at a step's end as dropped until the clock passed the jump).
    #[test]
    fn a_picture_that_jumps_ahead_and_back_drops_nothing() {
        let mut t = trace(1.0);
        for k in 0..50usize {
            let want = (k as i64 / 2, (k as i64 + 1) / 2);
            let mut v = vs(k, if k == 4 { 20 } else { want.0 }, None);
            v.want = Some(want);
            t.vsyncs.push(v);
        }
        assert_eq!(t.metrics()["dropped_frames"], Some(0.0));
        assert_live_agrees(&t);
    }

    #[test]
    fn a_held_frame_counts_as_a_hold_late_and_wrong_time() {
        let mut t = trace(1.0);
        // The clock asks for frame k/2 at vsync k (30 fps at 60 Hz); frame 3 renders a vsync late.
        for k in 0..20 {
            let want = (k / 2) as i64;
            let shown = if k == 6 { 2 } else { want };
            t.vsyncs.push(vs(k, shown, Some(want)));
        }
        let m = t.metrics();
        assert_live_agrees(&t);
        assert_eq!(m["holds"], Some(1.0));
        assert!((m["longest_hold_ms"].unwrap_or(0.0) - VS * 1000.0).abs() < 1e-6, "{m:?}");
        assert_eq!(m["late_frames"], Some(1.0), "frame 3 first shown at vsync 7, asked for at 6");
        assert_eq!(m["dropped_frames"], Some(0.0));
        assert!((m["wrong_time_pct"].unwrap_or(0.0) - 5.0).abs() < 1e-9, "1 of 20 vsyncs");
        assert_eq!(m["first_frame_ms"].map(|v| v.round()), Some((3.0 * VS * 1000.0f64).round()), "frame 1 at vsync 2");
    }

    #[test]
    fn a_skipped_frame_is_dropped_and_a_frame_ahead_is_wrong_time_but_not_a_hold() {
        let mut t = trace(1.0);
        for (k, (shown, want)) in [(0, 0), (0, 0), (1, 1), (1, 1), (3, 2), (3, 3), (4, 4), (4, 4)].into_iter().enumerate() {
            t.vsyncs.push(vs(k, shown, Some(want)));
        }
        let m = t.metrics();
        assert_live_agrees(&t);
        assert_eq!(m["dropped_frames"], Some(1.0), "frame 2 never shown");
        assert_eq!(m["holds"], Some(0.0));
        assert!((m["wrong_time_pct"].unwrap_or(0.0) - 12.5).abs() < 1e-9);
    }

    #[test]
    fn an_underrun_gap_counts_once_with_its_silence() {
        let mut t = trace(10.0);
        // 10 full periods, 3 empty ones (30 ms), then full again; silence before the first sound
        // and at a finished feed's end isn't an underrun.
        pulls(&mut t, 0.0, 2, |_| 0);
        pulls(&mut t, 0.02, 10, |_| PERIOD);
        pulls(&mut t, 0.12, 3, |k| if k == 0 { 100 } else { 0 });
        pulls(&mut t, 0.15, 5, |_| PERIOD);
        let n = t.pulls.len();
        if let Some(p) = t.pulls.get_mut(n - 1) {
            p.real = 10;
            p.finished = true;
        }
        let m = t.metrics();
        assert_live_agrees(&t);
        assert_eq!(m["underruns"], Some(3.0));
        let silence = f64::from(3 * PERIOD - 100) * 1000.0 / f64::from(RATE);
        assert!((m["longest_silence_ms"].unwrap_or(0.0) - silence).abs() < 1e-9, "{m:?}");
        assert!((m["first_sound_ms"].unwrap_or(0.0) - 30.0).abs() < 1e-9, "the pull at 20 ms, heard 10 ms later");
    }

    #[test]
    fn the_av_offset_compares_the_picture_with_the_sound_heard() {
        let mut t = trace(1.0);
        pulls(&mut t, 0.0, 100, |_| PERIOD);
        // 0.5052 s: pull 49 (at 0.49 s) is heard from 0.50 s, 249 frames into it.
        let at = 0.5052;
        let heard = t.audible(at).unwrap_or(-1);
        assert!((heard - 23_769).abs() <= 1, "{heard}");
        let a = heard as f64 / f64::from(RATE);
        assert_eq!(t.av_offset_ms(14, at), Some(0.0), "frame 14 spans 0.4667..0.5 s");
        // Frame 16 starts at 0.5333 s: the picture is ahead of the sound.
        let ahead = t.av_offset_ms(16, at).unwrap_or(0.0);
        assert!((ahead - (16.0 / 30.0 - a) * 1000.0).abs() < 1e-6, "{ahead}");
        // Frame 12 ends at 0.4333 s: behind.
        let behind = t.av_offset_ms(12, at).unwrap_or(0.0);
        assert!((behind + (a - 13.0 / 30.0) * 1000.0).abs() < 1e-6, "{behind}");
        // Offsets go into the mean and p99 of the vsyncs that show a frame while the clock runs.
        t.vsyncs.push(Vsync {
            start: at - VS,
            end: at - 0.01,
            present: at,
            ui_ms: 1.0,
            shown: Some(Shown { frame: 16, scale: 1000, stale: false }),
            want: Some((16, 16)),
        });
        let m = t.metrics();
        assert_live_agrees(&t);
        assert!((m["av_mean_ms"].unwrap_or(0.0) - ahead).abs() < 1e-6 && (m["av_p99_ms"].unwrap_or(0.0) - ahead).abs() < 1e-6, "{m:?}");
        // A pull with no audio is silence.
        t.pulls.iter_mut().for_each(|p| p.real = 0);
        assert_eq!(t.audible(at), None);
    }

    #[test]
    fn events_time_the_sharp_frame_and_the_frame_after_an_edit() {
        let mut t = trace(0.1);
        for k in 0..30 {
            let mut v = vs(k, k as i64 / 2, None);
            if let Some(s) = v.shown.as_mut() {
                // Resolution Full at slot 6: the old scale until slot 10.
                s.scale = if k < 10 { 250 } else { 1000 };
                // An edit at slot 20: stale until slot 24.
                s.stale = (20..24).contains(&k);
            }
            if k == 20 {
                v.ui_ms = 40.0;
            }
            t.vsyncs.push(v);
        }
        t.events = vec![
            Event { at: 6.0 * VS, kind: EventKind::Scale, name: "res_full", target: Some(1000) },
            Event { at: 20.0 * VS, kind: EventKind::Edit, name: "edit", target: None },
            // Back to Auto at slot 26: the steady part's scale (250) never comes back.
            Event { at: 26.0 * VS, kind: EventKind::Scale, name: "res_auto", target: None },
        ];
        t.run_until = 30.0 * VS;
        let m = t.metrics();
        assert_live_agrees(&t);
        let ms = |slots: f64| slots * VS * 1000.0;
        assert!((m["sharp_after_res_full_ms"].unwrap_or(0.0) - ms(5.0)).abs() < 1e-6, "{m:?}");
        // Frame 2 was on screen at the change; frame 3 shows at slot 6.
        assert!((m["still_after_res_full_ms"].unwrap_or(0.0) - ms(1.0)).abs() < 1e-6, "{m:?}");
        assert_eq!(m["edit_ui_ms"], Some(40.0));
        assert!((m["edit_fresh_ms"].unwrap_or(0.0) - ms(5.0)).abs() < 1e-6);
        // The edit's slow frame is an event's, not the steady part's.
        assert_eq!((m["ui_hitches"], m["ui_max_ms"], m["event_ui_max_ms"]), (Some(0.0), Some(2.0), Some(40.0)), "{m:?}");
        assert_eq!(m.get("sharp_after_res_auto_ms"), Some(&None), "never sharp at the steady scale");
        assert_eq!(m.get("sharp_after_zoom_ms"), None, "no such metric");
    }

    #[test]
    fn a_frame_the_clock_reached_only_by_a_steps_end_is_due_in_the_next_step() {
        let mut t = trace(1.0);
        // The clock crosses into the next frame during every second step: (0, 1), then (1, 1), …
        // The frame shows in the step after (as the app picks it at the step's start): on time.
        for k in 0..20 {
            let f = (k / 2) as i64;
            let mut v = vs(k, f, Some(f));
            if k % 2 == 1 {
                v.want = Some((f, f + 1));
            }
            t.vsyncs.push(v);
        }
        let m = t.metrics();
        assert_live_agrees(&t);
        assert_eq!((m["late_frames"], m["holds"], m["wrong_time_pct"]), (Some(0.0), Some(0.0), Some(0.0)), "{m:?}");
        // Shown two steps after the clock reached it: late.
        if let Some(s) = t.vsyncs.get_mut(4).and_then(|v| v.shown.as_mut()) {
            s.frame = 1;
        }
        assert_eq!(t.metrics()["late_frames"], Some(1.0));
    }

    #[test]
    fn an_event_is_measured_only_until_the_next_one() {
        let mut t = trace(0.1);
        for k in 0..40 {
            let mut v = vs(k, k as i64 / 2, None);
            if let Some(s) = v.shown.as_mut() {
                // Full at slot 6 never sharp before Auto at slot 12 (sharp only from slot 14 on,
                // after the scale went back): not a 133 ms stall, never.
                s.scale = if (14..30).contains(&k) { 1000 } else { 250 };
                // The edit at slot 30: still stale at the end of the run.
                s.stale = k >= 30;
            }
            t.vsyncs.push(v);
        }
        t.events = vec![
            Event { at: 6.0 * VS, kind: EventKind::Scale, name: "res_full", target: Some(1000) },
            Event { at: 12.0 * VS, kind: EventKind::Scale, name: "res_auto", target: None },
            Event { at: 30.0 * VS, kind: EventKind::Edit, name: "edit", target: None },
        ];
        let m = t.metrics();
        assert_live_agrees(&t);
        assert_eq!(m.get("sharp_after_res_full_ms"), Some(&None), "{m:?}");
        assert!((m["sharp_after_res_auto_ms"].unwrap_or(0.0) - VS * 1000.0).abs() < 1e-6, "slot 12 still shows 250 ‰: {m:?}");
        assert_eq!(m.get("edit_fresh_ms"), Some(&None));
    }

    #[test]
    fn quantile_median_spread_and_delta() {
        assert_eq!(quantile(&[3.0, 1.0, 2.0], 0.5), Some(2.0));
        assert_eq!(quantile(&(1..=100).map(f64::from).collect::<Vec<_>>(), 0.99), Some(99.0));
        assert_eq!(quantile(&[], 0.99), None);
        let a = Stat { values: vec![Some(10.0), Some(12.0), Some(11.0)] };
        let b = Stat { values: vec![Some(20.0), None, Some(22.0)] };
        assert_eq!((a.median(), a.spread(), b.missing()), (Some(11.0), Some(2.0), 1));
        let d = delta(&a, &b);
        assert_eq!((d.delta, d.noise), (Some(10.0), false));
        let c = Stat { values: vec![Some(11.5), Some(9.5), Some(12.5)] };
        assert!(delta(&a, &c).noise, "0.5 is within the spread");
        // A 1-run side: never flagged (its spread is 0).
        assert!(!d.few && !delta(&a, &c).few);
        let one = Stat { values: vec![Some(30.0), None] };
        let d1 = delta(&a, &one);
        assert!(d1.few && !d1.noise && d1.delta == Some(19.0), "{d1:?}");
        assert!(delta(&one, &a).few);
    }

    /// Adaptive's settle time: the last change of the playing scale after the event
    /// and before the next one; 0 when it didn't change.
    #[test]
    fn adaptive_settles_at_its_last_change_in_the_events_window() {
        let c = [(0.0, 250), (5.2, 500), (5.9, 333), (7.0, 250)];
        assert!((adaptive_settle_ms(&c, 5.0, 6.5) - 900.0).abs() < 1e-9);
        assert_eq!(adaptive_settle_ms(&c, 1.0, 5.0), 0.0, "no change in the window");
        assert!((adaptive_settle_ms(&c, 5.0, 8.0) - 2000.0).abs() < 1e-9);
    }

    /// A looping preview: two passes of frames 0-9, the second drops frame 4 (it
    /// was shown in the first, which used to hide the drop) and starts with the last frame of the
    /// first still on screen (settling: wrong time, not a drop or a hold). The overlay agrees.
    #[test]
    fn a_looping_run_counts_each_pass_on_its_own() {
        let mut t = trace(1.0);
        let mut k = 0usize;
        for pass in 0..2 {
            for f in 0..10i64 {
                for half in 0..2 {
                    let shown = match (pass, f) {
                        (1, 0) if half == 0 => 9,
                        (1, 4) => 3,
                        _ => f,
                    };
                    let mut v = vs(k, shown, None);
                    v.want = Some((f, f));
                    t.vsyncs.push(v);
                    k += 1;
                }
            }
        }
        t.steady_until = k as f64 * VS + 1.0;
        let m = t.metrics();
        assert_live_agrees(&t);
        assert_eq!(m["loop_passes"], Some(2.0), "{m:?}");
        assert_eq!(m["dropped_frames"], Some(1.0), "frame 4 of the second pass: {m:?}");
        assert_eq!(m["holds"], Some(1.0), "frame 4's steps behind the clock: {m:?}");
        assert!((m["wrong_time_pct"].unwrap_or(0.0) - 3.0 * 100.0 / 40.0).abs() < 1e-9, "the settling step and frame 4's two: {m:?}");
        // The whole-run keys of before would have merged the passes: frame 4 shown in pass 1.
        assert_eq!(m["late_frames"], Some(0.0));
    }

    /// A wrap inside a UI step (the clock asked for the range's last frame
    /// at the step's start and its first by the end: `(9, 0)`) closes the pass too, in the harness
    /// and the overlay. Missed, the second pass's frames were already "asked for and shown" in the
    /// first, so its drop of frame 4 went uncounted (likely whenever the UI step is long against
    /// the vsync: `loop-fx` on the CPU). A silent preview's hold, whose clock goes back to the
    /// frame on screen during the step, is no wrap.
    #[test]
    fn a_wrap_inside_a_ui_step_closes_the_pass() {
        let build = |old_at_wrap: bool| {
            let mut t = trace(1.0);
            let mut k = 0usize;
            for pass in 0..2 {
                for f in 0..10i64 {
                    for half in 0..2 {
                        let shown = match (pass, f) {
                            (1, 0) if half == 0 && old_at_wrap => 9,
                            (1, 4) => 3,
                            _ => f,
                        };
                        let mut v = vs(k, shown, None);
                        // The wrap: the last step of the first pass ends at frame 0.
                        v.want = Some(if (pass, f, half) == (0, 9, 1) { (9, 0) } else { (f, f) });
                        t.vsyncs.push(v);
                        k += 1;
                    }
                }
            }
            t.steady_until = k as f64 * VS + 1.0;
            t
        };
        for old in [false, true] {
            let t = build(old);
            let m = t.metrics();
            assert_live_agrees(&t);
            assert_eq!(m["loop_passes"], Some(2.0), "{m:?}");
            assert_eq!(m["dropped_frames"], Some(1.0), "frame 4 of the second pass: {m:?}");
            assert_eq!(m["holds"], Some(1.0), "frame 4's steps behind the clock: {m:?}");
        }
        // A silent hold: the clock asked for 6 and went back to 5, the frame on screen; then 5 shows
        // on and the clock moves on from it: one pass, no drop.
        let mut t = trace(1.0);
        for (k, (shown, want)) in [(4, (4, 4)), (5, (5, 5)), (5, (6, 5)), (5, (5, 5)), (6, (6, 6)), (7, (7, 7))].into_iter().enumerate() {
            let mut v = vs(k, shown, None);
            v.want = Some(want);
            t.vsyncs.push(v);
        }
        let m = t.metrics();
        assert_live_agrees(&t);
        assert_eq!((m["loop_passes"], m["dropped_frames"]), (Some(1.0), Some(0.0)), "{m:?}");
    }

    // The regression tests of the review's fixes.

    #[test]
    fn frames_a_slow_step_skips_are_dropped_and_its_frame_is_a_hold() {
        let mut t = trace(1.0);
        // 30 fps at 60 Hz. Step 4 takes long: the clock goes from frame 2 to 4 during it, so
        // frame 3 is never shown; frame 2 reaches the screen after the clock left it.
        let steps: [(i64, (i64, i64)); 8] = [(0, (0, 0)), (0, (0, 1)), (1, (1, 1)), (1, (1, 2)), (2, (2, 4)), (4, (4, 4)), (4, (4, 5)), (5, (5, 5))];
        for (k, (shown, want)) in steps.into_iter().enumerate() {
            let mut v = vs(k, shown, None);
            v.want = Some(want);
            t.vsyncs.push(v);
        }
        let m = t.metrics();
        assert_live_agrees(&t);
        assert_eq!(m["dropped_frames"], Some(1.0), "frame 3, passed during the slow step: {m:?}");
        assert_eq!((m["holds"], m["late_frames"]), (Some(1.0), Some(0.0)), "{m:?}");
        assert!((m["longest_hold_ms"].unwrap_or(0.0) - VS * 1000.0).abs() < 1e-6, "{m:?}");
        // Frames the clock passed between two steps (a stall before the step) are dropped too.
        let mut t = trace(1.0);
        for (k, (shown, want)) in [(0, 0), (1, 1), (4, 4), (5, 5)].into_iter().enumerate() {
            t.vsyncs.push(vs(k, shown, Some(want)));
        }
        assert_eq!(t.metrics()["dropped_frames"], Some(2.0), "frames 2 and 3");
        // A loop's wrap (the clock jumps back) fills nothing in.
        let mut t = trace(1.0);
        for (k, (shown, want)) in [(298, 298), (299, 299), (0, 0), (1, 1)].into_iter().enumerate() {
            t.vsyncs.push(vs(k, shown, Some(want)));
        }
        assert_eq!(t.metrics()["dropped_frames"], Some(0.0));
    }

    #[test]
    fn real_audio_in_a_pull_ends_the_silence_before_it() {
        let mut t = trace(10.0);
        // Sound, an empty period, a period with 100 frames of audio, another empty one: two
        // silences of 480 and 380 + 480 frames, not one of 1340.
        pulls(&mut t, 0.0, 5, |_| PERIOD);
        pulls(&mut t, 0.05, 3, |k| if k == 1 { 100 } else { 0 });
        pulls(&mut t, 0.08, 5, |_| PERIOD);
        let m = t.metrics();
        assert_live_agrees(&t);
        assert_eq!(m["underruns"], Some(3.0));
        let silence = f64::from(PERIOD - 100 + PERIOD) * 1000.0 / f64::from(RATE);
        assert!((m["longest_silence_ms"].unwrap_or(0.0) - silence).abs() < 1e-9, "{m:?}");
    }

    #[test]
    fn ui_counts_cover_the_steady_part_and_events_stop_at_the_planned_end() {
        let mut t = trace(20.0 * VS);
        t.run_until = 40.0 * VS;
        for k in 0..60 {
            let mut v = vs(k, k as i64 / 2, Some(k as i64 / 2));
            v.ui_ms = match k {
                30 => 500.0,
                // The edit's grace past the planned end.
                45 => 900.0,
                _ => 5.0,
            };
            t.vsyncs.push(v);
        }
        t.events = vec![Event { at: 20.0 * VS, kind: EventKind::Edit, name: "edit", target: None }];
        // An underrun in the grace (pull at 0.75 s, the run ends at 0.667 s) isn't the event's.
        pulls(&mut t, 0.0, 74, |_| PERIOD);
        pulls(&mut t, 0.74, 1, |_| 0);
        pulls(&mut t, 0.75, 2, |_| PERIOD);
        let m = t.metrics();
        assert_live_agrees(&t);
        assert_eq!((m["ui_p99_ms"], m["ui_max_ms"], m["ui_hitches"]), (Some(5.0), Some(5.0), Some(0.0)), "{m:?}");
        assert_eq!(m["event_ui_max_ms"], Some(500.0), "the grace's 900 ms frame is past the planned end");
        assert_eq!(m["event_underruns"], Some(0.0));
        assert_eq!(m["missed_vsyncs"], Some(0.0));
        // The P0 check names the slow frame and its event; the grace's is past the end.
        assert_eq!(m["ui_slow_frames"], Some(1.0));
        let slow = t.slow_ui_frames();
        assert_eq!(slow.len(), 1, "{slow:?}");
        assert_eq!((slow[0].step, slow[0].after), (30, Some("edit")));
        assert_eq!(slow[0].to_string(), format!("step 30 at {:.2} s: 500.0 ms (after edit)", 30.0 * VS));
    }

    /// The first step after Play is left out of the P0 check; a slow steady frame
    /// counts with no event.
    #[test]
    fn the_ui_check_leaves_out_the_first_frame_after_play() {
        let mut t = trace(20.0 * VS);
        t.run_until = 20.0 * VS;
        for k in 0..20 {
            let mut v = vs(k, k as i64 / 2, Some(k as i64 / 2));
            v.ui_ms = if k == 0 {
                300.0
            } else if k == 7 {
                17.0
            } else {
                5.0
            };
            t.vsyncs.push(v);
        }
        let slow = t.slow_ui_frames();
        assert_eq!(slow.iter().map(|s| (s.step, s.after)).collect::<Vec<_>>(), vec![(7, None)]);
    }

    #[test]
    fn shown_fps_is_the_comps_rate_when_every_frame_shows() {
        let mut t = trace(5.0);
        for k in 0..240 {
            t.vsyncs.push(vs(k, k as i64 / 2, Some(k as i64 / 2)));
        }
        let fps = t.metrics()["shown_fps"].unwrap_or(0.0);
        assert!((fps - 30.0).abs() < 0.2, "{fps}");
        // Exactly: new frames every 2 vsyncs, the span from the first new frame to the last
        // vsync; with the last vsync on a change the rate is exact.
        t.vsyncs.truncate(239);
        let fps = t.metrics()["shown_fps"].unwrap_or(0.0);
        assert!((fps - 30.0).abs() < 1e-9, "{fps}");
    }
}
