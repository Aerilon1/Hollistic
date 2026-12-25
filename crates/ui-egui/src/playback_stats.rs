//! View ▸ Show Playback Stats, and one warning in the app log after a playback
//! that dropped frames or ran out of audio.
//!
//! **The same numbers as the perf harness.** `effectcraft-regress perf` works its metrics out
//! after a run from a recorded trace (`crates/regress/src/perf/metrics.rs`); the overlay counts
//! the same things live, one UI frame at a time ([`FrameTally`]). The definitions they share live
//! here and the harness calls them: what an underrun is ([`underrun`]), when the picture is
//! behind the clock ([`behind`]), the A/V offset ([`av_offset_ms`]), a UI hitch ([`hitch`]) and
//! how far the clock's frames are filled in ([`MAX_FILL`]). The harness's tests feed the same
//! scripted traces to both and check that dropped frames, holds and UI hitches agree.
//!
//! What the live counts can't see the way the harness does: the harness knows when a picture
//! reached the screen (its fake vsync), the app only when its UI frame ended, so the A/V offset
//! here takes the display's latency to be egui's `predicted_dt` (the sound the app
//! expects at the next vsync, [`crate::audio::AudioPlayback::target_clock`]; it was left out);
//! the UI time runs from `logic` to the end of `ui` (the harness adds the tessellation); and the counts cover the whole playback (the harness only its
//! steady part, before a scripted event). A looping preview starts its frame counts over at each
//! wrap, in both (the harness per pass).
//!
//! **the clock going back by one frame** (the device's `latency_frames` growing) is
//! taken for a loop wrap: the frame bookkeeping restarts and the next steps settle. That can only
//! undercount (frames asked for and not yet shown are forgotten), never invent drops.
//!
//! **a silent preview has a clock too**: the preview's own wall clock (the frame it
//! plays at a time, [`silent_clock`]), so a preview without sound counts its dropped frames and
//! holds as one with sound does ([`preview_clock`]). **A UI hitch is a frame longer than the
//! display's interval**: eframe doesn't pass the monitor's refresh rate on (winit's isn't reachable
//! through it), so the app measures it from its own frame pacing while a preview plays
//! ([`DisplayRate`]); the harness's fake display has its rate (`perf --display-hz`, 60 by default).
//!
//! **Cost.** Stopped: one `bool` test per UI frame. Playing: an `Instant`, two audio clock reads
//! (relaxed atomics) and a few set operations per UI frame; the audio callback only gains one
//! relaxed add when it finds the queue short ([`crate::audio::AudioFeed::underruns`]). The overlay
//! is drawn only while it is on.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use effectcraft_engine::render::DecodeCounters;
use effectcraft_engine::render::audio::ChunkStats;
use effectcraft_engine::time::FrameRate;

use crate::EffectcraftApp;
use crate::audio::{AudioFeed, frame_of_sample, sample_time};
use crate::frames::FrameKey;
use crate::i18n::{tr, tr_args};

/// The display interval a UI hitch is measured against when the display's isn't known:
/// the harness's default fake vsync, 60 Hz.
pub const DISPLAY_INTERVAL: f64 = 1.0 / 60.0;

/// The refresh rates a measured display interval snaps to (Hz).
pub const DISPLAY_RATES: &[f64] = &[60.0, 72.0, 75.0, 90.0, 100.0, 120.0, 144.0, 165.0, 170.0, 180.0, 200.0, 240.0, 280.0, 360.0];

/// The display's interval as the app's own frame pacing shows it: the intervals
/// between the starts of consecutive UI frames while a preview plays (it repaints every vsync).
/// Their fast end ([`DisplayRate::interval`]) is the refresh interval: a slow frame only makes an
/// interval longer.
#[derive(Clone, Debug, Default)]
pub struct DisplayRate {
    /// The newest intervals (s), at most [`DisplayRate::KEEP`].
    intervals: std::collections::VecDeque<f64>,
    last: Option<Instant>,
}

impl DisplayRate {
    const KEEP: usize = 240;
    /// Intervals needed before the measurement counts.
    pub const MIN: usize = 30;

    /// A UI frame started at `at`; `playing == false` ends the chain (the next interval starts at
    /// the next frame of a playing preview).
    pub fn frame(&mut self, at: Instant, playing: bool) {
        if let (Some(last), true) = (self.last, playing) {
            self.push(at.saturating_duration_since(last).as_secs_f64());
        }
        self.last = playing.then_some(at);
    }

    /// One measured interval (s).
    pub fn push(&mut self, dt: f64) {
        if dt.is_finite() && dt > 0.0 {
            if self.intervals.len() >= Self::KEEP {
                self.intervals.pop_front();
            }
            self.intervals.push_back(dt);
        }
    }

    /// The display's interval (s): the 10th percentile of the intervals, snapped to the nearest
    /// of [`DISPLAY_RATES`] within 5 %; `None` before [`Self::MIN`] intervals or when it matches
    /// none (then [`DISPLAY_INTERVAL`] stands).
    pub fn interval(&self) -> Option<f64> {
        if self.intervals.len() < Self::MIN {
            return None;
        }
        let mut v: Vec<f64> = self.intervals.iter().copied().collect();
        v.sort_by(f64::total_cmp);
        let hz = 1.0 / *v.get(v.len() / 10)?;
        let best = DISPLAY_RATES.iter().copied().min_by(|a, b| (a - hz).abs().total_cmp(&(b - hz).abs()))?;
        ((best - hz).abs() <= best * 0.05).then_some(1.0 / best)
    }
}

/// The most frames one step's clock range is filled in with: a longer jump isn't playback (a
/// loop's wrap or a seek).
pub const MAX_FILL: i64 = 600;

/// Kept frame numbers further than this below the newest shown one are forgotten.
const KEEP: i64 = 2 * MAX_FILL;

/// Hollistic: holds longer than this (s) are logged with their frame.
const LOGGED_HOLD: f64 = 0.1;

/// A device period that found the queue short is an underrun when the feed had already played
/// real audio (`live`: not the wait for the first block) and hadn't reached the end of a
/// non-looping span (`finished`: silence there is the end, not a gap).
pub fn underrun(live: bool, real: u64, frames: u64, finished: bool) -> bool {
    live && real < frames && !finished
}

/// The picture `shown` is behind the clock that asked for frame `a` when the step began and `b`
/// when it ended: older than `a`, or two or more frames older than `b` (a slow step presents its
/// frame after the clock has left it).
pub fn behind(shown: i64, (a, b): (i64, i64)) -> bool {
    shown < a.min(b) || (b >= a && shown + 1 < b)
}

/// The A/V offset of frame `frame` against the comp sample `heard` (at `rate` Hz), in ms: 0 while
/// the sample lies inside the frame's span, else the distance to it (+ = picture ahead).
pub fn av_offset_ms(frame: i64, heard: i64, rate: u32, fps: FrameRate) -> f64 {
    let heard_frame = frame_of_sample(heard, rate, fps);
    let at = sample_time(heard, rate).seconds();
    if heard_frame == frame {
        0.0
    } else if frame > heard_frame {
        (fps.tick_of(frame).seconds() - at) * 1000.0
    } else {
        -(at - fps.tick_of(frame + 1).seconds()) * 1000.0
    }
}

/// A UI frame of `ui_ms` is a hitch: longer than one display interval of `interval` seconds.
pub fn hitch(ui_ms: f64, interval: f64) -> bool {
    ui_ms > interval * 1000.0
}

/// The picture against the clock, counted one UI step at a time (the harness's `dropped_frames`,
/// `holds` and `ui_hitches`, and the A/V offset).
#[derive(Clone, Debug, Default)]
pub struct FrameTally {
    /// UI steps seen.
    pub steps: u64,
    /// Frames the clock asked for that were never shown (below the newest frame shown).
    pub dropped: u64,
    /// Times the picture fell behind the clock.
    pub holds: u64,
    /// UI steps longer than a display interval, the first timed one left out.
    pub hitches: u64,
    /// The display interval the hitches are measured against (s; `None`:
    /// [`DISPLAY_INTERVAL`]).
    pub interval: Option<f64>,
    /// The A/V offset of the latest step, and the sum and count of all of them.
    pub av_last: Option<f64>,
    pub av_sum: f64,
    pub av_n: u64,
    in_hold: bool,
    /// The UI time (s) of the current hold's first step, and the longest hold so
    /// far (s; the harness's `longest_hold_ms`, in wall time).
    hold_since: Option<f64>,
    longest_hold: f64,
    /// UI steps left out because the viewer wasn't drawn ([`Self::skip`]).
    pub skipped: u64,
    /// A step with a UI time was seen (the first one is left out).
    timed: bool,
    prev_end: Option<i64>,
    /// Frames asked for and not shown yet.
    pending: BTreeSet<i64>,
    /// Frames shown or already counted as dropped.
    resolved: BTreeSet<i64>,
    /// The frames counted in `dropped` (a picture that goes back and shows
    /// one after all takes it back out, as the harness never counts a frame that was shown).
    gone: BTreeSet<i64>,
    max_shown: Option<i64>,
    /// After a loop's wrap: the picture is still from before it.
    settling: bool,
}

impl FrameTally {
    /// One UI step: the frame the clock asked for at its start and end (`None` while no sound
    /// plays), the frame on screen after it, the step's UI time and its A/V offset.
    pub fn step(&mut self, want: Option<(i64, i64)>, shown: Option<i64>, ui_ms: Option<f64>, av: Option<f64>) {
        // The first step with a UI time is left out (was: the first step,
        // which after Play has none: the first frame after Play, the harness's skipped one, counted).
        if self.timed && ui_ms.is_some_and(|ms| hitch(ms, self.interval.unwrap_or(DISPLAY_INTERVAL))) {
            self.hitches += 1;
        }
        self.timed |= ui_ms.is_some();
        self.steps += 1;
        let Some(s) = shown else { return };
        if let (Some((a, _)), Some(p)) = (want, self.prev_end)
            && a < p
        {
            // The clock went back: a loop's wrap (or a restart). The counts start over.
            self.pending.clear();
            self.resolved.clear();
            self.gone.clear();
            (self.max_shown, self.prev_end, self.in_hold, self.settling) = (None, None, false, true);
        }
        if self.settling {
            match want {
                Some((a, b)) if s > a.max(b) => return,
                _ => self.settling = false,
            }
        }
        // The clock went back during the step, below the newest frame of the
        // pass: a wrap inside the UI step (a silent hold goes back to the frame on screen). `a`
        // closes the pass, `b` opens the next (the harness: `Trace::metrics`).
        if let Some((a, b)) = want
            && b < a
            && self.max_shown.is_some_and(|m| b < m)
        {
            let old = s > b;
            if old {
                self.show(s);
            }
            if let Some(p) = self.prev_end.filter(|p| a > *p && a - *p <= MAX_FILL) {
                for f in p + 1..a {
                    self.ask(f);
                }
            }
            self.ask(a);
            self.count_dropped();
            self.pending.clear();
            self.resolved.clear();
            self.gone.clear();
            (self.max_shown, self.in_hold, self.settling) = (None, false, old);
            self.ask(b);
            if !old {
                self.show(s);
            }
            self.prev_end = Some(b);
            if let Some(off) = av {
                self.av_last = Some(off);
                self.av_sum += off;
                self.av_n += 1;
            }
            return;
        }
        self.resolved.insert(s);
        self.pending.remove(&s);
        if self.gone.remove(&s) {
            self.dropped -= 1;
        }
        let mut behind_now = false;
        if let Some((a, b)) = want {
            if let Some(p) = self.prev_end.filter(|p| a > *p && a - *p <= MAX_FILL) {
                for f in p + 1..a {
                    self.ask(f);
                }
            }
            self.ask(a);
            if b > a && b - a <= MAX_FILL {
                for f in a + 1..b {
                    self.ask(f);
                }
            }
            self.ask(b);
            self.prev_end = Some(b);
            behind_now = behind(s, (a, b));
            if let Some(off) = av {
                self.av_last = Some(off);
                self.av_sum += off;
                self.av_n += 1;
            }
        }
        if behind_now && !self.in_hold {
            self.holds += 1;
        }
        self.in_hold = behind_now;
        let max = self.max_shown.map_or(s, |m| m.max(s));
        self.max_shown = Some(max);
        // Asked for, below the newest frame shown and never shown: dropped.
        let gone: Vec<i64> = self.pending.range(..max).copied().collect();
        for f in gone {
            self.pending.remove(&f);
            self.resolved.insert(f);
            self.gone.insert(f);
            self.dropped += 1;
        }
        if self.resolved.len() > 4 * KEEP as usize {
            self.resolved = self.resolved.split_off(&(max - KEEP));
            self.gone = self.gone.split_off(&(max - KEEP));
        }
    }

    /// The step just taken happened at UI time `now` (s): a hold lasts from its
    /// first step to the first step that isn't behind (as the harness measures it).
    pub fn timed(&mut self, now: f64) {
        if self.in_hold {
            self.hold_since.get_or_insert(now);
        } else if let Some(t0) = self.hold_since.take() {
            self.longest_hold = self.longest_hold.max(now - t0);
            // Hollistic: a long hold says where it happened (a clean play logs no summary line).
            if now - t0 > LOGGED_HOLD {
                log::info!("playback: a {:.0} ms hold ended at frame {}", (now - t0) * 1000.0, self.max_shown.unwrap_or(-1));
            }
        }
    }

    /// The longest hold (ms), a hold still going at `now` (s) included.
    pub fn longest_hold_ms(&self, now: f64) -> f64 {
        let open = self.hold_since.map_or(0.0, |t0| (now - t0).max(0.0));
        self.longest_hold.max(open) * 1000.0
    }

    /// A UI step at UI time `now` (s) whose viewer wasn't drawn (another panel is
    /// maximized: the picture stays while the sound plays on). Nothing is counted for it, and the
    /// frames the clock passes meanwhile aren't asked for afterwards, so they aren't dropped when
    /// the viewer comes back. A hold going on ends here (it counts toward the longest
    /// hold, it was lost), and the pass's frames are forgotten as at a loop's wrap (the clock may
    /// wrap while hidden: the next pass's frames were taken for shown and never counted).
    pub fn skip(&mut self, now: f64) {
        self.skipped += 1;
        if let Some(t0) = self.hold_since.take() {
            self.longest_hold = self.longest_hold.max(now - t0);
        }
        self.pending.clear();
        self.resolved.clear();
        self.gone.clear();
        (self.max_shown, self.prev_end, self.in_hold, self.settling) = (None, None, false, false);
    }

    /// Frame `f` is on screen (the steps of [`Self::step`], for a wrap).
    fn show(&mut self, f: i64) {
        self.resolved.insert(f);
        self.pending.remove(&f);
        if self.gone.remove(&f) {
            self.dropped = self.dropped.saturating_sub(1);
        }
        self.max_shown = Some(self.max_shown.map_or(f, |m| m.max(f)));
    }

    /// The frames asked for below the newest one shown: dropped.
    fn count_dropped(&mut self) {
        let Some(max) = self.max_shown else { return };
        let gone: Vec<i64> = self.pending.range(..max).copied().collect();
        for f in gone {
            self.pending.remove(&f);
            self.resolved.insert(f);
            self.gone.insert(f);
            self.dropped += 1;
        }
    }

    fn ask(&mut self, f: i64) {
        if !self.resolved.contains(&f) {
            self.pending.insert(f);
        }
    }

    /// The mean A/V offset (ms).
    pub fn av_mean(&self) -> Option<f64> {
        (self.av_n > 0).then(|| self.av_sum / self.av_n as f64)
    }
}

/// Which playback a UI frame belongs to: the comp and the comp time Play started from
/// (`Playback::start_time`, set only by Play). Not the wall-clock start: playback moves that
/// on every stall (the sound stops until frames are cached again) and every frame a silent
/// preview waits for, and a stall is part of the playback it interrupts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunKey {
    pub start: i64,
    pub comp: u64,
    /// Which Play (`PlaybackStats::plays`): Play while playing is a new playback
    /// even from the same start time.
    pub play: u64,
}

/// One playback's counts.
#[derive(Clone, Debug)]
pub struct Run {
    pub key: RunKey,
    pub comp: String,
    pub started: f64,
    pub last: f64,
    pub tally: FrameTally,
    /// Device periods that found the queue short (all the playback's feeds).
    pub underruns: u64,
    /// Times the sound stopped and started again (a stall): the feeds after the first.
    pub restarts: u64,
    /// The feed read last (its number) and its count then.
    feed: Option<(u64, u64)>,
    /// A step had an audio clock (the frame counts mean something).
    pub clocked: bool,
    /// An audio-only preview (Video off): only its sound is counted.
    pub audio_only: bool,
    /// UI frames that drew a stand-in (a frame of another scale) for the exact one.
    pub stand_ins: u64,
    /// The playback followed another directly (Play while playing): the previous
    /// playback's feed is a baseline, and the first other feed (the held sound) not a restart.
    carried: bool,
    chunks0: Option<ChunkStats>,
    /// The audio chunk cache's counters during the playback (as of the latest
    /// read; `entries`, `bytes` and `budget` are the latest values).
    pub chunks: Option<ChunkStats>,
    /// The render scale (‰) of the latest frame shown.
    pub scale: Option<u32>,
    /// Viewer lookups by render scale (‰): (exact frame cached, not).
    pub cache: BTreeMap<u32, (u64, u64)>,
    decode0: Option<DecodeCounters>,
    /// Decoded during the playback (as of the latest read).
    pub decoded: Option<DecodeCounters>,
    /// Comp time (ms) from the start of the preview's first frame to the first
    /// sample of its sound: the opening the sound skipped (0: it starts with the picture).
    pub start_gap_ms: Option<f64>,
    /// A frame of the preview (ms): a gap longer than this is reported.
    pub frame_ms: f64,
}

/// What one UI frame saw (gathered by [`end_frame`]).
#[derive(Clone, Debug, Default)]
pub struct Obs<'a> {
    /// The playback running (`None`: stopped, caching, or audio only).
    pub run: Option<RunKey>,
    pub comp: &'a str,
    pub now: f64,
    pub want: Option<(i64, i64)>,
    /// The frame on screen and its scale (‰).
    pub shown: Option<(i64, u32)>,
    pub ui_ms: Option<f64>,
    pub av_ms: Option<f64>,
    /// The audio feed (a number that changes with each new feed) and its underrun count.
    pub underruns: Option<(u64, u64)>,
    pub decode: Option<DecodeCounters>,
    /// The display's interval (s) as measured ([`DisplayRate`]).
    pub interval: Option<f64>,
    /// The audio chunk cache's counters.
    pub chunks: Option<ChunkStats>,
    /// An audio-only preview.
    pub audio_only: bool,
    /// The viewer wasn't drawn this UI frame.
    pub hidden: bool,
    /// The picture drawn is a stand-in for the exact frame.
    pub stand_in: bool,
    /// The sound playing (`start_gap`): ms of comp time from the start of the
    /// preview's first frame to its first sample, and a frame's length (ms).
    pub start_gap: Option<(f64, f64)>,
}

impl Run {
    /// A playback starting at `o`; `feed` is the feed the previous playback ended on, when this
    /// one follows it directly (Play while playing).
    fn new(key: RunKey, o: &Obs, feed: Option<(u64, u64)>) -> Run {
        Run {
            key,
            comp: o.comp.to_owned(),
            started: o.now,
            last: o.now,
            tally: FrameTally::default(),
            underruns: 0,
            restarts: 0,
            feed,
            clocked: false,
            audio_only: o.audio_only,
            stand_ins: 0,
            carried: feed.is_some(),
            chunks0: o.chunks,
            chunks: None,
            scale: None,
            cache: BTreeMap::new(),
            decode0: o.decode,
            decoded: None,
            start_gap_ms: None,
            frame_ms: 0.0,
        }
    }

    fn step(&mut self, o: &Obs) {
        self.last = o.now;
        if o.audio_only {
            // Nothing is shown to drop: only the sound is counted.
        } else if o.hidden {
            self.tally.skip(o.now);
        } else {
            if let Some((_, scale)) = o.shown {
                self.scale = Some(scale);
            }
            self.clocked |= o.want.is_some();
            self.stand_ins += u64::from(o.stand_in && o.shown.is_some());
            self.tally.interval = o.interval.or(self.tally.interval);
            self.tally.step(o.want, o.shown.map(|s| s.0), o.ui_ms, o.av_ms);
            self.tally.timed(o.now);
        }
        // The first sound of the playback (a restart after a stall keeps it).
        if self.start_gap_ms.is_none()
            && let Some((gap, frame)) = o.start_gap
        {
            (self.start_gap_ms, self.frame_ms) = (Some(gap), frame);
        }
        self.read_underruns(o.underruns);
        self.read_decode(o.decode);
        self.read_chunks(o.chunks);
    }

    /// The longest hold (ms).
    pub fn longest_hold_ms(&self) -> f64 {
        self.tally.longest_hold_ms(self.last)
    }

    /// The chunk cache's hits, misses and per-block chains since the playback began.
    fn read_chunks(&mut self, now: Option<ChunkStats>) {
        if let (Some(a), Some(b)) = (self.chunks0, now) {
            self.chunks = Some(ChunkStats {
                hits: b.hits.saturating_sub(a.hits),
                misses: b.misses.saturating_sub(a.misses),
                per_block: b.per_block.saturating_sub(a.per_block),
                ..b
            });
        }
    }

    fn read_underruns(&mut self, now: Option<(u64, u64)>) {
        let Some((feed, n)) = now else { return };
        self.underruns += match self.feed {
            Some((f, last)) if f == feed => n.saturating_sub(last),
            // The first feed of a playback that followed another (Play while
            // playing) is not a restart. The old feed plays on (and is read) until the
            // held sound starts, so the baseline lasts until the first feed change, not one read.
            Some(_) if self.carried => {
                self.carried = false;
                n
            }
            // Another feed (the sound restarted): its own count from zero.
            Some(_) => {
                self.restarts += 1;
                n
            }
            None => n,
        };
        self.feed = Some((feed, n));
    }

    fn read_decode(&mut self, now: Option<DecodeCounters>) {
        if let (Some(a), Some(b)) = (self.decode0, now) {
            self.decoded = Some(b.since(&a));
        }
    }

    /// The log line for a playback that dropped frames or ran out of audio (`None`: clean).
    pub fn warning(&self) -> Option<String> {
        // Or its sound skipped more than a frame of the opening.
        let gap = self.start_gap_ms.filter(|g| *g > self.frame_ms);
        if self.underruns == 0 && self.tally.dropped == 0 && self.restarts == 0 && gap.is_none() {
            return None;
        }
        if self.audio_only {
            return Some(format!(
                "audio-only playback of \"{}\" for {:.1} s: {} audio underruns, {} sound restarts",
                self.comp,
                (self.last - self.started).max(0.0),
                self.underruns,
                self.restarts
            ));
        }
        let scale = self.scale.map_or_else(|| "?".to_owned(), |s| format!("{:.0}%", f64::from(s) / 10.0));
        Some(format!(
            "playback of \"{}\" at {scale} for {:.1} s: {} dropped frames, {} audio underruns, {} sound restarts ({} holds, longest {:.0} ms, {} UI hitches){}",
            self.comp,
            (self.last - self.started).max(0.0),
            self.tally.dropped,
            self.underruns,
            self.restarts,
            self.tally.holds,
            self.longest_hold_ms(),
            self.tally.hitches,
            gap.map_or_else(String::new, |g| format!("; the sound started {g:.0} ms after the first frame"))
        ))
    }
}

/// The app's playback counters: the running playback's, and the last finished one's (the overlay
/// keeps showing it after Stop).
#[derive(Debug, Default)]
pub struct PlaybackStats {
    /// The current UI frame's start (and its UI time) and the frame the clock asked
    /// for then.
    frame: Option<(Instant, f64, Option<i64>)>,
    /// The display's interval from the frame pacing.
    pub display: DisplayRate,
    pub run: Option<Run>,
    pub last: Option<Run>,
    /// The audio feed seen last (a `Weak` keeps its allocation, so a new feed never reuses its
    /// address) and its number.
    feed: Option<(std::sync::Weak<AudioFeed>, u64)>,
    /// Plays so far ([`played`]): part of the [`RunKey`].
    pub plays: u64,
    /// The viewer was drawn this UI frame.
    drawn: bool,
}

impl PlaybackStats {
    /// A number for `feed` that changes whenever the app starts a new one.
    fn feed_number(&mut self, feed: &std::sync::Arc<AudioFeed>) -> u64 {
        match &self.feed {
            Some((w, n)) if std::ptr::eq(w.as_ptr(), std::sync::Arc::as_ptr(feed)) => *n,
            other => {
                let n = other.as_ref().map_or(0, |(_, n)| n + 1);
                self.feed = Some((std::sync::Arc::downgrade(feed), n));
                n
            }
        }
    }

    /// One UI frame. Returns the warning to log when it ended a playback that dropped frames or
    /// ran out of audio (once per playback).
    pub fn observe(&mut self, o: &Obs) -> Option<String> {
        let mut report = None;
        let mut carry = None;
        if self.run.as_ref().is_some_and(|r| Some(r.key) != o.run)
            && let Some(mut r) = self.run.take()
        {
            r.read_decode(o.decode);
            r.read_chunks(o.chunks);
            report = r.warning();
            carry = r.feed;
            self.last = Some(r);
        }
        let Some(key) = o.run else { return report };
        let run = self.run.get_or_insert_with(|| Run::new(key, o, carry));
        run.step(o);
        report
    }

    /// The app is quitting: the playback still running ends here, and its log line
    /// (if it was bad) is returned.
    pub fn finish(&mut self) -> Option<String> {
        self.observe(&Obs::default())
    }

    /// The viewer looked up the frame it wants at render scale `scale` (‰): `hit` when the cache
    /// had that exact frame.
    pub fn lookup(&mut self, scale: u32, hit: bool) {
        if let Some(r) = self.run.as_mut().filter(|r| !r.audio_only) {
            let e = r.cache.entry(scale).or_default();
            if hit {
                e.0 += 1;
            } else {
                e.1 += 1;
            }
        }
    }
}

// ------------------------------------------------------------------ app glue

/// The frame the preview's clock asks for at UI time `now` (s): with sound the audio clock's
/// (the frame for the sound heard when this UI frame is on screen,
/// [`crate::audio::AudioPlayback::target_clock`], the one the viewer shows); without
/// sound the preview's own wall clock ([`silent_clock`]). `None` while nothing plays.
pub fn preview_clock(app: &EffectcraftApp, now: f64) -> Option<i64> {
    let fps = app.session.active_comp()?.frame_rate;
    match app.audio.as_ref() {
        Some(a) => Some(frame_of_sample(a.target_clock(), a.rate, fps)),
        None => silent_clock(app, now),
    }
}

/// The frame a silent preview plays at `now`, as `advance_playback` picks it: its
/// start frame plus the frames its wall clock passed since (a frame that isn't ready holds the
/// clock: it waits with the picture). `None` while caching first, for an audio-only preview and
/// past the end of a preview that doesn't loop.
pub fn silent_clock(app: &EffectcraftApp, now: f64) -> Option<i64> {
    let p = &app.playback;
    let plan = p.plan.filter(|pl| p.playing && !p.caching && pl.video)?;
    let n = ((now - p.start_wall).max(0.0) * p.fps / plan.step.max(1) as f64).floor() as i64;
    plan.frame_after(p.start_frame, n)
}

/// While a preview's sound plays: comp time (ms) from the start of the preview's
/// first frame (its plan's `first`) to the first sample of that sound, and a frame's length (ms).
/// The sound started at a later frame than the picture's first skipped that much of the opening.
pub fn start_gap(app: &EffectcraftApp) -> Option<(f64, f64)> {
    let a = app.audio.as_ref()?;
    let plan = app.playback.plan.filter(|p| app.playback.playing && p.video)?;
    let fps = app.session.active_comp()?.frame_rate;
    let rate = i64::from(a.rate.max(1));
    let first = fps.tick_of(plan.first).to_units_floor(rate);
    let ms = |frames: i64| frames as f64 * 1000.0 / rate as f64;
    Some((ms(a.span.start - first), 1000.0 / fps.as_f64().max(1.0)))
}

/// The playback counted now: playing (not caching); an audio-only preview too (its
/// underruns are counted, [`Run::audio_only`]).
pub fn run_key(app: &EffectcraftApp) -> Option<RunKey> {
    let p = &app.playback;
    p.plan.filter(|pl| p.playing && !p.caching && (pl.video || pl.audio))?;
    Some(RunKey { start: p.start_time.0, comp: app.session.active_comp_id()?.0, play: app.playback_stats.plays })
}

/// Play was pressed (`EffectcraftApp::play_with`): a playback of its own, even when
/// the one before it is still running from the same start time.
pub(crate) fn played(app: &mut EffectcraftApp) {
    app.playback_stats.plays = app.playback_stats.plays.wrapping_add(1);
}

/// The app is quitting (`on_exit`): a playback still running is over, and its log
/// line is written (the UI frame that would have seen it end never comes).
pub(crate) fn flush(app: &mut EffectcraftApp) {
    if let Some(line) = app.playback_stats.finish() {
        log::warn!("{line}");
    }
}

/// The start of a UI frame (`logic`) at UI time `now`.
pub(crate) fn begin_frame(app: &mut EffectcraftApp, now: f64) {
    let (at, playing) = (Instant::now(), app.playback.playing);
    app.playback_stats.display.frame(at, playing);
    app.playback_stats.frame = if playing { Some((at, now, preview_clock(app, now))) } else { None };
    app.playback_stats.drawn = false;
}

/// The end of a UI frame (`ui`): count it, and log a playback that just ended badly.
pub(crate) fn end_frame(app: &mut EffectcraftApp, now: f64) {
    let started = app.playback_stats.frame.take();
    let run = run_key(app);
    // An audio-only preview shows nothing to count; a viewer that wasn't drawn
    // (another panel is maximized) leaves the picture frozen while the sound plays.
    let audio_only = app.playback.plan.is_some_and(|p| !p.video);
    let hidden = !app.playback_stats.drawn;
    if run.is_none() && app.playback_stats.run.is_none() {
        return;
    }
    let comp = app.session.active_comp_id();
    let fps = app.session.active_comp().map(|c| c.frame_rate);
    // A new playback starts (or one ends) this frame: only then is the comp's name needed.
    let starting_or_ending = app.playback_stats.run.as_ref().map(|r| r.key) != run;
    let name = match comp {
        Some(c) if starting_or_ending => app.session.project.item(c).map(|i| i.name.clone()).unwrap_or_default(),
        _ => String::new(),
    };
    let shown = app.viewer_shown.as_ref().map(|(_, k)| *k).filter(|k| comp.is_some_and(|c| c.0 == k.comp)).map(|k| (k.frame, k.scale));
    // With Skip, the preview shows every n-th frame on purpose: the frame counts are left out.
    let skips = app.playback.plan.is_some_and(|p| p.step > 1);
    // The clock at the frame's end: its start's UI time plus the time it took.
    let end_now = started.map_or(now, |s| s.1 + s.0.elapsed().as_secs_f64());
    let want = match (started.and_then(|s| s.2), preview_clock(app, end_now)) {
        (Some(a), Some(b)) if !skips && !audio_only => Some((a, b)),
        _ => None,
    };
    let av = match (&app.audio, shown, fps) {
        (Some(a), Some((f, _)), Some(fps)) if want.is_some() => Some(av_offset_ms(f, a.target_clock(), a.rate, fps)),
        _ => None,
    };
    let watching = starting_or_ending || app.ui.viewer.playback_stats;
    let decode = watching.then(|| app.session.footage.decode_counters()).flatten();
    let chunks = watching.then(|| app.audio_chunks.stats());
    let feed = app.audio.as_ref().map(|a| a.feed.clone());
    let underruns = feed.map(|f| (app.playback_stats.feed_number(&f), f.underruns()));
    let interval = app.playback_stats.display.interval();
    let ui_ms = started.map(|s| s.0.elapsed().as_secs_f64() * 1000.0).filter(|_| !audio_only);
    let (shown, stand_in) = if audio_only { (None, false) } else { (shown, app.viewer_stand_in) };
    let start_gap = start_gap(app);
    let o = Obs { run, comp: &name, now, want, shown, ui_ms, av_ms: av, underruns, decode, interval, chunks, audio_only, hidden, stand_in, start_gap };
    if let Some(line) = app.playback_stats.observe(&o) {
        log::warn!("{line}");
    }
}

/// The viewer's part (one call after it picks its frame): count the cache lookup of `key`, and
/// draw the overlay in the corner of `area` while View ▸ Show Playback Stats is on, just above
/// the viewer's own layer `layer`.
pub(crate) fn viewer(app: &mut EffectcraftApp, ctx: &egui::Context, key: &FrameKey, area: egui::Rect, layer: egui::LayerId) {
    app.playback_stats.drawn = true;
    if app.playback.playing {
        let hit = app.viewer_shown.as_ref().is_some_and(|(_, s)| s == key);
        app.playback_stats.lookup(key.scale, hit);
    }
    if app.ui.viewer.playback_stats {
        draw(app, ctx, area, layer);
    }
}

fn pct(scale: u32) -> String {
    format!("{:.0}%", f64::from(scale) / 10.0)
}

/// The overlay's lines.
pub fn lines(app: &EffectcraftApp) -> Vec<String> {
    let stats = &app.playback_stats;
    let live = stats.run.as_ref();
    let mut out = vec![if live.is_some() { tr("Playback Stats").to_owned() } else { tr("Playback Stats (last playback)").to_owned() }];
    let Some(r) = live.or(stats.last.as_ref()) else {
        out.push(tr("Play a preview to measure it.").to_owned());
        return out;
    };
    if live.is_some() && !r.audio_only {
        let achieved = app.playback.achieved_fps().map_or_else(|| "-".to_owned(), |f| format!("{f:.2}"));
        out.push(tr_args("Rate: {} of {} fps", &[&achieved, &format!("{:.2}", app.playback.fps)]));
    }
    // The overlay's new lines are plain English (translations tabled outside captions / TTS).
    if r.audio_only {
        out.push("Audio-only preview".to_owned());
    } else if r.clocked {
        out.push(tr_args("Dropped frames: {}", &[&r.tally.dropped]));
        out.push(tr_args("Holds: {}", &[&r.tally.holds]));
        out.push(format!("Longest hold: {:.0} ms", r.longest_hold_ms()));
    } else {
        out.push(tr("Dropped frames: no audio clock").to_owned());
    }
    out.push(tr_args("Audio underruns: {}", &[&r.underruns]));
    out.push(tr_args("Sound restarts: {}", &[&r.restarts]));
    // How much of the opening the sound skipped (comp time from the first frame).
    if let Some(g) = r.start_gap_ms {
        out.push(format!("Sound started: {g:.0} ms after the first frame"));
    }
    if live.is_some()
        && let Some(a) = &app.audio
    {
        let ms = a.feed.queued_frames() as f64 * 1000.0 / f64::from(a.rate.max(1));
        out.push(tr_args("Audio queued: {} ms", &[&format!("{ms:.0}")]));
    }
    if let (Some(last), Some(mean)) = (r.tally.av_last, r.tally.av_mean()) {
        out.push(tr_args("A/V offset: {} ms (mean {} ms)", &[&format!("{last:+.0}"), &format!("{mean:+.1}")]));
    }
    if let Some(c) = r.chunks.filter(|c| c.hits + c.misses + c.per_block > 0) {
        out.push(format!("Audio chunks: {} hits, {} built, {} per-block chains", c.hits, c.misses, c.per_block));
    }
    if r.audio_only {
        return out;
    }
    out.push(tr_args("UI hitches: {}", &[&r.tally.hitches]));
    if r.stand_ins > 0 {
        out.push(format!("Stand-ins shown: {}", r.stand_ins));
    }
    for (scale, (hit, miss)) in &r.cache {
        let n = hit + miss;
        if n > 0 {
            out.push(tr_args("Cache hits at {}: {}", &[&pct(*scale), &format!("{:.0}%", *hit as f64 * 100.0 / n as f64)]));
        }
    }
    if let Some(d) = r.decoded {
        out.push(tr_args("Decoded frames: {} ({} on the GPU)", &[&d.decoded, &d.hardware.min(d.decoded)]));
    }
    if live.is_some()
        && let Some(sessions) = &app.hooks.decoder_sessions
    {
        let (open, hardware) = sessions();
        out.push(format!("Decoder sessions: {open} ({hardware} on the GPU)"));
    }
    out
}

/// The box is a sublayer of the viewer's layer `parent` (same order, drawn
/// right above it). It was its own `Order::Middle` area, which egui puts on top of every floating
/// panel each time it becomes visible (the overlay switched on, the viewer shown again): it was
/// drawn over floating panels placed on the viewer.
fn draw(app: &EffectcraftApp, ctx: &egui::Context, area: egui::Rect, parent: egui::LayerId) {
    let lines = lines(app);
    let id = egui::Id::unique("playback-stats-overlay");
    egui::Area::new(id).order(parent.order).fixed_pos(area.min + egui::vec2(8.0, 8.0)).constrain_to(area).interactable(false).show(ctx, |ui| {
        egui::Frame::new().fill(egui::Color32::from_black_alpha(170)).corner_radius(4.0).inner_margin(6.0).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            for l in lines {
                ui.label(egui::RichText::new(l).monospace().size(11.0).color(egui::Color32::from_gray(230)));
            }
        });
    });
    ctx.set_sublayer(parent, egui::LayerId::new(parent.order, id));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(start: i64) -> RunKey {
        RunKey { start, comp: 1, play: 0 }
    }

    /// A UI step at 30 fps / 60 Hz: the clock asks for `want`, `shown` is on screen.
    fn obs(run: Option<RunKey>, k: u32, want: i64, shown: i64, underruns: u64) -> Obs<'static> {
        Obs {
            run,
            comp: "Comp 1",
            now: f64::from(k) / 60.0,
            want: Some((want, want)),
            shown: Some((shown, 500)),
            ui_ms: Some(2.0),
            av_ms: Some(0.0),
            underruns: Some((7, underruns)),
            ..Obs::default()
        }
    }

    #[test]
    fn behind_and_underrun_follow_the_harness_definitions() {
        assert!(behind(3, (4, 4)), "older than the clock");
        assert!(behind(3, (4, 5)));
        assert!(behind(3, (3, 5)), "two frames older than the clock at the step's end");
        assert!(!behind(4, (4, 5)));
        assert!(!behind(6, (4, 5)), "ahead isn't behind");
        assert!(underrun(true, 100, 480, false));
        assert!(!underrun(false, 0, 480, false), "the wait for the first block");
        assert!(!underrun(true, 100, 480, true), "the end of the span");
        assert!(!underrun(true, 480, 480, false));
        assert!(hitch(17.0, DISPLAY_INTERVAL) && !hitch(16.0, DISPLAY_INTERVAL));
    }

    #[test]
    fn av_offset_is_zero_inside_the_frame_and_signed_outside() {
        let fps = FrameRate::FPS_30;
        // Frame 3 spans 0.1 s .. 0.1333 s; sample 4800 at 48 kHz is 0.1 s.
        assert_eq!(av_offset_ms(3, 4800, 48_000, fps), 0.0);
        let ahead = av_offset_ms(4, 4800, 48_000, fps);
        assert!((ahead - 100.0 / 3.0).abs() < 1e-6, "{ahead}");
        let behind = av_offset_ms(2, 4800, 48_000, fps);
        assert!(behind.abs() < 1e-6, "frame 2 ends where frame 3 begins: {behind}");
        assert!(av_offset_ms(1, 4800, 48_000, fps) < -30.0);
    }

    #[test]
    fn a_skipped_frame_is_dropped_and_a_held_one_is_a_hold() {
        let mut t = FrameTally::default();
        // The clock asks for frame k/2 at step k; frame 3 is never shown, frame 5 a step late.
        for k in 0..20i64 {
            let want = k / 2;
            let shown = match want {
                3 => 2,
                5 if k == 10 => 4,
                w => w,
            };
            t.step(Some((want, want)), Some(shown), Some(if k == 4 { 40.0 } else { 2.0 }), None);
        }
        assert_eq!(t.dropped, 1, "frame 3");
        assert_eq!(t.holds, 2, "frame 3's two steps, then frame 5's first");
        assert_eq!(t.hitches, 1);
    }

    #[test]
    fn a_loop_wrap_starts_the_frame_counts_over() {
        let mut t = FrameTally::default();
        for f in 0..10 {
            t.step(Some((f, f)), Some(f), None, None);
        }
        // The clock wraps to 0 while the last frame is still on screen, then plays on.
        t.step(Some((0, 0)), Some(9), None, None);
        for f in 0..10 {
            t.step(Some((f, f)), Some(f), None, None);
        }
        assert_eq!((t.dropped, t.holds), (0, 0), "{t:?}");
    }

    /// The plan's scripted playback: a device that starves once gives one underrun, and the bad
    /// playback is logged once at its end.
    #[test]
    fn a_bad_playback_is_reported_once_and_a_clean_one_never() {
        let mut s = PlaybackStats::default();
        let mut reports = vec![];
        let run = Some(key(1));
        for k in 0..60 {
            // The feed's count goes to 1 at step 30 (one starved period).
            reports.extend(s.observe(&obs(run, k, i64::from(k / 2), i64::from(k / 2), u64::from(k >= 30))));
        }
        assert!(reports.is_empty(), "nothing is logged while it plays");
        assert_eq!(s.run.as_ref().map(|r| r.underruns), Some(1));
        // Stop: one report.
        reports.extend(s.observe(&Obs { run: None, now: 1.0, ..Obs::default() }));
        reports.extend(s.observe(&Obs { run: None, now: 1.1, ..Obs::default() }));
        assert_eq!(reports.len(), 1, "{reports:?}");
        assert!(reports[0].contains("1 audio underruns") && reports[0].contains("0 dropped frames") && reports[0].contains("Comp 1"), "{}", reports[0]);
        assert!(reports[0].contains("at 50%"), "{}", reports[0]);
        assert_eq!(s.last.as_ref().map(|r| r.underruns), Some(1), "the overlay keeps the last playback");
        // A clean playback, then a new Play (another start time) and Stop: nothing.
        let mut reports = vec![];
        for k in 0..60 {
            reports.extend(s.observe(&obs(Some(key(5)), k, i64::from(k / 2), i64::from(k / 2), 0)));
        }
        for k in 0..10 {
            reports.extend(s.observe(&obs(Some(key(9)), k, i64::from(k / 2), i64::from(k / 2), 0)));
        }
        reports.extend(s.observe(&Obs { run: None, ..Obs::default() }));
        assert!(reports.is_empty(), "{reports:?}");
    }

    /// A sound that started a frame or more into the preview is reported (the
    /// opening it skipped); one inside the first frame isn't, and a later feed (a restart after a
    /// stall) doesn't change the first one's gap.
    #[test]
    fn a_sound_that_skipped_the_opening_is_reported() {
        let frame = 1000.0 / 30.0;
        for (gap, reported) in [(0.0, false), (20.0, false), (750.0, true)] {
            let mut s = PlaybackStats::default();
            let mut reports = vec![];
            for k in 0..20 {
                let later = if k < 10 { gap } else { 5000.0 };
                reports.extend(s.observe(&Obs { start_gap: Some((later, frame)), ..obs(Some(key(1)), k, i64::from(k / 2), i64::from(k / 2), 0) }));
            }
            assert_eq!(s.run.as_ref().and_then(|r| r.start_gap_ms), Some(gap), "the first sound's gap");
            reports.extend(s.observe(&Obs { run: None, ..Obs::default() }));
            assert_eq!(reports.len(), usize::from(reported), "gap {gap}: {reports:?}");
            if reported {
                assert!(reports[0].contains("the sound started 750 ms after the first frame"), "{}", reports[0]);
            }
        }
    }

    #[test]
    fn dropped_frames_are_reported_and_a_new_feed_counts_from_zero() {
        let mut s = PlaybackStats::default();
        let run = Some(key(1));
        for k in 0..20 {
            // Frame 4 is never shown.
            let want = i64::from(k / 2);
            let shown = if want == 4 { 3 } else { want };
            let mut o = obs(run, k, want, shown, 2);
            if k >= 10 {
                o.underruns = Some((8, 1));
            }
            assert!(s.observe(&o).is_none());
        }
        assert_eq!(s.run.as_ref().map(|r| r.underruns), Some(3), "2 on the first feed, 1 on the second");
        assert_eq!(s.run.as_ref().map(|r| r.restarts), Some(1), "the second feed is a restart");
        let line = s.observe(&Obs::default());
        assert!(line.as_deref().is_some_and(|l| l.contains("1 dropped frames")), "{line:?}");
    }

    /// View ▸ Show Playback Stats is a command with no default key, its menu row is checked while
    /// it's on, and the state is saved with the other view toggles.
    #[test]
    fn the_toggle_round_trips_through_the_command_and_the_saved_state() {
        use serde_json::json;
        let spec = effectcraft_engine::commands::find("view.playbackStats");
        assert!(spec.is_some_and(|s| s.shortcut.is_none() && s.alt_shortcuts.is_empty() && s.menu == ["View"]));
        let (_, entry) = effectcraft_engine::menus::entries().into_iter().find(|(_, e)| e.command == "view.playbackStats").expect("the View menu row");
        let mut app = EffectcraftApp::new(effectcraft_engine::Session::default());
        let ctx = egui::Context::default();
        assert_eq!(crate::menus::entry_checked(&app, entry), Some(false));
        assert_eq!(crate::menus::frontend(&mut app, &ctx, "view.playbackStats", json!({})), Ok(json!(true)));
        assert_eq!(crate::menus::entry_checked(&app, entry), Some(true));
        let saved = serde_json::to_string(&app.ui.viewer).expect("serialize");
        let back: crate::state::ViewerState = serde_json::from_str(&saved).expect("deserialize");
        assert!(back.playback_stats);
        let old: crate::state::ViewerState = serde_json::from_str("{}").expect("an older state");
        assert!(!old.playback_stats, "off by default");
        assert_eq!(crate::menus::frontend(&mut app, &ctx, "view.playbackStats", json!({"value": false})), Ok(json!(false)));
        assert!(!app.ui.viewer.playback_stats);
        // Stopped, it draws without a playback: one title line and the hint.
        assert_eq!(lines(&app).len(), 2);
    }

    /// A stall (the sound stops until frames are cached) and a silent preview waiting for a frame
    /// move `start_wall`; it's still the same playback, logged once at its end.
    #[test]
    fn a_stall_is_part_of_the_playback_it_interrupts() {
        use serde_json::json;
        let mut s = effectcraft_engine::Session::default();
        s.execute("comp.new", json!({"name": "C", "width": 16, "height": 16, "duration": 2})).expect("comp");
        let mut app = EffectcraftApp::new(s);
        app.play(0.0);
        let k = run_key(&app);
        assert!(k.is_some(), "playing video is counted");
        app.playback.start_wall = 5.0;
        app.playback.start_frame = 12;
        assert_eq!(run_key(&app), k);
        app.playback.caching = true;
        assert_eq!(run_key(&app), None, "Cache Before Playback isn't playback yet");
        app.playback.caching = false;
        app.stop();
        assert_eq!(run_key(&app), None);
    }

    /// Play comes during a UI frame, so the first step has no UI time; the
    /// first timed one (the first frame after Play, often slow) is the one left out, as the
    /// harness leaves out the first frame after Play. It was counted.
    #[test]
    fn the_first_timed_step_after_play_is_left_out_of_the_hitches() {
        let mut t = FrameTally::default();
        t.step(None, Some(0), None, None);
        t.step(Some((0, 0)), Some(0), Some(40.0), None);
        for f in 1..5 {
            t.step(Some((f, f)), Some(f), Some(2.0), None);
        }
        t.step(Some((5, 5)), Some(5), Some(30.0), None);
        assert_eq!(t.hitches, 1, "only the later slow step: {t:?}");
    }

    /// A picture that jumps ahead of the clock and comes back: the frames it
    /// then shows aren't dropped (the harness counts only frames never shown). Every frame the
    /// clock asked for at a step's end was counted dropped until the clock passed the jump.
    #[test]
    fn a_frame_shown_after_the_picture_went_back_is_not_dropped() {
        let mut t = FrameTally::default();
        // 30 fps at 60 Hz: the clock asks for (k/2, (k+1)/2); step 4 shows frame 20.
        for k in 0..50i64 {
            let want = (k / 2, (k + 1) / 2);
            t.step(Some(want), Some(if k == 4 { 20 } else { want.0 }), None, None);
        }
        assert_eq!(t.dropped, 0, "{t:?}");
    }

    /// The overlay is drawn just above the viewer's layer, not on top of a
    /// floating panel (an `Order::Middle` area that became visible went over every floating one).
    #[test]
    fn the_overlay_stays_under_floating_panels() {
        let mut app = EffectcraftApp::new(effectcraft_engine::Session::default());
        let ctx = egui::Context::default();
        let floating = egui::LayerId::new(egui::Order::Middle, egui::Id::unique("a floating panel"));
        for k in 0..4 {
            app.ui.viewer.playback_stats = k >= 2;
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                egui::Area::new(floating.id).order(egui::Order::Middle).fixed_pos(egui::pos2(10.0, 10.0)).show(ui.ctx(), |ui| {
                    ui.allocate_space(egui::vec2(80.0, 40.0));
                });
                if app.ui.viewer.playback_stats {
                    draw(&app, ui.ctx(), ui.max_rect(), ui.layer_id());
                }
            });
            out.textures_delta.clear();
        }
        assert_eq!(ctx.memory(|m| m.areas().top_layer_id(egui::Order::Middle)), Some(floating));
        let overlay = egui::LayerId::new(egui::LayerId::background().order, egui::Id::unique("playback-stats-overlay"));
        let order: Vec<egui::LayerId> = ctx.memory(|m| m.layer_ids().collect());
        let at = |l: egui::LayerId| order.iter().position(|x| *x == l);
        assert!(at(overlay).is_some_and(|o| at(floating).is_some_and(|f| o < f)), "{order:?}");
    }

    /// The display's interval from the frame pacing: the fast end of the intervals,
    /// snapped to a refresh rate; slow frames don't move it, too few or no match leave 1/60 s.
    #[test]
    fn the_display_interval_comes_from_the_frame_pacing() {
        let mut d = DisplayRate::default();
        for k in 0..100 {
            // 144 Hz, every fourth frame a vsync late, a few a little early.
            d.push(match k % 4 {
                0 => 2.0 / 144.0,
                1 => 0.995 / 144.0,
                _ => 1.0 / 144.0,
            });
            if k + 1 < DisplayRate::MIN {
                assert_eq!(d.interval(), None, "too few intervals");
            }
        }
        assert_eq!(d.interval(), Some(1.0 / 144.0));
        // UI frames slower than every refresh (30 Hz pacing): no rate matches, 1/60 s stands.
        let mut slow = DisplayRate::default();
        (0..50).for_each(|_| slow.push(1.0 / 30.0));
        assert_eq!(slow.interval(), None);
        // A stop breaks the chain: the pause isn't an interval.
        let mut chain = DisplayRate::default();
        let t0 = Instant::now();
        chain.frame(t0, true);
        chain.frame(t0 + std::time::Duration::from_millis(16), true);
        chain.frame(t0 + std::time::Duration::from_secs(5), false);
        chain.frame(t0 + std::time::Duration::from_secs(6), true);
        assert_eq!(chain.intervals.len(), 1, "{chain:?}");
    }

    /// A 10 ms UI frame misses a vsync at 144 Hz (a hitch), not at 60 Hz.
    #[test]
    fn hitches_are_measured_against_the_display_interval() {
        let run = |interval: Option<f64>| {
            let mut t = FrameTally { interval, ..Default::default() };
            for f in 0..10 {
                t.step(Some((f, f)), Some(f), Some(10.0), None);
            }
            t.hitches
        };
        assert_eq!(run(None), 0);
        assert_eq!(run(Some(1.0 / 144.0)), 9, "the first timed step is left out");
    }

    /// A silent preview's clock is its wall clock from its start frame, held when it
    /// waits (the start moves), and no clock while it caches first.
    #[test]
    fn a_silent_preview_has_a_wall_clock() {
        use serde_json::json;
        let mut s = effectcraft_engine::Session::default();
        s.execute("comp.new", json!({"name": "C", "width": 16, "height": 16, "frameRate": 30, "duration": 4})).expect("comp");
        let mut app = EffectcraftApp::new(s);
        assert_eq!(preview_clock(&app, 1.0), None, "stopped");
        app.play(10.0);
        assert!(app.audio.is_none(), "no sound device in a test");
        assert_eq!(silent_clock(&app, 10.0), Some(0));
        assert_eq!(preview_clock(&app, 10.5), Some(15), "half a second at 30 fps");
        // A frame that wasn't ready: the app moved the start to it.
        (app.playback.start_wall, app.playback.start_frame) = (11.0, 20);
        assert_eq!(preview_clock(&app, 11.11), Some(23), "a tenth of a second on");
        app.playback.caching = true;
        assert_eq!(silent_clock(&app, 11.1), None, "Cache Before Playback has no clock yet");
    }

    #[test]
    fn cache_lookups_count_per_scale_while_a_playback_runs() {
        let mut s = PlaybackStats::default();
        s.lookup(500, true);
        assert!(s.run.is_none());
        s.observe(&obs(Some(key(1)), 0, 0, 0, 0));
        s.lookup(500, true);
        s.lookup(500, false);
        s.lookup(1000, false);
        let cache = s.run.as_ref().map(|r| r.cache.clone()).unwrap_or_default();
        assert_eq!(cache.get(&500), Some(&(1, 1)));
        assert_eq!(cache.get(&1000), Some(&(0, 1)));
    }
}
