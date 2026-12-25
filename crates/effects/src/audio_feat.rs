//! The audio feature cache.
//!
//! One deterministic analysis of a footage file's sound, shared by everything that reacts to
//! audio (React to, Jolt's audio onsets, Pin Field): per **hop** of [`Layout::hop`] samples at
//! [`RATE`] Hz, the mono sum's `rms` and sample `peak` over the hop, `bands` (log-spaced band
//! power over a [`WINDOW`]-sample Hann window centred on the hop, the spectrum read linearly
//! between bins; dB mapped 0…1 over −60…0 dB, 0 dB = a full-scale sine's peak bin) and `onset`
//! (half-wave-rectified flux of the log-compressed band powers against its 1 s look-back median,
//! mapped 0…1).
//!
//! Analysis runs in **source time**, in chunks of [`CHUNK_HOPS`] hops, keyed by the file, its
//! audio track and the layout ([`FeatKey`]), never by a layer: moving, trimming or duplicating a
//! layer reuses the chunks. Every hop's values depend only on the samples around it, so a value is
//! the same whichever chunk computed it and in any lookup order. Chunks live in a process-wide,
//! byte-bounded LRU ([`cache`], [`DEFAULT_BYTES`]); memory only (the analysis is cheap).
//!
//! The source's samples come from a `fetch(first, frames)` callback: `frames` interleaved stereo
//! frames at [`RATE`] starting at source sample `first` (≥ 0; a shorter answer reads as silence
//! after its end, `None` as "unavailable": nothing is cached then). Samples before the source's
//! start are silence. [`fetch_from_host`] builds it from [`EffectHost::audio`].

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::EffectHost;

/// The analysis sample rate (Hz): the fetch is asked for samples at this rate.
pub const RATE: u32 = 48_000;
/// The FFT window (samples) the bands and the onset read, centred on each hop.
pub const WINDOW: usize = 2048;
/// Hops per cached chunk (≈ 10.9 s at the default hop).
pub const CHUNK_HOPS: i64 = 1024;
/// The process-wide cache's bound.
pub const DEFAULT_BYTES: usize = 64 << 20;
/// The onset normaliser's floor (band units), so silence → sound isn't a division by zero.
const ONSET_FLOOR: f32 = 0.01;
/// The onset reads band power through `log10(1 + ONSET_GAIN × power) / 3` (≈ 0…1
/// up to 0 dB, knee at −30 dB), so a quiet click in silence barely counts while a loud hit does;
/// the −60 dB-floored `bands` made a −50 dB click (a cut-off sample's tail) as big a rise as a kick.
const ONSET_GAIN: f32 = 1000.0;
/// The bands' dB range mapped to 0…1.
const DB_RANGE: f32 = 60.0;

/// What a hop holds and how the bands are laid out. Part of [`FeatKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Layout {
    /// Samples per hop at [`RATE`].
    pub hop: u32,
    /// Number of log-spaced bands.
    pub bands: u32,
    /// The lowest band's lower edge (Hz).
    pub lo_hz: u32,
    /// The highest band's upper edge (Hz).
    pub hi_hz: u32,
}

impl Default for Layout {
    fn default() -> Self {
        Layout { hop: 512, bands: 32, lo_hz: 40, hi_hz: 16_000 }
    }
}

impl Layout {
    fn valid(&self) -> bool {
        (16..=WINDOW as u32).contains(&self.hop) && (1..=256).contains(&self.bands) && self.lo_hz > 0 && self.hi_hz > self.lo_hz && self.hi_hz <= RATE / 2
    }
    /// Seconds per hop.
    pub fn hop_s(&self) -> f64 {
        f64::from(self.hop) / f64::from(RATE)
    }
    /// The source time (s) hop `k` stands for: the centre of its samples.
    pub fn hop_time(&self, k: i64) -> f64 {
        (k as f64 + 0.5) * self.hop_s()
    }
    /// The `bands + 1` band edges (Hz), log-spaced.
    pub fn edges(&self) -> Vec<f64> {
        let (lo, hi, n) = (f64::from(self.lo_hz), f64::from(self.hi_hz), f64::from(self.bands.max(1)));
        (0..=self.bands).map(|i| lo * (hi / lo).powf(f64::from(i) / n)).collect()
    }
    /// Hops in the onset normaliser's 1 s look-back median.
    fn median_hops(&self) -> usize {
        ((f64::from(RATE) / f64::from(self.hop)).round() as usize).max(1)
    }
}

/// What an analysis is keyed by: the file's identity (a stamp of its path, size and modification
/// time), its audio track and the layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FeatKey {
    pub file: u128,
    pub track: u32,
    pub layout: Layout,
}

/// A layer's sound as the cache keys it ([`EffectHost::audio_source`]).
#[derive(Clone, Debug, PartialEq)]
pub struct AudioSource {
    /// The file stamp ([`FeatKey::file`]).
    pub key_file: u128,
    /// The layer's audio track (0 = the file's first).
    pub track: u32,
    /// `(offset_s, rate)`: source time = (comp time − offset_s) × rate. how the
    /// host *addresses* source samples (`EffectHost::audio` turns a comp time into a source time
    /// this way), so [`fetch_from_host`] always uses it; what is *heard* may differ
    /// ([`AudioSource::back`], [`AudioSource::remap`]).
    pub to_source: (f64, f64),
    /// The comp times `[in, out)` at which the layer is heard (its in and
    /// out points: the mixer is silent outside them).
    pub plays: [f64; 2],
    /// Comp seconds the mixer reads the layer earlier: one comp frame on a
    /// reversed layer (negative Stretch), 0 otherwise.
    pub back: f64,
    /// The layer's Time Remap, which replaces `to_source` and `back` for what is
    /// heard (the mixer plays a remapped layer along the curve).
    pub remap: Option<Arc<RemapGrid>>,
    /// Effect ▸ Audio ▸ Backwards on the layer's enabled chain: the mixer plays the
    /// layer's [in, out) mirrored (`render/src/audio.rs` `layer_raw(.., reversed)`), so comp time
    /// `c` is heard as the plain mapping's comp time `mirror − c` (`mirror` = in + out less one
    /// sample). Applied before `back`, `remap` and `to_source`; `None`: no Backwards.
    pub mirror: Option<f64>,
}

impl AudioSource {
    /// A layer with the plain start / stretch mapping `to_source`, heard over
    /// `plays` (no reversal, no Time Remap).
    pub fn affine(key_file: u128, track: u32, to_source: (f64, f64), plays: [f64; 2]) -> AudioSource {
        AudioSource { key_file, track, to_source, plays, back: 0.0, remap: None, mirror: None }
    }
    /// The source time (s) the layer plays at comp time `comp_t`.
    pub fn source_time(&self, comp_t: f64) -> f64 {
        let comp_t = self.unmirrored(comp_t);
        match &self.remap {
            Some(g) => g.source_time(comp_t),
            None => (comp_t - self.back - self.to_source.0) * self.to_source.1,
        }
    }
    /// The comp time (s) at which the layer plays source time `source_t` (the first, along a Time
    /// Remap; NaN when the remap never plays it).
    pub fn comp_time(&self, source_t: f64) -> f64 {
        let c = match &self.remap {
            // Mirrored, the last time along the remap is heard first.
            Some(g) if self.mirror.is_some() => g.comp_times(source_t).last().copied().unwrap_or(f64::NAN),
            Some(g) => g.comp_times(source_t).first().copied().unwrap_or(f64::NAN),
            None => self.fetch_comp_time(source_t) + self.back,
        };
        self.unmirrored(c) // The mirror is its own inverse
    }
    /// Comp time `comp_t` as the plain mapping reads it ([`AudioSource::mirror`]).
    fn unmirrored(&self, comp_t: f64) -> f64 {
        self.mirror.map_or(comp_t, |m| m - comp_t)
    }
    /// The comp time whose `EffectHost::audio` read starts at source time
    /// `source_t`: the exact inverse of `to_source`, which addressing source samples needs
    /// whatever is heard when.
    pub fn fetch_comp_time(&self, source_t: f64) -> f64 {
        if self.to_source.1 == 0.0 { self.to_source.0 } else { self.to_source.0 + source_t / self.to_source.1 }
    }
    /// Is the layer heard at comp time `comp_t` ([`AudioSource::plays`])?
    /// And not in a silent stretch of its Time Remap (held, running backwards or
    /// jumping).
    pub fn plays_at(&self, comp_t: f64) -> bool {
        self.plays[0] <= comp_t && comp_t < self.plays[1] && self.remap.as_ref().is_none_or(|g| g.plays_at(self.unmirrored(comp_t)))
    }
    /// The source times to search for sounds heard in comp times `c0..=c1`
    /// (none: nothing is heard there, which can happen along a Time Remap).
    /// one span per stretch of source a remap plays there ([`RemapGrid::spans`]), so a jump or a
    /// replay inside the window doesn't search (and analyse) all the source between.
    pub fn source_spans(&self, c0: f64, c1: f64) -> Vec<[f64; 2]> {
        match &self.remap {
            Some(g) => g.spans(self.unmirrored(c0), self.unmirrored(c1)),
            None => vec![[self.source_time(c0), self.source_time(c1)]],
        }
    }
    /// Every comp time in `c0..=c1` at which source time `source_t` is heard (one
    /// without a Time Remap, if the layer plays there; a remap may play it more than once).
    pub fn heard_times(&self, source_t: f64, c0: f64, c1: f64) -> Vec<f64> {
        self.heard(source_t, c0, c1).into_iter().map(|(_, c)| c).collect()
    }
    /// [`AudioSource::heard_times`] with each time's replay number: 0 the
    /// first time the layer plays `source_t`, counted along the whole layer (not just the window),
    /// so a hit keeps its number from frame to frame as the window slides.
    pub fn heard(&self, source_t: f64, c0: f64, c1: f64) -> Vec<(usize, f64)> {
        match &self.remap {
            // A windowed grid doesn't know the replays before its window: each
            // time is numbered by where it is (10 ms steps), which no window changes.
            Some(g) if g.windowed => g
                .comp_times(source_t)
                .into_iter()
                .map(|c| self.unmirrored(c))
                .filter(|c| (c0..=c1).contains(c) && self.plays_at(*c))
                // signed: every time before comp 0 (Jolt's window there) was 1.
                .map(|c| (((c * 100.0).round() as i64).wrapping_add(1) as usize, c))
                .collect(),
            Some(g) => {
                // Mirrored, the grid's last time is heard first: numbered 0.
                let mut times: Vec<f64> = g.comp_times(source_t).into_iter().map(|c| self.unmirrored(c)).collect();
                if self.mirror.is_some() {
                    times.reverse();
                }
                times.into_iter().enumerate().filter(|(_, c)| (c0..=c1).contains(c) && self.plays_at(*c)).collect()
            }
            None => Some(self.comp_time(source_t)).filter(|c| self.plays_at(*c)).map(|c| (0, c)).into_iter().collect(),
        }
    }
    /// The source time where the continuous run of sound containing comp time
    /// `comp_t` began: the in point, the end of a hold or of a backward run, the target of a jump
    /// ([`FeatCache::smoothed_from`]'s `from`: a follower starts from silence there, as the ear
    /// does). `f64::NEG_INFINITY`: no bound that matters, because the run began more than
    /// [`HEARD_LOOK_BACK_S`] of source before `comp_t`, or a windowed grid doesn't reach back to
    /// the start. a reversed layer ([`AudioSource::backwards`]) is heard from its
    /// in point's source time *down*: that time, which lies after `comp_t`'s source time (it was
    /// `-inf`, and its follower ran forwards).
    /// With Backwards over a Time Remap, heard from the *end* of the remap's run
    /// (the run is heard mirrored): `-inf` also when that end lies past a windowed grid that stops
    /// before the layer's out point.
    pub fn heard_from(&self, comp_t: f64) -> f64 {
        match &self.remap {
            Some(g) if self.mirror.is_some() => {
                let open_end = g.windowed && g.pts.last().is_some_and(|p| p.0 < self.plays[1] - 1e-9);
                g.run_end(self.unmirrored(comp_t), HEARD_LOOK_BACK_S, open_end)
            }
            // The grid begins at the in point (or later: then `run_start` says "unknown").
            Some(g) => g.run_start(comp_t, HEARD_LOOK_BACK_S),
            None if self.to_source.1 != 0.0 => self.source_time(self.plays[0]),
            None => f64::NEG_INFINITY,
        }
    }
    /// Is the layer heard in decreasing source time (a reversed layer: negative
    /// Stretch and no Time Remap; a remap's backward runs are silent)?
    /// Backwards ([`AudioSource::mirror`]) turns that around: a reversed layer with
    /// Backwards is heard forwards, a remap's sounding runs are heard backwards.
    pub fn backwards(&self) -> bool {
        match &self.remap {
            None => (self.to_source.1 < 0.0) != self.mirror.is_some(),
            Some(_) => self.mirror.is_some(),
        }
    }
    /// `feature` at comp time `comp_t` as heard ([`FeatCache::smoothed_from`] from
    /// [`AudioSource::heard_from`]): the follower runs in the order the sound is heard, along the
    /// source on a forward layer and back along it on a reversed one ([`FeatCache::smoothed_back`]).
    pub fn smoothed(&self, cache: &FeatCache, layout: Layout, comp_t: f64, feature: Feature, smooth: Smooth, fetch: &Fetch) -> Option<f32> {
        let (key, st, from) = (self.key(layout), self.source_time(comp_t), self.heard_from(comp_t));
        if self.backwards() { cache.smoothed_back(&key, st, from, feature, smooth, fetch) } else { cache.smoothed_from(&key, st, from, feature, smooth, fetch) }
    }
    /// The cache key of this source under `layout`.
    pub fn key(&self, layout: Layout) -> FeatKey {
        FeatKey { file: self.key_file, track: self.track, layout }
    }
}

/// A Time Remap sampled as points `(comp s, source s)` the way the mixer plays it
/// (`render/src/audio_resample.rs` `layer_remapped`: the source time runs linearly between
/// points; a segment that holds, runs backwards or jumps is silent).
#[derive(Clone, Debug, PartialEq)]
pub struct RemapGrid {
    pts: Vec<(f64, f64)>,
    /// The grid covers only the span an effect asked for (an expression Time
    /// Remap, built in chunks): replays are numbered by their comp time, and when `open_start`
    /// the first point is not the layer's in point, so a run reaching it began earlier, unknown.
    windowed: bool,
    open_start: bool,
}

/// How far back along the source (s) [`AudioSource::heard_from`] looks for the
/// start of a run: the longest look-back a follower has ([`Smooth`]'s window cap).
pub const HEARD_LOOK_BACK_S: f64 = 2.0;

/// A segment advancing less source than this per comp second holds or runs backwards: silent
/// (`audio_resample::HOLD_SPEED`). public: the slowest run's
/// [`HEARD_LOOK_BACK_S`] in comp seconds bounds how far back an expression remap's grid is built.
pub const REMAP_HOLD_SPEED: f64 = 1.0 / 8.0;
/// One advancing more jumps: silent too (`audio_resample::JUMP_SPEED`).
const REMAP_JUMP_SPEED: f64 = 128.0;

impl RemapGrid {
    /// The grid through `pts` (comp times strictly increasing; a non-finite source time makes its
    /// segments silent). `None`: fewer than two points or comp times out of order.
    pub fn new(pts: Vec<(f64, f64)>) -> Option<RemapGrid> {
        let sorted = pts.windows(2).all(|w| w[0].0 < w[1].0) && pts.iter().all(|p| p.0.is_finite());
        (pts.len() >= 2 && sorted).then_some(RemapGrid { pts, windowed: false, open_start: false })
    }
    /// [`RemapGrid::new`] for a grid that covers part of the layer; `open_start`:
    /// its first point is later than the layer's in point.
    pub fn windowed(pts: Vec<(f64, f64)>, open_start: bool) -> Option<RemapGrid> {
        RemapGrid::new(pts).map(|g| RemapGrid { windowed: true, open_start, ..g })
    }
    /// The points, back (to build a grid that starts earlier).
    pub fn into_points(self) -> Vec<(f64, f64)> {
        self.pts
    }
    /// The source time at which the run of sounding segments containing comp time
    /// `t` began, looking back at most `look_back` source seconds from `t`'s source time;
    /// `f64::NEG_INFINITY` when the run began earlier than that or before this (windowed) grid,
    /// or when nothing sounds at `t`.
    pub fn run_start(&self, t: f64, look_back: f64) -> f64 {
        match self.run_first(t, look_back) {
            Some(i) if i > 0 || !self.open_start => self.pts[i].1,
            _ => f64::NEG_INFINITY,
        }
    }
    /// Does the run of sounding segments containing comp time `t` reach back to
    /// this windowed grid's open start within `look_back` source seconds ([`RemapGrid::run_start`]
    /// can't tell where it began: a grid built further back can)?
    pub fn run_reaches_open_start(&self, t: f64, look_back: f64) -> bool {
        self.open_start && self.run_first(t, look_back) == Some(0)
    }
    /// [`RemapGrid::run_start`] the other way (a remap heard mirrored, Backwards):
    /// the source time at which the run of sounding segments containing comp time `t` ends,
    /// looking ahead at most `look_ahead` source seconds; `f64::NEG_INFINITY` when it ends later
    /// than that, at the last point of a grid whose end is `open_end`, or nothing sounds at `t`.
    pub fn run_end(&self, t: f64, look_ahead: f64, open_end: bool) -> f64 {
        match self.run_last(t, look_ahead) {
            Some(i) if i + 1 < self.pts.len() || !open_end => self.pts[i].1,
            _ => f64::NEG_INFINITY,
        }
    }
    /// [`RemapGrid::run_reaches_open_start`] the other way: does the run of
    /// sounding segments containing comp time `t` reach this grid's last point within
    /// `look_ahead` source seconds (a grid built further on can tell where it ends)?
    pub fn run_reaches_end(&self, t: f64, look_ahead: f64) -> bool {
        self.run_last(t, look_ahead).is_some_and(|i| i + 1 == self.pts.len())
    }
    /// The point where the run of sounding segments containing `t` ends (`None`:
    /// nothing sounds at `t`, or the run ends more than `look_ahead` source seconds on).
    fn run_last(&self, t: f64, look_ahead: f64) -> Option<usize> {
        let mut i = self.segment_at(t)?;
        let speed = |i: usize| (self.pts[i + 1].1 - self.pts[i].1) / (self.pts[i + 1].0 - self.pts[i].0);
        if !Self::sounds(speed(i)) {
            return None;
        }
        let now = self.source_time(t);
        while i + 2 < self.pts.len() && Self::sounds(speed(i + 1)) {
            i += 1;
            if self.pts[i + 1].1 - now > look_ahead {
                return None;
            }
        }
        Some(i + 1)
    }
    /// The point where the run of sounding segments containing `t` began (`None`: nothing
    /// sounds at `t`, or the run began more than `look_back` source seconds back).
    fn run_first(&self, t: f64, look_back: f64) -> Option<usize> {
        let mut i = self.segment_at(t)?;
        let speed = |i: usize| (self.pts[i + 1].1 - self.pts[i].1) / (self.pts[i + 1].0 - self.pts[i].0);
        if !Self::sounds(speed(i)) {
            return None;
        }
        let now = self.source_time(t);
        while i > 0 && Self::sounds(speed(i - 1)) {
            i -= 1;
            if now - self.pts[i].1 > look_back {
                return None;
            }
        }
        Some(i)
    }
    /// Each segment's index and source seconds advanced per comp second.
    fn segments(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.pts.windows(2).enumerate().map(|(i, w)| (i, (w[1].1 - w[0].1) / (w[1].0 - w[0].0)))
    }
    fn sounds(speed: f64) -> bool {
        (REMAP_HOLD_SPEED..=REMAP_JUMP_SPEED).contains(&speed)
    }
    /// The segment holding comp time `t` (`None` outside the grid).
    fn segment_at(&self, t: f64) -> Option<usize> {
        let (first, last) = (self.pts.first()?.0, self.pts.last()?.0);
        if !(first..last).contains(&t) {
            return None;
        }
        Some(self.pts.partition_point(|p| p.0 <= t).saturating_sub(1))
    }
    /// The source time at comp time `t`, linear between points (the end values outside the grid).
    pub fn source_time(&self, t: f64) -> f64 {
        let (Some(a), Some(b)) = (self.pts.first(), self.pts.last()) else { return f64::NAN };
        if t < a.0 {
            return a.1;
        }
        let Some(i) = self.segment_at(t) else { return b.1 };
        let (p, q) = (self.pts[i], self.pts[i + 1]);
        p.1 + (q.1 - p.1) * (t - p.0) / (q.0 - p.0)
    }
    /// Does the remap sound at comp time `t`?
    pub fn plays_at(&self, t: f64) -> bool {
        self.segment_at(t).and_then(|i| self.segments().nth(i)).is_some_and(|(_, v)| Self::sounds(v))
    }
    /// Every comp time at which a sounding segment reaches source time `s`.
    pub fn comp_times(&self, s: f64) -> Vec<f64> {
        self.segments()
            .filter(|(_, v)| Self::sounds(*v))
            .filter_map(|(i, v)| {
                let (p, q) = (self.pts[i], self.pts[i + 1]);
                (p.1 <= s && s < q.1).then(|| p.0 + (s - p.1) / v)
            })
            .collect()
    }
    /// The source times (lowest, highest) sounding in comp times `c0..=c1`.
    pub fn hull(&self, c0: f64, c1: f64) -> Option<[f64; 2]> {
        let (c0, c1) = (c0.min(c1), c0.max(c1));
        let mut out: Option<[f64; 2]> = None;
        for (i, v) in self.segments() {
            let (p, q) = (self.pts[i], self.pts[i + 1]);
            if !Self::sounds(v) || q.0 < c0 || p.0 > c1 {
                continue;
            }
            for t in [c0.max(p.0), c1.min(q.0)] {
                let s = p.1 + v * (t - p.0);
                out = Some(out.map_or([s, s], |o| [o[0].min(s), o[1].max(s)]));
            }
        }
        out
    }
    /// The source spans sounding in comp times `c0..=c1`, lowest first: one
    /// per run of sounding segments that plays the source on without a gap (overlapping runs, a
    /// replay, merged). Unlike [`RemapGrid::hull`] a jump leaves out the source it skips.
    pub fn spans(&self, c0: f64, c1: f64) -> Vec<[f64; 2]> {
        let (c0, c1) = (c0.min(c1), c0.max(c1));
        let mut runs: Vec<[f64; 2]> = Vec::new();
        for (i, v) in self.segments() {
            let (p, q) = (self.pts[i], self.pts[i + 1]);
            if !Self::sounds(v) || q.0 < c0 || p.0 > c1 {
                continue;
            }
            let (a, b) = (p.1 + v * (c0.max(p.0) - p.0), p.1 + v * (c1.min(q.0) - p.0));
            runs.push([a.min(b), a.max(b)]);
        }
        runs.sort_by(|x, y| x[0].total_cmp(&y[0]));
        let mut out: Vec<[f64; 2]> = Vec::with_capacity(runs.len());
        for r in runs {
            match out.last_mut() {
                Some(last) if r[0] <= last[1] + 1e-9 => last[1] = last[1].max(r[1]),
                _ => out.push(r),
            }
        }
        out
    }
}

/// The effect's own layer time ↔ comp time: `EffectHost::comp_time_of` where the
/// host knows the layer's Stretch, the 1:1 `env.comp_time − time` otherwise.
#[derive(Clone, Copy, Debug)]
pub struct OwnTime {
    start: f64,
    per_second: f64,
}

impl OwnTime {
    pub fn of(ctx: &crate::EffectCtx) -> OwnTime {
        let plain = OwnTime { start: ctx.env.comp_time - ctx.time, per_second: 1.0 };
        let Some(host) = ctx.env.host else { return plain };
        let (Some(a), Some(b)) = (host.comp_time_of(0.0), host.comp_time_of(1.0)) else { return plain };
        let k = b - a;
        if a.is_finite() && k.is_finite() && k != 0.0 { OwnTime { start: a, per_second: k } } else { plain }
    }
    /// The comp time of layer time `t`.
    pub fn comp(&self, t: f64) -> f64 {
        self.start + t * self.per_second
    }
    /// The layer time of comp time `c`.
    pub fn layer(&self, c: f64) -> f64 {
        (c - self.start) / self.per_second
    }
}

/// The features at one time.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Frame {
    pub rms: f32,
    pub peak: f32,
    pub onset: f32,
    /// [`Layout::bands`] values, 0…1.
    pub bands: Vec<f32>,
}

/// A feature [`FeatCache::smoothed`] follows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Feature {
    Rms,
    Peak,
    Onset,
    /// The bands overlapping `lo_hz..hi_hz`, averaged ([`FeatCache::band`]).
    Bands {
        lo_hz: f32,
        hi_hz: f32,
    },
}

/// An attack / release follower over a fixed look-back window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Smooth {
    /// Rise time constant (s); 0 = instant.
    pub attack: f64,
    /// Fall time constant (s); 0 = instant.
    pub release: f64,
    /// Look-back (s); `None` = 9 × the longer time constant, capped at 2 s.
    pub window: Option<f64>,
}

impl Smooth {
    fn window_s(&self) -> f64 {
        let w = self.window.unwrap_or(9.0 * self.attack.max(self.release).max(0.0));
        if w.is_finite() { w.clamp(0.0, 2.0) } else { 2.0 }
    }
}

/// The samples behind a source: `fetch(first, frames)` (module docs).
pub type Fetch<'a> = dyn Fn(i64, usize) -> Option<Vec<f32>> + 'a;

/// One chunk's hops.
struct Chunk {
    rms: Vec<f32>,
    peak: Vec<f32>,
    onset: Vec<f32>,
    /// `hops × bands`.
    bands: Vec<f32>,
}

impl Chunk {
    fn bytes(&self) -> usize {
        (self.rms.len() + self.peak.len() + self.onset.len() + self.bands.len()) * 4 + 128
    }
}

type Cell = Arc<OnceLock<Option<Arc<Chunk>>>>;

struct Slot {
    cell: Cell,
    used: u64,
    bytes: usize,
}

#[derive(Default)]
struct Inner {
    map: HashMap<(FeatKey, i64), Slot>,
    bytes: usize,
    clock: u64,
}

/// A byte-bounded LRU of analysed chunks. [`cache`] is the process-wide one; tests make their own.
pub struct FeatCache {
    inner: Mutex<Inner>,
    cap: usize,
    analyses: AtomicU64,
}

/// The process-wide cache.
pub fn cache() -> &'static FeatCache {
    static CACHE: OnceLock<FeatCache> = OnceLock::new();
    CACHE.get_or_init(|| FeatCache::new(DEFAULT_BYTES))
}

/// [`FeatCache::at`] on the process-wide cache.
pub fn at(key: &FeatKey, source_t: f64, fetch: &Fetch) -> Option<Frame> {
    cache().at(key, source_t, fetch)
}

/// [`FeatCache::band`] on the process-wide cache.
pub fn band(key: &FeatKey, source_t: f64, range: [f32; 2], fetch: &Fetch) -> Option<f32> {
    cache().band(key, source_t, range, fetch)
}

/// [`FeatCache::smoothed`] on the process-wide cache.
pub fn smoothed(key: &FeatKey, source_t: f64, feature: Feature, smooth: Smooth, fetch: &Fetch) -> Option<f32> {
    cache().smoothed(key, source_t, feature, smooth, fetch)
}

/// [`FeatCache::smoothed_from`] on the process-wide cache.
pub fn smoothed_from(key: &FeatKey, source_t: f64, from: f64, feature: Feature, smooth: Smooth, fetch: &Fetch) -> Option<f32> {
    cache().smoothed_from(key, source_t, from, feature, smooth, fetch)
}

/// [`FeatCache::smoothed_back`] on the process-wide cache.
pub fn smoothed_back(key: &FeatKey, source_t: f64, from: f64, feature: Feature, smooth: Smooth, fetch: &Fetch) -> Option<f32> {
    cache().smoothed_back(key, source_t, from, feature, smooth, fetch)
}

/// [`FeatCache::onsets`] on the process-wide cache.
pub fn onsets(key: &FeatKey, span: [f64; 2], threshold: f32, min_gap_s: f64, fetch: &Fetch) -> Option<Vec<Onset>> {
    cache().onsets(key, span, threshold, min_gap_s, fetch)
}

/// The default least spacing of two onsets (s).
pub const MIN_GAP_S: f64 = 0.08;
/// Hops one [`FeatCache::onsets`] call looks at, at most (≈ 3 h at the default hop).
const MAX_ONSET_HOPS: i64 = 1 << 20;

/// An onset [`FeatCache::onsets`] picked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Onset {
    /// The peak's hop: its absolute number in source time (stable whatever span was searched).
    pub index: i64,
    /// The source time of the peak ([`Layout::hop_time`]).
    pub time: f64,
    /// The `onset` value at the peak, 0…1.
    pub strength: f32,
}

/// Layer `layer`'s [`AudioSource`] and a fetch of its source samples through
/// [`EffectHost::audio`] (each request asks for the comp time of the middle of its first sample,
/// so the host's floor lands on that sample whatever the layer's stretch). `None`: the layer has
/// no footage sound.
pub fn fetch_from_host(host: &dyn EffectHost, layer: u64) -> Option<(AudioSource, impl Fn(i64, usize) -> Option<Vec<f32>> + '_)> {
    fetch_from_host_over(host, layer, None)
}

/// [`fetch_from_host`] with the comp times `span` the caller will ask the
/// [`AudioSource`] about (`EffectHost::audio_source_over`).
pub fn fetch_from_host_over(host: &dyn EffectHost, layer: u64, span: Option<[f64; 2]>) -> Option<(AudioSource, impl Fn(i64, usize) -> Option<Vec<f32>> + '_)> {
    let src = match span {
        Some(s) => host.audio_source_over(layer, s)?,
        None => host.audio_source(layer)?,
    };
    let addr = src.clone();
    let fetch = move |first: i64, frames: usize| {
        let s = (first as f64 + 0.5) / f64::from(RATE);
        host.audio(layer, addr.fetch_comp_time(s), frames, RATE) // Addressing, not what is heard
    };
    Some((src, fetch))
}

impl FeatCache {
    /// An empty cache holding at most about `bytes` of chunks (always at least the newest one).
    pub fn new(bytes: usize) -> FeatCache {
        FeatCache { inner: Mutex::new(Inner::default()), cap: bytes, analyses: AtomicU64::new(0) }
    }

    /// How many chunks this cache has analysed (tests and benches).
    pub fn analyses(&self) -> u64 {
        self.analyses.load(Ordering::Relaxed)
    }

    /// The bytes of chunks held now.
    pub fn bytes(&self) -> usize {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner).bytes
    }

    fn chunk(&self, key: &FeatKey, index: i64, fetch: &Fetch) -> Option<Arc<Chunk>> {
        let cell = {
            let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            g.clock += 1;
            let clock = g.clock;
            let slot = g.map.entry((*key, index)).or_insert_with(|| Slot { cell: Arc::default(), used: 0, bytes: 0 });
            slot.used = clock;
            slot.cell.clone()
        };
        let got = cell
            .get_or_init(|| {
                self.analyses.fetch_add(1, Ordering::Relaxed);
                analyse(&key.layout, index, fetch).map(Arc::new)
            })
            .clone();
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let inner = &mut *g;
        match (&got, inner.map.get_mut(&(*key, index))) {
            (None, Some(slot)) if Arc::ptr_eq(&slot.cell, &cell) => {
                inner.map.remove(&(*key, index));
            }
            (Some(c), Some(slot)) if Arc::ptr_eq(&slot.cell, &cell) && slot.bytes == 0 => {
                slot.bytes = c.bytes();
                inner.bytes += slot.bytes;
                while inner.bytes > self.cap {
                    let old = inner.map.iter().filter(|(k, s)| s.bytes > 0 && **k != (*key, index)).min_by_key(|(_, s)| s.used).map(|(k, _)| *k);
                    let Some(old) = old else { break };
                    if let Some(s) = inner.map.remove(&old) {
                        inner.bytes -= s.bytes;
                    }
                }
            }
            _ => {}
        }
        got
    }

    /// The values of hop `k` (silence before the source's start).
    pub fn hop(&self, key: &FeatKey, k: i64, fetch: &Fetch) -> Option<Frame> {
        let mut last = None;
        self.hop_frame(key, k, fetch, &mut last)
    }

    fn hop_chunk(&self, key: &FeatKey, k: i64, fetch: &Fetch, last: &mut Option<(i64, Arc<Chunk>)>) -> Option<(Arc<Chunk>, usize)> {
        let ci = k.div_euclid(CHUNK_HOPS);
        let i = k.rem_euclid(CHUNK_HOPS) as usize;
        if let Some((li, c)) = last
            && *li == ci
        {
            return Some((c.clone(), i));
        }
        let c = self.chunk(key, ci, fetch)?;
        *last = Some((ci, c.clone()));
        Some((c, i))
    }

    fn hop_frame(&self, key: &FeatKey, k: i64, fetch: &Fetch, last: &mut Option<(i64, Arc<Chunk>)>) -> Option<Frame> {
        let l = &key.layout;
        if !l.valid() {
            return None;
        }
        let nb = l.bands as usize;
        if k < 0 {
            return Some(Frame { bands: vec![0.0; nb], ..Frame::default() });
        }
        let (c, i) = self.hop_chunk(key, k, fetch, last)?;
        Some(Frame { rms: c.rms[i], peak: c.peak[i], onset: c.onset[i], bands: c.bands[i * nb..(i + 1) * nb].to_vec() })
    }

    fn hop_value(&self, key: &FeatKey, k: i64, feature: Feature, weights: &[(usize, f32)], fetch: &Fetch, last: &mut Option<(i64, Arc<Chunk>)>) -> Option<f32> {
        if k < 0 {
            return Some(0.0);
        }
        let (c, i) = self.hop_chunk(key, k, fetch, last)?;
        let nb = key.layout.bands as usize;
        Some(match feature {
            Feature::Rms => c.rms[i],
            Feature::Peak => c.peak[i],
            Feature::Onset => c.onset[i],
            Feature::Bands { .. } => weights.iter().map(|&(b, w)| c.bands[i * nb + b] * w).sum(),
        })
    }

    /// The features at source time `source_t` (s), linearly interpolated between the two hops
    /// around it (exactly a hop's values at [`Layout::hop_time`]).
    pub fn at(&self, key: &FeatKey, source_t: f64, fetch: &Fetch) -> Option<Frame> {
        let (k0, f) = position(&key.layout, source_t)?;
        let mut last = None;
        let a = self.hop_frame(key, k0, fetch, &mut last)?;
        if f == 0.0 {
            return Some(a);
        }
        let b = self.hop_frame(key, k0 + 1, fetch, &mut last)?;
        let mix = |x: f32, y: f32| x + (y - x) * f;
        Some(Frame {
            rms: mix(a.rms, b.rms),
            peak: mix(a.peak, b.peak),
            onset: mix(a.onset, b.onset),
            bands: a.bands.iter().zip(&b.bands).map(|(x, y)| mix(*x, *y)).collect(),
        })
    }

    /// The bands overlapping `range` (Hz) at `source_t`, averaged with weights by overlap in
    /// log frequency (a band half inside counts half). `None`: no band overlaps.
    pub fn band(&self, key: &FeatKey, source_t: f64, range: [f32; 2], fetch: &Fetch) -> Option<f32> {
        let w = band_weights(&key.layout, range)?;
        let fr = self.at(key, source_t, fetch)?;
        Some(w.iter().map(|&(b, x)| fr.bands[b] * x).sum())
    }

    /// `feature` at `source_t` through an attack / release follower that starts from zero at
    /// `source_t − window` and steps once per hop, then to `source_t` itself: the value never
    /// depends on which times were asked before.
    pub fn smoothed(&self, key: &FeatKey, source_t: f64, feature: Feature, smooth: Smooth, fetch: &Fetch) -> Option<f32> {
        self.smoothed_from(key, source_t, f64::NEG_INFINITY, feature, smooth, fetch)
    }

    /// [`FeatCache::smoothed`] for sound that is heard only from source time `from`
    /// on ([`AudioSource::heard_from`]): the follower starts from zero there, not at the window's
    /// start, so a level just after a trimmed layer's in point or a remap jump is the attack from
    /// silence and carries nothing that is never heard. A `from` before the window changes nothing.
    pub fn smoothed_from(&self, key: &FeatKey, source_t: f64, from: f64, feature: Feature, smooth: Smooth, fetch: &Fetch) -> Option<f32> {
        self.follow(key, source_t, from, false, feature, smooth, fetch)
    }

    /// [`FeatCache::smoothed_from`] for a layer heard backwards (a reversed layer):
    /// the follower starts from zero at `source_t + window` (or at `from`, the in point's source
    /// time, when that is nearer: [`AudioSource::heard_from`]) and steps *down* to `source_t`,
    /// so the level carries what was heard before the frame, not after it.
    pub fn smoothed_back(&self, key: &FeatKey, source_t: f64, from: f64, feature: Feature, smooth: Smooth, fetch: &Fetch) -> Option<f32> {
        self.follow(key, source_t, from, true, feature, smooth, fetch)
    }

    /// The follower of [`FeatCache::smoothed_from`] (`back`: [`FeatCache::smoothed_back`]). The
    /// forward branch is the earlier loop unchanged (bit for bit); the backward one is its mirror:
    /// `anchor` is the hop at or past `source_t` in the direction of travel, `frac` what is left
    /// from it to `source_t` (in hops).
    #[allow(clippy::too_many_arguments)]
    fn follow(&self, key: &FeatKey, source_t: f64, from: f64, back: bool, feature: Feature, smooth: Smooth, fetch: &Fetch) -> Option<f32> {
        let l = &key.layout;
        let (k0, f) = position(l, source_t)?;
        let weights = match feature {
            Feature::Bands { lo_hz, hi_hz } => band_weights(l, [lo_hz, hi_hz])?,
            _ => Vec::new(),
        };
        let dt = l.hop_s();
        let span = (smooth.window_s() / dt).ceil() as i64;
        let step = |y: f32, v: f32, dt: f64| {
            let tc = if v > y { smooth.attack } else { smooth.release };
            let c = if tc > 0.0 { 1.0 - (-dt / tc).exp() } else { 1.0 };
            y + (v - y) * c as f32
        };
        let mut last = None;
        let mut y = 0.0f32;
        // Walking down the source: from the hop after `source_t` (`k0` itself when
        // `source_t` is on it), `1 − f` of a hop short of it.
        let dir: i64 = if back { -1 } else { 1 };
        let (anchor, frac) = if !back || f == 0.0 { (k0, f) } else { (k0 + 1, 1.0 - f) };
        // Signed distance along the direction of travel (exact: a negation).
        let ahead = |x: f64| if back { -x } else { x };
        // The first hop heard (its time is `from` or later), when that is inside the window.
        let bound = (from.is_finite() && from.abs() <= 1e7)
            .then(|| if back { (from / dt - 0.5).floor() as i64 } else { (from / dt - 0.5).ceil() as i64 })
            .filter(|k| dir * k > dir * anchor - span);
        let first = bound.unwrap_or(anchor - dir * span);
        if dir * first > dir * anchor {
            // `from` lies between hop `anchor` and `source_t`: silence, then the stretch to `source_t`.
            let a = self.hop_value(key, k0, feature, &weights, fetch, &mut last)?;
            let b = self.hop_value(key, k0 + 1, feature, &weights, fetch, &mut last)?;
            let at = a + (b - a) * f;
            return Some(step(0.0, at, ahead(source_t - from).clamp(0.0, dt)));
        }
        for i in 0..=dir * (anchor - first) {
            let k = first + dir * i;
            let v = self.hop_value(key, k, feature, &weights, fetch, &mut last)?;
            // The first heard hop was reached from silence at `from`, not a whole hop earlier.
            let d = if bound == Some(k) { ahead(l.hop_time(k) - from).clamp(0.0, dt) } else { dt };
            y = step(y, v, d);
        }
        if frac > 0.0 {
            let a = self.hop_value(key, k0, feature, &weights, fetch, &mut last)?;
            let b = self.hop_value(key, k0 + 1, feature, &weights, fetch, &mut last)?;
            y = step(y, a + (b - a) * f, f64::from(frac) * dt);
        }
        Some(y)
    }

    /// The onsets whose peak time lies in `span` (source seconds): hops whose
    /// `onset` is above `threshold`, a local maximum (the first hop of a flat top), and the
    /// strongest of the maxima closer than `min_gap_s` (equal ones: the earliest). The rule only
    /// looks `min_gap_s` either side, and the search reads that much past the span, so an onset
    /// is found (with the same [`Onset::index`]) whatever span it is searched in.
    pub fn onsets(&self, key: &FeatKey, span: [f64; 2], threshold: f32, min_gap_s: f64, fetch: &Fetch) -> Option<Vec<Onset>> {
        let l = &key.layout;
        let (a, b) = (span[0].min(span[1]), span[0].max(span[1]));
        if !l.valid() || !a.is_finite() || !b.is_finite() || a.abs() > 1e7 || b.abs() > 1e7 {
            return None;
        }
        let hs = l.hop_s();
        let k0 = (a / hs - 0.5).ceil() as i64;
        let k1 = (b / hs - 0.5).floor() as i64;
        if k1 < k0 || k1 < 0 {
            return Some(Vec::new());
        }
        let k0 = k0.max(k1 - MAX_ONSET_HOPS).max(0);
        // Neighbours closer than the gap: d hops with d × hop < min_gap.
        let gap = if min_gap_s.is_finite() && min_gap_s > 0.0 { ((min_gap_s / hs).ceil() as i64 - 1).clamp(0, 1 << 16) } else { 0 };
        let first = k0 - gap - 1;
        let mut last = None;
        let mut v = Vec::with_capacity((k1 + gap + 2 - first) as usize);
        for k in first..=k1 + gap + 1 {
            v.push(self.hop_value(key, k, Feature::Onset, &[], fetch, &mut last)?);
        }
        let at = |k: i64| v[(k - first) as usize];
        let peak = |k: i64| {
            let x = at(k);
            x > threshold && x >= at(k - 1) && x > at(k + 1)
        };
        let mut out = Vec::new();
        for k in k0..=k1 {
            if !peak(k) {
                continue;
            }
            let x = at(k);
            let beaten = (k - gap..=k + gap).any(|j| j != k && peak(j) && (at(j) > x || (at(j) == x && j < k)));
            if !beaten {
                out.push(Onset { index: k, time: l.hop_time(k), strength: x });
            }
        }
        Some(out)
    }
}

/// The hop at or before `t` and the fraction towards the next (snapped to 0 within 1e-9).
fn position(l: &Layout, t: f64) -> Option<(i64, f32)> {
    // Beyond ~115 days of source is no footage; the bound keeps the hop arithmetic in range.
    if !l.valid() || !t.is_finite() || t.abs() > 1e7 {
        return None;
    }
    let mut x = t / l.hop_s() - 0.5;
    if (x - x.round()).abs() < 1e-9 {
        x = x.round();
    }
    let k = x.floor();
    Some((k as i64, (x - k) as f32))
}

/// Per band index, its weight in the average over `range` (Hz).
fn band_weights(l: &Layout, range: [f32; 2]) -> Option<Vec<(usize, f32)>> {
    if !l.valid() {
        return None;
    }
    let (a, b) = (f64::from(range[0].min(range[1])), f64::from(range[0].max(range[1])));
    if !(a.is_finite() && b.is_finite()) || b <= 0.0 {
        return None;
    }
    let e = l.edges();
    let lg = |x: f64| x.max(1e-6).ln();
    let (la, lb) = (lg(a), lg(b));
    let mut w: Vec<(usize, f32)> = Vec::new();
    for i in 0..l.bands as usize {
        let (e0, e1) = (lg(e[i]), lg(e[i + 1]));
        let o = if lb > la {
            (lb.min(e1) - la.max(e0)).max(0.0) / (e1 - e0)
        } else if la >= e0 && la < e1 {
            1.0
        } else {
            0.0
        };
        if o > 0.0 {
            w.push((i, o as f32));
        }
    }
    let sum: f32 = w.iter().map(|x| x.1).sum();
    if sum <= 0.0 {
        return None;
    }
    w.iter_mut().for_each(|x| x.1 /= sum);
    Some(w)
}

/// What one layout's analysis needs, built once.
struct Plan {
    window: Vec<f32>,
    fft: Arc<dyn Fft<f32>>,
    /// Per band, `(bin, weight)`: the band's power is `Σ weight × power[bin]`.
    weights: Vec<Vec<(usize, f32)>>,
}

fn plan(l: &Layout) -> Arc<Plan> {
    static PLANS: OnceLock<Mutex<HashMap<Layout, Arc<Plan>>>> = OnceLock::new();
    let mut g = PLANS.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner);
    g.entry(*l)
        .or_insert_with(|| {
            let n = WINDOW;
            let window = (0..n).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos()) as f32).collect();
            let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
            let df = f64::from(RATE) / n as f64;
            let bins = n / 2;
            let edges = l.edges();
            let weights = edges
                .windows(2)
                .map(|e| {
                    let (f0, f1) = (e[0], e[1]);
                    let mut w = vec![0.0f64; bins + 1];
                    // The power spectrum read as linear between bin centres, integrated over [f0, f1].
                    for j in 0..bins {
                        let (s0, s1) = (j as f64 * df, (j + 1) as f64 * df);
                        let (a, b) = (f0.max(s0), f1.min(s1));
                        if b <= a {
                            continue;
                        }
                        let (ua, ub) = ((a - s0) / df, (b - s0) / df);
                        let sq = (ub * ub - ua * ua) / 2.0;
                        w[j] += df * ((ub - ua) - sq);
                        w[j + 1] += df * sq;
                    }
                    // A band narrower than a bin reads the density there; a wider one the power
                    // of the bins it spans (a sine reads about its level whatever the band's width).
                    let width = (f1 - f0).clamp(1e-9, df);
                    w.iter().enumerate().filter(|(_, x)| **x > 0.0).map(|(j, x)| (j, (x / width) as f32)).collect()
                })
                .collect();
            Arc::new(Plan { window, fft, weights })
        })
        .clone()
}

/// Analyses chunk `index` of a source (module docs). `None`: the fetch failed or bad layout.
fn analyse(l: &Layout, index: i64, fetch: &Fetch) -> Option<Chunk> {
    if !l.valid() {
        return None;
    }
    let p = plan(l);
    let hop = i64::from(l.hop);
    let nb = l.bands as usize;
    let m = l.median_hops();
    let c0 = index.checked_mul(CHUNK_HOPS)?;
    // Bands from `c0 − m`: the first hop's flux needs the hop before it, its median `m` fluxes.
    let k_first = c0 - m as i64;
    let k_end = c0 + CHUNK_HOPS;
    let half = (WINDOW / 2) as i64;
    let s0 = k_first * hop + hop / 2 - half;
    let s1 = (k_end - 1) * hop + hop / 2 + half;
    let mono = samples(fetch, s0, (s1 - s0) as usize)?;
    let at = |s: i64| -> f32 { mono.get((s - s0) as usize).copied().unwrap_or(0.0) };

    // Bands per hop over k_first..k_end.
    let hist = (k_end - k_first) as usize;
    let mut bands = vec![0.0f32; hist * nb];
    let mut comp = vec![0.0f32; hist * nb];
    let mut buf = vec![Complex::new(0.0f32, 0.0); WINDOW];
    let mut scratch = vec![Complex::new(0.0f32, 0.0); p.fft.get_inplace_scratch_len()];
    let mut power = vec![0.0f32; WINDOW / 2 + 1];
    // 0 dB = a full-scale sine's peak bin: |X| = sum(window) / 2.
    let norm = {
        let s: f32 = p.window.iter().sum::<f32>() / 2.0;
        1.0 / (s * s).max(1e-12)
    };
    for h in 0..hist {
        let k = k_first + h as i64;
        let start = k * hop + hop / 2 - half;
        let off = (start - s0) as usize;
        for (i, z) in buf.iter_mut().enumerate() {
            *z = Complex::new(mono.get(off + i).copied().unwrap_or(0.0) * p.window[i], 0.0);
        }
        p.fft.process_with_scratch(&mut buf, &mut scratch);
        for (j, pw) in power.iter_mut().enumerate() {
            *pw = buf[j].norm_sqr() * norm;
        }
        for (b, w) in p.weights.iter().enumerate() {
            let d: f32 = w.iter().map(|&(j, x)| power[j] * x).sum();
            let db = 10.0 * d.max(1e-12).log10();
            bands[h * nb + b] = ((db + DB_RANGE) / DB_RANGE).clamp(0.0, 1.0);
            comp[h * nb + b] = (1.0 + ONSET_GAIN * d.max(0.0)).log10() / 3.0;
        }
    }
    // Flux per hop (index h ≥ 1 of the history).
    let mut flux = vec![0.0f32; hist];
    for h in 1..hist {
        let (prev, cur) = (&comp[(h - 1) * nb..h * nb], &comp[h * nb..(h + 1) * nb]);
        flux[h] = cur.iter().zip(prev).map(|(c, p)| (c - p).max(0.0)).sum::<f32>() / nb as f32;
    }
    let n = CHUNK_HOPS as usize;
    let mut out = Chunk { rms: vec![0.0; n], peak: vec![0.0; n], onset: vec![0.0; n], bands: Vec::with_capacity(n * nb) };
    let mut med = vec![0.0f32; m];
    for i in 0..n {
        let h = m + i;
        let k = c0 + i as i64;
        let (mut sq, mut pk) = (0.0f64, 0.0f32);
        for s in k * hop..(k + 1) * hop {
            let v = at(s);
            sq += f64::from(v) * f64::from(v);
            pk = pk.max(v.abs());
        }
        out.rms[i] = (sq / hop as f64).sqrt() as f32;
        out.peak[i] = pk;
        med.copy_from_slice(&flux[h + 1 - m..=h]);
        let mid = m / 2;
        let (_, md, _) = med.select_nth_unstable_by(mid, f32::total_cmp);
        let md = *md;
        let x = (flux[h] - md).max(0.0);
        out.onset[i] = x / (x + md + ONSET_FLOOR);
        out.bands.extend_from_slice(&bands[h * nb..(h + 1) * nb]);
    }
    Some(out)
}

/// `n` mono samples of the source from sample `s0` (silence before 0 and after a short answer).
fn samples(fetch: &Fetch, s0: i64, n: usize) -> Option<Vec<f32>> {
    let mut out = vec![0.0f32; n];
    let lead = (-s0).clamp(0, n as i64) as usize;
    if lead < n {
        let st = fetch(s0.max(0), n - lead)?;
        for (o, fr) in out[lead..].iter_mut().zip(st.as_chunks::<2>().0) {
            let v = (fr[0] + fr[1]) * 0.5;
            *o = if v.is_finite() { v } else { 0.0 };
        }
    }
    Some(out)
}
