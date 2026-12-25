//! Preview Resolution ▸ Adaptive.
//!
//! A preview at Adaptive plays at the viewer's scale (its Resolution, Auto's by the zoom) while
//! rendering keeps up, and renders at Half, Third or Quarter while it can't, never below Settings ▸
//! Previews ▸ Adaptive Resolution Limit. What it shows:
//!
//! - A frame cached at a finer scale (up to the viewer's) is shown instead of rendering it coarser
//!   ([`EffectcraftApp::adaptive_shown_scale`], the look-ahead's `covered`): the pre-render's sharp
//!   frames always win.
//! - A frame not cached at the playing scale shows through the stand-ins (the same frame, time,
//!   content, view and options at another scale), finer first; never another frame.
//! - The Resolution readout says "Half → Full" (the scale shown → the viewer's) while it plays below
//!   the viewer's scale.
//!
//! **The chooser** ([`Adaptive::tick`]) works from measurements only: the render time of a frame at
//! each scale (`Frames::render_cost`, the frame workers' running average per comp and scale) and the
//! frames rendered per second while the look-ahead is saturated, from which the number of frames
//! effectively rendering at once follows (`rate × time per frame`). A scale keeps up when `time per
//! frame / frames at once` fits the interval between played frames.
//! - **Down** as soon as the playing scale's own frames say it can't keep up (after [`SETTLE`]), to
//!   the finest scale predicted to fit with room ([`DOWN_TO`]); a coarser scale is predicted to cost
//!   in proportion to its side (less than its pixels: footage decoding and fixed costs don't shrink
//!   with the area), or its own measurement when recent.
//! - **Up** one step after [`UP_WAIT`] at a scale, when the finer one is predicted to fit within
//!   [`UP_AT`] of the interval, predicted in proportion to its pixels (more than its side) or by its
//!   own recent measurement, whichever is slower. The gap between "can't keep up" (100 %) and "steps
//!   up" (70 % at four times the pixels for Half → Full) is the hysteresis.
//! - A step up undone within [`FAILED_UP`] doubles the wait before the next one (up to
//!   [`MAX_UP_WAIT`]); a scale held for [`CALM`] resets it. So a preview can't flap.
//! - A new preview of the same comp starts where the last one ended (its scale and frames at once).

use std::cell::Cell;

use effectcraft_engine::preview::PreviewPlan;
use effectcraft_engine::project::ItemId;

use crate::EffectcraftApp;
use crate::frames::FrameKey;
use crate::frames::frames_adaptive::Cost;

/// The pixel steps Adaptive plays at: Full, Half, Third, Quarter.
pub const STEPS: [u32; 4] = [1, 2, 3, 4];
/// The playing scale can't keep up: its frames take longer than the interval (× this).
pub const DOWN_AT: f64 = 1.0;
/// Down to the finest scale predicted within this share of the interval.
pub const DOWN_TO: f64 = 0.85;
/// Up when the finer scale is predicted within this share of the interval.
pub const UP_AT: f64 = 0.7;
/// Seconds at a scale before its own frames can step it down (they need to render first).
pub const SETTLE: f64 = 0.5;
/// Frames measured at a scale before it counts.
pub const MIN_SAMPLES: u32 = 2;
/// Seconds at a scale before a step up.
pub const UP_WAIT: f64 = 2.0;
pub const MAX_UP_WAIT: f64 = 16.0;
/// A step down this soon (s) after a step up undoes it: the next step up waits twice as long.
pub const FAILED_UP: f64 = 4.0;
/// A scale held this long (s) resets the wait before a step up.
pub const CALM: f64 = 20.0;
/// A measured render time this recent (s) stands for its scale.
pub const FRESH: f64 = 5.0;
/// Seconds of saturated rendering per measurement of the frames rendering at once.
pub const METER: f64 = 1.0;
/// Scale changes kept in [`Adaptive::changes`].
const MAX_CHANGES: usize = 512;

/// A scale's thousandths for pixel step `n` (as the frame keys: Third = 333).
pub fn milli(n: u32) -> u32 {
    (1000.0 / f64::from(n.max(1))).round() as u32
}

/// The pixel step of a render scale (1 Full, 2 Half …; a Custom 1/n viewer gives n).
pub fn step_of(scale: f64) -> u32 {
    if scale.is_finite() && scale > 0.0 { (1.0 / scale).round().clamp(1.0, 40.0) as u32 } else { 1 }
}

/// The pixel steps a preview at the viewer's step `viewer` may play at, finest first: the
/// viewer's, then the coarser of Half, Third and Quarter down to the scale `floor`.
pub fn candidates(viewer: u32, floor: f64) -> Vec<u32> {
    let mut v = vec![viewer.max(1)];
    v.extend(STEPS.iter().copied().filter(|n| *n > viewer && 1.0 / f64::from(*n) >= floor - 1e-9));
    v
}

/// What one UI frame of a playing preview tells the chooser.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    /// The UI clock (s).
    pub now: f64,
    /// Settings ▸ Previews ▸ Adaptive Resolution Limit as a scale.
    pub floor: f64,
    /// Milliseconds between the frames the preview plays (Skip counted).
    pub interval_ms: f64,
    /// The frame threads.
    pub workers: usize,
    /// Frames rendered so far and the render times' clock ([`crate::frames::Frames::rendered`]).
    pub rendered: u64,
    pub cost_now: f64,
    /// The look-ahead has as many frames queued or rendering as it asks for at most.
    pub saturated: bool,
}

/// Frames rendered per second while the look-ahead was saturated.
#[derive(Clone, Copy, Debug, Default)]
struct Meter {
    last: Option<(f64, u64, bool)>,
    secs: f64,
    frames: u64,
}

impl Meter {
    fn note(&mut self, now: f64, rendered: u64, saturated: bool) -> Option<f64> {
        if let Some((t, n, sat)) = self.last
            && sat
            && saturated
            && now >= t
        {
            self.secs += now - t;
            self.frames += rendered.saturating_sub(n);
        }
        self.last = Some((now, rendered, saturated));
        if self.secs >= METER && self.frames >= u64::from(MIN_SAMPLES) {
            let rate = self.frames as f64 / self.secs;
            (self.secs, self.frames) = (0.0, 0);
            return Some(rate);
        }
        None
    }
}

/// A preview's Adaptive state ([`crate::Playback::adaptive`]).
#[derive(Clone, Debug)]
pub struct Adaptive {
    /// The comp it plays.
    pub comp: u64,
    /// The viewer's own scale this UI frame (written by `viewer_scale`).
    viewer: Cell<f64>,
    /// The coarsest pixel step it renders at (1: the viewer's, whatever it is).
    cap: u32,
    /// When the cap last changed (UI clock), the render times' clock and the frames rendered then.
    changed: Option<(f64, f64, u64)>,
    up_wait: f64,
    last_up: Option<f64>,
    meter: Meter,
    /// Frames rendering at once, measured ([`Meter`]); `None`: the frame threads.
    at_once: Option<f64>,
    /// Every change of the playing scale (UI clock, ‰), the first entry the start.
    changes: Vec<(f64, u32)>,
}

impl Adaptive {
    /// A new preview of `comp`: where the last one (`prev`) left off when it played the same comp.
    pub fn start(prev: Option<&Adaptive>, comp: u64) -> Adaptive {
        let prev = prev.filter(|p| p.comp == comp);
        Adaptive {
            comp,
            viewer: Cell::new(prev.map_or(1.0, |p| p.viewer.get())),
            cap: prev.map_or(1, |p| p.cap),
            changed: None,
            up_wait: UP_WAIT,
            last_up: None,
            meter: Meter::default(),
            at_once: prev.and_then(|p| p.at_once),
            changes: vec![],
        }
    }

    /// The Adaptive state of a preview starting now ([`Self::start`]). 1920 review: a preview that
    /// caches before it plays (`cache_first`) starts at the viewer's own scale. Cache Before
    /// Playback renders at the scale `viewer_scale` returns; with the last preview's cap it filled
    /// the range at that cap (Quarter) and played it soft, although the whole range was rendered
    /// before Play.
    pub fn for_preview(prev: Option<&Adaptive>, comp: u64, cache_first: bool) -> Adaptive {
        let mut a = Adaptive::start(prev, comp);
        if cache_first {
            a.cap = 1;
        }
        a
    }

    /// The viewer's own scale now (Resolution, or Auto's by the zoom).
    pub fn set_viewer(&self, scale: f64) {
        if scale.is_finite() && scale > 0.0 {
            self.viewer.set(scale);
        }
    }

    pub fn viewer_scale(&self) -> f64 {
        self.viewer.get()
    }

    /// The scale it renders at for a viewer at `viewer`: the viewer's when not capped below it.
    pub fn render_scale(&self, viewer: f64) -> f64 {
        let n = step_of(viewer);
        if self.cap <= n { viewer } else { 1.0 / f64::from(self.cap) }
    }

    /// The scale it renders at now (‰).
    pub fn render_milli(&self) -> u32 {
        crate::frames::frames_passes::milli(self.render_scale(self.viewer.get()))
    }

    /// The changes of the playing scale (UI clock, ‰), the first entry the start.
    pub fn changes(&self) -> &[(f64, u32)] {
        &self.changes
    }

    /// Frames rendering at once as measured (`None`: not yet).
    pub fn at_once(&self) -> Option<f64> {
        self.at_once
    }

    /// The cap for pixel step `n` with the viewer at step `viewer`: none (1) at the viewer's own,
    /// so a viewer that goes finer (Resolution Full) plays at its new scale, not the old one's.
    fn cap_for(n: u32, viewer: u32) -> u32 {
        if n <= viewer { 1 } else { n }
    }

    fn set_cap(&mut self, cap: u32, s: &Sample) {
        self.cap = Self::cap_for(cap, step_of(self.viewer.get()));
        self.changed = Some((s.now, s.cost_now, s.rendered));
        self.meter = Meter::default();
        if self.changes.len() < MAX_CHANGES {
            self.changes.push((s.now, self.render_milli()));
        }
    }

    /// One UI frame of the playing preview: maybe step the playing scale (`cost`: the measured
    /// render time of this comp's frames at a scale ‰). Returns whether it changed.
    pub fn tick(&mut self, s: &Sample, cost: &dyn Fn(u32) -> Option<Cost>) -> bool {
        let viewer = step_of(self.viewer.get());
        let cands = candidates(viewer, s.floor);
        let cur = self.cap.max(viewer);
        let i = cands.iter().rposition(|n| *n <= cur).unwrap_or(0);
        let Some(&here) = cands.get(i) else { return false };
        // A cap the viewer's scale or the limit no longer allows follows them.
        if self.changed.is_none() {
            // The first UI frame: earlier measurements count at once (the frame on screen rendered
            // at the viewer's scale before Play).
            self.changed = Some((s.now - SETTLE, f64::NEG_INFINITY, 0));
            self.cap = Self::cap_for(here, viewer);
            self.changes.push((s.now, self.render_milli()));
        } else if here != cur {
            self.set_cap(here, s);
            return true;
        }
        let Some((since, since_clock, since_rendered)) = self.changed else { return false };
        let fresh = |c: &Cost| s.cost_now - c.at <= FRESH && c.samples >= MIN_SAMPLES;
        let Some(c) = cost(milli(here)).filter(fresh) else {
            self.meter.note(s.now, s.rendered, s.saturated);
            return false;
        };
        let workers = s.workers.max(1) as f64;
        if let Some(rate) = self.meter.note(s.now, s.rendered, s.saturated) {
            let at_once = (rate * c.ms / 1000.0).clamp(0.25, workers);
            self.at_once = Some(self.at_once.map_or(at_once, |a| a * 0.5 + at_once * 0.5));
        }
        let at_once = self.at_once.unwrap_or(workers);
        let period = |ms: f64| ms / at_once;
        let budget = s.interval_ms.max(1.0);
        if s.now - since > CALM {
            self.up_wait = UP_WAIT;
        }
        // Its own frames since the change (or before Play, for the first scale).
        let own = c.at > since_clock && s.rendered.saturating_sub(since_rendered) >= u64::from(MIN_SAMPLES);
        if period(c.ms) > budget * DOWN_AT && s.now - since >= SETTLE && own && i + 1 < cands.len() {
            let pred = |n: u32| cost(milli(n)).filter(fresh).map_or(c.ms * f64::from(here) / f64::from(n), |x| x.ms);
            let to = cands.get(i + 1..).and_then(|rest| rest.iter().copied().find(|n| period(pred(*n)) <= budget * DOWN_TO));
            let to = to.or_else(|| cands.last().copied()).unwrap_or(here);
            if self.last_up.is_some_and(|t| s.now - t < FAILED_UP) {
                self.up_wait = (self.up_wait * 2.0).min(MAX_UP_WAIT);
            }
            self.last_up = None;
            self.set_cap(to, s);
            return true;
        }
        if i > 0
            && s.now - since >= self.up_wait
            && let Some(&finer) = cands.get(i - 1)
        {
            let area = (f64::from(here) / f64::from(finer)).powi(2);
            let mut pred = c.ms * area;
            if let Some(x) = cost(milli(finer)).filter(fresh) {
                pred = pred.max(x.ms);
            }
            if period(pred) <= budget * UP_AT {
                self.last_up = Some(s.now);
                self.set_cap(finer, s);
                return true;
            }
        }
        false
    }
}

/// The render scale of a cached scale `m` ‰ for a viewer at `viewer`: the viewer's own, else the
/// exact 1/n step (333 ‰ is 1/3).
fn scale_of_milli(m: u32, viewer: f64) -> f64 {
    if m == crate::frames::frames_passes::milli(viewer) { viewer } else { 1.0 / f64::from(step_of(f64::from(m) / 1000.0)) }
}

/// A held sound that gives up. A composition's preview holds its sound until the
/// frames ahead are playable (`Playback::audio_held`); a preview whose frames cost more than real
/// time never builds that lead (fx-1080 on the CPU: 7 fps at Quarter), and its whole length played
/// silent. Once the wait has lasted as long as the lead would take to play, the sound starts and
/// the picture drops frames, as a sequence's does (`advance_playback`'s drops branch).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeldSound {
    /// When this hold was first seen (UI clock, s).
    first_tick: Option<f64>,
    /// When this hold's first frame was on screen (UI clock, s): the wait counts
    /// from here, not from `first_tick` (a slow first frame is not a preview that can't keep up).
    since: Option<f64>,
    /// The sound gave up waiting: this preview plays it over dropped frames.
    dropping: bool,
    /// Since when the preview has kept real time while dropping (UI clock, s).
    keeping_since: Option<f64>,
    /// This Play gave up once: a frame it misses later drops (`missed`)
    /// instead of holding the sound again.
    gave_up: bool,
}

/// How much longer than its wait a hold may last while no frame has reached the
/// screen (s): a comp that never renders still gets its sound, but a slow first frame (a cold
/// decode, a kernel compile, a first AI pass) isn't taken for a preview that can't keep up.
pub const HELD_NO_FRAME_GRACE_S: f64 = 3.0;

/// How long (s) a preview must keep real time before it leaves drop mode.
pub const DROP_MODE_KEEP_UP_S: f64 = 1.0;

impl HeldSound {
    /// One UI frame of a held sound whose frames aren't ready: `wait` (s, [`held_sound_wait`]) is
    /// how long the hold may last, counted from the first frame on screen (`frame_on_screen`: the
    /// frame under the playhead is playable); until one is, the hold lasts `wait` plus
    /// [`HELD_NO_FRAME_GRACE_S`] from the first tick. True on the frame it gives up.
    pub fn gives_up(&mut self, now: f64, wait: f64, frame_on_screen: bool) -> bool {
        let first = *self.first_tick.get_or_insert(now);
        if frame_on_screen {
            self.since.get_or_insert(now);
        }
        let up = match self.since {
            Some(since) => now - since >= wait,
            None => now - first >= wait + HELD_NO_FRAME_GRACE_S,
        };
        if up {
            self.dropping = true;
            self.gave_up = true;
            self.keeping_since = None;
        }
        up
    }

    /// The sound starts (or the hold ended): the next hold times afresh. Whether this preview
    /// plays its sound over dropped frames.
    pub fn finish(&mut self) -> bool {
        self.first_tick = None;
        self.since = None;
        self.dropping
    }

    /// One UI frame while playing: drop mode ends once the preview has kept real
    /// time (`keeps_up`, `Playback::keeps_up`) for [`DROP_MODE_KEEP_UP_S`], so one slow stretch
    /// doesn't drop frames for the rest of the Play. It is judged every frame, across a loop's wrap
    /// too; falling behind again starts the timing over, and a frame missed later goes straight
    /// back to drop mode ([`HeldSound::missed`]).
    pub fn keeping_up(&mut self, now: f64, keeps_up: bool) {
        if !self.dropping || !keeps_up {
            self.keeping_since = None;
            return;
        }
        let since = *self.keeping_since.get_or_insert(now);
        if now - since >= DROP_MODE_KEEP_UP_S {
            self.dropping = false;
            self.keeping_since = None;
        }
    }

    /// The frame under the sound isn't ready and the preview isn't dropping:
    /// a Play that gave up once goes back to drop mode, so its sound plays on over dropped frames
    /// instead of stopping and being held again (up to its wait in silence, then giving up anyway:
    /// a near-real-time comp did that each time it missed a frame after a second of keeping up).
    /// True when it drops.
    pub fn missed(&mut self) -> bool {
        if self.gave_up {
            self.dropping = true;
            self.keeping_since = None;
        }
        self.dropping
    }

    /// The sound gave up waiting earlier in this preview.
    pub fn dropping(&self) -> bool {
        self.dropping
    }
}

/// The longest a held sound waits (s, D44's default): a preview that can't keep
/// real time plays its sound over dropped frames after this, not near its end.
pub const HELD_SOUND_CAP_S: f64 = 1.5;

/// How long a held sound waits for `fit` frames of `plan` from comp frame `cur` (at most the rest
/// of the preview): as long as they take to play, `steps × step / fps` seconds, but never more than
/// [`HELD_SOUND_CAP_S`] (and never less than one step). A preview that renders at least that fast
/// has the lead in time.
pub fn held_sound_wait(plan: &PreviewPlan, cur: i64, fit: i64) -> f64 {
    let step = plan.step.max(1);
    let left = (plan.end - cur.clamp(plan.start, plan.end)).div_euclid(step) + 1;
    let frame = step as f64 / plan.fps.max(0.01);
    (fit.min(left).max(1) as f64 * step as f64 / plan.fps.max(0.01)).min(HELD_SOUND_CAP_S.max(frame))
}

impl EffectcraftApp {
    /// Adaptive while a preview plays (not while Cache Before Playback renders).
    fn adaptive_playing(&self) -> Option<&Adaptive> {
        self.playback.adaptive.as_ref().filter(|_| self.playback.playing && !self.playback.caching)
    }

    /// One UI frame of a playing preview at Adaptive (`advance_playback`, after the look-ahead's
    /// window is set): steps the playing scale ([`Adaptive::tick`]) and returns the scale to render
    /// at, `scale` unless it changed. A change drops the frames queued at the old scale.
    pub(crate) fn adaptive_tick(&mut self, cid: ItemId, plan: Option<PreviewPlan>, now: f64, scale: f64, queued: usize, ahead: i64) -> f64 {
        let Some(p) = plan.filter(|p| p.video) else { return scale };
        if self.adaptive_playing().is_none() {
            return scale;
        }
        let floor = self.session.prefs.adaptive_limit();
        let workers = self.frames.parallelism_now(); // The play pool's threads
        let (rendered, cost_now) = self.frames.rendered();
        let s = Sample {
            now,
            floor,
            interval_ms: 1000.0 * p.step.max(1) as f64 / p.fps.max(0.01),
            workers,
            rendered,
            cost_now,
            saturated: queued as i64 >= (ahead / 2).max(1),
        };
        let frames = &self.frames;
        let Some(a) = self.playback.adaptive.as_mut() else { return scale };
        // Another comp became active mid-preview: its own costs, from the viewer's
        // scale (the old comp's cap and measurements don't apply to it).
        let restarted = a.comp != cid.0;
        if restarted {
            let viewer = a.viewer_scale();
            *a = Adaptive::start(None, cid.0);
            a.set_viewer(viewer);
        }
        if !a.tick(&s, &|m| frames.render_cost(cid.0, m)) && !restarted {
            return scale;
        }
        let new = a.render_scale(a.viewer_scale());
        log::debug!(target: "effectcraft::prefetch", "adaptive: plays at {} ‰", a.render_milli());
        let series = self.frame_series(cid, new);
        self.frames.drop_queued_other_scales(&series);
        new
    }

    /// The look-ahead's "nothing to render" for frame `k`: cached, or (Adaptive) cached at a finer
    /// scale up to the viewer's, which shows instead.
    pub(crate) fn adaptive_covered(&self, k: &FrameKey) -> bool {
        match self.adaptive_playing() {
            Some(a) => self.frames.covered(k, crate::frames::frames_passes::milli(a.viewer_scale())),
            None => self.frames.is_cached(k),
        }
    }

    /// The scale the viewer shows frame `frame` of `cid` at while Adaptive plays at `scale`: the
    /// finest scale up to the viewer's it is cached at, when finer than `scale` (a cached sharp
    /// frame wins over rendering it coarser, and over a cached coarser one); else `scale`.
    pub fn adaptive_shown_scale(&self, cid: ItemId, frame: i64, scale: f64) -> f64 {
        let Some(a) = self.adaptive_playing() else { return scale };
        let viewer = a.viewer_scale();
        // The scale it plays at after this repaint's step: the viewer took `scale`
        // before `tick_playback` stepped, and showed one repaint at the old scale.
        let scale = if a.comp == cid.0 { a.render_scale(viewer) } else { scale };
        // At the viewer's own scale nothing finer counts: no second frame series this repaint
        // (a playing repaint computes it once).
        if crate::frames::frames_passes::milli(scale) >= crate::frames::frames_passes::milli(viewer) {
            return scale;
        }
        let k = self.frame_key(cid, frame, scale);
        self.frames.cached_finer(&k, crate::frames::frames_passes::milli(viewer)).map_or(scale, |m| scale_of_milli(m, viewer))
    }

    /// [`EffectcraftApp::viewer_scale`] for the viewer that drives playback (the
    /// one that calls `tick_playback`): it alone sets Adaptive's viewer scale.
    /// every caller set it, and the last one's zoom won.
    pub fn playing_viewer_scale(&self, zoom: f32, ppp: f32) -> f64 {
        if self.playback.playing
            && self.playback.res.is_none()
            && let Some(a) = &self.playback.adaptive
        {
            a.set_viewer(self.viewer_res().scale(zoom, ppp));
        }
        self.viewer_scale(zoom, ppp)
    }

    /// The viewer's own scale while Adaptive plays (the Resolution readout's).
    pub fn adaptive_viewer_scale(&self) -> Option<f64> {
        self.adaptive_playing().map(Adaptive::viewer_scale)
    }

    /// The Resolution readout while Adaptive plays below the viewer's scale: "Half → Full" (the
    /// scale of the pixels shown → the viewer's).
    pub fn adaptive_readout(&self) -> Option<String> {
        self.adaptive_readout_scales().map(|(px, v)| crate::frames::frames_scale::readout(px, v))
    }

    /// [`Self::adaptive_readout`]'s scales (shown, viewer's; ‰).
    pub fn adaptive_readout_scales(&self) -> Option<(u32, u32)> {
        let a = self.adaptive_playing()?;
        let shown = self.viewer_shown.as_ref()?.1;
        let px = self.frames.stand_in_of(&shown).map_or(shown.scale, |(_, from)| from);
        let v = crate::frames::frames_passes::milli(a.viewer_scale());
        (px < v).then_some((px, v))
    }
}

#[cfg(test)]
#[path = "tests_playback_adaptive.rs"]
mod tests;
