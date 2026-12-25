//! One long AI job split across both cards.
//!
//! The [`Router`] sends a whole job to one card. Here a job that is naturally parallel runs on
//! both at once, each card with its own copy of the model on part of the work:
//!
//! - **The lease** ([`Router::split`]): both cards for one feature label, held for the job's whole
//!   life (the state keeps the second claimed by it: Generative Fill skips the card, other
//!   labels stay on the primary). Only under Auto, never while viewer or export requests are in flight
//!   ([`crate::worker::frames_in_flight`]), and only for a kind [`auto_split`] switches on (or
//!   [`ENV_SPLIT`]` = on`, which never overrides Primary only, a named card or a pinned worker).
//! - **Lanes**: each share's thread runs its requests under [`effectcraft_render::ai::on_lane`];
//!   the host sends them to that card ([`Router::begin_lane`]) and hands a failure back here.
//! - **The plan** ([`plan`]): contiguous shares cut only where the job allows, sized by each card's
//!   speed less its cold start; one share on its own choice (`single`) unless the split's
//!   longest share beats that card's time by [`MIN_GAIN`].
//! - **The run** ([`run_shares`]): the primary's share on the caller's thread, the second's on a
//!   thread of its own; a second share that fails (out of memory, a crash, silence, no start)
//!   runs again on the primary after the primary's own; one cancel stops both; the progress
//!   never goes back. Speeds are learned per kind and card from each finished share ([`learned`]).

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::route::{Mode, OOM_COOLDOWN, Router, Target, Ticket, choose, exe_fits, inc, kind_of};

/// `off`: no job splits; `on`: every kind may (tests, the bench). Unset: [`auto_split`].
pub const ENV_SPLIT: &str = "EFFECTCRAFT_AI_SPLIT";
/// The least a split must save against the single card (a tenth of its time).
pub const MIN_GAIN: f64 = 0.10;
/// How often the caller's thread looks at a share still running on the second card.
const WAIT_TICK: Duration = Duration::from_millis(100);
/// The weight of a speed measured now in the learned one.
const LEARN: f64 = 0.5;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A job that may split.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SplitKind {
    /// Whisper's `recognise` over long speech (units: its pieces, weight: frames).
    Captions,
    /// The aligner over a transcript's segments (units: segments, weight: seconds).
    Align,
    /// Sidon's `enhance` (units: its chunks, weight: samples).
    Sidon,
    /// Remove Background's propagation (units: segments between anchors, weight: frames).
    Cutout,
}

impl SplitKind {
    pub const ALL: [SplitKind; 4] = [SplitKind::Captions, SplitKind::Align, SplitKind::Sidon, SplitKind::Cutout];

    pub fn name(self) -> &'static str {
        match self {
            SplitKind::Captions => "captions",
            SplitKind::Align => "align",
            SplitKind::Sidon => "sidon",
            SplitKind::Cutout => "cutout",
        }
    }

    /// The worker command whose routing rules the kind follows.
    pub fn cmd(self) -> &'static str {
        match self {
            SplitKind::Captions => "recognise",
            SplitKind::Align => "align",
            SplitKind::Sidon => "enhance",
            SplitKind::Cutout => "cutoutPropagate",
        }
    }
}

/// Under Auto, whether a kind splits: only the ones the GPU turn measured faster than the
/// own card by 10 % or more with the same output (2026-11-08, medians of 5): Auto Captions 20 min
/// 20.4 s vs 30.8 s on the 2080 Ti alone (1 min 1.96 vs 2.68 s; WER 0), Sidon 10 min 9.7 vs
/// 15.0 s (3 min 3.3 vs 4.5 s; each share = its card's unsplit run to 106-108 dB). Cutout: not
/// measured (no SAM 2.1 memory graphs when this was measured).
pub fn auto_split(kind: SplitKind) -> bool {
    match kind {
        SplitKind::Captions | SplitKind::Align | SplitKind::Sidon => true,
        SplitKind::Cutout => false,
    }
}

/// [`ENV_SPLIT`] as read through `var`: `Some(true)` on, `Some(false)` off, `None` unset / other.
pub fn forced(var: &dyn Fn(&str) -> Option<std::ffi::OsString>) -> Option<bool> {
    let v = var(ENV_SPLIT)?;
    match v.to_string_lossy().trim().to_ascii_lowercase().as_str() {
        "on" | "1" => Some(true),
        "off" | "0" => Some(false),
        _ => None,
    }
}

/// [`forced`] for this process.
pub(crate) fn forced_now() -> Option<bool> {
    #[cfg(test)]
    if let Some(f) = *lock(&tests::FORCE) {
        return Some(f);
    }
    forced(&|k| std::env::var_os(k))
}

/// Whether `kind` may split in this process (`forced`: [`forced`]).
pub fn kind_on(kind: SplitKind, forced: Option<bool>) -> bool {
    forced.unwrap_or_else(|| auto_split(kind))
}

/// The kinds that may split now (`ai.gpus`).
pub fn splitting_kinds() -> Vec<String> {
    let f = forced_now();
    SplitKind::ALL.into_iter().filter(|k| kind_on(*k, f)).map(|k| k.name().to_string()).collect()
}

/// The first guess of a kind's speeds, before a share measured them this session (the GPU turn's
/// numbers; seconds).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prior {
    /// Seconds per unit of weight on the primary card.
    pub primary: f64,
    /// The second card's seconds per unit over the primary's.
    pub second_ratio: f64,
    /// Starting the second card's worker.
    pub start: f64,
    /// Loading the kind's model on a card that doesn't hold it (each side).
    pub load: f64,
}

/// See [`Prior`].
pub fn prior(kind: SplitKind) -> Prior {
    match kind {
        // 100 frames = 1 s of speech at about 30× real time.
        SplitKind::Captions => Prior { primary: 1.0 / 3000.0, second_ratio: 1.0, start: 6.0, load: 3.0 },
        SplitKind::Align => Prior { primary: 0.01, second_ratio: 1.0, start: 6.0, load: 2.0 },
        // 16 000 samples = 1 s at about 10× real time.
        SplitKind::Sidon => Prior { primary: 1.0 / 160_000.0, second_ratio: 1.0, start: 6.0, load: 4.0 },
        SplitKind::Cutout => Prior { primary: 0.1, second_ratio: 1.0, start: 6.0, load: 3.0 },
    }
}

/// A card as the planner sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneSpeed {
    pub target: Target,
    /// Seconds per unit of weight.
    pub secs_per_unit: f64,
    /// Seconds before its first unit (a worker start, a model load).
    pub cold: f64,
}

impl LaneSpeed {
    fn time(&self, weight: f64) -> f64 {
        self.cold.max(0.0) + weight * self.secs_per_unit.max(0.0)
    }
}

/// One card's part of a job: units `range` of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Share {
    pub target: Target,
    pub range: Range<usize>,
}

/// The shares of a job of units with `weights`, cut only before a unit index in `cuts` (`0 < k <
/// n`), on `primary` and `second`: the primary takes `0..k`, the second `k..n` at the `k` with the
/// shortest longest share; one share of everything on `single` (the choice) unless that beats
/// `single`'s own time by [`MIN_GAIN`].
pub fn plan(weights: &[f64], cuts: &[usize], primary: LaneSpeed, second: LaneSpeed, single: Target) -> Vec<Share> {
    let n = weights.len();
    let whole = vec![Share { target: single, range: 0..n }];
    let total: f64 = weights.iter().map(|w| w.max(0.0)).sum();
    if n < 2 || !total.is_finite() || total <= 0.0 {
        return whole;
    }
    let alone = if single == Target::Second { second } else { primary }.time(total);
    let mut acc = 0.0f64;
    let prefix: Vec<f64> = std::iter::once(0.0)
        .chain(weights.iter().map(|w| {
            acc += w.max(0.0);
            acc
        }))
        .collect();
    let best = cuts
        .iter()
        .copied()
        .filter(|k| *k > 0 && *k < n)
        .filter_map(|k| {
            let head = *prefix.get(k)?;
            Some((k, primary.time(head).max(second.time(total - head))))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1));
    match best {
        Some((k, t)) if t.is_finite() && t < alone * (1.0 - MIN_GAIN) => {
            vec![Share { target: Target::Primary, range: 0..k }, Share { target: Target::Second, range: k..n }]
        }
        _ => whole,
    }
}

/// Speeds measured this session: seconds per unit of weight per (kind, card UUID).
static SPEEDS: Mutex<BTreeMap<(SplitKind, String), f64>> = Mutex::new(BTreeMap::new());

/// The learned seconds per unit of `kind` on the card `uuid`.
pub fn learned(kind: SplitKind, uuid: &str) -> Option<f64> {
    lock(&SPEEDS).get(&(kind, uuid.to_ascii_lowercase())).copied()
}

/// A share of `weight` took `secs` on the card `uuid` (its cold start included: what the next
/// plan pays too).
pub fn record(kind: SplitKind, uuid: &str, weight: f64, secs: f64) {
    if uuid.is_empty() || !weight.is_finite() || weight <= 0.0 || !secs.is_finite() || secs <= 0.0 {
        return;
    }
    let now = secs / weight;
    let mut s = lock(&SPEEDS);
    let e = s.entry((kind, uuid.to_ascii_lowercase())).or_insert(now);
    *e = *e * (1.0 - LEARN) + now * LEARN;
}

/// What a lease may be taken for, as [`may_split`] sees it.
#[derive(Clone, Copy, Debug)]
pub struct SplitFacts {
    pub mode_auto: bool,
    /// A second card is listed, big enough, not named by the setting, and a build runs on it.
    pub second_ok: bool,
    /// Viewer / export requests in flight in the process.
    pub frames: usize,
    pub forced: Option<bool>,
}

/// Whether `label` may split a job of `kind` now (see the module docs).
pub fn may_split(st: &crate::route::State, f: &SplitFacts, kind: SplitKind, label: &str, now: Instant) -> bool {
    kind_on(kind, f.forced)
        && f.mode_auto
        && f.second_ok
        && f.frames == 0
        && !label.is_empty()
        && st.missing.is_none()
        && st.fill.is_none()
        && st.lease.is_none()
        && !st.oom.get(label).is_some_and(|at| now.saturating_duration_since(*at) < OOM_COOLDOWN)
        && !st.second_busy_with_other(label)
}

/// Both cards for one job of a feature label ([`Router::split`]); dropping it frees them.
pub struct Lease {
    router: Arc<Router>,
    pub label: String,
    pub kind: SplitKind,
    /// Where the router would have run the whole job.
    pub single: Target,
    pub primary_uuid: String,
    pub second_uuid: String,
    /// The second card's worker is running (no start to pay).
    pub second_running: bool,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut st = lock(&self.router.state);
        if st.lease.as_deref() == Some(self.label.as_str()) {
            st.lease = None;
        }
    }
}

impl Lease {
    /// The two cards' speeds for this job (`extra_primary`: what the primary pays before its
    /// first unit, e.g. Whisper's f16 reload).
    pub fn lanes(&self, extra_primary: f64) -> (LaneSpeed, LaneSpeed) {
        self.lanes_of(self.kind, extra_primary)
    }

    /// [`Lease::lanes`] for a step of another kind under the same lease (Auto Captions'
    /// alignment: [`SplitKind::Align`]).
    pub fn lanes_of(&self, kind: SplitKind, extra_primary: f64) -> (LaneSpeed, LaneSpeed) {
        let p = prior(kind);
        let (lp, ls) = (learned(kind, &self.primary_uuid), learned(kind, &self.second_uuid));
        let primary = lp.unwrap_or(p.primary);
        let second = ls.unwrap_or(p.primary * p.second_ratio);
        // GPU turn: a card that ran a share of this kind this session holds its model (a running
        // second worker); counting its load anyway gave the 2080 Ti a fifth of a 20-minute job.
        let start = if self.second_running { 0.0 } else { p.start };
        let load = if self.second_running && ls.is_some() { 0.0 } else { p.load };
        let extra = if lp.is_some() { 0.0 } else { extra_primary.max(0.0) };
        (
            LaneSpeed { target: Target::Primary, secs_per_unit: primary, cold: extra },
            LaneSpeed { target: Target::Second, secs_per_unit: second, cold: start + load },
        )
    }

    /// The lane number of `t` ([`effectcraft_render::ai::on_lane`]).
    pub fn lane_of(t: Target) -> effectcraft_render::ai::Lane {
        match t {
            Target::Primary => 0,
            Target::Second => 1,
        }
    }

    fn uuid(&self, t: Target) -> &str {
        match t {
            Target::Primary => &self.primary_uuid,
            Target::Second => &self.second_uuid,
        }
    }
}

impl Router {
    /// Both cards for a job of `kind` under `label`, when [`may_split`] says so.
    pub fn split(self: &Arc<Self>, kind: SplitKind, label: &str) -> Option<Lease> {
        let (cards, p, s) = self.resolve()?;
        let (si, named) = s?;
        let second = cards.get(si)?.clone();
        let primary_uuid = p.and_then(|i| cards.get(i)).map(|c| c.uuid.clone()).unwrap_or_default();
        let held = self.held(label);
        let facts = SplitFacts {
            mode_auto: self.mode() == Mode::Auto,
            second_ok: !named && exe_fits(second.compute_cap, self.sm75_there()),
            frames: crate::worker::frames_in_flight(),
            forced: forced_now(),
        };
        let now = Instant::now();
        let mut st = lock(&self.state);
        if !may_split(&st, &facts, kind, label, now) {
            return None;
        }
        let rf = crate::route::Facts { second: Some(&second), named, exe_ok: facts.second_ok };
        let single = choose(&st, &rf, kind.cmd(), label, false, held, now);
        st.lease = Some(label.to_string());
        drop(st);
        self.second.set_card(second.clone());
        log::info!("AI jobs GPU: {label} may split its {} job across both cards", kind.name());
        Some(Lease {
            router: self.clone(),
            label: label.to_string(),
            kind,
            single,
            primary_uuid,
            second_uuid: second.uuid,
            second_running: self.second.running_pid().is_some(),
        })
    }

    /// A request of `cmd` under the split's `label` on `lane` (`1`: the second
    /// card), registered there. `None`: no lease for that label, or not a routable command.
    pub(crate) fn begin_lane(self: &Arc<Self>, cmd: &str, label: &str, lane: effectcraft_render::ai::Lane) -> Option<Ticket> {
        kind_of(cmd)?;
        let target = if lane == 1 { Target::Second } else { Target::Primary };
        let mut st = lock(&self.state);
        if st.lease.as_deref() != Some(label) {
            return None;
        }
        inc(&mut st, label, target);
        drop(st);
        Some(Ticket { router: self.clone(), label: label.to_string(), target, lane: true })
    }
}

/// The router of the process-wide host (`None`: one card, a pinned worker, tests).
pub fn router() -> Option<Arc<Router>> {
    crate::worker::MlHost::global().and_then(|h| h.router())
}

/// What a share returns, and how the coordinator knows a cancel.
pub const CANCELLED: &str = "cancelled";

fn store_max(a: &AtomicU64, v: f64) {
    let v = v.clamp(0.0, 1.0);
    let _ = a.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |old| (v > f64::from_bits(old)).then_some(v.to_bits()));
}

/// Run `shares` of a job with unit `weights` (see the module docs): `work(target, range, progress)`
/// does one share and answers its result (`progress(fraction)` false: stop, then answer
/// [`CANCELLED`]). Results in share order. `progress` gets the whole job's fraction, which never
/// goes back; false cancels both shares.
pub fn run_shares<T: Send>(
    lease: &Lease,
    weights: &[f64],
    shares: &[Share],
    progress: &dyn Fn(f64) -> bool,
    work: &(dyn Fn(Target, Range<usize>, &dyn Fn(f64) -> bool) -> Result<T, String> + Sync),
) -> Result<Vec<T>, String> {
    run_shares_of(lease.kind, lease, weights, shares, progress, work)
}

/// [`run_shares`] for a step of `kind` under `lease` (its speeds are learned as `kind`'s).
pub fn run_shares_of<T: Send>(
    kind: SplitKind,
    lease: &Lease,
    weights: &[f64],
    shares: &[Share],
    progress: &dyn Fn(f64) -> bool,
    work: &(dyn Fn(Target, Range<usize>, &dyn Fn(f64) -> bool) -> Result<T, String> + Sync),
) -> Result<Vec<T>, String> {
    let w = |r: &Range<usize>| weights.get(r.clone()).map_or(0.0, |s| s.iter().map(|x| x.max(0.0)).sum::<f64>());
    let total: f64 = shares.iter().map(|s| w(&s.range)).sum::<f64>().max(f64::MIN_POSITIVE);
    let parts: Vec<f64> = shares.iter().map(|s| w(&s.range) / total).collect();
    let done: Vec<AtomicU64> = shares.iter().map(|_| AtomicU64::new(0)).collect();
    let cancel = AtomicBool::new(false);
    let whole = || parts.iter().zip(&done).map(|(p, d)| p * f64::from_bits(d.load(Ordering::SeqCst))).sum::<f64>();
    let report = |i: usize, f: f64| -> bool {
        if let Some(d) = done.get(i) {
            store_max(d, f);
        }
        !cancel.load(Ordering::SeqCst)
    };
    // `here`: the caller's thread, which also tells the caller (its progress may cancel).
    let run = |i: usize, s: &Share, on: Target, here: Option<&dyn Fn() -> bool>| -> Result<T, String> {
        let t0 = Instant::now();
        let tick = |f: f64| {
            let go = report(i, f);
            match here {
                Some(h) => h() && go,
                None => go,
            }
        };
        let r = effectcraft_render::ai::on_lane(Lease::lane_of(on), || work(on, s.range.clone(), &tick));
        if r.is_ok() {
            report(i, 1.0);
            record(kind, lease.uuid(on), w(&s.range), t0.elapsed().as_secs_f64());
        }
        #[cfg(test)]
        lock(&tests::SHARE_LOG).push((kind, on, s.range.len(), w(&s.range), t0.elapsed().as_secs_f64(), r.is_ok()));
        r
    };
    let tell = || {
        if !progress(whole()) {
            cancel.store(true, Ordering::SeqCst);
        }
        !cancel.load(Ordering::SeqCst)
    };
    let mut out: Vec<Option<Result<T, String>>> = shares.iter().map(|_| None).collect();
    #[cfg(test)]
    tests::SPLITS.fetch_add(1, Ordering::SeqCst);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (i, s) in shares.iter().enumerate() {
            if s.target == Target::Second {
                let run = &run;
                match std::thread::Builder::new().name("ai-split-second".into()).spawn_scoped(scope, move || run(i, s, Target::Second, None)) {
                    Ok(h) => handles.push((i, h)),
                    Err(e) => {
                        if let Some(o) = out.get_mut(i) {
                            *o = Some(Err(format!("no thread for the second card's share: {e}")));
                        }
                    }
                }
            }
        }
        for (i, s) in shares.iter().enumerate() {
            if s.target == Target::Primary {
                let r = run(i, s, Target::Primary, Some(&tell));
                if let Some(o) = out.get_mut(i) {
                    *o = Some(r);
                }
                if !progress(whole()) {
                    cancel.store(true, Ordering::SeqCst);
                }
            }
        }
        for (i, h) in handles {
            while !h.is_finished() {
                if !progress(whole()) {
                    cancel.store(true, Ordering::SeqCst);
                }
                std::thread::sleep(WAIT_TICK);
            }
            let r = h.join().unwrap_or_else(|_| Err("the second card's share stopped".to_string()));
            if let Some(o) = out.get_mut(i) {
                *o = Some(r);
            }
        }
    });
    // A failed second share runs again on the primary, after the primary's own.
    for (i, s) in shares.iter().enumerate() {
        let failed = matches!(out.get(i), Some(Some(Err(e))) if e != CANCELLED);
        if s.target == Target::Second && failed && !cancel.load(Ordering::SeqCst) {
            if let Some(Some(Err(e))) = out.get(i) {
                log::warn!("AI jobs GPU: {}'s share on the second card failed ({e}); it runs on the primary card", lease.label);
            }
            let r = run(i, s, Target::Primary, Some(&tell));
            if let Some(o) = out.get_mut(i) {
                *o = Some(r);
            }
        }
    }
    let _ = progress(whole());
    if cancel.load(Ordering::SeqCst) {
        return Err(CANCELLED.to_string());
    }
    out.into_iter().map(|r| r.unwrap_or_else(|| Err("a share didn't run".to_string()))).collect()
}

#[cfg(test)]
#[path = "split_tests.rs"]
pub(crate) mod tests;
