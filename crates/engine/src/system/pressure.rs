//! Hollistic: the memory-pressure watcher.
//!
//! The 30 s memory reading behind the cache budgets ([`crate::sysinfo`]) starts PowerShell on
//! Windows and is far too slow to catch an editor that runs the machine out of memory between two
//! readings (the tester's app died with "memory allocation of 2073600 bytes failed" while system
//! commit was exhausted). The desktop host installs a cheap reader ([`set_hooks`]: `sysinfo`'s
//! `GlobalMemoryStatusEx` / performance info, microseconds) and the frontend calls
//! [`crate::Session::pressure_tick`] about once a second. The reading is classified into a
//! [`Level`] with hysteresis ([`classify`]), and a level change:
//!
//! - **Low**: new memory is held back: the in-flight frame budget halves and Cache Frames When Idle
//!   and the export pre-render pause; what the caches hold stays (halving them dropped the frames
//!   a playing preview was about to show). The user sees one plain line ("Low memory: preview
//!   caching paused").
//! - **Critical**: the RAM caches' budgets drop to a quarter (they shrink least recently used
//!   first, a few entries at a time while a preview plays, keeping the frames it shows next),
//!   the in-flight frame budget to a quarter, and unsaved work is auto-saved at once; while it
//!   lasts, changes made afterwards are saved within [`CRITICAL_SAVE_EVERY`] seconds (a save
//!   writes only when something changed). The notice says whether anything was saved.
//! - Back to **Normal**: the budgets come back.
//!
//! Every change is logged with its numbers (the session log, whose tail goes into the crash
//! report) and handed to the host's observer (the crash reporter's lifecycle events), so an
//! allocation failure that still aborts the process leaves its cause behind.
//!
//! Hollistic: an export parks the editor's caches for its length on a machine under 24 GB
//! ([`parked_at`], `Session::cache_budgets`): the RAM preview and the editor's layer cache drop to a
//! quarter (the export doesn't read them), and come back when it ends.
//!
//! The state is process-global (one editor per process), read lock-free with [`level`]; tests
//! drive the pure [`Watcher`] and [`classify`] with injected readings.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// One reading of the machine's memory (bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    /// Physical RAM.
    pub total: u64,
    /// Physical RAM the system can hand out without paging (free + standby).
    pub available: u64,
    /// Commit the system can still grant (commit limit − commit charge; `None`: unknown). An
    /// allocation past it fails, and Rust aborts the process on that.
    pub commit_free: Option<u64>,
    /// This process's private bytes (`None`: unknown), for the log line.
    pub own_private: Option<u64>,
}

/// How short of memory the machine is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    #[default]
    Normal,
    Low,
    Critical,
}

impl Level {
    fn from_u8(v: u8) -> Level {
        match v {
            1 => Level::Low,
            2 => Level::Critical,
            _ => Level::Normal,
        }
    }

    /// `normal`, `low` or `critical`.
    pub fn name(self) -> &'static str {
        match self {
            Level::Normal => "normal",
            Level::Low => "low",
            Level::Critical => "critical",
        }
    }
}

/// Free commit under which the level is Low / Critical, whatever the RAM.
pub const LOW_COMMIT: u64 = 3 * GIB;
pub const CRITICAL_COMMIT: u64 = GIB;

/// The available physical RAM under which a machine of `total` bytes is Low / Critical:
/// 1/8 (1-3 GiB) and 1/32 (384 MiB-1 GiB) of it. 16 GB: 2 GiB and 512 MiB. Pure.
pub fn thresholds(total: u64) -> (u64, u64) {
    ((total / 8).clamp(GIB, 3 * GIB), (total / 32).clamp(384 * MIB, GIB))
}

/// The level of `r`, coming from `prev`: a level is left only once the headroom is a quarter
/// above its threshold (no flapping around one). An unknown total (0) is Normal. Pure.
pub fn classify(r: Reading, prev: Level) -> Level {
    if r.total == 0 {
        return Level::Normal;
    }
    let (low, critical) = thresholds(r.total);
    // Leaving a level takes 25 % more headroom than entering it.
    let at = |threshold: u64, level: Level| if prev >= level { threshold.saturating_add(threshold / 4) } else { threshold };
    let commit = r.commit_free.unwrap_or(u64::MAX);
    if r.available < at(critical, Level::Critical) || commit < at(CRITICAL_COMMIT, Level::Critical) {
        Level::Critical
    } else if r.available < at(low, Level::Low) || commit < at(LOW_COMMIT, Level::Low) {
        Level::Low
    } else {
        Level::Normal
    }
}

/// A level change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Change {
    pub from: Level,
    pub to: Level,
}

/// The watcher's state machine (pure: fed readings, it says what changed).
#[derive(Clone, Copy, Debug, Default)]
pub struct Watcher {
    pub level: Level,
    /// The wall-clock second of the last critical auto-save.
    pub last_save: Option<f64>,
    /// When the level last changed (wall-clock seconds).
    pub changed_at: Option<f64>,
}

/// Seconds between two looks for unsaved changes while the level stays Critical: a change is
/// saved within this time (it waited up to a minute), and a save only happens when something
/// changed, so an idle project is never written again.
pub const CRITICAL_SAVE_EVERY: f64 = 10.0;

/// What the auto-save at Critical did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Saved {
    /// Nothing unsaved (or no save was due).
    Nothing,
    /// Saved, to this file.
    To(String),
    /// The save failed, for this reason.
    Failed(String),
}

/// Seconds a level is held before an easing reading lowers it: emptying the caches frees memory
/// at once, so the next reading looked fine and the level flapped Critical ↔ Low every second,
/// emptying the caches each time (measured under 16 GB emulation on a loaded PC).
pub const HOLD: f64 = 10.0;

impl Watcher {
    /// Take a reading at `now` (wall-clock seconds; `None`: no reading, the level stays). A worse
    /// level applies at once; a better one only once the level has held for [`HOLD`] seconds.
    /// Returns the change, if any.
    pub fn step(&mut self, r: Option<Reading>, now: f64) -> Option<Change> {
        let mut to = classify(r?, self.level);
        if to < self.level && self.changed_at.is_some_and(|t| now >= t && now - t < HOLD) {
            to = self.level;
        }
        let from = std::mem::replace(&mut self.level, to);
        if from != to {
            self.changed_at = Some(now);
        }
        (from != to).then_some(Change { from, to })
    }

    /// Whether a look for unsaved changes is due at `now`: Critical, and none in the last
    /// [`CRITICAL_SAVE_EVERY`] seconds. Records it when it is.
    pub fn save_due(&mut self, now: f64) -> bool {
        if self.level != Level::Critical || self.last_save.is_some_and(|t| now - t < CRITICAL_SAVE_EVERY && now >= t) {
            return false;
        }
        self.last_save = Some(now);
        true
    }
}

/// Hollistic: what Hollistic itself may use on a machine with `total` bytes of RAM before it
/// counts as the cause of the pressure: the editor's caches and frames (30 %) plus 1 GiB for the
/// program. 16 GB: 5.8 GiB. Pure.
pub fn own_allowance(total: u64) -> u64 {
    (total / 100).saturating_mul(30).saturating_add(GIB)
}

/// Hollistic: whether our caches are trimmed after `r` (`now`: they are): on once our own private
/// memory passes [`own_allowance`], off once it is 15 % under it (a trim that ended at once
/// refilled and trimmed again). Unknown: unchanged. Pure.
pub fn self_trim_next(r: &Reading, now: bool) -> bool {
    let Some(own) = r.own_private.filter(|_| r.total > 0) else { return now };
    let allowance = own_allowance(r.total);
    if now { own > allowance - allowance / 100 * 15 } else { own > allowance }
}

static SELF_TRIM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Hollistic: seconds a self-trim lasts at least.
pub const TRIM_HOLD: f64 = 30.0;

/// Hollistic: whether a level change after `r` is our own doing: our private memory is past
/// 85 % of [`own_allowance`] (the user then hears nothing; the caches trim instead). Pure.
pub fn own_doing(r: &Reading) -> bool {
    r.own_private.is_some_and(|o| r.total > 0 && o > own_allowance(r.total) / 100 * 85)
}

/// Hollistic: our own memory is over its allowance: the RAM caches work at a quarter of their
/// budgets and background caching waits, quietly ([`crate::Session::pressure_tick`]).
pub fn self_trim() -> bool {
    SELF_TRIM.load(Ordering::Relaxed)
}

/// Hollistic: the share of their budgets the RAM preview and the editor's layer cache keep
/// while an export runs on a machine under [`crate::hardware::SMALL_RAM`] (1 in 4: on 16 GB the
/// preview's 2.5 GiB and the layer cache's 0.57 GiB become 0.62 and 0.14 GiB). The export renders
/// with its own layer caches and reads footage through the footage cache, which stays.
pub const PARK_DIVISOR: u64 = 4;

/// Hollistic: a RAM cache budget of `bytes` on a machine of `total` bytes (0: unknown)
/// while an export runs (`exporting`): a quarter below [`crate::hardware::SMALL_RAM`],
/// unchanged on 24 GB and up, with RAM unknown, or with no export. Pure.
pub fn parked_at(bytes: u64, total: u64, exporting: bool) -> u64 {
    if exporting && total > 0 && total < crate::hardware::SMALL_RAM { bytes / PARK_DIVISOR } else { bytes }
}

/// The process's level, lock-free.
static LEVEL: AtomicU8 = AtomicU8::new(0);

/// The process's current level ([`crate::Session::pressure_tick`] keeps it).
pub fn level() -> Level {
    Level::from_u8(LEVEL.load(Ordering::Relaxed))
}

fn set_level(l: Level) {
    LEVEL.store(l as u8, Ordering::Relaxed);
}

/// Low or worse: background work (Cache Frames When Idle, the export pre-render) waits.
pub fn background_paused() -> bool {
    level() >= Level::Low
}

type Reader = Box<dyn Fn() -> Option<Reading> + Send + Sync>;
type Observer = Box<dyn Fn(Level) + Send + Sync>;

struct Hooks {
    reader: Reader,
    observer: Option<Observer>,
}

static HOOKS: OnceLock<Hooks> = OnceLock::new();
static WATCHER: Mutex<Watcher> = Mutex::new(Watcher { level: Level::Normal, last_save: None, changed_at: None });

/// Install the host's cheap reader and (optionally) an observer told about every level change.
/// Once per process; a second call is ignored (returns false). Without it [`crate::Session::pressure_tick`]
/// does nothing (headless sessions, the web, tests).
pub fn set_hooks(reader: impl Fn() -> Option<Reading> + Send + Sync + 'static, observer: Option<Box<dyn Fn(Level) + Send + Sync>>) -> bool {
    HOOKS.set(Hooks { reader: Box::new(reader), observer }).is_ok()
}

/// The variable that holds the level at Low or Critical for tests and measurements
/// (`EFFECTCRAFT_EMULATE_PRESSURE=low|critical`, as `EFFECTCRAFT_EMULATE` injects hardware
/// readings): every reading's free RAM is put just under that level's threshold.
pub const FORCE_VAR: &str = "EFFECTCRAFT_EMULATE_PRESSURE";

/// The level [`FORCE_VAR`] asks for (read once; logged when set).
fn forced() -> Option<Level> {
    static FORCED: OnceLock<Option<Level>> = OnceLock::new();
    *FORCED.get_or_init(|| {
        let level = match std::env::var(FORCE_VAR).ok()?.trim().to_ascii_lowercase().as_str() {
            "low" => Level::Low,
            "critical" => Level::Critical,
            _ => return None,
        };
        log::warn!("{FORCE_VAR}: memory pressure held at {} or worse (injected readings)", level.name());
        Some(level)
    })
}

/// `r` with its free RAM put just under `force`'s threshold (unchanged without one, or when it is
/// lower already). Pure.
pub fn injected(r: Reading, force: Option<Level>) -> Reading {
    let (low, critical) = thresholds(r.total);
    let cap = match force {
        Some(Level::Low) => low.saturating_sub(1),
        Some(Level::Critical) => critical.saturating_sub(1),
        _ => return r,
    };
    Reading { available: r.available.min(cap), ..r }
}

/// Whether the host installed its reader ([`set_hooks`]): frontends then tick once a second.
pub fn installed() -> bool {
    HOOKS.get().is_some()
}

/// The host reader's reading as the emulated machine would report it (`EFFECTCRAFT_EMULATE`'s
/// RAM: the free amounts shrink with the machine, this process's own use counted in full).
fn read() -> Option<Reading> {
    let r = (HOOKS.get()?.reader)()?;
    let e = effectcraft_ml_protocol::emulate::Emulation::active();
    if e.ram.is_none() {
        return Some(r);
    }
    let own = r.own_private.unwrap_or(0);
    let (total, available) = e.ram_own(r.total, r.available, own);
    Some(Reading { total, available, commit_free: r.commit_free.map(|c| e.with_ram_own(r.total, c, own)), ..r })
}

/// The frame budget's limit at the current level: half at Low, a quarter at Critical (at 0 every
/// consumer rendered one frame at a time and a playing preview dropped most of its frames).
pub fn frame_limit(limit: u64) -> u64 {
    // (our own use over its allowance holds new frames back as Low does)
    frame_limit_at(limit, if self_trim() { level().max(Level::Low) } else { level() })
}

/// [`frame_limit`] at `level`. Pure.
pub fn frame_limit_at(limit: u64, level: Level) -> u64 {
    scale_cache(limit, level)
}

/// A RAM cache's budget at `level`: unchanged at Low (what the caches hold stays: a playing
/// preview needs it), a quarter at Critical. Pure.
pub fn cache_budget_at(bytes: u64, level: Level) -> u64 {
    if level == Level::Critical { scale_cache(bytes, level) } else { bytes }
}

/// A budget scaled for `level`: halved at Low (the frame budget), a quarter at Critical (the RAM
/// caches' too; the callers' floors still apply).
pub fn scale_cache(bytes: u64, level: Level) -> u64 {
    match level {
        Level::Normal => bytes,
        Level::Low => bytes / 2,
        Level::Critical => bytes / 4,
    }
}

/// The one-line notice for a change (`None`: nothing to say), by what the auto-save did.
pub fn notice(c: Change, saved: &Saved) -> Option<String> {
    let line = match (c.from, c.to) {
        (_, Level::Critical) => match saved {
            Saved::To(_) => "Very low memory: caches were reduced and your work was auto-saved",
            Saved::Failed(_) => "Very low memory: caches were reduced, but the auto-save failed: save your work now",
            Saved::Nothing => "Very low memory: caches were reduced. Close other programs if you can",
        },
        (Level::Normal, Level::Low) => "Low memory: preview caching paused",
        (_, Level::Normal) => "Memory is back to normal: preview caching resumed",
        _ => return None,
    };
    Some(line.to_string())
}

fn gb(b: u64) -> f64 {
    (b as f64 / GIB as f64 * 100.0).round() / 100.0
}

/// The log line for a reading.
pub fn describe(r: &Reading) -> String {
    let opt = |v: Option<u64>| v.map_or_else(|| "unknown".to_string(), |b| format!("{} GB", gb(b)));
    format!("{} GB of {} GB RAM available, free commit {}, Hollistic's private memory {}", gb(r.available), gb(r.total), opt(r.commit_free), opt(r.own_private))
}

impl crate::Session {
    /// Hollistic: take a cheap memory reading (frontends call this about once a second; nothing
    /// without the host's reader, [`set_hooks`]) and act on a level change: shrink or restore the
    /// RAM caches and the frame budget, tell the user in one line, and at Critical auto-save
    /// unsaved work. `now`: wall-clock seconds. Returns the change.
    pub fn pressure_tick(&mut self, now: f64) -> Option<Change> {
        // The reading runs on a thread of its own (the process query can take milliseconds,
        // which the interface thread can't spare during playback): this tick takes the last one.
        static LAST: std::sync::OnceLock<crate::sysinfo::Watch<Reading>> = std::sync::OnceLock::new();
        let watch = LAST.get_or_init(crate::sysinfo::Watch::default);
        let reading = watch.latest();
        watch.poll_with("ec-pressure", read);
        let reading = injected(reading?, forced());
        // Hollistic: our own use over its allowance trims our caches quietly, whatever the level.
        // (held at least TRIM_HOLD seconds: a trim frees memory at once, and ending it then let
        // the caches refill and trim again every few seconds)
        static TRIM_SINCE: Mutex<Option<f64>> = Mutex::new(None);
        let since = *TRIM_SINCE.lock().unwrap_or_else(PoisonError::into_inner);
        let held = since.is_some_and(|t| now >= t && now - t < TRIM_HOLD);
        let trim = self_trim_next(&reading, self_trim()) || (self_trim() && held);
        if trim != self_trim() {
            SELF_TRIM.store(trim, Ordering::Relaxed);
            *TRIM_SINCE.lock().unwrap_or_else(PoisonError::into_inner) = trim.then_some(now);
            log::info!(
                "Hollistic's own memory {} its allowance: caches {}: {}",
                if trim { "passed" } else { "is back under" },
                if trim { "trimmed" } else { "restored" },
                describe(&reading)
            );
            self.apply_cache_budgets();
            crate::hardware::apply_frame_budget(self);
        }
        let mut w = *WATCHER.lock().unwrap_or_else(PoisonError::into_inner);
        let change = w.step(Some(reading), now);
        set_level(w.level);
        // The save first, so the notice says what it did.
        // An auto-save is forced by the system's shortage, not our own (our caches are trimmed
        // instead), unless the commit is nearly gone.
        let forced = !(trim || own_doing(&reading)) || reading.commit_free.is_some_and(|c| c < CRITICAL_COMMIT / 2);
        let saved = if w.save_due(now) && forced { self.critical_save() } else { Saved::Nothing };
        if let Some(c) = change {
            self.apply_pressure(c, &reading, &saved);
        }
        *WATCHER.lock().unwrap_or_else(PoisonError::into_inner) = w;
        change
    }

    fn apply_pressure(&mut self, c: Change, r: &Reading, saved: &Saved) {
        let line = format!("memory pressure {} -> {}: {}", c.from.name(), c.to.name(), describe(r));
        if c.to > c.from {
            log::warn!("{line}");
        } else {
            log::info!("{line}");
        }
        if let Some(o) = HOOKS.get().and_then(|h| h.observer.as_ref()) {
            o(c.to);
        }
        // The caches follow at once (the budgets read `level()`); frontends re-apply the preview
        // cache's budget when the tick returns the change. Not through `prefs_revision`: a bump
        // threw away the sound primed for the next Play (an HEVC MKV's cold audio track then held
        // its first frame 300 ms) and re-applied every setting.
        self.apply_cache_budgets();
        // Critical lowers the caches' budgets to a quarter (`Prefs::cache_budgets`): they shrink
        // least recently used first, and the RAM preview keeps the frames a playing preview shows
        // next (it emptied everything before, decoders included, and playback stalled on it).
        crate::hardware::apply_frame_budget(self);
        // The user hears about it only when the rest of the system is short: when our own use
        // is the reason, the trim above is all (no "Low memory" line).
        // ("back to normal" only after a notice the user saw)
        static NOTIFIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let quiet = self_trim() || own_doing(r);
        let shown = if c.to == Level::Normal { NOTIFIED.swap(false, Ordering::Relaxed) } else { !quiet };
        if shown && let Some(n) = notice(c, saved) {
            if c.to != Level::Normal {
                NOTIFIED.store(true, Ordering::Relaxed);
            }
            self.toast(n);
        }
    }

    /// Auto-save unsaved work now (Critical): a failure is logged, never fatal. Nothing is
    /// written when nothing changed since the last save or auto-save.
    pub(crate) fn critical_save(&mut self) -> Saved {
        if !self.is_dirty() || self.autosave.saved_revision == Some(self.revision) {
            return Saved::Nothing;
        }
        match self.autosave_now() {
            Ok(p) => {
                log::warn!("memory pressure critical: auto-saved to {p}");
                Saved::To(p)
            }
            Err(e) => {
                log::error!("memory pressure critical: the auto-save failed: {e}");
                Saved::Failed(e.to_string())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(total_gb: u64, available_mb: u64, commit_mb: Option<u64>) -> Reading {
        Reading { total: total_gb * GIB, available: available_mb * MIB, commit_free: commit_mb.map(|c| c * MIB), own_private: None }
    }

    #[test]
    fn thresholds_scale_with_the_ram() {
        assert_eq!(thresholds(16 * GIB), (2 * GIB, 512 * MIB));
        assert_eq!(thresholds(8 * GIB), (GIB, 384 * MIB));
        assert_eq!(thresholds(64 * GIB), (3 * GIB, GIB));
    }

    #[test]
    fn readings_classify_with_hysteresis() {
        use Level::*;
        assert_eq!(classify(r(16, 8000, Some(20000)), Normal), Normal);
        assert_eq!(classify(r(16, 1900, Some(20000)), Normal), Low, "under 2 GiB available");
        assert_eq!(classify(r(16, 8000, Some(2500)), Normal), Low, "under 3 GiB of commit");
        assert_eq!(classify(r(16, 400, Some(20000)), Normal), Critical);
        assert_eq!(classify(r(16, 8000, Some(900)), Low), Critical, "commit nearly gone");
        // Leaving takes a quarter more: 2.2 GiB available stays Low, 2.6 GiB is Normal again.
        assert_eq!(classify(r(16, 2250, Some(20000)), Low), Low);
        assert_eq!(classify(r(16, 2600, Some(20000)), Low), Normal);
        assert_eq!(classify(r(16, 600, Some(20000)), Critical), Critical, "under 640 MiB stays Critical");
        assert_eq!(classify(r(16, 700, Some(20000)), Critical), Low);
        // Unknown machine, unknown commit.
        assert_eq!(classify(Reading::default(), Critical), Normal);
        assert_eq!(classify(r(16, 8000, None), Normal), Normal);
    }

    #[test]
    fn the_watcher_reports_each_change_once_and_looks_for_changes_every_ten_seconds() {
        let mut w = Watcher::default();
        assert_eq!(w.step(None, 0.0), None, "no reading: nothing changes");
        assert_eq!(w.step(Some(r(16, 8000, Some(20000))), 1.0), None);
        assert_eq!(w.step(Some(r(16, 1500, Some(20000))), 2.0), Some(Change { from: Level::Normal, to: Level::Low }));
        assert_eq!(w.step(Some(r(16, 1500, Some(20000))), 3.0), None, "still Low");
        assert!(!w.save_due(10.0), "Low never auto-saves");
        assert_eq!(w.step(Some(r(16, 300, Some(500))), 4.0), Some(Change { from: Level::Low, to: Level::Critical }), "worse: at once");
        assert!(w.save_due(10.0));
        assert!(!w.save_due(15.0), "not again within ten seconds");
        assert!(w.save_due(20.5), "a change made after the first save waits at most ten seconds");
        assert_eq!(w.step(Some(r(16, 9000, Some(20000))), 80.0), Some(Change { from: Level::Critical, to: Level::Normal }));
        assert!(!w.save_due(200.0));
    }

    /// Our own use over its allowance trims quietly; a tenth under it, the caches come back.
    #[test]
    fn our_own_use_over_the_allowance_trims_quietly() {
        let own = |gib: f64| Reading { total: 16 * GIB, available: 8 * GIB, commit_free: None, own_private: Some((gib * GIB as f64) as u64) };
        assert_eq!(own_allowance(16 * GIB), 16 * GIB / 100 * 30 + GIB);
        assert!(!self_trim_next(&own(5.0), false));
        assert!(self_trim_next(&own(6.6), false), "the retest's 6.6 GB");
        assert!(self_trim_next(&own(5.5), true), "held until 15 % under");
        assert!(!self_trim_next(&own(4.8), true));
        assert!(self_trim_next(&Reading { own_private: None, ..own(9.0) }, true), "unknown: unchanged");
        // A level change while we hold 85 % of the allowance is ours: no notice, no auto-save.
        assert!(own_doing(&own(5.2)));
        assert!(!own_doing(&own(3.0)), "the rest of the system is short");
        assert!(!own_doing(&Reading { own_private: None, ..own(9.0) }));
    }

    /// `EFFECTCRAFT_EMULATE_PRESSURE` holds the level (the readings are lowered, never raised).
    #[test]
    fn injected_readings_hold_the_level() {
        let real = r(16, 8000, Some(20000));
        assert_eq!(injected(real, None), real);
        assert_eq!(classify(injected(real, Some(Level::Low)), Level::Normal), Level::Low);
        assert_eq!(classify(injected(real, Some(Level::Critical)), Level::Normal), Level::Critical);
        let worse = r(16, 100, Some(20000));
        assert_eq!(injected(worse, Some(Level::Low)), worse, "never raised");
    }

    /// Emptying the caches frees memory at once: the next reading must not end Critical (it
    /// flapped every second, emptying the caches each time).
    #[test]
    fn a_level_holds_before_it_eases() {
        let mut w = Watcher::default();
        assert!(w.step(Some(r(16, 300, Some(20000))), 100.0).is_some_and(|c| c.to == Level::Critical));
        assert_eq!(w.step(Some(r(16, 9000, Some(20000))), 101.0), None, "held");
        assert_eq!(w.step(Some(r(16, 9000, Some(20000))), 109.0), None, "held");
        assert_eq!(w.step(Some(r(16, 9000, Some(20000))), 110.5), Some(Change { from: Level::Critical, to: Level::Normal }));
        assert!(w.step(Some(r(16, 300, Some(20000))), 111.0).is_some_and(|c| c.to == Level::Critical), "worse is never held back");
    }

    /// Hollistic: an export parks a cache at a quarter below 24 GB only.
    #[test]
    fn an_export_parks_caches_below_24_gb_only() {
        assert_eq!(parked_at(4000, 16 * GIB, true), 1000);
        assert_eq!(parked_at(4000, 8 * GIB, true), 1000);
        assert_eq!(parked_at(4000, 16 * GIB, false), 4000, "no export");
        assert_eq!(parked_at(4000, 24 * GIB, true), 4000, "24 GB and up keep their caches");
        assert_eq!(parked_at(4000, 64 * GIB, true), 4000);
        assert_eq!(parked_at(4000, 0, true), 4000, "RAM unknown (headless): unchanged");
    }

    #[test]
    fn budgets_shrink_with_the_level() {
        assert_eq!(scale_cache(4000, Level::Normal), 4000);
        assert_eq!(scale_cache(4000, Level::Low), 2000);
        assert_eq!(scale_cache(4000, Level::Critical), 1000);
        // The RAM caches keep what they hold at Low (a playing preview's frames: halving them
        // dropped 33-105 frames a minute under 16 GB emulation); only Critical shrinks them.
        assert_eq!(cache_budget_at(4000, Level::Low), 4000);
        assert_eq!(cache_budget_at(4000, Level::Critical), 1000);
        // Frames in flight: never down to one at a time (playback needs several).
        assert_eq!((frame_limit_at(4000, Level::Low), frame_limit_at(4000, Level::Critical)), (2000, 1000));
        let none = Saved::Nothing;
        assert_eq!(notice(Change { from: Level::Normal, to: Level::Low }, &none).as_deref(), Some("Low memory: preview caching paused"));
        // The notice says what the auto-save did.
        let critical = Change { from: Level::Low, to: Level::Critical };
        assert!(notice(critical, &Saved::To("a.ecproj".into())).is_some_and(|n| n.contains("auto-saved")));
        assert!(notice(critical, &none).is_some_and(|n| !n.contains("saved")), "nothing was saved: it doesn't say so");
        assert!(notice(critical, &Saved::Failed("disk full".into())).is_some_and(|n| n.contains("failed")));
        // A clean project: nothing to save, nothing written.
        assert_eq!(crate::Session::default().critical_save(), Saved::Nothing);
        assert_eq!(notice(Change { from: Level::Critical, to: Level::Low }, &none), None);
    }
}
