//! video-memory pressure.
//!
//! On Windows (WDDM) a CUDA allocation that doesn't fit in video memory doesn't fail: the driver
//! moves memory to system RAM and every model gets 50–100× slower (measured: depth 3.4 s per
//! 1080p frame, the animation matte 8 s, after interpolation, upscaling, depth, matte and detection
//! models had all been loaded by one worker). The engine therefore keeps free video memory
//! itself ([`crate::engine::Engine::model`]): before a model loads, the least recently used
//! models no running job holds are unloaded until the free memory covers the model's cost plus
//! a reserve; after each model job the reserve is restored the same way (the models that job used
//! stay). A model's cost is first [`estimate`]d from its files, then measured: the free memory a
//! load takes, and the memory an unload gives back (which includes ONNX Runtime's arena, grown
//! by the frame sizes the model ran at).
//!
//! The reserve is what the budget leaves of the GPU's memory, at least [`MARGIN`]: with the
//! default budget of 85 %, 2.4 GB stay free on a 16 GB card for the frames of the job about to run
//! and for the other programs on the GPU (the editor's own compositor among them).
//! `runtime.json`'s `vramBudget` (→ `--vram-budget` / `EFFECTCRAFT_VRAM_BUDGET`) sets it: a
//! fraction of the total (`0.85`) or gigabytes (`12`).
//!
//! A job's activation peak is planned too: a request's frame size falls in a
//! [`Bucket`], a [`PeakSampler`] watches the free memory while a model job runs, and the deepest
//! dip it saw (less the weights the job loaded) is the job's peak for its models and bucket, kept
//! in [`crate::costs`]. Eviction prefers the idle model whose cost alone covers what is missing
//! and that reloads fastest ([`victim`]).
//!
//! The reserve grows while other programs (the editor's compositor) used more
//! lately ([`OthersTracker`]), and a run far slower than usual while little memory is free counts
//! as a spill ([`SpillWatch`]).

use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::{ModelKind, Vram};

const MIB: u64 = 1024 * 1024;
const GB: f64 = 1e9;

/// The least free memory kept whatever the budget says.
pub const MARGIN: u64 = 512 * MIB;

/// A model used this recently is unloaded only when the next load wouldn't
/// fit at all (free memory under its cost plus [`MARGIN`]), never for the rest of the reserve:
/// a render alternating between models (interpolation, then upscaling, every frame) would
/// otherwise load each again every frame once other programs leave less than the reserve free.
pub const RECENT: std::time::Duration = std::time::Duration::from_secs(5);

/// The part of the GPU's memory the worker plans with, unless told otherwise.
pub const DEFAULT_BUDGET: Budget = Budget::Permille(850);

/// How much of the GPU's memory may be in use (by every program) once a model is loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Budget {
    /// A share of the total, in thousandths.
    Permille(u32),
    /// A size.
    Bytes(u64),
}

impl Default for Budget {
    fn default() -> Budget {
        DEFAULT_BUDGET
    }
}

impl Budget {
    /// `0.85` (a fraction of the total, at most 1) or `12` / `12.5` (gigabytes).
    pub fn parse(v: &str) -> Result<Budget, String> {
        let bad = || format!("the video-memory budget is a fraction of the total (0.85) or gigabytes (12), not {v:?}");
        let x: f64 = v.trim().trim_end_matches(['G', 'g', 'B', 'b']).trim().parse().map_err(|_| bad())?;
        if !x.is_finite() || x <= 0.0 {
            return Err(bad());
        }
        if x <= 1.0 {
            // Below 10 % nothing useful fits: a typo, not a wish.
            Ok(Budget::Permille(((x * 1000.0).round() as u32).max(100)))
        } else {
            Ok(Budget::Bytes((x * GB) as u64))
        }
    }

    /// The budget in bytes on a GPU with `total` bytes (never more than `total`).
    pub fn bytes(self, total: u64) -> u64 {
        match self {
            Budget::Permille(p) => (u128::from(total) * u128::from(p.min(1000)) / 1000) as u64,
            Budget::Bytes(b) => b.min(total),
        }
    }

    /// The free memory to keep on a GPU with `total` bytes.
    pub fn reserve(self, total: u64) -> u64 {
        self.reserve_in(total, MARGIN)
    }

    /// [`Self::reserve`] with the profile's `margin` instead of [`MARGIN`].
    pub fn reserve_in(self, total: u64, margin: u64) -> u64 {
        total.saturating_sub(self.bytes(total)).max(margin)
    }
}

/// What a model of `kind` with `file_bytes` of weights is expected to hold in video memory before
/// it was measured: ONNX models twice their file (session copies, cuDNN workspaces) plus room for
/// a frame's activations; Candle models their weights plus a quarter and a little.
pub fn estimate(kind: ModelKind, file_bytes: u64) -> u64 {
    // The rule lives in the protocol crate (the host's Auto model choice uses it).
    effectcraft_ml_protocol::estimate_cost(kind == ModelKind::Onnx, file_bytes)
}

/// Reads free and total video memory (`None`: no GPU, nothing to manage).
pub type Probe = Arc<dyn Fn() -> Option<Vram> + Send + Sync>;

/// A loaded model as eviction sees it.
#[derive(Clone, Copy, Debug)]
pub struct Candidate<'a> {
    pub id: &'a str,
    pub last_used: Instant,
    /// A job holds it now: never unloaded for room.
    pub in_use: bool,
    /// The video memory it is taken to hold ([`crate::engine::Loaded::cost`]).
    pub cost: u64,
    /// How long its last load took (`None`: never measured).
    pub load_ms: Option<u64>,
    /// A feature pinned it (`pin`): never unloaded for room.
    pub pinned: bool,
}

/// Reload times closer than this count as equal (the least recently used of them
/// goes first).
pub const RELOAD_TIE_MS: u64 = 100;

/// The model to unload first among those no job holds and that aren't in `protect`.
///
/// The one whose cost alone covers `short_by` (the bytes still missing) and that
/// reloads fastest (an unmeasured reload counts as slowest; ties: the least recently used); when
/// no single model covers it, the least recently used (the rule before).
/// Never a pinned one.
pub fn victim<'a>(models: impl IntoIterator<Item = Candidate<'a>>, protect: &[String], short_by: u64) -> Option<&'a str> {
    let idle: Vec<Candidate<'a>> = models.into_iter().filter(|m| !m.in_use && !m.pinned && !protect.iter().any(|p| p == m.id)).collect();
    let reload = |m: &Candidate<'_>| m.load_ms.map_or(u64::MAX, |t| t / RELOAD_TIE_MS);
    let covering = idle.iter().filter(|m| m.cost >= short_by).min_by_key(|m| (reload(m), m.last_used));
    covering.or_else(|| idle.iter().min_by_key(|m| m.last_used)).map(|m| m.id)
}

/// A request's frame-size class, for activation peaks: the long and the short side
/// of its frame against 1280×720, 1920×1088, 2560×1440 and 3840×2160 (a portrait frame falls where
/// its landscape twin does); `One` for commands without a frame size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Bucket {
    P720,
    P1080,
    P1440,
    P2160,
    Larger,
    #[default]
    One,
    /// Whisper decoding `n` (1 … 8) pieces at a time ([`Bucket::batch`]); serde
    /// id `batch<n>`. Older cost files have none and load as before.
    Batch(u8),
}

/// The names of [`Bucket::Batch`] (index = the batch size).
const BATCH_NAMES: [&str; 9] = ["batch0", "batch1", "batch2", "batch3", "batch4", "batch5", "batch6", "batch7", "batch8"];

/// The batch sizes Whisper decodes at, largest first.
pub const BATCHES: [u8; 4] = [8, 4, 2, 1];

impl Bucket {
    pub const ALL: [Bucket; 6] = [Bucket::P720, Bucket::P1080, Bucket::P1440, Bucket::P2160, Bucket::Larger, Bucket::One];

    /// The bucket of a `width × height` frame.
    pub fn of(width: u32, height: u32) -> Bucket {
        let (long, short) = (width.max(height), width.min(height));
        let fits = |l: u32, s: u32| long <= l && short <= s;
        if fits(1280, 720) {
            Bucket::P720
        } else if fits(1920, 1088) {
            Bucket::P1080
        } else if fits(2560, 1440) {
            Bucket::P1440
        } else if fits(3840, 2160) {
            Bucket::P2160
        } else {
            Bucket::Larger
        }
    }

    /// The name in `ml-costs.json` and the `memory` reply.
    pub fn name(self) -> &'static str {
        match self {
            Bucket::P720 => "720p",
            Bucket::P1080 => "1080p",
            Bucket::P1440 => "1440p",
            Bucket::P2160 => "2160p",
            Bucket::Larger => "larger",
            Bucket::One => "one",
            Bucket::Batch(n) => BATCH_NAMES.get(usize::from(n)).copied().unwrap_or("batch"),
        }
    }

    pub fn parse(name: &str) -> Option<Bucket> {
        if let Some(n) = name.strip_prefix("batch") {
            return n.parse::<u8>().ok().and_then(Bucket::batch);
        }
        Bucket::ALL.into_iter().find(|b| b.name() == name)
    }

    /// The bucket of a Whisper decode `n` pieces at a time (`None` outside 1 … 8).
    pub fn batch(n: u8) -> Option<Bucket> {
        (1..=8).contains(&n).then_some(Bucket::Batch(n))
    }
}

/// How many pieces Whisper decodes at a time: the largest of [`BATCHES`] whose
/// measured peak (`peak(n)`, bucket `Batch(n)`, less what the loaded model already holds) fits
/// `room` (free memory less the reserve). Sizes larger than every measured one aren't tried
/// (measuring 8 first is what a run without measurements does); a size smaller than a measured
/// one without its own measurement is estimated from it in proportion. No measurement at all: 8
/// on CUDA. The CPU decodes one at a time. Without a probe (`room` `None`): the largest measured.
pub fn batch_size(room: Option<u64>, peak: impl Fn(u8) -> Option<u64>, cuda: bool) -> u8 {
    if !cuda {
        return 1;
    }
    let measured: Vec<(u8, u64)> = BATCHES.iter().filter_map(|&n| peak(n).map(|p| (n, p))).collect();
    let Some(largest) = measured.iter().map(|(n, _)| *n).max() else { return BATCHES[0] };
    let Some(room) = room else { return largest };
    for n in BATCHES.into_iter().filter(|n| *n <= largest) {
        let need = measured.iter().find(|(m, _)| *m == n).map(|(_, p)| *p).or_else(|| {
            // The smallest measured size above `n`, scaled down.
            measured.iter().filter(|(m, _)| *m > n).min_by_key(|(m, _)| *m).map(|(m, p)| p / u64::from(*m) * u64::from(n))
        });
        if need.is_some_and(|need| need <= room) {
            return n;
        }
    }
    1
}

impl serde::Serialize for Bucket {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.name())
    }
}

impl<'de> serde::Deserialize<'de> for Bucket {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Bucket, D::Error> {
        let name = String::deserialize(d)?;
        Bucket::parse(&name).ok_or_else(|| serde::de::Error::custom(format!("unknown size bucket {name:?}")))
    }
}

/// How often a [`PeakSampler`] reads the free memory.
pub const SAMPLE_EVERY: Duration = Duration::from_millis(10);

/// The free memory before a job and the lowest seen while it ran (the pure part
/// of [`PeakSampler`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Low {
    pub before: u64,
    pub lowest: u64,
}

impl Low {
    pub fn new(before: u64) -> Low {
        Low { before, lowest: before }
    }

    /// One reading of the free memory.
    pub fn note(&mut self, free: u64) {
        self.lowest = self.lowest.min(free);
    }

    /// The most the job took at once: free before − the lowest free.
    pub fn peak(&self) -> u64 {
        self.before.saturating_sub(self.lowest)
    }
}

/// Watches the free video memory while a model job runs: a thread reads the probe
/// every [`SAMPLE_EVERY`] and keeps the lowest value ([`Low`]). cudarc's `mem_get_info` binds the
/// CUDA context to the calling thread itself, so the thread can read it while the job's thread
/// computes.
pub struct PeakSampler {
    low: Arc<Mutex<Low>>,
    probe: Probe,
    stop: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl PeakSampler {
    /// Start watching `probe`; `None` when it reads nothing (no GPU: nothing to watch, no thread).
    /// A thread that can't start leaves the readings at the start and the end.
    pub fn start(probe: Probe, every: Duration) -> Option<PeakSampler> {
        let before = probe()?.free;
        let low = Arc::new(Mutex::new(Low::new(before)));
        let (stop, stopped) = channel::<()>();
        let (p, l) = (probe.clone(), low.clone());
        let thread = std::thread::Builder::new()
            .name("ml-vram-peak".into())
            .spawn(move || {
                while let Err(RecvTimeoutError::Timeout) = stopped.recv_timeout(every) {
                    if let Some(v) = p() {
                        l.lock().unwrap_or_else(PoisonError::into_inner).note(v.free);
                    }
                }
            })
            .map_err(|e| log::warn!("could not start the video-memory sampler: {e}"))
            .ok();
        Some(PeakSampler { low, probe, stop: Some(stop), thread })
    }

    /// The free memory when it started.
    pub fn before(&self) -> u64 {
        self.low.lock().unwrap_or_else(PoisonError::into_inner).before
    }

    /// Whether a thread samples.
    pub fn sampling(&self) -> bool {
        self.thread.is_some()
    }

    fn halt(&mut self) {
        drop(self.stop.take());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }

    /// Stop, read the probe once more, and return what was seen.
    pub fn finish(mut self) -> Low {
        self.halt();
        let mut low = *self.low.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(v) = (self.probe)() {
            low.note(v.free);
        }
        low
    }
}

impl Drop for PeakSampler {
    fn drop(&mut self) {
        self.halt();
    }
}

/// Megabytes, for log lines.
pub fn mb(bytes: u64) -> u64 {
    bytes / 1_000_000
}

/// Gigabytes with one decimal, for reasons shown to the user (`3.1 GB`).
pub fn gb_text(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / GB)
}

/// Runs a (model, bucket) needs before a slow one can count as a spill.
pub const SPILL_MIN_RUNS: u32 = 3;
/// How many times its average a run must take to count as a spill.
pub const SPILL_FACTOR: f64 = 5.0;
/// Normal runs after which a spill warning is cleared.
pub const SPILL_CLEARS_AFTER: u32 = 10;
/// The moving average's window (runs): once warm, the newest run weighs 1 / this.
const SPILL_WINDOW: f64 = 8.0;

/// The slowdown detector. On Windows a GPU whose memory is overcommitted doesn't
/// fail: the driver moves memory to system RAM and every model gets 50–100× slower. So the worker
/// keeps a moving average of each job's run time per (model, size bucket) and treats a run of at
/// least [`SPILL_FACTOR`] × that average, while the free memory was under the reserve, as a spill
/// (the engine then unloads its idle models and reports the line). The average needs
/// [`SPILL_MIN_RUNS`] runs; the first run at a new size (it picks the convolution algorithms, slow
/// by design) neither counts nor moves the average. [`SPILL_CLEARS_AFTER`] normal runs clear the
/// warning. Pure: the engine passes the numbers in.
#[derive(Clone, Debug, Default)]
pub struct SpillWatch {
    avg: std::collections::HashMap<(String, Bucket), (f64, u32)>,
    spill: Option<String>,
    normal: u32,
}

impl SpillWatch {
    /// A run of job `key` at `bucket` took `run_ms`; `first`: the first at its size (not
    /// counted); `low_free`: the least free memory seen while it ran; `reserve`: what the worker
    /// keeps free. Returns the warning line when this run is a new spill.
    pub fn note(&mut self, key: &str, bucket: Bucket, run_ms: u64, first: bool, low_free: u64, reserve: u64) -> Option<String> {
        if first {
            return None;
        }
        let slot = self.avg.entry((key.to_string(), bucket)).or_insert((0.0, 0));
        let (avg, runs) = *slot;
        let ms = run_ms as f64;
        if runs >= SPILL_MIN_RUNS && avg > 0.0 && ms >= SPILL_FACTOR * avg && low_free < reserve {
            // Not folded into the average: a spill isn't how fast the model is.
            let line = format!("GPU memory is overcommitted: {key} ran {:.1}× slower", ms / avg);
            self.spill = Some(line.clone());
            self.normal = 0;
            return Some(line);
        }
        let n = f64::from(runs.saturating_add(1)).min(SPILL_WINDOW);
        *slot = (avg + (ms - avg) / n, runs.saturating_add(1));
        if self.spill.is_some() {
            self.normal = self.normal.saturating_add(1);
            if self.normal >= SPILL_CLEARS_AFTER {
                self.spill = None;
                self.normal = 0;
            }
        }
        None
    }

    /// The warning while a spill is current.
    pub fn spill(&self) -> Option<&str> {
        self.spill.as_deref()
    }

    /// Forget the average of `key` at `bucket` (its jobs now run another way: a new retry level).
    pub fn forget(&mut self, key: &str, bucket: Bucket) {
        self.avg.remove(&(key.to_string(), bucket));
    }

    /// The average run time of `key` at `bucket` and the runs it covers.
    pub fn average(&self, key: &str, bucket: Bucket) -> Option<(f64, u32)> {
        self.avg.get(&(key.to_string(), bucket)).copied()
    }
}

/// How long the other programs' peak is remembered.
pub const OTHERS_WINDOW: Duration = Duration::from_secs(600);
/// Samples kept at most (the oldest go first; a spike lasts far longer than this
/// many jobs take).
const OTHERS_SAMPLES: usize = 4096;

/// Why the reserve is what it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReserveWhy {
    /// What the budget leaves ([`Budget::reserve`]).
    Budget(Budget),
    /// Other programs (the editor's compositor) used up to this much lately.
    Others(u64),
}

impl ReserveWhy {
    /// `"budget 85 %"`, `"budget 12.0 GB"`, `"editor peak 3.1 GB"`.
    pub fn text(self) -> String {
        match self {
            ReserveWhy::Budget(Budget::Permille(p)) => format!("budget {} %", p.min(1000) / 10),
            ReserveWhy::Budget(Budget::Bytes(b)) => format!("budget {}", gb_text(b)),
            ReserveWhy::Others(peak) => format!("editor peak {}", gb_text(peak)),
        }
    }
}

/// The editor's share (decision D-S4). The worker sees only the GPU's total free
/// memory; the editor's compositor (texture caches of up to ~2.3 GB, viewer frames, working
/// textures) and other programs use the rest. "Other programs" = total − free − what the loaded
/// models are taken to hold, sampled **between jobs only** (during a job its own activations
/// would count). The tracker keeps the samples of the last [`OTHERS_WINDOW`]; the reserve is the
/// larger of the budget's reserve and `others_peak − others_now +` [`MARGIN`], so memory the editor
/// used lately (and will want again: a 4K comp played a minute ago) stays free while it is idle.
/// Pure: the engine passes the clock and the numbers.
#[derive(Clone, Debug, Default)]
pub struct OthersTracker {
    /// (when, bytes), the newest last, each smaller than every earlier one still kept (a sample
    /// that can never be the peak again is dropped).
    peaks: std::collections::VecDeque<(Instant, u64)>,
    /// The newest sample.
    now: Option<u64>,
}

impl OthersTracker {
    /// Other programs used `bytes` at `at`.
    pub fn note(&mut self, at: Instant, bytes: u64) {
        while self.peaks.back().is_some_and(|(_, b)| *b <= bytes) {
            self.peaks.pop_back();
        }
        self.peaks.push_back((at, bytes));
        if self.peaks.len() > OTHERS_SAMPLES {
            self.peaks.pop_front();
        }
        self.now = Some(bytes);
    }

    /// The most other programs used within [`OTHERS_WINDOW`] before `at` (`None`: no sample).
    pub fn peak(&self, at: Instant) -> Option<u64> {
        let since = at.checked_sub(OTHERS_WINDOW);
        self.peaks.iter().find(|(t, _)| since.is_none_or(|s| *t >= s)).map(|(_, b)| *b)
    }

    /// What they use now (the newest sample).
    pub fn now(&self) -> Option<u64> {
        self.now
    }

    /// Forget the samples older than [`OTHERS_WINDOW`] before `at` (the newest stays).
    pub fn expire(&mut self, at: Instant) {
        if let Some(since) = at.checked_sub(OTHERS_WINDOW) {
            while self.peaks.len() > 1 && self.peaks.front().is_some_and(|(t, _)| *t < since) {
                self.peaks.pop_front();
            }
        }
    }

    /// The free memory to keep on a GPU with `total` bytes under `budget` at `at`, and why. What
    /// other programs add is capped at half the card (a mismeasured model must not make the
    /// worker unload everything after every job).
    pub fn reserve(&self, budget: Budget, total: u64, at: Instant) -> (u64, ReserveWhy) {
        self.reserve_with(budget, total, at, MARGIN, 500)
    }

    /// [`Self::reserve`] with the profile's `margin` and its cap on what other
    /// programs add (`cap_permille` of the card; 500 = half).
    pub fn reserve_with(&self, budget: Budget, total: u64, at: Instant, margin: u64, cap_permille: u32) -> (u64, ReserveWhy) {
        self.reserve_capped(budget, total, at, margin, cap_permille, None)
    }

    /// Hollistic: [`Self::reserve_with`] while the editor yields to the job: it has shrunk its GPU
    /// caches and grows by at most `editor` bytes until the job ends (`sched.editorCap`), so what
    /// other programs add is at most that, not their peak of the last minutes (one shared budget).
    /// `None`: the editor doesn't yield.
    pub fn reserve_capped(&self, budget: Budget, total: u64, at: Instant, margin: u64, cap_permille: u32, editor: Option<u64>) -> (u64, ReserveWhy) {
        let base = budget.reserve_in(total, margin);
        let (Some(peak), Some(now)) = (self.peak(at), self.now) else { return (base, ReserveWhy::Budget(budget)) };
        let cap = (u128::from(total) * u128::from(cap_permille.min(1000)) / 1000) as u64;
        let grow = peak.saturating_sub(now).min(editor.unwrap_or(u64::MAX));
        let headroom = grow.saturating_add(margin).min(cap);
        if headroom > base { (headroom, ReserveWhy::Others(peak)) } else { (base, ReserveWhy::Budget(budget)) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Hollistic: an editor that yields to the job (it shrank its caches to grow by at most its
    /// cap) is planned with that cap, not its peak; without a cap the peak still counts, and a cap
    /// over the peak changes nothing.
    #[test]
    fn a_yielding_editor_is_planned_with_its_cap_not_its_peak() {
        const G: u64 = 1 << 30;
        let t = Instant::now();
        let mut o = OthersTracker::default();
        // The editor held 3 GB playing a 4K comp a minute ago; it holds 1 GB now.
        o.note(t, 3 * G);
        o.note(t + Duration::from_secs(60), G);
        let at = t + Duration::from_secs(61);
        let six = 6 * G;
        let budget = Budget::Permille(850);
        let (peak, why) = o.reserve_capped(budget, six, at, MARGIN, 500, None);
        assert_eq!((peak, why), (2 * G + MARGIN, ReserveWhy::Others(3 * G)), "no yield: the peak");
        assert_eq!(o.reserve_with(budget, six, at, MARGIN, 500), (peak, why));
        let (yielded, why) = o.reserve_capped(budget, six, at, MARGIN, 500, Some(G / 4));
        assert_eq!(yielded, budget.reserve_in(six, MARGIN).max(G / 4 + MARGIN), "the cap, or the budget's reserve");
        assert!(yielded < peak, "{yielded} < {peak}: the AI job gets the editor's peak");
        assert!(matches!(why, ReserveWhy::Budget(_) | ReserveWhy::Others(_)));
        assert_eq!(o.reserve_capped(budget, six, at, MARGIN, 500, Some(4 * G)).0, peak, "a cap over the peak changes nothing");
    }

    #[test]
    fn budgets_parse_as_fractions_or_gigabytes() {
        assert_eq!(Budget::parse("0.85"), Ok(Budget::Permille(850)));
        assert_eq!(Budget::parse(" 1 "), Ok(Budget::Permille(1000)));
        assert_eq!(Budget::parse("0.01"), Ok(Budget::Permille(100)));
        assert_eq!(Budget::parse("12"), Ok(Budget::Bytes(12_000_000_000)));
        assert_eq!(Budget::parse("12.5GB"), Ok(Budget::Bytes(12_500_000_000)));
        for bad in ["", "-1", "0", "lots", "NaN", "inf"] {
            assert!(Budget::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_reserve_is_what_the_budget_leaves_and_at_least_the_margin() {
        let total = 16 * 1024 * MIB;
        assert_eq!(Budget::Permille(850).reserve(total), total - total * 85 / 100);
        assert_eq!(Budget::Permille(1000).reserve(total), MARGIN);
        assert_eq!(Budget::Bytes(u64::MAX).reserve(total), MARGIN);
        assert_eq!(Budget::Bytes(4 * 1024 * MIB).reserve(total), 12 * 1024 * MIB);
        assert_eq!(Budget::Permille(850).reserve(0), MARGIN);
    }

    const GIB: u64 = 1024 * MIB;

    fn candidate(id: &str, last_used: Instant, in_use: bool, cost: u64, load_ms: Option<u64>) -> Candidate<'_> {
        Candidate { id, last_used, in_use, cost, load_ms, pinned: false }
    }

    /// A pinned model is never the victim, however idle, cheap or old it is.
    #[test]
    fn a_pinned_model_is_never_a_victim() {
        let t = Instant::now();
        let at = |s: u64| t + Duration::from_secs(s);
        let pinned = Candidate { pinned: true, ..candidate("pinned", at(0), false, 8 * GIB, Some(10)) };
        let models = [pinned, candidate("other", at(5), false, GIB, Some(9_000))];
        assert_eq!(victim(models, &[], 3 * GIB), Some("other"), "the covering pinned one is skipped");
        assert_eq!(victim(models, &[], u64::MAX), Some("other"));
        assert_eq!(victim([pinned], &[], GIB), None);
    }

    #[test]
    fn the_least_recently_used_idle_unprotected_model_goes_first() {
        let t = Instant::now();
        let at = |s: u64| t + Duration::from_secs(s);
        // Equal costs and reload times: the rule before (least recently used),
        // whether one model covers the shortfall or none does.
        let models = [
            candidate("old-busy", at(0), true, GIB, Some(500)),
            candidate("old", at(1), false, GIB, Some(500)),
            candidate("new", at(5), false, GIB, Some(500)),
        ];
        for short_by in [1, 2 * GIB] {
            assert_eq!(victim(models, &[], short_by), Some("old"));
            assert_eq!(victim(models, &["old".into()], short_by), Some("new"));
            assert_eq!(victim(models, &["old".into(), "new".into()], short_by), None);
        }
    }

    /// Of the idle models whose cost alone covers what is missing, the one that
    /// reloads fastest goes, even when another was used longer ago.
    #[test]
    fn the_cheapest_model_that_frees_enough_goes_first() {
        let t = Instant::now();
        let at = |s: u64| t + Duration::from_secs(s);
        let models = [
            candidate("small-old", at(0), false, GIB / 2, Some(50)),
            candidate("big-slow", at(1), false, 6 * GIB, Some(9_000)),
            candidate("big-fast", at(2), false, 4 * GIB, Some(800)),
            candidate("big-held", at(0), true, 8 * GIB, Some(10)),
            candidate("never-timed", at(0), false, 5 * GIB, None),
        ];
        assert_eq!(victim(models, &[], 3 * GIB), Some("big-fast"));
        // Only the slow one covers 5.5 GiB.
        assert_eq!(victim(models, &[], 11 * GIB / 2), Some("big-slow"));
        // An unmeasured reload counts as slowest.
        assert_eq!(victim(models, &["big-fast".into(), "big-slow".into()], 3 * GIB), Some("never-timed"));
        // Reload times within the tie window: the least recently used of them.
        let tied = [candidate("a", at(3), false, GIB, Some(120)), candidate("b", at(1), false, GIB, Some(180))];
        assert_eq!(victim(tied, &[], GIB), Some("b"));
    }

    /// No single idle model covers the shortfall: the least recently used goes
    /// (more follow in later rounds).
    #[test]
    fn without_a_covering_model_lru_decides() {
        let t = Instant::now();
        let at = |s: u64| t + Duration::from_secs(s);
        let models =
            [candidate("fast", at(4), false, GIB, Some(10)), candidate("lru", at(1), false, 2 * GIB, Some(9_000)), candidate("mid", at(2), false, GIB, None)];
        assert_eq!(victim(models, &[], 3 * GIB), Some("lru"));
        assert_eq!(victim(models, &[], u64::MAX), Some("lru"));
        assert_eq!(victim(Vec::<Candidate<'_>>::new(), &[], GIB), None);
    }

    /// The frame-size buckets (both sides; a portrait frame like its landscape twin).
    #[test]
    fn buckets_follow_the_frame_size() {
        assert_eq!(Bucket::of(1280, 720), Bucket::P720);
        assert_eq!(Bucket::of(4, 4), Bucket::P720);
        assert_eq!(Bucket::of(1281, 720), Bucket::P1080);
        assert_eq!(Bucket::of(1920, 1080), Bucket::P1080);
        assert_eq!(Bucket::of(1920, 1088), Bucket::P1080);
        assert_eq!(Bucket::of(1080, 1920), Bucket::P1080);
        assert_eq!(Bucket::of(1921, 1080), Bucket::P1440);
        assert_eq!(Bucket::of(1920, 1089), Bucket::P1440);
        assert_eq!(Bucket::of(2560, 1440), Bucket::P1440);
        assert_eq!(Bucket::of(3840, 2160), Bucket::P2160);
        assert_eq!(Bucket::of(4096, 2160), Bucket::Larger);
        assert_eq!(Bucket::of(u32::MAX, 0), Bucket::Larger);
        for b in Bucket::ALL {
            assert_eq!(Bucket::parse(b.name()), Some(b));
            assert_eq!(serde_json::to_string(&b).unwrap(), format!("\"{}\"", b.name()));
            assert_eq!(serde_json::from_str::<Bucket>(&format!("\"{}\"", b.name())).unwrap(), b);
        }
        assert_eq!(Bucket::parse("batch-8"), None);
        assert!(serde_json::from_str::<Bucket>("\"batch-8\"").is_err());
        assert_eq!(Bucket::default(), Bucket::One);
    }

    /// Whisper's batch buckets round-trip as `batch<n>` for 1 … 8 only.
    #[test]
    fn batch_buckets_round_trip() {
        for n in 1..=8u8 {
            let b = Bucket::batch(n).unwrap();
            assert_eq!(b.name(), format!("batch{n}"));
            assert_eq!(Bucket::parse(b.name()), Some(b));
            assert_eq!(serde_json::from_str::<Bucket>(&format!("\"batch{n}\"")).unwrap(), b);
        }
        assert_eq!(Bucket::batch(0), None);
        assert_eq!(Bucket::batch(9), None);
        assert_eq!(Bucket::parse("batch9"), None);
        assert_eq!(Bucket::parse("batch"), None);
    }

    /// 3 GB free (2.5 GB after the reserve) and a measured 1 GB peak at 4: 4 (8
    /// isn't measured, so isn't tried); a size below a measured one is estimated from it.
    #[test]
    fn whisper_batches_fit_the_room() {
        let peaks = |table: Vec<(u8, u64)>| move |n: u8| table.iter().find(|(m, _)| *m == n).map(|(_, p)| *p);
        assert_eq!(batch_size(Some(5 * GIB / 2), peaks(vec![(4, GIB)]), true), 4);
        assert_eq!(batch_size(Some(5 * GIB / 2), peaks(vec![(8, 2 * GIB), (4, GIB)]), true), 8);
        assert_eq!(batch_size(Some(5 * GIB / 2), peaks(vec![(8, 4 * GIB)]), true), 4, "4 estimated at 2 GB");
        assert_eq!(batch_size(Some(GIB / 4), peaks(vec![(8, 4 * GIB)]), true), 1, "nothing fits: one at a time");
        assert_eq!(batch_size(None, peaks(vec![(2, GIB)]), true), 2);
        assert_eq!(batch_size(Some(GIB), peaks(vec![]), true), 8, "no measurement: 8 on CUDA");
        assert_eq!(batch_size(Some(100 * GIB), peaks(vec![(8, GIB)]), false), 1, "the CPU decodes one at a time");
    }

    #[test]
    fn a_low_is_the_deepest_dip_below_the_start() {
        let mut l = Low::new(10 * GIB);
        assert_eq!(l.peak(), 0);
        l.note(7 * GIB);
        l.note(9 * GIB);
        assert_eq!(l.peak(), 3 * GIB);
        l.note(11 * GIB);
        assert_eq!(l.peak(), 3 * GIB, "more free than before is no peak");
    }

    /// A probe that dips while the job runs reports that dip, though the memory came
    /// back before the end.
    #[test]
    fn a_dip_during_a_run_is_the_peak() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let used = Arc::new(AtomicU64::new(GIB));
        // How many times the sampler read the dip, so the test lets it end only once the
        // sampler has seen it (a fixed 100 ms dip was missed when the machine was loaded).
        let seen = Arc::new(AtomicU64::new(0));
        let (u, n) = (used.clone(), seen.clone());
        let probe: Probe = Arc::new(move || {
            let now = u.load(Ordering::SeqCst);
            if now > 5 * GIB {
                n.fetch_add(1, Ordering::SeqCst);
            }
            Some(Vram { total: 16 * GIB, free: (16 * GIB).saturating_sub(now) })
        });
        let s = PeakSampler::start(probe, Duration::from_millis(2)).unwrap();
        assert!(s.sampling());
        assert_eq!(s.before(), 15 * GIB);
        used.store(6 * GIB, Ordering::SeqCst);
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while seen.load(Ordering::SeqCst) < 1 {
            assert!(std::time::Instant::now() < deadline, "the sampler never read the dip");
            std::thread::sleep(Duration::from_millis(2));
        }
        used.store(GIB, Ordering::SeqCst);
        let low = s.finish();
        assert_eq!(low.peak(), 5 * GIB, "{low:?}");
    }

    /// No GPU (a probe that reads nothing): no sampler, no thread.
    #[test]
    fn without_a_gpu_nothing_samples() {
        let probe: Probe = Arc::new(|| None);
        assert!(PeakSampler::start(probe, SAMPLE_EVERY).is_none());
    }

    #[test]
    fn estimates_cover_the_weights() {
        assert!(estimate(ModelKind::Onnx, 100 * MIB) >= 200 * MIB);
        assert!(estimate(ModelKind::Safetensors, 4000 * MIB) >= 5000 * MIB);
        assert_eq!(estimate(ModelKind::Onnx, u64::MAX), u64::MAX);
    }

    const RESERVE: u64 = 2 * GIB;

    /// Three warm runs of 100 ms make the average.
    fn warmed() -> SpillWatch {
        let mut w = SpillWatch::default();
        for _ in 0..3 {
            assert_eq!(w.note("depth", Bucket::P1080, 100, false, 8 * GIB, RESERVE), None);
        }
        w
    }

    /// A run 6× the average while the free memory was under the reserve is a spill.
    #[test]
    fn a_slow_run_under_the_reserve_is_a_spill() {
        let mut w = warmed();
        let line = w.note("depth", Bucket::P1080, 600, false, GIB, RESERVE).expect("a spill");
        assert_eq!(line, "GPU memory is overcommitted: depth ran 6.0× slower");
        assert_eq!(w.spill(), Some(line.as_str()));
        assert_eq!(w.average("depth", Bucket::P1080), Some((100.0, 3)), "a spill doesn't move the average");
    }

    /// The same slow run with free memory above the reserve is just a slow run;
    /// too few runs to judge: none either.
    #[test]
    fn a_slow_run_with_memory_free_is_no_spill() {
        let mut w = warmed();
        assert_eq!(w.note("depth", Bucket::P1080, 600, false, 8 * GIB, RESERVE), None);
        assert_eq!(w.spill(), None);
        let mut fresh = SpillWatch::default();
        fresh.note("depth", Bucket::P1080, 100, false, GIB, RESERVE);
        fresh.note("depth", Bucket::P1080, 100, false, GIB, RESERVE);
        assert_eq!(fresh.note("depth", Bucket::P1080, 900, false, GIB, RESERVE), None);
    }

    /// The first run at a new size (it picks the convolution algorithms) neither
    /// counts as a spill nor moves the average.
    #[test]
    fn a_first_run_at_a_size_is_no_spill() {
        let mut w = warmed();
        assert_eq!(w.note("depth", Bucket::P1080, 5_000, true, 0, RESERVE), None);
        assert_eq!(w.spill(), None);
        assert_eq!(w.average("depth", Bucket::P1080), Some((100.0, 3)));
        // Another bucket of the same model has an average of its own.
        assert_eq!(w.note("depth", Bucket::P2160, 600, false, 0, RESERVE), None);
    }

    /// Ten normal runs after a spill clear the warning; nine don't, and a first run
    /// at a size isn't a normal run.
    #[test]
    fn ten_normal_runs_clear_the_spill() {
        let mut w = warmed();
        assert!(w.note("depth", Bucket::P1080, 700, false, 0, RESERVE).is_some());
        for _ in 0..9 {
            assert_eq!(w.note("rife", Bucket::P1080, 30, false, 8 * GIB, RESERVE), None);
        }
        assert!(w.spill().is_some(), "nine normal runs: still set");
        w.note("rife", Bucket::P2160, 30, true, 8 * GIB, RESERVE);
        assert!(w.spill().is_some());
        w.note("depth", Bucket::P1080, 110, false, 8 * GIB, RESERVE);
        assert_eq!(w.spill(), None);
    }

    /// An editor spike of 3 GB with no model loaded raises the reserve while the
    /// editor is back down (by what it may want again plus the margin).
    #[test]
    fn an_editor_spike_raises_the_reserve_while_it_is_down() {
        let total = 16 * GIB;
        let budget = Budget::Permille(850);
        let base = budget.reserve(total);
        let t = Instant::now();
        let mut o = OthersTracker::default();
        assert_eq!(o.reserve(budget, total, t), (base, ReserveWhy::Budget(budget)), "nothing measured: the budget's");
        o.note(t, GIB / 2);
        o.note(t + Duration::from_secs(5), 3 * GIB + GIB / 2);
        o.note(t + Duration::from_secs(20), GIB / 2);
        let at = t + Duration::from_secs(30);
        assert_eq!(o.peak(at), Some(3 * GIB + GIB / 2));
        assert_eq!(o.now(), Some(GIB / 2));
        let (r, why) = o.reserve(budget, total, at);
        assert_eq!(r, 3 * GIB + MARGIN);
        assert_eq!(why, ReserveWhy::Others(3 * GIB + GIB / 2));
        assert!(r > base);
        assert_eq!(why.text(), "editor peak 3.8 GB");
        // While the editor uses it again, nothing extra is kept: the budget's reserve.
        o.note(at, 3 * GIB + GIB / 2);
        assert_eq!(o.reserve(budget, total, at).1, ReserveWhy::Budget(budget));
        assert_eq!(ReserveWhy::Budget(budget).text(), "budget 85 %");
        assert_eq!(ReserveWhy::Budget(Budget::Bytes(12_000_000_000)).text(), "budget 12.0 GB");
        // A 12 GB "spike" (a model measured too small) keeps at most half the card.
        o.note(at, 12 * GIB);
        o.note(at, 0);
        assert_eq!(o.reserve(budget, total, at).0, 8 * GIB);
    }

    /// Ten minutes after the spike the reserve falls back to the budget's; many
    /// falling samples stay bounded.
    #[test]
    fn the_editor_peak_falls_back_after_ten_minutes() {
        let total = 16 * GIB;
        let budget = Budget::Permille(850);
        let t = Instant::now();
        let mut o = OthersTracker::default();
        o.note(t, 3 * GIB);
        o.note(t + Duration::from_secs(60), GIB / 4);
        assert!(matches!(o.reserve(budget, total, t + Duration::from_secs(599)).1, ReserveWhy::Others(_)));
        let later = t + OTHERS_WINDOW + Duration::from_secs(1);
        assert_eq!(o.peak(later), Some(GIB / 4));
        assert_eq!(o.reserve(budget, total, later), (budget.reserve(total), ReserveWhy::Budget(budget)));
        o.expire(later + OTHERS_WINDOW);
        assert_eq!(o.now(), Some(GIB / 4), "the newest sample stays");
        let mut many = OthersTracker::default();
        for i in 0..(OTHERS_SAMPLES as u64 + 10) {
            many.note(t + Duration::from_millis(i), u64::MAX - i);
        }
        assert_eq!(many.peaks.len(), OTHERS_SAMPLES);
    }
}
