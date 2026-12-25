//! The hardware allowance: how much of this machine Hollistic and its AI models
//! may use (Settings ▸ Memory & CPU ▸ Hardware Allowance, `hardware.*`).
//!
//! - **Automatic** (the default) is what Hollistic always did: the RAM caches keep RAM Reserved
//!   for Other Applications free, the AI models size themselves from the card (the memory
//!   profile), and nothing limits the GPU's or the CPU's share. Nothing is sent, capped or paced.
//! - **Small / Medium / Large** take a share of the detected hardware ([`Preset::shares`]): RAM,
//!   VRAM, GPU % and CPU %. The OS always keeps 4 GB of RAM. Large sets no VRAM limit: the AI
//!   models and the editor size themselves from the card as under Automatic (a VRAM limit covers
//!   the editor's share too, so a 90 % one gave the AI less than Automatic does).
//! - **Custom**: the four values as typed, clamped to the machine. Choosing it starts from the
//!   values the previous preset resolved to ([`apply`]).
//!
//! What each limit does ([`Allowance`]):
//! - **RAM**: the three RAM caches together take at most [`CACHE_SHARE`] of it
//!   ([`crate::prefs::Prefs::cache_budgets`]; the configured budgets are never rewritten), and an
//!   ML worker without CUDA plans with what the caches and the app leave.
//! - **VRAM**: Hollistic's whole use of the card. The editor's GPU budgets (layer uploads, the
//!   texture pool, the viewer's GPU frames) shrink to fit a quarter of it, and the AI models get
//!   the rest (the worker's budget is never raised, only capped). The whole card (or Custom's 0)
//!   is no limit at all ([`Allowance::vram_limited`]).
//! - **GPU %**: a duty cycle, not a hardware limit (Windows has no per-process GPU cap an app can
//!   set): after a request that kept the GPU busy for `t`, the ML worker rests `t × (100 − p) / p`
//!   before the next one; the editor's background work (Cache Frames When Idle, the Flow Retime
//!   drawings and motion analyses) rests the same way.
//! - **CPU %**: the preview render threads (`ceil(cores × p)`, live) and the ML worker's CPU
//!   threads (new model sessions at once, its thread pools from its next start).
//!
//! The facts ([`HardwareFacts`]) come from the measurements Hollistic already makes: system RAM
//! (`sysinfo`), the editor's adapter, and the card the ML worker measured (its `hello`, or the
//! cost table it keeps between sessions, `ml-costs.json`).

use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

use effectcraft_ml_protocol::allowance::duty_rest;
use effectcraft_render::ai::WorkerAllowance;
use serde_json::{Value, json};

use crate::Session;
use crate::prefs::Hardware;

const GIB: u64 = 1 << 30;

/// Settings ▸ Memory & CPU ▸ Load Preset: (label, `hardware.preset` value).
pub const PRESETS: &[(&str, &str)] = &[("Automatic", "automatic"), ("Small", "small"), ("Medium", "medium"), ("Large", "large"), ("Custom", "custom")];

/// AI Engine ▸ System ▸ AI jobs GPU: (label, `hardware.aiJobsGpu` value).
pub const AI_JOBS_GPU: &[(&str, &str)] = &[("Automatic", "auto"), ("Primary only", "primary"), ("A named card", "card")];

/// AI jobs GPU as [`apply`] hands it to the worker host (which reads it per job).
pub fn ai_jobs_gpu_of(h: &Hardware) -> effectcraft_render::ai::AiJobsGpu {
    effectcraft_render::ai::AiJobsGpu { mode: h.ai_jobs_gpu.clone(), name: h.ai_jobs_gpu_name.clone(), bus: h.ai_jobs_gpu_bus.clone() }
}

/// The RAM a preset always leaves to the operating system.
pub const OS_KEEPS: u64 = 4 * GIB;
/// The RAM Custom always leaves to the operating system.
pub const CUSTOM_OS_KEEPS: u64 = 2 * GIB;
/// The least RAM allowance.
pub const MIN_RAM: u64 = GIB;
/// The least VRAM allowance Custom takes.
pub const MIN_VRAM: u64 = GIB / 2;
/// The share of the RAM allowance the editor's three RAM caches may take together (the rest is
/// the app itself, its decoders and the AI worker).
pub const CACHE_SHARE: u64 = 60;
/// The RAM the app itself is taken to need besides its caches.
pub const APP_RAM: u64 = GIB;
/// The share of the VRAM allowance the editor's GPU budgets may take (the rest is the AI's).
pub const EDITOR_VRAM_SHARE: u64 = 25;
/// Under Automatic, a card smaller than this ([`Allowance::editor_vram_permille`])
/// scales the editor's GPU budgets to its size against [`FULL_CARD`]. 11.5 GiB, not
/// 12: a card reports ~100 MiB under its size (the 5060 Ti's 16 GB: 15.9 GiB), so a 12 GB card
/// (an RTX 3060) reads 11.9 GiB and isn't small; an 11 GB card (10.9 GiB) is.
pub const SMALL_CARD: u64 = 23 * GIB / 2;
/// The card the editor's GPU budgets were sized on (16 GB).
pub const FULL_CARD: u64 = 16 * GIB;
/// The longest stretch Cache Frames When Idle queues frames before it lets
/// them finish and rests (seconds; below 100 % GPU). It keeps frames in flight all the time, so
/// without it the stretch lasted the whole work area and it never rested.
pub const IDLE_SLICE: f64 = 1.0;
/// A background task's rest is taken in steps this long (a cancel, or a
/// raised share, ends it).
const REST_STEP: Duration = Duration::from_millis(100);

/// A load preset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Preset {
    #[default]
    Automatic,
    Small,
    Medium,
    Large,
    Custom,
}

impl Preset {
    /// `hardware.preset`'s value (anything unknown: Automatic).
    pub fn parse(id: &str) -> Preset {
        match id.trim() {
            "small" => Preset::Small,
            "medium" => Preset::Medium,
            "large" => Preset::Large,
            "custom" => Preset::Custom,
            _ => Preset::Automatic,
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Preset::Automatic => "automatic",
            Preset::Small => "small",
            Preset::Medium => "medium",
            Preset::Large => "large",
            Preset::Custom => "custom",
        }
    }

    /// The English label (the Settings page's choice).
    pub fn label(self) -> &'static str {
        PRESETS.iter().find(|(_, v)| *v == self.id()).map_or("Automatic", |(l, _)| *l)
    }

    /// A preset's shares in percent: RAM, VRAM, GPU, CPU (`None`: Automatic and Custom).
    pub fn shares(self) -> Option<[u64; 4]> {
        match self {
            Preset::Small => Some([40, 50, 50, 50]),
            Preset::Medium => Some([60, 75, 80, 75]),
            // 100 % VRAM: no VRAM limit (Large never gives the AI less
            // than Automatic).
            Preset::Large => Some([80, 100, 100, 100]),
            Preset::Automatic | Preset::Custom => None,
        }
    }
}

/// What the allowance is resolved from (see the module docs).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HardwareFacts {
    /// System RAM (bytes; `None` until measured).
    pub ram_total: Option<u64>,
    /// Logical CPU cores.
    pub cores: usize,
    /// The graphics card's name.
    pub gpu_name: Option<String>,
    /// The card's memory (bytes) as the ML worker measured it (`None`: not known yet).
    pub vram_total: Option<u64>,
    /// The ML worker runs on CUDA.
    pub cuda: bool,
    /// The editor's adapter is integrated graphics (its memory is system RAM).
    pub integrated: bool,
    /// The editor's compositor runs on another card than the ML worker's (two GPUs):
    /// its GPU budgets and the flow estimator's buffers then take nothing from the worker's card.
    /// `false` when either card is unknown or both are the same.
    pub editor_elsewhere: bool,
}

/// `31 GB` (whole GiB, rounded).
fn gb(bytes: u64) -> u64 {
    (bytes + GIB / 2) / GIB
}

/// Bytes as GB with one decimal (`11.9`).
pub fn gb1(bytes: u64) -> f64 {
    (bytes as f64 / GIB as f64 * 10.0).round() / 10.0
}

/// `percent` % of `x` (exact to the byte).
pub fn share(x: u64, percent: u64) -> u64 {
    u64::try_from(u128::from(x) * u128::from(percent) / 100).unwrap_or(x)
}

fn bytes_of_gb(gb: f64) -> u64 {
    if gb.is_finite() && gb > 0.0 { (gb * GIB as f64) as u64 } else { 0 }
}

impl HardwareFacts {
    /// "31 GB RAM · NVIDIA GeForce RTX 5060 Ti 16 GB (CUDA) · 16 cores".
    pub fn line(&self) -> String {
        let ram = match self.ram_total {
            Some(t) => format!("{} GB RAM", gb(t)),
            None => "RAM not measured yet".to_string(),
        };
        let gpu = match (&self.gpu_name, self.vram_total) {
            (Some(n), Some(v)) => format!("{n} {} GB{}", gb(v), if self.cuda { " (CUDA)" } else { "" }),
            (Some(n), None) if self.integrated => format!("{n} (integrated, shares system RAM)"),
            (Some(n), None) => n.clone(),
            (None, _) => "no graphics card found yet".to_string(),
        };
        let cores = if self.cores == 1 { "1 core".to_string() } else { format!("{} cores", self.cores) };
        format!("{ram} · {gpu} · {cores}")
    }

    pub fn to_json(&self) -> Value {
        json!({
            "ramTotal": self.ram_total, "cores": self.cores, "gpu": self.gpu_name, "vramTotal": self.vram_total,
            "cuda": self.cuda, "integrated": self.integrated, "line": self.line(),
        })
    }
}

/// The allowance resolved for a machine (see the module docs). Bytes; percentages 10-100.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Allowance {
    pub preset: Preset,
    /// The RAM Hollistic may use (`None`: system RAM not measured yet). Automatic: what RAM
    /// Reserved for Other Applications leaves.
    pub ram: Option<u64>,
    /// The video memory Hollistic may use, the editor's share included (`None`: the card's
    /// size isn't known yet). Automatic: the card.
    pub vram: Option<u64>,
    /// A preset's VRAM share in per mille while the card's size isn't known (the worker knows).
    pub vram_permille: Option<u32>,
    /// The VRAM allowance limits anything: `false` under Automatic, Large,
    /// and a Custom VRAM of the whole card (or 0), where the AI models and the editor size
    /// themselves from the card as under Automatic.
    pub vram_limited: bool,
    pub gpu_percent: u8,
    /// [`HardwareFacts::editor_elsewhere`]: the editor holds nothing on the worker's card.
    pub editor_elsewhere: bool,
    pub cpu_percent: u8,
}

/// The RAM allowance of `h` on a machine with `total` bytes (`None`: unknown RAM).
pub fn ram_allowance(h: &Hardware, reserved_gb: u32, total: Option<u64>) -> Option<u64> {
    let total = total.filter(|t| *t > 0)?;
    let automatic = total.saturating_sub(u64::from(reserved_gb) << 30);
    let preset = Preset::parse(&h.preset);
    Some(match preset {
        Preset::Automatic => automatic,
        Preset::Custom => {
            let typed = bytes_of_gb(h.ram_gb);
            let want = if typed > 0 { typed } else { automatic };
            want.min(total.saturating_sub(CUSTOM_OS_KEEPS)).max(MIN_RAM)
        }
        p => share(total, p.shares().map_or(100, |s| s[0])).min(total.saturating_sub(OS_KEEPS)).max(MIN_RAM),
    })
}

/// The most the editor's three RAM caches may hold together under `h` (`None`: Automatic, which
/// keeps today's rule, or RAM unknown).
pub fn cache_cap(h: &Hardware, reserved_gb: u32, total: Option<u64>) -> Option<u64> {
    if Preset::parse(&h.preset) == Preset::Automatic {
        return None;
    }
    ram_allowance(h, reserved_gb, total).map(|r| share(r, CACHE_SHARE))
}

/// Resolve the setting `h` on the machine `facts` (pure).
pub fn resolve(h: &Hardware, reserved_gb: u32, facts: &HardwareFacts) -> Allowance {
    let preset = Preset::parse(&h.preset);
    let ram = ram_allowance(h, reserved_gb, facts.ram_total);
    let card = facts.vram_total.filter(|v| *v > 0);
    let editor_elsewhere = facts.editor_elsewhere;
    let pct = |p: u32| u8::try_from(p.clamp(10, 100)).unwrap_or(100);
    match preset {
        Preset::Automatic => {
            Allowance { preset, ram, vram: card, vram_permille: None, vram_limited: false, gpu_percent: 100, cpu_percent: 100, editor_elsewhere }
        }
        Preset::Custom => {
            let typed = bytes_of_gb(h.vram_gb);
            // The whole card as the page shows it (one decimal) is no limit, as 0 is.
            let whole = typed == 0 || card.is_some_and(|c| gb1(typed) >= gb1(c));
            let vram = if whole { card } else { Some(card.map_or(typed, |c| typed.min(c)).max(MIN_VRAM)) };
            Allowance {
                preset,
                ram,
                vram,
                vram_permille: None,
                vram_limited: !whole,
                gpu_percent: pct(h.gpu_percent),
                cpu_percent: pct(h.cpu_percent),
                editor_elsewhere,
            }
        }
        p => {
            let [_, v, g, c] = p.shares().unwrap_or([100; 4]);
            let vram_limited = v < 100;
            let vram = card.map(|t| share(t, v));
            let vram_permille = (vram.is_none() && vram_limited).then(|| u32::try_from(v * 10).unwrap_or(1000));
            Allowance { preset, ram, vram, vram_permille, vram_limited, gpu_percent: pct(g as u32), cpu_percent: pct(c as u32), editor_elsewhere }
        }
    }
}

impl Allowance {
    pub fn is_automatic(&self) -> bool {
        self.preset == Preset::Automatic
    }

    /// The editor's GPU budgets within the VRAM allowance, per mille of their defaults
    /// (`defaults`: their sum; 1000 = today's).
    pub fn editor_vram_permille(&self, defaults: u64) -> u32 {
        // Automatic on a card under 12 GB ([`SMALL_CARD`]) the ML worker shares (its measured total):
        // the editor's budgets follow the card, vram / 16 GB (6 GB: 375 ‰).
        if self.is_automatic() {
            return match self.vram.filter(|v| *v > 0 && *v < SMALL_CARD && !self.editor_elsewhere) {
                Some(v) => u32::try_from(u128::from(v) * 1000 / u128::from(FULL_CARD)).unwrap_or(1000).clamp(1, 1000),
                None => 1000,
            };
        }
        let (true, Some(v)) = (self.vram_limited && !self.is_automatic(), self.vram) else { return 1000 };
        if defaults == 0 {
            return 1000;
        }
        let cap = share(v, EDITOR_VRAM_SHARE).min(defaults);
        u32::try_from(u128::from(cap) * 1000 / u128::from(defaults)).unwrap_or(1000).clamp(1, 1000)
    }

    /// Hollistic: whether the editor gives video memory to AI jobs on its card while they run
    /// (`effectcraft_render::ai::ai_gpu_job`): when it shares a card under [`SMALL_CARD`] with them
    /// (its size known from the worker, its cost table or the editor's own reading at startup), or
    /// a preset limits the VRAM. Never on a bigger card or when the editor draws on another card.
    pub fn editor_yields(&self) -> bool {
        !self.editor_elsewhere && (self.vram.is_some_and(|v| v > 0 && v < SMALL_CARD) || (self.vram_limited && !self.is_automatic()))
    }

    /// What the editor's GPU budgets come to (bytes) out of `defaults`.
    pub fn editor_vram(&self, defaults: u64) -> u64 {
        u64::try_from(u128::from(defaults) * u128::from(self.editor_vram_permille(defaults)) / 1000).unwrap_or(defaults)
    }

    /// What the editor's GPU budgets take of the worker's card: [`Allowance::editor_vram`],
    /// or nothing when the compositor runs on another card ([`HardwareFacts::editor_elsewhere`]).
    pub fn editor_on_card(&self, defaults: u64) -> u64 {
        if self.editor_elsewhere { 0 } else { self.editor_vram(defaults) }
    }

    /// The AI models' share of the VRAM allowance (bytes; `None`: not capped).
    pub fn ai_vram(&self, editor_defaults: u64) -> Option<u64> {
        if self.is_automatic() || !self.vram_limited {
            return None;
        }
        self.vram.map(|v| v.saturating_sub(self.editor_on_card(editor_defaults)))
    }

    /// The preview render threads on a machine with `cores` (Automatic and 100 %: today's 2-16).
    pub fn render_threads(&self, cores: usize) -> usize {
        if self.is_automatic() || self.cpu_percent >= 100 {
            return automatic_render_threads(cores);
        }
        threads(cores, self.cpu_percent).clamp(1, 16)
    }

    /// Whether [`Self::render_threads`] holds a whole core back for the UI and the
    /// audio feeder (Automatic and 100 % on a machine of 12 threads or fewer).
    pub fn render_reserved(&self, cores: usize) -> bool {
        (self.is_automatic() || self.cpu_percent >= 100) && render_reserve_now(cores.clamp(2, 16)) > 0
    }

    /// The ML worker's CPU threads (`None`: Automatic or 100 %, its defaults).
    pub fn worker_threads(&self, cores: usize) -> Option<u32> {
        (!self.is_automatic() && self.cpu_percent < 100).then(|| u32::try_from(threads(cores, self.cpu_percent)).unwrap_or(u32::MAX))
    }

    /// What the ML worker gets (Automatic: nothing). `editor_defaults`: the editor's GPU budgets
    /// at their defaults; `caches`: what the RAM caches take now.
    pub fn worker(&self, cores: usize, editor_defaults: u64, caches: u64) -> WorkerAllowance {
        if self.is_automatic() {
            return WorkerAllowance::default();
        }
        let editor = self.editor_on_card(editor_defaults);
        let limited = self.vram_limited;
        WorkerAllowance {
            vram: self.vram.filter(|_| limited),
            vram_permille: self.vram_permille.filter(|_| limited),
            editor_vram: (limited && (self.vram.is_some() || self.vram_permille.is_some())).then_some(editor),
            ram: self.ram.map(|r| r.saturating_sub(caches).saturating_sub(APP_RAM).max(MIN_RAM)),
            gpu_percent: (self.gpu_percent < 100).then_some(self.gpu_percent),
            cpu_threads: self.worker_threads(cores),
        }
    }

    /// [`Allowance::worker`] with `held` bytes on the GPU (the flow estimator's
    /// kept buffers, [`flow_kept`]) counted as the editor's video memory while they are held.
    pub fn worker_holding(&self, cores: usize, editor_defaults: u64, caches: u64, held: u64) -> WorkerAllowance {
        let mut w = self.worker(cores, editor_defaults, caches);
        if let Some(e) = w.editor_vram.as_mut().filter(|_| !self.editor_elsewhere) {
            *e = e.saturating_add(held);
        }
        w
    }

    /// "Medium — 19 GB RAM, 12 GB VRAM, GPU 80 %, CPU 75 %" (the AI Engine panel's line).
    pub fn summary(&self) -> String {
        if self.is_automatic() {
            return "Automatic — Hollistic sizes itself; no GPU or CPU limit".to_string();
        }
        let ram = self.ram.map_or_else(|| "RAM not measured".to_string(), |r| format!("{} GB RAM", gb1(r)));
        let vram = match (self.vram, self.vram_permille) {
            (Some(v), _) => format!("{} GB VRAM", gb1(v)),
            (None, Some(p)) => format!("{} % of VRAM", p / 10),
            (None, None) => "VRAM not limited".to_string(),
        };
        format!("{} — {ram}, {vram}, GPU {} %, CPU {} %", self.preset.label(), self.gpu_percent, self.cpu_percent)
    }

    /// `hardware.info`'s allowance and what it does on a machine with `cores`.
    pub fn to_json(&self, cores: usize, editor_defaults: u64) -> Value {
        json!({
            "preset": self.preset.id(),
            "ramGb": self.ram.map(gb1),
            "vramGb": self.vram.map(gb1),
            "vramPercent": self.vram_permille.map(|p| p / 10),
            "gpuPercent": self.gpu_percent,
            "cpuPercent": self.cpu_percent,
            "summary": self.summary(),
            "renderThreads": self.render_threads(cores),
            "aiThreads": self.worker_threads(cores),
            "aiVramGb": self.ai_vram(editor_defaults).map(gb1),
            "editorVramGb": (!self.is_automatic() && editor_defaults > 0).then(|| gb1(self.editor_vram(editor_defaults))),
        })
    }
}

/// `ceil(cores × percent / 100)`, at least 1.
/// The threads the preview frame pool gives up so playback keeps a whole core: the
/// logical threads of one physical core (`logical / physical`, rounded up) on a machine of 4 to 12
/// threads (a 6-core / 12-thread PC: 2 of 12); nothing on 16 threads (today's pools), below 4, or
/// when the physical count is unknown.
pub fn render_reserve(logical: usize, physical: Option<usize>) -> usize {
    if !(4..=12).contains(&logical) {
        return 0;
    }
    physical.filter(|p| *p > 0 && *p <= logical).map_or(0, |p| logical.div_ceil(p))
}

/// [`render_reserve`] with the physical cores read from the system (once, shared
/// with the ML worker's probe; asked only on a machine of 12 threads or fewer). Never
/// waits for the read (about a second of PowerShell, on the UI thread at launch): until it lands,
/// nothing ([`render_reserve_pending`]).
pub fn render_reserve_now(logical: usize) -> usize {
    if !(4..=12).contains(&logical) {
        return 0;
    }
    effectcraft_ml_protocol::emulate::physical_cores_if_read().map_or(0, |p| render_reserve(logical, p))
}

/// Whether [`render_reserve_now`] on `logical` threads still waits for the
/// physical-core read (the editor applies the reserve again when it lands); never on 16 threads.
pub fn render_reserve_pending(logical: usize) -> bool {
    (4..=12).contains(&logical) && effectcraft_ml_protocol::emulate::physical_cores_if_read().is_none()
}

/// Automatic's preview render threads on `cores` logical threads: today's 2-16,
/// less [`render_reserve_now`].
pub fn automatic_render_threads(cores: usize) -> usize {
    automatic_threads(cores, render_reserve_now(cores.clamp(2, 16)))
}

/// [`automatic_render_threads`] given the reserve (pure).
pub fn automatic_threads(cores: usize, reserve: usize) -> usize {
    cores.clamp(2, 16).saturating_sub(reserve).max(2)
}

fn threads(cores: usize, percent: u8) -> usize {
    (cores.max(1) * usize::from(percent)).div_ceil(100).max(1)
}

/// Custom starts from what `from` resolved to: its values written into `h`.
pub fn seed_custom(h: &mut Hardware, from: &Allowance) {
    if let Some(r) = from.ram {
        h.ram_gb = gb1(r);
    }
    // No VRAM limit stays none (0), not the card rounded to 0.1 GB.
    h.vram_gb = if from.vram_limited { from.vram.map_or(0.0, gb1) } else { 0.0 };
    h.gpu_percent = u32::from(from.gpu_percent);
    h.cpu_percent = u32::from(from.cpu_percent);
}

/// [`seed_custom`] for a switch to Custom: a value changed together with the
/// preset (`prefs.set` with `values`) differs from `last`, the setting before, and stays as set.
pub fn seed_custom_unless_set(h: &mut Hardware, from: &Allowance, last: &Hardware) {
    let set = h.clone();
    seed_custom(h, from);
    if set.ram_gb != last.ram_gb {
        h.ram_gb = set.ram_gb;
    }
    if set.vram_gb != last.vram_gb {
        h.vram_gb = set.vram_gb;
    }
    if set.gpu_percent != last.gpu_percent {
        h.gpu_percent = set.gpu_percent;
    }
    if set.cpu_percent != last.cpu_percent {
        h.cpu_percent = set.cpu_percent;
    }
}

/// The retired AI Memory setting (`memory.aiMemory`) becomes Custom once the card is known:
/// the AI models get 75 % (Conservative) or 125 % (Generous) of the AI budget Automatic gives (85 %
/// of the card), so the VRAM allowance is that plus the editor's share of it, never more than the
/// card (the whole card: no limit); RAM, GPU and CPU stay at Automatic's. Returns whether it
/// finished (it waits while the card isn't known; without CUDA there is no card to size).
pub fn finish_legacy(h: &mut Hardware, reserved_gb: u32, facts: &HardwareFacts, worker_answered: bool) -> bool {
    let k = match h.legacy_ai_memory.as_str() {
        "" => return false,
        "conservative" => 750,
        "generous" => 1250,
        _ => {
            h.legacy_ai_memory.clear();
            return true;
        }
    };
    let card = facts.vram_total.filter(|v| *v > 0 && facts.cuda);
    if card.is_none() && !worker_answered {
        return false;
    }
    let auto = resolve(&Hardware::default(), reserved_gb, facts);
    h.preset = Preset::Custom.id().into();
    // The AI's budget is what the setting meant: the VRAM allowance adds the
    // editor's quarter on top (a 75 % allowance left the AI 7.1 of the 10.2 GB Conservative gave).
    let vram = |c: u64| (c / 1000 * 850 / 1000 * k) * 100 / (100 - EDITOR_VRAM_SHARE);
    h.vram_gb = card.filter(|c| vram(*c) < *c).map_or(0.0, |c| gb1(vram(c)));
    h.ram_gb = auto.ram.map_or(0.0, gb1);
    h.gpu_percent = 100;
    h.cpu_percent = 100;
    h.legacy_ai_memory.clear();
    true
}

/// The editor's background work's GPU %, set by [`apply`] (100: no rests).
static BACKGROUND_GPU: AtomicU8 = AtomicU8::new(100);

/// The GPU % the editor's background work keeps to.
pub fn background_gpu_percent() -> u8 {
    BACKGROUND_GPU.load(Ordering::Relaxed)
}

/// How long background work rests after `busy` at `percent` ([`duty_rest`], at most 60 s as the
/// worker's). the 2 s cap kept any share under about 50 % from being kept
/// (a 1 s step at 10 % needs 9 s); the rests no longer block a cancel, so they need no cap of
/// their own.
pub fn background_rest(busy: Duration, percent: u8) -> Duration {
    duty_rest(busy, percent)
}

/// Rest after `busy` of work at the share `percent()` reads now, in short
/// steps (`sleep`; tests: a fake clock) until it is done, `stop()` says so (a cancel) or the share
/// was raised. Returns the time rested.
pub fn rest_in_steps(busy: Duration, percent: &dyn Fn() -> u8, stop: &dyn Fn() -> bool, sleep: &mut dyn FnMut(Duration)) -> Duration {
    let mut rested = Duration::ZERO;
    loop {
        let want = background_rest(busy, percent());
        let Some(left) = want.checked_sub(rested).filter(|d| !d.is_zero() && !stop()) else { return rested };
        let d = left.min(REST_STEP);
        sleep(d);
        rested += d;
    }
}

/// Paces a background job's steps (a Flow Retime analysis): [`Pacer::step`] after each unit of
/// work rests so the job's busy share stays near the allowance's GPU %.
pub struct Pacer {
    since: std::sync::Mutex<std::time::Instant>,
}

impl Default for Pacer {
    fn default() -> Pacer {
        Pacer { since: std::sync::Mutex::new(std::time::Instant::now()) }
    }
}

impl Pacer {
    /// The pacer of a task started with `wait` (`None`): a task run to the
    /// end on the caller's thread is foreground work, and resting there would freeze the caller
    /// (the UI thread for a script's command).
    pub fn for_task(wait: bool) -> Option<Pacer> {
        (!wait).then(Pacer::default)
    }

    /// A unit of work ended: rest for its share (nothing at 100 %) unless `cancelled()` says the
    /// task is cancelled.
    pub fn step(&self, cancelled: &dyn Fn() -> bool) {
        let mut since = self.since.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        rest_in_steps(since.elapsed(), &background_gpu_percent, cancelled, &mut std::thread::sleep);
        *since = std::time::Instant::now();
    }
}

/// Paces Cache Frames When Idle (the UI's clock, seconds): while its frames render it is busy;
/// when they are done it rests for its share before queuing more.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IdlePacer {
    busy_since: Option<f64>,
    rest_until: f64,
}

impl IdlePacer {
    /// Seconds left to rest at `now` (`None`: free to queue).
    pub fn resting(&self, now: f64) -> Option<f64> {
        (now < self.rest_until).then_some(self.rest_until - now)
    }

    /// Whether the idle cacher may queue more frames at `now` under
    /// `percent`: not while it rests, nor once a busy stretch lasted [`IDLE_SLICE`] (its frames
    /// in flight finish, then it rests). 100 % always may.
    pub fn may_queue(&self, now: f64, percent: u8) -> bool {
        percent >= 100 || (self.resting(now).is_none() && self.busy_since.is_none_or(|s| now - s < IDLE_SLICE))
    }

    /// At `now` the idle cacher has frames in flight (`busy`) or not, at `percent`.
    pub fn note(&mut self, now: f64, busy: bool, percent: u8) {
        if busy {
            self.busy_since.get_or_insert(now);
        } else if let Some(start) = self.busy_since.take() {
            let rest = background_rest(Duration::from_secs_f64((now - start).max(0.0)), percent);
            self.rest_until = now + rest.as_secs_f64();
        }
    }
}

/// The session's view (see [`apply`]).
#[derive(Clone, Debug, Default)]
pub struct HardwareState {
    /// The allowance last applied (`None`: not yet).
    pub allowance: Option<Allowance>,
    /// The facts it was resolved from.
    pub facts: HardwareFacts,
    /// The card the ML worker's cost table remembers (`gpu`, `vramTotal`), read once.
    remembered: Option<Option<(String, u64)>>,
    /// The setting as last applied (what a switch to Custom compares with).
    setting: Option<Hardware>,
    /// A frontend started the memory readings ([`crate::Session::start_memory_reading`]).
    pub(crate) memory_started: bool,
    /// The machine is known to have less than [`SMALL_RAM`] ([`starts_cautious`]):
    /// until the first reading lands the frame budget is [`CAUTIOUS_LIMIT`].
    pub(crate) cautious: bool,
    /// The machine's RAM the settings store remembers ([`MACHINE_RAM_ENTRY`]).
    pub(crate) ram_remembered: Option<u64>,
}

impl HardwareState {
    /// The allowance in effect (Automatic until applied).
    pub fn current(&self) -> Allowance {
        self.allowance.unwrap_or_default()
    }
}

/// The card in the ML worker's cost table (`%LOCALAPPDATA%\Hollistic\ml-costs.json`, a portable
/// copy's `HollisticData\ml-costs.json`, or `EFFECTCRAFT_ML_COSTS`): measured by the worker in an
/// earlier session. `config_dir`: the settings folder.
fn remembered_card(config_dir: Option<&std::path::Path>) -> Option<(String, u64)> {
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(std::path::Path::to_path_buf));
    let path = costs_table_path(|k| std::env::var_os(k), config_dir, exe_dir.as_deref())?;
    parse_remembered_card(&std::fs::read_to_string(path).ok()?, &effectcraft_ml_protocol::emulate::Emulation::active())
}

/// Hollistic: where the ML worker keeps its cost table, as [`remembered_card`] reads it:
/// `EFFECTCRAFT_ML_COSTS` (not `-`), else a portable copy's `HollisticData\ml-costs.json` (the
/// worker is told so, `effectcraft_aibridge`'s `Runtime::costs_file`), else
/// `%LOCALAPPDATA%\Hollistic\ml-costs.json`. The real card's table: an emulated card's is never read.
pub fn costs_table_path(
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
    config_dir: Option<&std::path::Path>,
    exe_dir: Option<&std::path::Path>,
) -> Option<std::path::PathBuf> {
    if let Some(v) = env("EFFECTCRAFT_ML_COSTS").filter(|v| !v.is_empty() && v != "-") {
        return Some(std::path::PathBuf::from(v));
    }
    if let Some(p) = config_dir.and_then(|c| effectcraft_components::folders::portable_costs_file(c, exe_dir, false)) {
        return Some(p);
    }
    Some(std::path::PathBuf::from(env("LOCALAPPDATA").filter(|v| !v.is_empty())?).join("Hollistic").join("ml-costs.json"))
}

/// The card in a cost table's text ([`remembered_card`]), its total as
/// `EFFECTCRAFT_EMULATE` reports it (before the first `hello` the editor sees the emulated card
/// too; unchanged when nothing is emulated).
pub fn parse_remembered_card(text: &str, e: &effectcraft_ml_protocol::emulate::Emulation) -> Option<(String, u64)> {
    let v: Value = serde_json::from_str(text).ok()?;
    let key = v.get("key")?;
    let total = key.get("vramTotal")?.as_u64().filter(|t| *t > 0)?;
    Some((key.get("gpu")?.as_str()?.to_string(), e.vram(effectcraft_ml_protocol::Vram { total, free: total }).total))
}

/// The facts of this session's machine.
pub fn facts(s: &mut Session) -> HardwareFacts {
    // Only a frontend with a settings store reads the worker's file (never a test or a headless
    // session: their facts don't depend on the machine's history).
    if s.hardware.remembered.is_none() {
        let read = s.config.is_some() && !cfg!(test) && !cfg!(target_arch = "wasm32");
        s.hardware.remembered = Some(if read { remembered_card(s.config.as_ref().and_then(|c| c.dir()).as_deref()) } else { None });
    }
    let remembered = s.hardware.remembered.clone().flatten();
    let device = effectcraft_render::ai::ai_device();
    let window = s.window_adapter.as_deref().map(|a| a.split(" (").next().unwrap_or(a).trim().to_string()).filter(|n| !n.is_empty());
    let editor_card = window.clone();
    // Hollistic: the editor's own card as its compositor read it at startup (the NVIDIA driver or
    // the registry), as `EFFECTCRAFT_EMULATE` reports it: until the worker says otherwise, the
    // budgets follow it, so a 6 GB card's are right from the first frame.
    let own = effectcraft_render::ai::editor_card()
        .map(|c| effectcraft_ml_protocol::emulate::Emulation::active().vram(effectcraft_ml_protocol::Vram { total: c.vram_total, free: c.vram_total }).total)
        .filter(|t| *t > 0);
    let (gpu_name, cuda, vram_total) = card_facts(device.as_ref(), remembered.as_ref(), window, own);
    // Two cards: the editor's compositor (eframe's adapter) and the worker's CUDA device.
    let editor_elsewhere = cuda && is_elsewhere(editor_card.as_deref(), gpu_name.as_deref());
    if let (true, Some(w), Some(c)) = (cuda, &editor_card, &gpu_name)
        && !LOGGED_CARDS.swap(true, Ordering::Relaxed)
    {
        let note = if editor_elsewhere { " (two cards: the editor's budgets don't count on the worker's)" } else { "" };
        log::info!("hardware: the editor draws on {w}, the ML worker runs on {c}{note}");
    }
    HardwareFacts {
        ram_total: s.sys_memory.map(|m| m.total).filter(|t| *t > 0),
        cores: crate::sysinfo::cpu_cores(),
        gpu_name,
        vram_total,
        cuda,
        integrated: effectcraft_render::ai::gpu_shared() || s.window_adapter.as_deref().is_some_and(|a| a.contains("IntegratedGpu")),
        editor_elsewhere,
    }
}

/// Hollistic: the card's name, whether the ML worker runs on CUDA and its memory, from the worker's
/// `hello` (`device`), else its cost table (`remembered`), else the editor's adapter (`window`)
/// with the memory its compositor read at startup (`own`). A worker on the CPU leaves the memory
/// unknown, as before. Pure ([`facts`]).
pub fn card_facts(
    device: Option<&effectcraft_render::ai::AiDevice>,
    remembered: Option<&(String, u64)>,
    window: Option<String>,
    own: Option<u64>,
) -> (Option<String>, bool, Option<u64>) {
    match (device, remembered) {
        (Some(d), _) if d.cuda => (d.gpu.clone(), true, d.vram_total),
        (Some(d), _) => (window, false, d.vram_total.filter(|_| d.cuda)),
        (None, Some((gpu, total))) => match gpu.strip_prefix("cuda:") {
            Some(name) => (Some(name.to_string()), true, Some(*total)),
            None => (window, false, own),
        },
        (None, None) => (window, false, own),
    }
}

/// [`facts`] logged the editor's and the worker's cards once.
static LOGGED_CARDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The editor's adapter (`window`) and the ML worker's CUDA card (`worker`) are two
/// different cards: both known, and neither name contains the other (case-insensitive). Unknown
/// is not "elsewhere": the editor's budgets count on the worker's card, as before.
pub fn is_elsewhere(window: Option<&str>, worker: Option<&str>) -> bool {
    let norm = |s: Option<&str>| s.map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty());
    match (norm(window), norm(worker)) {
        (Some(w), Some(c)) => !(w.contains(&c) || c.contains(&w)),
        _ => false,
    }
}

/// Resolve and apply the allowance: Custom chosen just now starts from the previous preset's
/// values, the retired AI Memory setting finishes its move, and the ML worker host and the
/// editor's background work get what they keep to. Returns whether the allowance or the facts
/// changed (frontends then apply their part: render threads, the editor's GPU budgets).
pub fn apply(s: &mut Session) -> bool {
    effectcraft_render::ai::set_ai_jobs_gpu(Some(ai_jobs_gpu_of(&s.prefs.hardware)));
    let facts = facts(s);
    let reserved = s.prefs.memory.ram_reserved_gb;
    let chosen = Preset::parse(&s.prefs.hardware.preset);
    if chosen == Preset::Custom
        && let Some(before) = s.hardware.allowance.filter(|a| a.preset != Preset::Custom)
        && s.prefs.hardware.legacy_ai_memory.is_empty()
    {
        let last = s.hardware.setting.clone().unwrap_or_default();
        seed_custom_unless_set(&mut s.prefs.hardware, &before, &last);
    }
    let answered = effectcraft_render::ai::ai_device().is_some();
    finish_legacy(&mut s.prefs.hardware, reserved, &facts, answered);
    // While the old setting waits for the card, the worker keeps following it.
    let legacy = s.prefs.hardware.legacy_ai_memory.clone();
    effectcraft_render::ai::set_ai_memory(if legacy.is_empty() { "automatic" } else { &legacy });
    let a = resolve(&s.prefs.hardware, reserved, &facts);
    let b = s.prefs.cache_budgets(s.sys_memory);
    let caches = (b.layer + b.media + b.preview) as u64;
    let worker = a.worker_holding(facts.cores, effectcraft_render::ai::editor_vram(), caches, flow_kept());
    let changed = s.hardware.allowance != Some(a) || s.hardware.facts != facts || effectcraft_render::ai::worker_allowance() != worker;
    effectcraft_render::ai::set_worker_allowance(worker);
    // A new VRAM limit frees the flow estimator's kept GPU buffers.
    if s.hardware.allowance.is_some_and(|before| (before.vram, before.vram_permille) != (a.vram, a.vram_permille)) {
        effectcraft_effects::flow_lib::release();
    }
    BACKGROUND_GPU.store(a.gpu_percent, Ordering::Relaxed);
    s.hardware.allowance = Some(a);
    s.hardware.facts = facts;
    s.hardware.setting = Some(s.prefs.hardware.clone());
    changed
}

/// The flow estimator's kept GPU buffers ([`effectcraft_effects::flow_lib::held_bytes`],
/// the pool, the last pyramids and the resident pairs: ≈ 0.5-0.9 GB at 1080p while held), rounded
/// up to [`FLOW_KEPT_STEP`] so the readings between pairs don't move the allowance.
pub fn flow_kept() -> u64 {
    effectcraft_effects::flow_lib::held_bytes().div_ceil(FLOW_KEPT_STEP).saturating_mul(FLOW_KEPT_STEP)
}

/// See [`flow_kept`].
pub const FLOW_KEPT_STEP: u64 = 256 << 20;

/// `hardware.info`: the facts, the setting, the resolved allowance and what it does.
pub fn info(s: &mut Session) -> Value {
    apply(s);
    let a = s.hardware.current();
    let f = &s.hardware.facts;
    json!({
        "facts": f.to_json(),
        "setting": serde_json::to_value(&s.prefs.hardware).unwrap_or_default(),
        "allowance": a.to_json(f.cores, effectcraft_render::ai::editor_vram()),
        "cacheCapGb": cache_cap(&s.prefs.hardware, s.prefs.memory.ram_reserved_gb, f.ram_total).map(gb1),
    })
}

/// The commit (RAM plus page file) a frame budget always leaves to the system,
/// the other programs and the app's own growth between readings.
pub const FRAME_HEADROOM: u64 = 4 * GIB;

/// The frame budget between the launch and the first memory reading
/// ([`crate::Session::start_memory_reading`]): an 8 GB machine no longer starts at
/// [`effectcraft_render::frame_budget::DEFAULT_LIMIT`]'s 8 GiB. Only on a machine known
/// to be small ([`starts_cautious`]); a big card keeps the default until its reading.
pub const CAUTIOUS_LIMIT: u64 = 2 * GIB;

/// The settings store's entry holding the machine's RAM from the last
/// reading (`{"ramTotal": bytes}`), so the next launch knows the machine before its first reading.
pub const MACHINE_RAM_ENTRY: &str = "machine-ram.json";

/// Whether the launch starts at [`CAUTIOUS_LIMIT`]: only on a machine known
/// to have less than [`SMALL_RAM`] (`emulated`: `EFFECTCRAFT_EMULATE`'s RAM; `remembered`: the last
/// session's reading). Unknown (the first launch) or bigger keeps today's
/// [`effectcraft_render::frame_budget::DEFAULT_LIMIT`] until the reading: the default 20 GB
/// budget never drops to 2 GiB for the seconds a launch, a `--control` script or an export started
/// then would size itself on. Pure.
pub fn starts_cautious(emulated: Option<u64>, remembered: Option<u64>) -> bool {
    emulated.or(remembered).is_some_and(|t| t > 0 && t < SMALL_RAM)
}

/// The machine's RAM in the settings store ([`MACHINE_RAM_ENTRY`]).
pub fn remembered_ram(config: Option<&dyn crate::config::ConfigStore>) -> Option<u64> {
    let v: Value = serde_json::from_str(&config?.read(MACHINE_RAM_ENTRY)?).ok()?;
    v.get("ramTotal")?.as_u64().filter(|t| *t > 0)
}

/// Remember the machine's RAM from the session's reading for the next launch
/// (only a session that started its readings, once per change; never an emulated reading).
pub fn remember_machine_ram(s: &mut Session) {
    let Some(total) = s.sys_memory.map(|m| m.total).filter(|t| *t > 0) else { return };
    if !s.hardware.memory_started || s.hardware.ram_remembered == Some(total) || effectcraft_ml_protocol::emulate::Emulation::active().ram.is_some() {
        return;
    }
    s.hardware.ram_remembered = Some(total);
    if let Some(c) = &s.config
        && let Err(e) = c.write(MACHINE_RAM_ENTRY, &json!({ "ramTotal": total }).to_string())
    {
        log::warn!("hardware: the machine's RAM isn't remembered ({e})");
    }
}

/// The in-flight frame budget ([`effectcraft_render::frame_budget`]): what the
/// RAM allowance leaves after the RAM caches' budgets (`caches`: preview frames, layers,
/// media), and no more than the free commit plus the frames' bytes already in it (`admitted`)
/// less [`FRAME_HEADROOM`]: commit is what aborts (an allocation past it fails). At least one
/// 8K frame (each consumer renders one past the budget anyway); the default limit when neither
/// is known. Pure.
pub fn frame_budget_for(free_commit: Option<u64>, allowance_ram: Option<u64>, caches: u64, admitted: u64) -> u64 {
    frame_budget_on(free_commit, allowance_ram, caches, admitted, None)
}

/// Below this much RAM the frame budget's floor is the largest frame admitted, not
/// an 8K frame, and the free physical RAM bounds it too ([`frame_budget_on`]).
pub const SMALL_RAM: u64 = 24 * GIB;

/// The physical RAM a frame budget leaves free below [`SMALL_RAM`].
pub const PHYSICAL_HEADROOM: u64 = 3 * GIB / 2;

/// The machine's RAM as [`frame_budget_on`] takes it, from the memory reading the
/// free commit came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RamReading {
    /// Physical RAM (bytes).
    pub total: u64,
    /// Free physical RAM (bytes; `None`: unknown).
    pub free_physical: Option<u64>,
    /// The largest frame admitted so far (bytes; 0: none yet,
    /// [`effectcraft_render::frame_budget::FrameBudget::largest`]).
    pub largest_frame: u64,
}

/// [`frame_budget_for`] on a machine with `ram` (`None`: unknown, as before). Below
/// [`SMALL_RAM`] the limit is also at most the free physical RAM plus `admitted` less
/// [`PHYSICAL_HEADROOM`] (frames past it page), and its floor is the largest frame admitted (at
/// least a 1080p one) instead of an 8K frame: on 8 GB the 8K floor alone let the preview and an
/// export each render one past 1.6 GB. 24 GB and up: exactly [`frame_budget_for`]'s numbers. Pure.
pub fn frame_budget_on(free_commit: Option<u64>, allowance_ram: Option<u64>, caches: u64, admitted: u64, ram: Option<RamReading>) -> u64 {
    use effectcraft_render::frame_budget::{DEFAULT_LIMIT, eight_k_frame, frame_bytes};
    let allowance = allowance_ram.filter(|r| *r > 0).map(|r| r.saturating_sub(caches));
    let commit = free_commit.filter(|c| *c > 0).map(|c| c.saturating_add(admitted).saturating_sub(FRAME_HEADROOM));
    let limit = match (allowance, commit) {
        (Some(r), Some(c)) => r.min(c),
        (r, c) => r.or(c).unwrap_or(DEFAULT_LIMIT),
    };
    match ram.filter(|r| r.total > 0 && r.total < SMALL_RAM) {
        Some(r) => {
            let physical = r.free_physical.filter(|f| *f > 0).map(|f| f.saturating_add(admitted).saturating_sub(PHYSICAL_HEADROOM));
            physical.map_or(limit, |p| limit.min(p)).max(r.largest_frame.max(frame_bytes(1920, 1080, 1.0)))
        }
        None => limit.max(eight_k_frame()),
    }
}

/// A free-commit reading and the frame bytes the ledger had admitted when it
/// was taken: those frames' memory is already out of `free`, so they, and not the frames
/// admitted when the budget is next set (up to 30 s later), are what goes back into the budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitReading {
    /// Free commit (bytes).
    pub free: u64,
    /// The ledger's admitted bytes at the reading.
    pub admitted: u64,
}

impl CommitReading {
    /// The free commit in a memory reading's output (`cim`, [`parse_free_commit`]) with what
    /// `ledger` admits now; `None` when the reading has none.
    pub fn take(cim: &str, ledger: &effectcraft_render::frame_budget::FrameBudget) -> Option<CommitReading> {
        Some(CommitReading { free: parse_free_commit(cim)?, admitted: ledger.admitted() })
    }
}

/// The last memory reading's free commit (`None`: unknown). With the
/// bytes admitted at that reading ([`CommitReading`]).
static FREE_COMMIT: std::sync::Mutex<Option<CommitReading>> = std::sync::Mutex::new(None);

/// The free commit (`FreeVirtualMemory`, KB) from the memory reading's output,
/// the third number of `sysinfo`'s Windows CIM query (`total free-physical free-virtual`).
pub fn parse_free_commit(cim: &str) -> Option<u64> {
    cim.split_whitespace().nth(2)?.parse::<u64>().ok().filter(|kb| *kb > 0).map(|kb| kb.saturating_mul(1024))
}

/// Record the free commit from a memory reading's output ([`parse_free_commit`];
/// unknown when it has none).
pub fn note_free_commit(cim: &str) {
    let reading = CommitReading::take(cim, effectcraft_render::frame_budget::global());
    *FREE_COMMIT.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = reading;
}

/// Set `ledger`'s limit from `reading` ([`frame_budget_for`] with the bytes
/// admitted at the reading, never the ones admitted now: the reading is up to 30 s old, and
/// frames admitted since it are not in its free commit yet; counting them as room raised the
/// limit by what the frames took at every tick, past the commit there is). Returns the limit.
pub fn set_frame_budget_from(
    ledger: &effectcraft_render::frame_budget::FrameBudget,
    reading: Option<CommitReading>,
    allowance_ram: Option<u64>,
    caches: u64,
) -> u64 {
    let limit = frame_budget_for(reading.map(|r| r.free), allowance_ram, caches, reading.map_or(0, |r| r.admitted));
    ledger.set_limit(limit);
    limit
}

/// The limit last logged ([`apply_frame_budget`]; 0: none yet).
static LOGGED_FRAME_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Set the process's frame budget from the session's last memory reading
/// (`Session::memory_tick`): [`frame_budget_for`] with the allowance's RAM, the RAM caches'
/// budgets and the free commit. Logged when it moves by 1 GiB or more.
pub fn apply_frame_budget(s: &Session) {
    let ledger = effectcraft_render::frame_budget::global();
    // Hollistic: the caches' unparked budgets (not `Session::cache_budgets`): the room an
    // export parks never goes to more frames in flight.
    let b = s.prefs.cache_budgets(s.sys_memory);
    let caches = (b.layer as u64).saturating_add(b.media as u64).saturating_add(b.preview as u64);
    let ram = s.hardware.current().ram.or_else(|| ram_allowance(&s.prefs.hardware, s.prefs.memory.ram_reserved_gb, s.sys_memory.map(|m| m.total)));
    let reading = *FREE_COMMIT.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Started at launch on a machine known to be small, no reading
    // yet: the cautious limit, not the default (the first limit from a reading is logged whatever it is).
    if s.hardware.cautious && s.sys_memory.is_none() {
        if ledger.set_limit(CAUTIOUS_LIMIT) != CAUTIOUS_LIMIT {
            log::info!("frame memory budget: {:.1} GB until the first memory reading", gb1(CAUTIOUS_LIMIT));
        }
        return;
    }
    // The machine's RAM from the same reading (`available` is the free physical
    // RAM on Windows), and the largest frame admitted so far.
    let machine =
        s.sys_memory.filter(|m| m.total > 0).map(|m| RamReading { total: m.total, free_physical: Some(m.available), largest_frame: ledger.largest() });
    let limit = frame_budget_on(reading.map(|r| r.free), ram, caches, reading.map_or(0, |r| r.admitted), machine);
    let limit = crate::pressure::frame_limit(editor_frame_cap(limit, s.sys_memory.map(|m| m.total), caches, &s.prefs.hardware)); // Hollistic
    ledger.set_limit(limit);
    apply_ram_budgets(s.sys_memory.map(|m| m.total));
    let logged = LOGGED_FRAME_BUDGET.load(Ordering::Relaxed);
    if logged == 0 || limit.abs_diff(logged) >= GIB {
        LOGGED_FRAME_BUDGET.store(limit, Ordering::Relaxed);
        let frames = limit / effectcraft_render::frame_budget::eight_k_frame().max(1);
        log::info!("frame memory budget: {:.1} GB, {frames} 8K frames", gb1(limit));
    }
}

/// Hollistic: the most of the time Cache Frames When Idle may keep the preview threads busy on a
/// machine with `logical` threads (it rests the remainder, [`IdlePacer`]): 25 % up to 12 threads
/// (a 6-core PC: measured 2.6 threads busy on average at 40 %), 60 % up to 16, no limit above.
/// It kept 5.5 cores of 6 busy. Pure.
pub fn idle_cpu_percent(logical: usize) -> u8 {
    match logical {
        0..=12 => 25,
        13..=16 => 60,
        _ => 100,
    }
}

/// Hollistic: frames Cache Frames When Idle queues at once: one up to 12 threads, else half the
/// preview pool (`parallelism`), at least one. Pure.
pub fn idle_slots(parallelism: usize, logical: usize) -> usize {
    if logical <= 12 { 1 } else { (parallelism / 2).max(1) }
}

/// Hollistic: whether the idle pre-render of the work area at Full for export is skipped: on a
/// machine with 16 GB of RAM or less (or unknown RAM below 20 GiB counted as such when known). Pure.
pub fn small_for_export_prerender(total: Option<u64>) -> bool {
    total.is_some_and(|t| t > 0 && t < 20 * GIB)
}

/// Hollistic: the most each of the editor's GPU caches (uploaded footage, the viewer's GPU frames)
/// may hold on a machine with `total` bytes of RAM. They commit system memory beside the video
/// memory (measured: 1080p editing on the GPU held 2.3-2.6 GB more private memory than on the CPU,
/// and kept it after New Project): below 28 GB, 1/32 of the RAM each (512 MiB on 16 GB). `None`:
/// no cap (28 GB and up, or the RAM unknown). Pure.
pub fn gpu_cache_cap(total: Option<u64>) -> Option<usize> {
    let t = total.filter(|t| *t > 0 && *t < 28 * GIB)?;
    usize::try_from((t / 32).max(128 << 20)).ok()
}

/// Hollistic: the share of the RAM the editor's caches and frames in flight take together under
/// Automatic ([`editor_frame_cap`]; the caches' defaults take 23 % on 16 GB, `Prefs::cache_budgets`).
pub const EDITOR_SHARE_PERCENT: u64 = 30;

/// Hollistic: `limit` (the frame budget from the free commit and the allowance) within one overall
/// editor budget under Automatic: [`EDITOR_SHARE_PERCENT`] of the machine's `total` RAM less the RAM
/// caches' budgets (`caches`), at least one 1080p frame. On 16 GB that is about 1.1 GB of frames
/// beside 3.7 GB of caches, so 1080p editing and export plateau near 6 GB in all instead of
/// growing to the 10 GB the allowance (RAM less 6 GB reserved) let them. Other presets keep their
/// own allowance; unknown RAM changes nothing. Pure.
pub fn editor_frame_cap(limit: u64, total: Option<u64>, caches: u64, h: &Hardware) -> u64 {
    let Some(total) = total.filter(|t| *t > 0) else { return limit };
    if Preset::parse(&h.preset) != Preset::Automatic {
        return limit;
    }
    let share = total / 100 * EDITOR_SHARE_PERCENT;
    limit.min(share.saturating_sub(caches).max(effectcraft_render::frame_budget::frame_bytes(1920, 1080, 1.0)))
}

/// The fixed RAM budgets' scale ([`effectcraft_render::frame_budget::ram_scaled`]).
pub use effectcraft_render::frame_budget::{SMALL_RAM_BUDGETS, ram_scaled};

/// Scale the fixed RAM budgets ([`ram_scaled`]) to a machine with `total` bytes of
/// RAM: the PSD decode budget, the flow fields' RAM tier and (through the machine's RAM recorded
/// in `render`) the EXR channel cache.
pub fn apply_ram_budgets(total: Option<u64>) {
    effectcraft_render::frame_budget::set_machine_ram(total);
    let (psd, flow) = ram_budgets(total);
    effectcraft_psd::set_decode_budget(psd);
    effectcraft_effects::flow_lib::set_ram_bytes(flow);
}

/// What [`apply_ram_budgets`] sets: (the PSD decode budget, the flow RAM tier). Pure.
pub fn ram_budgets(total: Option<u64>) -> (u64, usize) {
    let flow = effectcraft_effects::flow_lib::RAM_BYTES;
    (ram_scaled(effectcraft_psd::default_decode_budget(), total), usize::try_from(ram_scaled(flow as u64, total)).unwrap_or(flow))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hollistic: the editor reads the remembered card from where the worker keeps its
    /// cost table: a set `EFFECTCRAFT_ML_COSTS`, a portable copy's `HollisticData`, or
    /// `%LOCALAPPDATA%\Hollistic`.
    #[test]
    fn the_cost_table_of_a_portable_copy_is_beside_its_settings() {
        let d = std::env::temp_dir().join(format!("ec-costs-table-{}", std::process::id()));
        let (exe, local) = (d.join("Hollistic"), d.join("local"));
        let portable = exe.join("HollisticData");
        std::fs::create_dir_all(&portable).unwrap();
        let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| std::ffi::OsString::from(v));
        let local_env = {
            let local = local.clone().into_os_string();
            move |k: &str| (k == "LOCALAPPDATA").then(|| local.clone())
        };
        assert_eq!(costs_table_path(&local_env, Some(&portable), Some(&exe)), Some(portable.join("ml-costs.json")));
        let installed = d.join("roaming").join("Hollistic");
        assert_eq!(costs_table_path(&local_env, Some(&installed), Some(&exe)), Some(local.join("Hollistic").join("ml-costs.json")));
        assert_eq!(costs_table_path(&local_env, None, Some(&exe)), Some(local.join("Hollistic").join("ml-costs.json")));
        assert_eq!(
            costs_table_path(env(&[("EFFECTCRAFT_ML_COSTS", "D:/mine.json")]), Some(&portable), Some(&exe)),
            Some(std::path::PathBuf::from("D:/mine.json"))
        );
        assert_eq!(costs_table_path(env(&[]), None, None), None);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// This machine: 31.1 GiB of RAM, 16 cores, an RTX 5060 Ti 16 GB (CUDA) as the worker's cost
    /// table recorded it.
    fn this_machine() -> HardwareFacts {
        HardwareFacts {
            ram_total: Some(33_409_265_664),
            cores: 16,
            gpu_name: Some("NVIDIA GeForce RTX 5060 Ti".into()),
            vram_total: Some(17_074_421_760),
            cuda: true,
            integrated: false,
            editor_elsewhere: false,
        }
    }

    fn card(gib: u64) -> HardwareFacts {
        HardwareFacts {
            vram_total: Some(gib * GIB),
            ram_total: Some(32 * GIB),
            cores: 8,
            gpu_name: Some("GPU".into()),
            cuda: true,
            integrated: false,
            editor_elsewhere: false,
        }
    }

    fn preset(id: &str) -> Hardware {
        Hardware { preset: id.into(), ..Hardware::default() }
    }

    /// The invariant: Automatic on this machine changes nothing, field by field — the cache
    /// budgets are today's, the worker gets an empty allowance (`{}`), the editor's GPU budgets
    /// stay at their defaults, the preview threads are today's 2-16, nothing is paced.
    #[test]
    fn automatic_on_this_machine_is_todays_values_field_by_field() {
        let f = this_machine();
        let h = Hardware::default();
        assert_eq!(h.preset, "automatic", "the default");
        let a = resolve(&h, 6, &f);
        assert_eq!(
            a,
            Allowance {
                preset: Preset::Automatic,
                ram: Some(33_409_265_664 - (6 << 30)),
                vram: Some(17_074_421_760),
                vram_permille: None,
                vram_limited: false,
                gpu_percent: 100,
                cpu_percent: 100,
                editor_elsewhere: false
            }
        );
        assert_eq!(cache_cap(&h, 6, f.ram_total), None, "the RAM caches keep today's rule");
        let mem = Some(crate::sysinfo::SysMemory { total: 33_409_265_664, available: 20 << 30 });
        let b = crate::prefs::Prefs::default().cache_budgets(mem);
        assert_eq!((b.layer, b.media, b.preview, b.capped, b.reduced), (1 << 30, 1 << 30, 3 << 30, false, false));
        let editor = (1536 + 768 + 1024) << 20;
        assert_eq!(a.worker(16, editor, 5 << 30), WorkerAllowance::default(), "nothing sent");
        assert_eq!(a.editor_vram_permille(editor), 1000);
        assert_eq!(a.editor_vram(editor), editor);
        assert_eq!(a.ai_vram(editor), None);
        assert_eq!(a.render_threads(16), 16);
        assert_eq!(a.render_threads(1), 2, "today's clamp");
        assert_eq!(a.render_threads(64), 16);
        assert_eq!(a.worker_threads(16), None);
        assert_eq!(background_rest(Duration::from_secs(1), a.gpu_percent), Duration::ZERO);
        assert!(!serde_json::to_string(&crate::prefs::Prefs::default().hardware).unwrap_or_default().contains("legacyAiMemory"));
    }

    /// Small / Medium / Large: shares of a 4 / 8 / 16 / 24 GB card on a 32 GB machine; the OS keeps
    /// 4 GB; the editor's GPU budgets take at most a quarter of the VRAM allowance.
    #[test]
    fn presets_take_shares_of_the_hardware() {
        let editor = 3 * GIB;
        for gib in [4, 8, 16, 24] {
            let f = card(gib);
            let s = resolve(&preset("small"), 6, &f);
            let m = resolve(&preset("medium"), 6, &f);
            let l = resolve(&preset("large"), 6, &f);
            assert_eq!((s.ram, m.ram, l.ram), (Some(share(32 * GIB, 40)), Some(share(32 * GIB, 60)), Some(share(32 * GIB, 80))), "{gib}");
            assert_eq!((s.vram, m.vram, l.vram), (Some(share(gib * GIB, 50)), Some(share(gib * GIB, 75)), Some(gib * GIB)));
            assert_eq!((s.gpu_percent, m.gpu_percent, l.gpu_percent), (50, 80, 100));
            assert_eq!((s.cpu_percent, m.cpu_percent, l.cpu_percent), (50, 75, 100));
            for a in [s, m] {
                let v = a.vram.unwrap_or(0);
                assert!(a.vram_limited);
                assert!(a.editor_vram(editor) <= v / 4 && a.editor_vram(editor) <= editor);
                assert_eq!(a.ai_vram(editor), Some(v - a.editor_vram(editor)));
                assert!(a.ai_vram(editor).unwrap_or(0) < gib * GIB, "the AI never gets the whole card");
            }
            // Large sets no VRAM limit (see below).
            assert!(!l.vram_limited);
            assert_eq!((l.ai_vram(editor), l.editor_vram(editor), l.editor_vram_permille(editor)), (None, editor, 1000));
        }
        // 16 GB card, Medium: 12 GB for Hollistic, the editor 3 GB, the AI 9 GB.
        let m = resolve(&preset("medium"), 6, &card(16));
        assert_eq!((m.editor_vram(editor), m.ai_vram(editor)), (3 * GIB, Some(12 * GIB - 3 * GIB)));
        let w = m.worker(8, editor, 5 * GIB);
        assert_eq!((w.vram, w.editor_vram, w.gpu_percent, w.cpu_threads), (m.vram, Some(3 * GIB), Some(80), Some(6)));
        assert_eq!(w.ram, Some(share(32 * GIB, 60) - 5 * GIB - APP_RAM), "the RAM the caches and the app leave");
        // Large: GPU 100 % and CPU 100 % are no limit (the worker keeps its own thread counts).
        let l = resolve(&preset("large"), 6, &card(16)).worker(8, editor, 0);
        assert_eq!((l.gpu_percent, l.cpu_threads), (None, None));
        assert_eq!(resolve(&preset("large"), 6, &card(16)).render_threads(1), 2, "100 %: today's 2-16");
        // An 8 GB machine: the OS keeps 4 GB even under Large.
        let small = HardwareFacts { ram_total: Some(8 * GIB), ..card(4) };
        assert_eq!(resolve(&preset("large"), 6, &small).ram, Some(4 * GIB));
        assert_eq!(resolve(&preset("small"), 6, &small).ram, Some(share(8 * GIB, 40)));
        // Threads: ceil(cores × p), at least 1, previews at most 16.
        assert_eq!(resolve(&preset("small"), 6, &card(16)).render_threads(8), 4);
        assert_eq!(resolve(&preset("medium"), 6, &card(16)).render_threads(6), 5);
        assert_eq!(resolve(&preset("small"), 6, &card(16)).render_threads(1), 1);
        assert_eq!(resolve(&preset("large"), 6, &card(16)).render_threads(32), 16);
    }

    /// An integrated GPU with 16 GB shared RAM: no card size (wgpu doesn't report one, the worker
    /// runs on the CPU), so the RAM allowance is what matters; the VRAM share waits as a share.
    #[test]
    fn an_integrated_gpu_is_sized_by_ram() {
        let f = HardwareFacts {
            ram_total: Some(16 * GIB),
            cores: 8,
            gpu_name: Some("Intel Arc Graphics".into()),
            vram_total: None,
            cuda: false,
            integrated: true,
            editor_elsewhere: false,
        };
        assert_eq!(f.line(), "16 GB RAM · Intel Arc Graphics (integrated, shares system RAM) · 8 cores");
        let m = resolve(&preset("medium"), 6, &f);
        assert_eq!((m.ram, m.vram, m.vram_permille), (Some(share(16 * GIB, 60)), None, Some(750)));
        assert_eq!(cache_cap(&preset("medium"), 6, f.ram_total), Some(share(share(16 * GIB, 60), 60)));
        let w = m.worker(8, 0, 4 * GIB);
        assert_eq!(w.ram, Some(share(16 * GIB, 60) - 4 * GIB - APP_RAM));
        assert_eq!((w.vram, w.vram_permille, w.editor_vram), (None, Some(750), Some(0)));
        assert_eq!(m.editor_vram_permille(1 << 30), 1000, "the editor keeps its budgets while the size is unknown");
        let small = resolve(&preset("small"), 6, &f);
        assert_eq!(small.ram, Some(share(16 * GIB, 40)));
        assert_eq!(small.summary(), "Small — 6.4 GB RAM, 50 % of VRAM, GPU 50 %, CPU 50 %");
    }

    /// Custom: the typed values, clamped to the machine (RAM ≤ total − 2 GB, VRAM ≤ the card,
    /// 10 % ≤ GPU / CPU ≤ 100 %); unset values are Automatic's.
    #[test]
    fn custom_values_are_clamped_to_the_machine() {
        let f = card(16);
        let h = Hardware { preset: "custom".into(), ram_gb: 100.0, vram_gb: 40.0, gpu_percent: 3, cpu_percent: 250, ..Hardware::default() };
        let a = resolve(&h, 6, &f);
        assert_eq!((a.ram, a.vram, a.gpu_percent, a.cpu_percent), (Some(30 * GIB), Some(16 * GIB), 10, 100));
        let h = Hardware { preset: "custom".into(), ram_gb: 0.2, vram_gb: 0.1, gpu_percent: 60, cpu_percent: 40, ..Hardware::default() };
        let a = resolve(&h, 6, &f);
        assert_eq!((a.ram, a.vram, a.gpu_percent, a.cpu_percent), (Some(MIN_RAM), Some(MIN_VRAM), 60, 40));
        let unset = Hardware { preset: "custom".into(), ..Hardware::default() };
        let a = resolve(&unset, 6, &f);
        assert_eq!((a.ram, a.vram), (Some(26 * GIB), Some(16 * GIB)));
        // A card not known yet: the typed VRAM as it is.
        let a = resolve(&Hardware { vram_gb: 6.0, ..unset }, 6, &HardwareFacts { vram_total: None, ..f });
        assert_eq!(a.vram, Some(6 * GIB));
    }

    /// Custom starts from the previous preset's resolved values.
    #[test]
    fn custom_starts_from_the_previous_presets_values() {
        let f = this_machine();
        let medium = resolve(&preset("medium"), 6, &f);
        let mut h = preset("custom");
        seed_custom(&mut h, &medium);
        assert_eq!((h.ram_gb, h.vram_gb, h.gpu_percent, h.cpu_percent), (18.7, 11.9, 80, 75));
        let custom = resolve(&h, 6, &f);
        assert_eq!((custom.gpu_percent, custom.cpu_percent), (medium.gpu_percent, medium.cpu_percent));
        let close = |a: Option<u64>, b: Option<u64>| a.zip(b).is_some_and(|(a, b)| a.abs_diff(b) < GIB / 10);
        assert!(close(custom.ram, medium.ram) && close(custom.vram, medium.vram), "{custom:?} vs {medium:?}");
        // From Automatic: what RAM Reserved leaves, and no VRAM limit (0, not the card rounded:
        // 15.9 GB was 2 MB under the card and capped the AI at 12.7 GB).
        let mut h = preset("custom");
        seed_custom(&mut h, &resolve(&Hardware::default(), 6, &f));
        assert_eq!((h.ram_gb, h.vram_gb, h.gpu_percent, h.cpu_percent), (25.1, 0.0, 100, 100));
        let c = resolve(&h, 6, &f);
        assert_eq!((c.vram, c.vram_limited, c.worker(16, 3 * GIB, 0).vram), (f.vram_total, false, None));
    }

    /// A value set together with the switch to Custom (`prefs.set` with
    /// `values`) stays; the others start from the previous preset's.
    #[test]
    fn values_set_with_the_switch_to_custom_stay() {
        let f = this_machine();
        let medium = resolve(&preset("medium"), 6, &f);
        let last = preset("medium");
        let mut h = Hardware { preset: "custom".into(), ram_gb: 12.0, gpu_percent: 30, ..preset("medium") };
        seed_custom_unless_set(&mut h, &medium, &last);
        assert_eq!((h.ram_gb, h.vram_gb, h.gpu_percent, h.cpu_percent), (12.0, 11.9, 30, 75));
        // Only the preset changed (the Settings page): every value is the previous preset's.
        let mut h = preset("custom");
        seed_custom_unless_set(&mut h, &medium, &last);
        assert_eq!((h.ram_gb, h.vram_gb, h.gpu_percent, h.cpu_percent), (18.7, 11.9, 80, 75));
    }

    /// Large never gives the AI models less than Automatic: no VRAM limit, so
    /// the worker gets no VRAM fields and keeps its profile; the editor keeps its GPU budgets. A
    /// Custom VRAM of the whole card (as the page shows it) is no limit either; just under it is.
    #[test]
    fn large_and_the_whole_card_never_give_the_ai_less_than_automatic() {
        let editor = (1536 + 768 + 1024) << 20;
        for gib in [4, 6, 8, 12, 16, 24, 32] {
            let f = card(gib);
            let w = resolve(&preset("large"), 6, &f).worker(8, editor, 0);
            assert_eq!((w.vram, w.vram_permille, w.editor_vram), (None, None, None), "{gib} GB");
            let unknown = resolve(&preset("large"), 6, &HardwareFacts { vram_total: None, ..f.clone() });
            assert_eq!((unknown.vram_permille, unknown.worker(8, editor, 0).vram_permille), (None, None));
        }
        let f = this_machine();
        let card = f.vram_total.unwrap_or(0);
        for typed in [gb1(card), 16.0, 0.0] {
            let a = resolve(&Hardware { preset: "custom".into(), vram_gb: typed, ..Hardware::default() }, 6, &f);
            assert!(!a.vram_limited && a.ai_vram(editor).is_none(), "{typed}");
        }
        let a = resolve(&Hardware { preset: "custom".into(), vram_gb: gb1(card) - 0.1, ..Hardware::default() }, 6, &f);
        assert!(a.vram_limited && a.ai_vram(editor).is_some());
    }

    /// `memory.aiMemory`: Automatic leaves the allowance at Automatic; Conservative and Generous
    /// become Custom with 75 % / 125 % of Automatic's AI budget once the card is known (Generous
    /// capped at the card); until then they wait.
    #[test]
    fn the_ai_memory_setting_migrates_into_the_allowance() {
        let load = |v: &str| crate::prefs::Prefs::from_json(&format!(r#"{{"version": 2, "memory": {{"ramReservedGb": 6, "aiMemory": "{v}"}}}}"#));
        let auto = load("automatic");
        assert_eq!(auto.hardware, Hardware::default());
        assert!(!auto.to_json().contains("aiMemory"), "the old key is never written again");
        let f = this_machine();
        // The AI gets 75 % of Automatic's budget: the allowance adds the
        // editor's quarter; Generous reaches the card, which is no limit (0).
        let card = 17_074_421_760u64;
        let editor = (1536 + 768 + 1024) << 20;
        for (v, want) in [("conservative", gb1(card / 1000 * 850 / 1000 * 750 * 100 / 75)), ("generous", 0.0)] {
            let mut p = load(v);
            assert_eq!((p.hardware.preset.as_str(), p.hardware.legacy_ai_memory.as_str()), ("custom", v));
            assert!(!p.to_json().contains("aiMemory"));
            // No card known yet: it waits.
            assert!(!finish_legacy(&mut p.hardware, 6, &HardwareFacts { vram_total: None, cuda: false, ..f.clone() }, false));
            assert_eq!(p.hardware.legacy_ai_memory, v);
            assert!(finish_legacy(&mut p.hardware, 6, &f, true));
            assert_eq!(p.hardware.legacy_ai_memory, "");
            assert_eq!(p.hardware.vram_gb, want, "{v}");
            if v == "conservative" {
                let ai = resolve(&p.hardware, 6, &f).ai_vram(editor).unwrap_or(0);
                let meant = card / 1000 * 850 / 1000 * 750;
                assert!(ai >= meant - GIB / 10 && ai <= meant + GIB / 2, "{} GB for {} GB", gb1(ai), gb1(meant));
            }
            assert_eq!((p.hardware.ram_gb, p.hardware.gpu_percent, p.hardware.cpu_percent), (25.1, 100, 100));
            // Written as Custom, read back as Custom.
            let again = crate::prefs::Prefs::from_json(&p.to_json());
            assert_eq!(again.hardware, p.hardware);
        }
        // An explicit allowance already saved is never overwritten by the old key.
        let p = crate::prefs::Prefs::from_json(r#"{"memory": {"aiMemory": "generous"}, "hardware": {"preset": "small"}}"#);
        assert_eq!((p.hardware.preset.as_str(), p.hardware.legacy_ai_memory.as_str()), ("small", ""));
        // Explicit cache budgets stay the user's.
        let p = crate::prefs::Prefs::from_json(r#"{"memory": {"layerCacheMb": 2048, "previewCacheMb": 8192, "aiMemory": "conservative"}}"#);
        assert_eq!((p.memory.layer_cache_mb, p.memory.preview_cache_mb), (2048, 8192));
    }

    /// The RAM allowance caps the cache budgets under a preset; their configured values stay.
    #[test]
    fn a_preset_scales_the_ram_caches_to_fit() {
        let mut p = crate::prefs::Prefs::default();
        // Hollistic: sizes the user set (the defaults already scale to a 16 GB machine below the cap).
        (p.memory.layer_cache_mb, p.memory.media_cache_mb, p.memory.preview_cache_mb) = (1536, 1536, 4608);
        let mem = Some(crate::sysinfo::SysMemory { total: 16 * GIB, available: 12 * GIB });
        let before = p.cache_budgets(mem);
        assert!(!before.capped);
        p.hardware.preset = "small".into();
        let b = p.cache_budgets(mem);
        let cap = share(share(16 * GIB, 40), 60);
        assert!(b.capped);
        assert!((b.layer + b.media + b.preview) as u64 <= cap + 3);
        assert_eq!((b.preview + 3) / b.layer, 3, "in proportion");
        assert_eq!((p.memory.layer_cache_mb, p.memory.preview_cache_mb), (1536, 4608), "never rewritten");
        p.hardware.preset = "large".into();
        let b = p.cache_budgets(Some(crate::sysinfo::SysMemory { total: 64 * GIB, available: 40 * GIB }));
        assert_eq!((b.layer, b.preview, b.capped), (1536 << 20, 4608 << 20, false), "room enough: as configured");
    }

    /// The idle cacher's and a background job's rests on a fake clock: at 50 % a second of
    /// rendering earns a second of rest; 100 % never rests.
    #[test]
    fn background_work_rests_for_its_share() {
        let mut p = IdlePacer::default();
        p.note(10.0, true, 50);
        p.note(10.5, true, 50);
        assert_eq!(p.resting(10.5), None, "busy, not resting");
        p.note(11.0, false, 50);
        assert_eq!(p.resting(11.0), Some(1.0));
        assert_eq!(p.resting(12.0), None);
        let mut q = IdlePacer::default();
        q.note(0.0, true, 100);
        q.note(5.0, false, 100);
        assert_eq!(q.resting(5.0), None);
        assert_eq!(background_rest(Duration::from_millis(300), 75), Duration::from_millis(100));
        // A share under 50 % is kept (it was capped at a 2 s rest).
        assert_eq!(background_rest(Duration::from_secs(1), 10), Duration::from_secs(9));
        assert_eq!(background_rest(Duration::from_secs(30), 10), Duration::from_secs(60));
    }

    /// Cache Frames When Idle keeps frames in flight all the time: below
    /// 100 % it stops queuing after a slice of busy time, lets them finish and rests; at 100 % it
    /// never stops.
    #[test]
    fn the_idle_cacher_stops_queuing_after_a_slice_and_rests() {
        let mut p = IdlePacer::default();
        p.note(0.0, true, 50);
        assert!(p.may_queue(0.5, 50));
        p.note(1.0, true, 50);
        assert!(!p.may_queue(1.0, 50), "a slice of work: let it finish");
        assert!(p.may_queue(1.0, 100), "100 %: always");
        p.note(1.4, false, 50);
        assert_eq!(p.resting(1.4), Some(1.4));
        assert!(!p.may_queue(2.0, 50));
        assert!(p.may_queue(2.8, 50));
        // Automatic (100 %): busy for minutes, never a rest.
        let mut q = IdlePacer::default();
        q.note(0.0, true, 100);
        q.note(300.0, false, 100);
        assert!(q.may_queue(300.0, 100) && q.resting(300.0).is_none());
    }

    /// A background task's rest is taken in steps: a cancel ends it, and so
    /// does a share raised to 100 %.
    #[test]
    fn a_background_rest_ends_on_cancel() {
        use std::cell::Cell;
        let at = |p: u8| move || p;
        let mut slept = Duration::ZERO;
        assert_eq!(rest_in_steps(Duration::from_secs(1), &at(50), &|| false, &mut |d| slept += d), Duration::from_secs(1));
        assert_eq!(slept, Duration::from_secs(1));
        assert_eq!(rest_in_steps(Duration::from_secs(1), &at(100), &|| false, &mut |_| {}), Duration::ZERO);
        let steps = Cell::new(0);
        let cancelled = || steps.get() >= 3;
        assert_eq!(rest_in_steps(Duration::from_secs(1), &at(10), &cancelled, &mut |_| steps.set(steps.get() + 1)), Duration::from_millis(300));
    }

    /// Only background tasks rest: one run with `wait` doesn't.
    #[test]
    fn a_task_run_with_wait_is_not_paced() {
        assert!(Pacer::for_task(true).is_none());
        assert!(Pacer::for_task(false).is_some());
    }

    #[test]
    fn the_facts_line_reads_like_the_machine() {
        assert_eq!(this_machine().line(), "31 GB RAM · NVIDIA GeForce RTX 5060 Ti 16 GB (CUDA) · 16 cores");
        assert_eq!(HardwareFacts { cores: 1, ..HardwareFacts::default() }.line(), "RAM not measured yet · no graphics card found yet · 1 core");
        let m = resolve(&preset("medium"), 6, &this_machine());
        assert_eq!(m.summary(), "Medium — 18.7 GB RAM, 11.9 GB VRAM, GPU 80 %, CPU 75 %");
        for (_, id) in PRESETS {
            assert_eq!(Preset::parse(id).id(), *id);
        }
        assert_eq!(Preset::parse("lots"), Preset::Automatic);
    }
}

/// Hollistic: the memory budgets scale with the machine (injected RAM sizes).
#[cfg(test)]
mod budget_scaling_tests {
    use super::*;
    use crate::sysinfo::SysMemory;

    fn mem(total_gib: u64) -> Option<SysMemory> {
        Some(SysMemory { total: total_gib * GIB, available: total_gib * GIB / 2 })
    }

    /// The caches' defaults follow the RAM, the RAM preview the least (3.7 GiB in all on 16 GB,
    /// 2.5 of them the preview's; all of their 5 GiB from 28 GB up); a size the user set is kept;
    /// the frames in flight get what is left of 30 % of the RAM.
    #[test]
    fn defaults_follow_the_ram_and_user_sizes_win() {
        let p = crate::prefs::Prefs::default();
        let b16 = p.cache_budgets_in(mem(16), false);
        let sum16 = (b16.layer + b16.media + b16.preview) as u64;
        assert!(sum16 < 4 * GIB && sum16 > 3 * GIB + GIB / 2, "16 GB: {b16:?}");
        assert!(b16.preview as u64 > 5 * GIB / 2 && (b16.layer as u64) < 6 * GIB / 10, "the preview keeps the most: {b16:?}");
        let b8 = p.cache_budgets_in(mem(8), false);
        assert!(((b8.layer + b8.media + b8.preview) as u64) < 2 * GIB, "8 GB: {b8:?}");
        let b32 = p.cache_budgets_in(mem(32), false);
        assert_eq!((b32.layer, b32.media, b32.preview), (1 << 30, 1 << 30, 3 << 30), "32 GB: the defaults");
        let mut set = crate::prefs::Prefs::default();
        set.memory.preview_cache_mb = 4096;
        assert_eq!(set.cache_budgets_in(mem(16), false).preview, 4 << 30, "a size the user set wins");
        // The frames: 30 % of 16 GiB less the caches, never above the commit-based limit.
        let h = Hardware::default();
        let cap = editor_frame_cap(20 * GIB, Some(16 * GIB), sum16, &h);
        assert_eq!(cap, 16 * GIB / 100 * EDITOR_SHARE_PERCENT - sum16);
        assert!(sum16 + cap <= 16 * GIB / 100 * EDITOR_SHARE_PERCENT, "caches and frames together within 30 % of 16 GB");
        assert!(cap > GIB, "room for ten 1080p frames at Full: {cap}");
        assert_eq!(editor_frame_cap(GIB, Some(16 * GIB), sum16, &h), GIB, "a lower limit stays");
        assert_eq!(editor_frame_cap(20 * GIB, None, sum16, &h), 20 * GIB, "unknown RAM: unchanged");
        let custom = Hardware { preset: "custom".into(), ..Hardware::default() };
        assert_eq!(editor_frame_cap(20 * GIB, Some(16 * GIB), sum16, &custom), 20 * GIB, "Custom keeps its allowance");
        assert!(editor_frame_cap(20 * GIB, Some(2 * GIB), 4 * GIB, &h) >= effectcraft_render::frame_budget::frame_bytes(1920, 1080, 1.0), "one frame at least");
    }

    /// Idle caching on a 6-core / 12-thread PC: one frame at a time, busy at most 40 % of the time;
    /// a 16 GB machine skips the export pre-render.
    #[test]
    fn idle_caching_is_bounded_on_small_machines() {
        assert_eq!((idle_slots(11, 12), idle_cpu_percent(12)), (1, 25));
        assert_eq!((idle_slots(15, 16), idle_cpu_percent(16)), (7, 60));
        assert_eq!((idle_slots(31, 32), idle_cpu_percent(32)), (15, 100));
        assert_eq!(idle_slots(1, 64), 1);
        assert!(small_for_export_prerender(Some(16 * GIB)));
        assert!(!small_for_export_prerender(Some(32 * GIB)));
        assert!(!small_for_export_prerender(None));
        // 25 %: it rests three times as long as it worked.
        let mut p = IdlePacer::default();
        p.note(0.0, true, 25);
        p.note(2.0, false, 25);
        assert!(p.resting(2.0).is_some_and(|r| r > 4.0), "{p:?}");
    }

    #[test]
    fn gpu_caches_are_capped_on_small_machines() {
        assert_eq!(gpu_cache_cap(Some(16 * GIB)), Some(512 << 20));
        assert_eq!(gpu_cache_cap(Some(2 * GIB)), Some(128 << 20), "at least 128 MiB");
        assert_eq!(gpu_cache_cap(Some(32 * GIB)), None);
        assert_eq!(gpu_cache_cap(None), None);
    }

    #[test]
    fn the_disk_cache_default_follows_the_free_space() {
        use crate::settings::session_settings::default_disk_cache_max as d;
        assert_eq!(d(60 * GIB, 30 * GIB), 6 * GIB, "a tenth of the free space");
        assert_eq!(d(900 * GIB, 30 * GIB), 30 * GIB, "at most the default");
        assert_eq!(d(3 * GIB, 30 * GIB), GIB, "at least 1 GiB (the free-space reserve still applies)");
    }
}
