//! The memory profile: every size the worker takes from the machine it runs on.
//!
//! CP6 and the batching packages were tuned on a 16 GB card. A
//! [`MemoryProfile`] is computed once from [`DeviceFacts`] (and again when the AI memory setting
//! changes) by the pure [`MemoryProfile::compute`], so tests feed fake machines:
//!
//! - **12-20 GB dedicated (CUDA)**: exactly the values the worker always had ([`MemoryProfile::default`]):
//!   85 % budget, 512 MiB margin, the editor's share capped at half the card, pins at half the
//!   budget, whole-frame upscales, Whisper and alignment 8 at a time, no limit on resident
//!   models, `preload` on.
//! - **Larger cards** (do more): the budget rises from 85 % at 20 GB to 90 % at 32 GB and the
//!   margin from 512 MiB to 1 GiB (more kept free in bytes, a smaller share of the card); pins
//!   stay a share of the budget, so they grow with it.
//! - **8-12 GB** (do less): upscales start in 1024 px tiles, Whisper and alignment 4 at a time.
//! - **Under 8 GB**: upscales start in 256 px tiles, Whisper and alignment one at a time, one
//!   model resident (the other is unloaded before a load, not after running out of memory), no
//!   `preload`, and a job whose planned need passes the budget is warned about before it runs.
//! - **CPU only** (no CUDA: integrated graphics and AMD / Intel cards included): the budget is
//!   system RAM ([`DeviceFacts::ram_available`]) less the editor's share (more with
//!   [`DeviceFacts::unified`] graphics, whose textures live in the same RAM); the tiers follow
//!   that budget; the preemption memory guard reads RAM ([`crate::ram`]).
//!
//! The AI memory setting ([`AiMemory`]) computes the profile as if the machine had 25 % less
//! (Conservative) or 25 % more (Generous) memory; a Generous budget is never more than the card.
//! A retry level the cost table recorded still wins over the profile's starting level, and
//! `runtime.json`'s `vramBudget` over its budget.
//!
//! Two flags follow the card's real size, not the setting or the allowance (the
//! big card's numbers stay as they are): under 12 GiB the frame and speech-enhancement retry levels
//! ([`MemoryProfile::low_end_levels`]); under 8 GiB ONNX Runtime fails fast instead of spilling
//! ([`MemoryProfile::ort_fail_fast`]).
//!
//! The hardware allowance (Settings ▸ Memory & CPU ▸ Hardware Allowance,
//! [`effectcraft_ml_protocol::Allowance`]) only ever lowers a profile ([`MemoryProfile::within`]):
//! on CUDA the budget becomes the video memory allowance less the editor's share when that is
//! smaller, and the tiers follow the smaller budget; without CUDA the RAM budget is capped the same
//! way. Automatic (`{}`) leaves every field as it was.

use effectcraft_ml_protocol::{Allowance, ProfileSummary};

use crate::memory::{Budget, MARGIN};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

/// Where the worker's models run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceKind {
    #[default]
    Cuda,
    /// No CUDA device: Candle and ONNX Runtime on the CPU, models in system RAM.
    CpuOnly,
}

/// What the profile is computed from (bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceFacts {
    pub kind: DeviceKind,
    pub vram_total: u64,
    pub vram_free: u64,
    /// The editor's graphics share system RAM (an integrated adapter).
    pub unified: bool,
    pub ram_total: Option<u64>,
    pub ram_available: Option<u64>,
}

impl DeviceFacts {
    /// A dedicated CUDA card with `total` bytes, all free.
    pub fn cuda(total: u64) -> DeviceFacts {
        DeviceFacts { kind: DeviceKind::Cuda, vram_total: total, vram_free: total, ..DeviceFacts::default() }
    }

    /// No CUDA, `ram_total` bytes of RAM of which `ram_available` are free.
    pub fn cpu(ram_total: Option<u64>, ram_available: Option<u64>, unified: bool) -> DeviceFacts {
        DeviceFacts { kind: DeviceKind::CpuOnly, unified, ram_total, ram_available, ..DeviceFacts::default() }
    }
}

/// The AI memory setting (Settings ▸ Memory & CPU ▸ AI Memory).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AiMemory {
    #[default]
    Automatic,
    /// As if the machine had 25 % less memory.
    Conservative,
    /// As if it had 25 % more (never more than the card).
    Generous,
}

impl AiMemory {
    pub const ALL: [AiMemory; 3] = [AiMemory::Automatic, AiMemory::Conservative, AiMemory::Generous];

    /// The id in settings, `--ai-memory` and `hello`'s `aiMemory`.
    pub fn id(self) -> &'static str {
        match self {
            AiMemory::Automatic => "automatic",
            AiMemory::Conservative => "conservative",
            AiMemory::Generous => "generous",
        }
    }

    /// `automatic` / `auto`, `conservative`, `generous` (any case); anything else: `None`.
    pub fn parse(v: &str) -> Option<AiMemory> {
        match v.trim().to_ascii_lowercase().as_str() {
            "automatic" | "auto" | "" => Some(AiMemory::Automatic),
            "conservative" => Some(AiMemory::Conservative),
            "generous" => Some(AiMemory::Generous),
            _ => None,
        }
    }

    /// The memory the profile is computed for, in per mille of the real amount.
    fn permille(self) -> u64 {
        match self {
            AiMemory::Automatic => 1000,
            AiMemory::Conservative => 750,
            AiMemory::Generous => 1250,
        }
    }
}

/// Every size the worker takes from the machine (see the module docs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryProfile {
    /// `"16 GB dedicated (CUDA)"`, `"integrated graphics, AI on the CPU (16 GB RAM)"`.
    pub label: String,
    pub kind: DeviceKind,
    pub setting: AiMemory,
    /// The budget unless `runtime.json` sets one ([`crate::memory::DEFAULT_BUDGET`] at 16 GB).
    pub budget: Budget,
    /// The least free memory kept ([`MARGIN`] at 16 GB).
    pub margin: u64,
    /// What other programs' peak may add to the reserve, per mille of the card (500: half).
    pub others_cap_permille: u32,
    /// Pins together plan at most this share of the budget, per mille
    /// ([`crate::engine::PIN_SHARE_PERMILLE`]).
    pub pin_share_permille: u64,
    /// The upscale retry level a job starts at when the cost table recorded none (0: whole frame).
    pub upscale_start: u8,
    /// The most Whisper windows decoded at a time ([`crate::memory::BATCHES`]`[0]` at 16 GB).
    pub whisper_batch: u8,
    /// The most alignment windows run at a time on CUDA (`speech::align::MAX_BATCH` at 16 GB).
    pub align_batch: usize,
    /// The most models loaded at once (`None`: as many as fit).
    pub max_resident: Option<usize>,
    /// Whether `preload` loads ahead of time.
    pub preload: bool,
    /// Warn before a job whose planned need passes the budget.
    pub warn_over_budget: bool,
    /// CPU only: the RAM the worker plans with (bytes).
    pub ram_budget: Option<u64>,
    /// CPU only: the RAM kept for the editor (its caches, and its textures on unified graphics).
    pub editor_share: u64,
    /// The budget (bytes) the hardware allowance capped this profile at (`None`:
    /// not capped).
    pub allowance_cap: Option<u64>,
    /// A CUDA card under 12 GiB: `enhance` (Sidon's chunk), `interp` and `depth` get
    /// retry levels and Sidon's starting chunk follows the room ([`crate::plan::low_end_levels`]).
    pub low_end_levels: bool,
    /// A CUDA card under 8 GiB: ONNX Runtime sessions search cuDNN's algorithms
    /// heuristically and stop at an arena limit (an allocation over it fails as `oom`, into the
    /// retry levels) instead of spilling into system memory.
    pub ort_fail_fast: bool,
}

impl Default for MemoryProfile {
    /// The values the worker always had (a 16 GB dedicated card, Automatic).
    fn default() -> MemoryProfile {
        MemoryProfile {
            label: "16 GB dedicated (CUDA)".into(),
            kind: DeviceKind::Cuda,
            setting: AiMemory::Automatic,
            budget: crate::memory::DEFAULT_BUDGET,
            margin: MARGIN,
            others_cap_permille: 500,
            pin_share_permille: 500,
            upscale_start: 0,
            whisper_batch: crate::memory::BATCHES[0],
            align_batch: 8,
            max_resident: None,
            preload: true,
            warn_over_budget: false,
            ram_budget: None,
            editor_share: 0,
            allowance_cap: None,
            low_end_levels: false,
            ort_fail_fast: false,
        }
    }
}

/// Where today's values hold: 12 GiB up to 20 GiB of (effective) video memory.
const PLATEAU: (u64, u64) = (12 * GIB, 20 * GIB);
/// From here on the budget and margin stop growing.
const LARGE: u64 = 32 * GIB;
/// Under this, a card is small.
const SMALL: u64 = 8 * GIB;

/// Below these card totals the low-end flags apply: an 11 GB card, not a 12 GB one
/// (cards report ~100 MiB under their size: a 12 GB card reads ~11.9 GiB), and a
/// 6-7 GB card, not an 8 GB one (~7.9 GiB).
const LOW_END_CARD: u64 = 11 * GIB + GIB / 2;
const FAIL_FAST_CARD: u64 = 7 * GIB + GIB / 2;

/// The RAM kept for the editor on a CPU-only worker (its caches), and more on unified graphics
/// (its working textures and upload buffers live in the same RAM).
const EDITOR_RAM: u64 = 2 * GIB;
const EDITOR_UNIFIED_EXTRA: u64 = GIB;
/// The least RAM budget (bytes) a CPU-only worker plans with.
const MIN_RAM_BUDGET: u64 = GIB;
/// The RAM assumed when the system doesn't say.
const UNKNOWN_RAM: u64 = 8 * GIB;
/// The least AI budget a hardware allowance leaves on a CUDA card.
const MIN_AI_VRAM: u64 = 512 * MIB;

/// `x` scaled by `permille`.
fn scale(x: u64, permille: u64) -> u64 {
    u64::try_from(u128::from(x) * u128::from(permille) / 1000).unwrap_or(u64::MAX)
}

/// `a + (b − a) · (x − lo) / (hi − lo)`, for `x` in `lo..=hi` (clamped).
fn lerp(x: u64, lo: u64, hi: u64, a: u64, b: u64) -> u64 {
    let x = x.clamp(lo, hi);
    let t = u128::from(x - lo);
    let span = u128::from((hi - lo).max(1));
    if b >= a { a + u64::try_from(u128::from(b - a) * t / span).unwrap_or(0) } else { a - u64::try_from(u128::from(a - b) * t / span).unwrap_or(0) }
}

/// `16 GB` (whole GiB, rounded).
fn gb(bytes: u64) -> u64 {
    (bytes + GIB / 2) / GIB
}

/// The sizes that follow from `memory` bytes in tiers (see the module docs).
struct Tier {
    upscale_start: u8,
    batch: u8,
    max_resident: Option<usize>,
    preload: bool,
    warn: bool,
}

fn tier(memory: u64) -> Tier {
    if memory < SMALL {
        Tier { upscale_start: crate::vision::upscale::LEVELS, batch: 1, max_resident: Some(1), preload: false, warn: true }
    } else if memory < PLATEAU.0 {
        Tier { upscale_start: 1, batch: 4, max_resident: None, preload: true, warn: false }
    } else {
        Tier { upscale_start: 0, batch: crate::memory::BATCHES[0], max_resident: None, preload: true, warn: false }
    }
}

impl MemoryProfile {
    /// The profile of `facts` under `setting` (pure).
    pub fn compute(facts: &DeviceFacts, setting: AiMemory) -> MemoryProfile {
        match facts.kind {
            DeviceKind::Cuda => Self::cuda(facts, setting),
            DeviceKind::CpuOnly => Self::cpu(facts, setting),
        }
    }

    fn cuda(facts: &DeviceFacts, setting: AiMemory) -> MemoryProfile {
        let total = facts.vram_total;
        let memory = scale(total, setting.permille());
        let budget_permille = u32::try_from(lerp(memory, PLATEAU.1, LARGE, 850, 900)).unwrap_or(850);
        let margin = lerp(memory, PLATEAU.1, LARGE, MARGIN, GIB);
        let budget = match setting {
            AiMemory::Automatic => Budget::Permille(budget_permille),
            // As if the card had 25 % less / more memory; never more than it has.
            _ => Budget::Bytes(scale(memory, u64::from(budget_permille)).min(total)),
        };
        let t = tier(memory);
        MemoryProfile {
            label: format!("{} GB dedicated (CUDA)", gb(total)),
            kind: DeviceKind::Cuda,
            setting,
            budget,
            margin,
            upscale_start: t.upscale_start,
            whisper_batch: t.batch,
            align_batch: usize::from(t.batch),
            max_resident: t.max_resident,
            preload: t.preload,
            warn_over_budget: t.warn,
            // The card's own size (below 16 GB only).
            low_end_levels: total < LOW_END_CARD,
            ort_fail_fast: total < FAIL_FAST_CARD,
            ..MemoryProfile::default()
        }
    }

    fn cpu(facts: &DeviceFacts, setting: AiMemory) -> MemoryProfile {
        let available = facts.ram_available.or(facts.ram_total.map(|t| t / 2)).unwrap_or(UNKNOWN_RAM);
        let editor_share = EDITOR_RAM + if facts.unified { EDITOR_UNIFIED_EXTRA } else { 0 };
        let ram_budget = scale(scale(available, setting.permille()), 850).saturating_sub(editor_share).max(MIN_RAM_BUDGET);
        let ram = facts.ram_total.map(|r| format!(" ({} GB RAM)", gb(r))).unwrap_or_default();
        let what = if facts.unified { "integrated graphics" } else { "no CUDA GPU" };
        MemoryProfile {
            label: format!("{what}, AI on the CPU{ram}"),
            kind: DeviceKind::CpuOnly,
            setting,
            // The CPU decodes one window at a time anyway.
            whisper_batch: 1,
            align_batch: 1,
            warn_over_budget: true,
            editor_share,
            ..MemoryProfile::default()
        }
        .with_ram_budget(ram_budget)
    }

    /// CPU only: the sizes that follow from a RAM budget of `ram_budget` bytes.
    fn with_ram_budget(mut self, ram_budget: u64) -> MemoryProfile {
        let t = tier(ram_budget);
        self.budget = Budget::Bytes(ram_budget);
        // On the CPU tiles only bound RAM: one step less cautious than a card of that size.
        self.upscale_start = t.upscale_start.saturating_sub(1);
        self.max_resident = if ram_budget < 4 * GIB {
            Some(1)
        } else if ram_budget < SMALL {
            Some(2)
        } else {
            None
        };
        self.preload = ram_budget >= SMALL;
        self.ram_budget = Some(ram_budget);
        self
    }

    /// This profile within the hardware allowance `a` on the machine `facts`
    /// describes (see the module docs). It only ever lowers the budget; without facts, or within
    /// an allowance that leaves more than the profile plans with, the profile is unchanged.
    pub fn within(self, facts: Option<&DeviceFacts>, a: &Allowance) -> MemoryProfile {
        let Some(facts) = facts else { return self };
        match self.kind {
            DeviceKind::Cuda => self.within_vram(facts.vram_total, a),
            DeviceKind::CpuOnly => self.within_ram(a),
        }
    }

    fn within_vram(mut self, total: u64, a: &Allowance) -> MemoryProfile {
        let whole = a.vram.or_else(|| a.vram_permille.map(|p| scale(total, u64::from(p))));
        let Some(whole) = whole.filter(|_| total > 0) else { return self };
        let cap = whole.min(total).saturating_sub(a.editor_vram.unwrap_or(0)).max(MIN_AI_VRAM);
        if cap >= self.budget.bytes(total) {
            return self;
        }
        self.budget = Budget::Bytes(cap);
        // The rest as for a card whose own budget this is, never less cautious than before.
        let t = tier(u64::try_from(u128::from(cap) * 1000 / 850).unwrap_or(u64::MAX));
        self.upscale_start = self.upscale_start.max(t.upscale_start);
        self.whisper_batch = self.whisper_batch.min(t.batch);
        self.align_batch = self.align_batch.min(usize::from(t.batch));
        self.max_resident = match (self.max_resident, t.max_resident) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, y) => x.or(y),
        };
        self.preload &= t.preload;
        self.warn_over_budget |= t.warn;
        self.capped_at(cap)
    }

    fn within_ram(self, a: &Allowance) -> MemoryProfile {
        let (Some(limit), Some(budget)) = (a.ram, self.ram_budget) else { return self };
        let cap = limit.max(MIN_RAM_BUDGET);
        if cap >= budget {
            return self;
        }
        self.with_ram_budget(cap).capped_at(cap)
    }

    fn capped_at(mut self, cap: u64) -> MemoryProfile {
        self.allowance_cap = Some(cap);
        // GB as the label's card size counts them (GiB).
        self.label = format!("{}, AI budget capped at {:.1} GB by the hardware allowance", self.label, cap as f64 / GIB as f64);
        self
    }

    /// The retry level command `cmd` starts at when the cost table recorded none.
    pub fn start_level(&self, cmd: &str) -> u8 {
        match cmd {
            "upscale" => self.upscale_start,
            _ => 0,
        }
    }

    /// The budget in bytes the worker plans with (`total`: the card's memory; the RAM budget on
    /// the CPU).
    pub fn budget_bytes(&self, total: Option<u64>) -> u64 {
        match (self.ram_budget, total) {
            (Some(r), _) => r,
            (None, Some(t)) => self.budget.bytes(t),
            (None, None) => 0,
        }
    }

    /// `hello.profile` / `memory.profile`.
    pub fn summary(&self, total: Option<u64>) -> ProfileSummary {
        ProfileSummary {
            label: self.label.clone(),
            setting: self.setting.id().to_string(),
            device: match self.kind {
                DeviceKind::Cuda => "cuda",
                DeviceKind::CpuOnly => "cpu",
            }
            .to_string(),
            budget: self.budget_bytes(total),
            upscale_start: self.upscale_start,
            whisper_batch: self.whisper_batch,
            max_resident: self.max_resident.map(|n| u32::try_from(n).unwrap_or(u32::MAX)),
            preload: self.preload,
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    /// What a 16 GB card reports: an RTX 5060 Ti 16 GB's `cudaMemGetInfo` total (15.92 GiB), and
    /// exactly 16 GiB.
    const RTX_5060_TI: u64 = 17_094_475_776;

    fn card(gib: u64) -> MemoryProfile {
        MemoryProfile::compute(&DeviceFacts::cuda(gib * GIB), AiMemory::Automatic)
    }

    /// The invariant: on a 16 GB dedicated card, Automatic, every field is what the worker used
    /// before profiles (the constants it had), field by field.
    #[test]
    fn a_16_gb_card_keeps_todays_values_field_by_field() {
        for total in [RTX_5060_TI, 16 * GIB, 12 * GIB, 20 * GIB] {
            let p = MemoryProfile::compute(&DeviceFacts::cuda(total), AiMemory::Automatic);
            assert_eq!(p.kind, DeviceKind::Cuda);
            assert_eq!(p.setting, AiMemory::Automatic);
            assert_eq!(p.budget, crate::memory::DEFAULT_BUDGET);
            assert_eq!(p.budget, Budget::Permille(850));
            assert_eq!(p.margin, crate::memory::MARGIN);
            assert_eq!(p.others_cap_permille, 500, "the editor's share capped at half the card");
            assert_eq!(p.pin_share_permille, crate::engine::PIN_SHARE_PERMILLE);
            assert_eq!(p.upscale_start, 0, "whole frames first");
            assert_eq!(p.whisper_batch, crate::memory::BATCHES[0]);
            assert_eq!(p.align_batch, crate::speech::align::MAX_BATCH);
            assert_eq!(p.max_resident, None);
            assert!(p.preload);
            assert!(!p.warn_over_budget);
            assert_eq!(p.ram_budget, None);
            assert_eq!(p.editor_share, 0);
            assert_eq!(p.start_level("upscale"), 0);
            assert_eq!(p.start_level("transcribe"), 0);
            assert!(!p.low_end_levels && !p.ort_fail_fast);
            // The reserve and the others' cap come out as with the constants.
            assert_eq!(p.budget.reserve_in(total, p.margin), p.budget.reserve(total));
        }
        assert_eq!(MemoryProfile::compute(&DeviceFacts::cuda(RTX_5060_TI), AiMemory::Automatic).label, "16 GB dedicated (CUDA)");
        // The whole profile equals the default, label included.
        assert_eq!(card(16), MemoryProfile::default());
    }

    /// The card's emulated total (`vram=6`) sizes the profile as a 6 GB card, and
    /// unset the facts (so the profile) are exactly the real card's.
    #[test]
    fn an_emulated_card_total_sizes_the_profile() {
        use effectcraft_ml_protocol::{Vram, emulate::Emulation};
        let real = Vram { total: RTX_5060_TI, free: RTX_5060_TI };
        let facts = |e: &Emulation| {
            let v = e.vram(real);
            DeviceFacts { vram_free: v.free, ..DeviceFacts::cuda(v.total) }
        };
        let off = MemoryProfile::compute(&facts(&Emulation::default()), AiMemory::Automatic);
        assert_eq!(off, MemoryProfile::default(), "unset: today's 16 GB values");
        let six = MemoryProfile::compute(&facts(&Emulation::parse("vram=6").unwrap()), AiMemory::Automatic);
        assert_eq!(six, card(6));
        assert_ne!(six, off);
    }

    /// 4 / 8 / 12 / 16 / 24 / 32 GB dedicated: less on small cards, more on large ones.
    #[test]
    fn profiles_scale_with_the_card() {
        let p4 = card(4);
        assert_eq!((p4.upscale_start, p4.whisper_batch, p4.align_batch), (3, 1, 1), "smallest tiles, one at a time");
        assert_eq!(p4.max_resident, Some(1));
        assert!(!p4.preload && p4.warn_over_budget);
        assert_eq!((p4.budget, p4.margin), (Budget::Permille(850), MARGIN));
        assert_eq!(p4.label, "4 GB dedicated (CUDA)");

        let p8 = card(8);
        assert_eq!((p8.upscale_start, p8.whisper_batch, p8.align_batch, p8.max_resident), (1, 4, 4, None));
        assert!(p8.preload && !p8.warn_over_budget);

        let p12 = card(12);
        assert_eq!(p12, MemoryProfile { label: "12 GB dedicated (CUDA)".into(), ..MemoryProfile::default() });

        let p24 = card(24);
        let p32 = card(32);
        let Budget::Permille(b24) = p24.budget else { panic!("{p24:?}") };
        assert!(b24 > 850 && b24 < 900, "{b24}");
        assert_eq!(p32.budget, Budget::Permille(900));
        assert!(p24.margin > MARGIN && p24.margin < GIB);
        assert_eq!(p32.margin, GIB, "more kept free in bytes");
        assert!(p32.budget.reserve_in(32 * GIB, p32.margin) > Budget::Permille(850).reserve(16 * GIB));
        assert!(p32.budget.reserve_in(32 * GIB, p32.margin) < Budget::Permille(850).reserve(32 * GIB), "a smaller share");
        assert_eq!(card(64).budget, Budget::Permille(900), "clamped");
        for p in [&p24, &p32] {
            assert_eq!((p.upscale_start, p.whisper_batch, p.max_resident, p.preload), (0, 8, None, true));
            assert_eq!(p.pin_share_permille, 500, "pins stay a share of the budget");
        }
        // The budget grows continuously between 20 and 32 GB.
        let mut last = 0;
        for gib in 20..=32 {
            let Budget::Permille(b) = card(gib).budget else { panic!() };
            assert!(b >= last);
            last = b;
        }
    }

    /// An integrated adapter with 16 GB shared RAM, and CPU-only with 8 GB RAM.
    #[test]
    fn without_cuda_the_budget_is_system_ram() {
        let igpu = MemoryProfile::compute(&DeviceFacts::cpu(Some(16 * GIB), Some(12 * GIB), true), AiMemory::Automatic);
        assert_eq!(igpu.kind, DeviceKind::CpuOnly);
        assert_eq!(igpu.label, "integrated graphics, AI on the CPU (16 GB RAM)");
        assert_eq!(igpu.editor_share, 3 * GIB);
        let want = scale(12 * GIB, 850) - 3 * GIB;
        assert_eq!(igpu.ram_budget, Some(want));
        assert_eq!(igpu.budget, Budget::Bytes(want));
        assert_eq!((igpu.whisper_batch, igpu.align_batch), (1, 1));
        assert_eq!(igpu.max_resident, Some(2));
        assert!(!igpu.preload && igpu.warn_over_budget);

        let cpu = MemoryProfile::compute(&DeviceFacts::cpu(Some(8 * GIB), Some(5 * GIB), false), AiMemory::Automatic);
        assert_eq!(cpu.label, "no CUDA GPU, AI on the CPU (8 GB RAM)");
        assert_eq!(cpu.editor_share, 2 * GIB);
        assert_eq!(cpu.ram_budget, Some(scale(5 * GIB, 850) - 2 * GIB));
        assert_eq!(cpu.max_resident, Some(1));
        assert_eq!(cpu.upscale_start, 2, "512 px tiles");
        assert_eq!(cpu.summary(None).device, "cpu");
        assert_eq!(cpu.summary(None).budget, cpu.ram_budget.unwrap());

        // Lots of RAM: no limit on models, preload on.
        let big = MemoryProfile::compute(&DeviceFacts::cpu(Some(64 * GIB), Some(48 * GIB), false), AiMemory::Automatic);
        assert_eq!((big.max_resident, big.preload, big.upscale_start), (None, true, 0));
        // Nothing known: 8 GB assumed, never below the least budget.
        let unknown = MemoryProfile::compute(&DeviceFacts::cpu(None, None, false), AiMemory::Automatic);
        assert_eq!(unknown.label, "no CUDA GPU, AI on the CPU");
        assert_eq!(unknown.ram_budget, Some(scale(UNKNOWN_RAM, 850) - 2 * GIB));
        let tiny = MemoryProfile::compute(&DeviceFacts::cpu(Some(2 * GIB), Some(GIB), true), AiMemory::Automatic);
        assert_eq!(tiny.ram_budget, Some(MIN_RAM_BUDGET));
    }

    /// Conservative computes as if the card had 25 % less, Generous 25 % more (never more than
    /// the card).
    #[test]
    fn the_setting_shifts_the_profile() {
        let total = 16 * GIB;
        let c = MemoryProfile::compute(&DeviceFacts::cuda(total), AiMemory::Conservative);
        assert_eq!(c.budget, Budget::Bytes(scale(12 * GIB, 850)));
        assert_eq!(c.label, "16 GB dedicated (CUDA)", "the label names the machine");
        assert_eq!(c.setting, AiMemory::Conservative);
        assert_eq!(c.summary(Some(total)).setting, "conservative");
        let c = MemoryProfile::compute(&DeviceFacts::cuda(RTX_5060_TI), AiMemory::Conservative);
        assert_eq!((c.upscale_start, c.whisper_batch), (1, 4), "15.9 GB × 0.75 is under 12 GB");
        let g = MemoryProfile::compute(&DeviceFacts::cuda(total), AiMemory::Generous);
        assert_eq!(g.budget, Budget::Bytes(total), "never more than the card");
        assert_eq!(g.budget.reserve_in(total, g.margin), g.margin);
        let g6 = MemoryProfile::compute(&DeviceFacts::cuda(6 * GIB + GIB / 2), AiMemory::Generous);
        assert_eq!(g6.upscale_start, 1, "6.5 GB × 1.25 is over 8 GB");
        let cpu_c = MemoryProfile::compute(&DeviceFacts::cpu(Some(16 * GIB), Some(12 * GIB), false), AiMemory::Conservative);
        assert_eq!(cpu_c.ram_budget, Some(scale(scale(12 * GIB, 750), 850) - 2 * GIB));
        for s in AiMemory::ALL {
            assert_eq!(AiMemory::parse(s.id()), Some(s));
        }
        assert_eq!(AiMemory::parse(" Auto "), Some(AiMemory::Automatic));
        assert_eq!(AiMemory::parse("lots"), None);
    }

    #[test]
    fn the_summary_names_the_sizes() {
        let s = card(4).summary(Some(4 * GIB));
        assert_eq!(s.label, "4 GB dedicated (CUDA)");
        assert_eq!((s.device.as_str(), s.setting.as_str()), ("cuda", "automatic"));
        assert_eq!(s.budget, scale(4 * GIB, 850));
        assert_eq!((s.upscale_start, s.whisper_batch, s.max_resident, s.preload), (3, 1, Some(1), false));
        assert_eq!(MemoryProfile::default().summary(None).budget, 0);
    }

    /// Automatic (`{}`) changes nothing; an allowance under the profile's budget
    /// shrinks it (less the editor's share) and the tiers follow; one over it changes nothing.
    #[test]
    fn the_hardware_allowance_only_lowers_the_profile() {
        let facts = DeviceFacts::cuda(RTX_5060_TI);
        let p = MemoryProfile::compute(&facts, AiMemory::Automatic);
        assert_eq!(p.clone().within(Some(&facts), &Allowance::default()), MemoryProfile::default(), "Automatic: today's values");
        assert_eq!(p.clone().within(None, &Allowance { vram: Some(4 * GIB), ..Allowance::default() }), p, "no facts: unchanged");
        // The whole card for Hollistic: the profile's 85 % is less than the card less the
        // editor's 1 GB, so nothing changes.
        let all = Allowance { vram: Some(RTX_5060_TI), editor_vram: Some(GIB), ..Allowance::default() };
        assert_eq!(p.clone().within(Some(&facts), &all), p);
        // Medium on this card: 75 % for Hollistic, the editor's 3 GB off it.
        let medium = Allowance { vram: Some(scale(RTX_5060_TI, 750)), editor_vram: Some(3 * GIB), ..Allowance::default() };
        let m = p.clone().within(Some(&facts), &medium);
        let cap = scale(RTX_5060_TI, 750) - 3 * GIB;
        assert_eq!((m.budget, m.allowance_cap), (Budget::Bytes(cap), Some(cap)));
        assert_eq!((m.upscale_start, m.whisper_batch, m.align_batch), (1, 4, 4), "a 9 GB budget sizes like a 10-11 GB card");
        assert_eq!(m.summary(Some(RTX_5060_TI)).budget, cap);
        assert_eq!(m.label, "16 GB dedicated (CUDA), AI budget capped at 8.9 GB by the hardware allowance");
        assert_eq!(m.margin, MARGIN, "the margin stays");
        // The same as a share of a card the host doesn't know yet.
        let share = Allowance { vram_permille: Some(750), editor_vram: Some(3 * GIB), ..Allowance::default() };
        assert_eq!(p.clone().within(Some(&facts), &share), m);
        // Small on a 4 GB card: never under the least AI budget; one model, no preload.
        let f4 = DeviceFacts::cuda(4 * GIB);
        let s = MemoryProfile::compute(&f4, AiMemory::Automatic)
            .within(Some(&f4), &Allowance { vram: Some(2 * GIB), editor_vram: Some(2 * GIB), ..Allowance::default() });
        assert_eq!(s.budget, Budget::Bytes(MIN_AI_VRAM));
        assert_eq!((s.max_resident, s.preload, s.warn_over_budget), (Some(1), false, true));
        // A 32 GB card capped to 6 GB: small-card sizes.
        let f32g = DeviceFacts::cuda(32 * GIB);
        let c = MemoryProfile::compute(&f32g, AiMemory::Automatic).within(Some(&f32g), &Allowance { vram: Some(6 * GIB), ..Allowance::default() });
        assert_eq!((c.budget, c.upscale_start, c.max_resident), (Budget::Bytes(6 * GIB), 3, Some(1)));
        assert_eq!(c.margin, GIB, "the big card's margin stays");
    }

    /// The low-end flags follow the card's own size: retry levels under 12 GiB, ORT
    /// fail-fast under 8 GiB; never on the CPU, never from the setting or the allowance.
    #[test]
    fn the_low_end_flags_follow_the_card() {
        let flags = |p: &MemoryProfile| (p.low_end_levels, p.ort_fail_fast);
        assert_eq!(flags(&card(6)), (true, true));
        assert_eq!(flags(&card(4)), (true, true));
        assert_eq!(flags(&card(8)), (true, false));
        assert_eq!(flags(&card(11)), (true, false));
        // What 12 GB and 8 GB cards report (~100 MiB under their size).
        let read = |gib: u64| MemoryProfile::compute(&DeviceFacts::cuda(gib * GIB - 100 * MIB), AiMemory::Automatic);
        assert_eq!(flags(&read(12)), (false, false), "a 12 GB card");
        assert_eq!(flags(&read(8)), (true, false), "an 8 GB card doesn't fail fast");
        assert_eq!(flags(&read(6)), (true, true));
        for gib in [12, 16, 24] {
            assert_eq!(flags(&card(gib)), (false, false), "{gib} GB");
        }
        assert_eq!(flags(&MemoryProfile::compute(&DeviceFacts::cuda(RTX_5060_TI), AiMemory::Conservative)), (false, false), "the setting doesn't");
        let f = DeviceFacts::cuda(RTX_5060_TI);
        let capped = MemoryProfile::compute(&f, AiMemory::Automatic).within(Some(&f), &Allowance { vram: Some(4 * GIB), ..Allowance::default() });
        assert_eq!(flags(&capped), (false, false), "nor the allowance");
        assert_eq!(flags(&MemoryProfile::compute(&DeviceFacts::cpu(Some(8 * GIB), Some(5 * GIB), false), AiMemory::Automatic)), (false, false));
    }

    /// Without CUDA the RAM allowance caps the RAM budget, and the resident limit
    /// and preload follow it.
    #[test]
    fn the_ram_allowance_caps_a_cpu_worker() {
        let facts = DeviceFacts::cpu(Some(64 * GIB), Some(48 * GIB), false);
        let big = MemoryProfile::compute(&facts, AiMemory::Automatic);
        assert_eq!(big.clone().within(Some(&facts), &Allowance::default()), big);
        assert_eq!(big.clone().within(Some(&facts), &Allowance { ram: Some(60 * GIB), ..Allowance::default() }), big, "over the budget: unchanged");
        let small = big.clone().within(Some(&facts), &Allowance { ram: Some(3 * GIB), vram: Some(GIB), ..Allowance::default() });
        assert_eq!((small.ram_budget, small.budget), (Some(3 * GIB), Budget::Bytes(3 * GIB)));
        assert_eq!((small.max_resident, small.preload, small.upscale_start), (Some(1), false, 2));
        assert_eq!(small.allowance_cap, Some(3 * GIB));
        assert!(small.label.starts_with("no CUDA GPU, AI on the CPU (64 GB RAM), AI budget capped at 3.0 GB"), "{}", small.label);
        let floor = big.within(Some(&facts), &Allowance { ram: Some(1), ..Allowance::default() });
        assert_eq!(floor.ram_budget, Some(MIN_RAM_BUDGET));
    }
}
