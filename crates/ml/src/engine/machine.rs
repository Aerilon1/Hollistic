//! The engine's side of the memory profile ([`crate::profile`]).
//!
//! - **The profile** ([`Engine::profile`]): computed at start from the CUDA device's memory
//!   ([`Engine::new`]), or from system RAM on a worker without CUDA ([`Engine::with_ram_probe`]);
//!   computed again when `hello` carries another AI memory setting ([`Engine::set_ai_memory`]).
//!   Its budget applies unless `runtime.json` sets one ([`Engine::budget`]).
//! - **Resident models** ([`Engine::keep_resident_under`]): on a machine whose profile limits the
//!   models kept loaded, the least recently used idle model (never a held, pinned or protected
//!   one) is unloaded **before** another loads.
//! - **The RAM guard** ([`Engine::ram_room`]): without CUDA, a nested job must fit in the
//!   available RAM less the editor's share and the margin, instead of the guard switching off.
//! - **Early warning** ([`Engine::warn_if_over_budget`]): on small machines a job whose planned
//!   need passes the whole budget is logged before it runs.
//! - **the hardware allowance** ([`Engine::set_allowance`]): the profile is sized
//!   within it ([`MemoryProfile::within`]); its GPU share paces the model lane
//!   ([`Engine::rest_after`]) and its CPU threads size new ONNX Runtime sessions
//!   ([`Engine::cpu_threads`]).

use std::collections::HashMap;
use std::sync::Arc;

use effectcraft_ml_protocol::{Allowance, ProfileSummary};

use super::{Engine, lock};
use crate::memory::{self, Budget, Candidate, Probe};
use crate::profile::{AiMemory, DeviceFacts, MemoryProfile};

/// The least a model holds (its weights and what its jobs grew it by) to count
/// against the profile's resident limit ([`Engine::keep_resident_under`]).
pub(crate) const RESIDENT_MIN: u64 = 256 * 1024 * 1024;

/// What the early warning said: the biggest plan each command was
/// warned about (its log line is written once per command, not per request), and the last one.
#[derive(Default)]
pub(super) struct OverBudget {
    warned: HashMap<String, u64>,
    last: Option<String>,
}

impl OverBudget {
    /// Record that `cmd` planned `need` (`line` says so); whether to log it: the first time for
    /// `cmd`, or when this plan is bigger than the one logged.
    pub(super) fn note(&mut self, cmd: &str, need: u64, line: &str) -> bool {
        let first = self.warned.get(cmd).is_none_or(|before| need > *before);
        if first {
            self.warned.insert(cmd.to_string(), need);
        }
        self.last = Some(line.to_string());
        first
    }
}

/// The profile of `facts` under `setting`; without facts today's values (with the setting named).
pub(super) fn profile_of(facts: Option<&DeviceFacts>, setting: AiMemory) -> MemoryProfile {
    match facts {
        Some(f) => MemoryProfile::compute(f, setting),
        None => MemoryProfile { setting, ..MemoryProfile::default() },
    }
}

impl Engine {
    /// The memory profile in effect.
    pub fn profile(&self) -> MemoryProfile {
        lock(&self.profile).clone()
    }

    /// The budget the worker plans with: `runtime.json`'s `vramBudget`, else the profile's.
    /// Within the hardware allowance's cap either way.
    pub(crate) fn budget(&self) -> Budget {
        let (budget, cap) = {
            let p = lock(&self.profile);
            (p.budget, p.allowance_cap)
        };
        match (self.config.vram_budget, cap) {
            (Some(b), Some(cap)) => match lock(&self.facts).map(|f| f.vram_total).filter(|t| *t > 0) {
                Some(total) if b.bytes(total) > cap => Budget::Bytes(cap),
                _ => b,
            },
            (Some(b), None) => b,
            (None, _) => budget,
        }
    }

    /// The least free memory kept ([`memory::MARGIN`] at 16 GB).
    pub(crate) fn margin(&self) -> u64 {
        lock(&self.profile).margin
    }

    /// The video memory one job may take at its peak: the budget on this GPU
    /// (within the hardware allowance, less the editor's share) less the margin. `None` without
    /// a GPU.
    pub(crate) fn job_vram(&self) -> Option<u64> {
        let total = (self.vram)()?.total;
        Some(self.budget().bytes(total).saturating_sub(self.margin()))
    }

    /// Whether this card has the low-end retry levels
    /// ([`MemoryProfile::low_end_levels`]).
    pub(crate) fn low_end_levels(&self) -> bool {
        lock(&self.profile).low_end_levels
    }

    /// The session options a new ONNX Runtime session opens with: `tuning`, or on
    /// a card under 8 GiB ([`MemoryProfile::ort_fail_fast`]) the heuristic search and an arena
    /// limit of the job's room less what the other loaded models hold now (their weights and grown
    /// arenas, not their planned cost: a job's second session would get too little)
    /// ([`crate::vision::onnx::session_limit`]). Without a reading, no limit.
    pub(crate) fn session_tuning(&self, tuning: crate::vision::onnx::Tuning) -> crate::vision::onnx::Tuning {
        use crate::vision::onnx;
        if !lock(&self.profile).ort_fail_fast {
            return tuning;
        }
        let limit = (self.vram)().map(|v| {
            let others = lock(&self.models).values().map(|m| m.bytes.saturating_add(m.grown)).fold(0, u64::saturating_add);
            onnx::session_limit(self.job_vram().unwrap_or(0), others, v.total, self.reserve(v.total))
        });
        onnx::fail_fast(tuning, true, limit)
    }

    /// Size the profile from `facts` (tests: a fake machine).
    pub fn with_facts(self, facts: DeviceFacts) -> Engine {
        let setting = lock(&self.profile).setting;
        let allowance = *lock(&self.allowance);
        *lock(&self.profile) = MemoryProfile::compute(&facts, setting).within(Some(&facts), &allowance);
        *lock(&self.facts) = Some(facts);
        self
    }

    /// A worker without CUDA: system RAM read by `probe` sizes the profile (once, now) and is
    /// the preemption guard's probe from now on.
    pub fn with_ram_probe(mut self, probe: Probe) -> Engine {
        let ram = probe();
        let facts = DeviceFacts::cpu(ram.map(|r| r.total), ram.map(|r| r.free), self.config.gpu_shared);
        self.ram = Some(probe);
        let e = self.with_facts(facts);
        log::info!("memory profile: {}", lock(&e.profile).label);
        e
    }

    /// The AI memory setting changed: compute the profile again from the same facts.
    pub fn set_ai_memory(&self, setting: AiMemory) {
        let facts = *lock(&self.facts);
        let mut p = lock(&self.profile);
        if p.setting == setting {
            return;
        }
        *p = profile_of(facts.as_ref(), setting).within(facts.as_ref(), &lock(&self.allowance));
        log::info!("AI memory {}: {}", setting.id(), p.label);
        // The budget changed: what was over the old one may fit now, and what fits may not.
        drop(p);
        *lock(&self.over_budget) = OverBudget::default();
    }

    /// The hardware allowance changed (`hello.allowance`): size the profile again
    /// within it; the GPU share and CPU threads apply from the next request.
    pub fn set_allowance(&self, allowance: Allowance) {
        if *lock(&self.allowance) == allowance {
            return;
        }
        *lock(&self.allowance) = allowance;
        let facts = *lock(&self.facts);
        let setting = lock(&self.profile).setting;
        let p = profile_of(facts.as_ref(), setting).within(facts.as_ref(), &allowance);
        log::info!("hardware allowance {}: {}", serde_json::to_string(&allowance).unwrap_or_default(), p.label);
        *lock(&self.profile) = p;
        *lock(&self.over_budget) = OverBudget::default();
    }

    /// The hardware allowance in effect.
    pub fn allowance(&self) -> Allowance {
        *lock(&self.allowance)
    }

    /// The CPU threads the allowance gives model sessions (`None`: their default).
    pub fn cpu_threads(&self) -> Option<usize> {
        lock(&self.allowance).cpu_threads.and_then(|n| usize::try_from(n).ok()).filter(|n| *n > 0)
    }

    /// ONNX Runtime's intra-op threads for the allowance's CPU threads: the
    /// same share of the physical cores (ORT's own default), so CPU 75 % never gives it more
    /// threads than Automatic (`None`: its default).
    pub fn ort_threads(&self) -> Option<usize> {
        let Some(n) = self.cpu_threads() else {
            return crate::ram::ort_default_threads(&effectcraft_ml_protocol::emulate::Emulation::active(), crate::ram::physical_cores);
        };
        let logical = effectcraft_ml_protocol::emulate::Emulation::active().cores(std::thread::available_parallelism().map_or(n, std::num::NonZero::get));
        crate::ram::ort_threads(n, logical, crate::ram::physical_cores())
    }

    /// After a model job that kept the GPU busy for `busy`: rest so the lane's
    /// busy share stays near the allowance's GPU % (no rest at 100 %). `sleep` waits (tests: a
    /// fake clock); the rest is taken in short steps so a raised share ends it early.
    /// And a closed queue (`quit`) ends it: the worker saves its costs and
    /// exits within the host's 2 s instead of being killed mid-rest.
    pub fn rest_after(&self, busy: std::time::Duration, sleep: &mut dyn FnMut(std::time::Duration)) -> std::time::Duration {
        const STEP: std::time::Duration = std::time::Duration::from_millis(100);
        let mut rested = std::time::Duration::ZERO;
        loop {
            let want = effectcraft_ml_protocol::allowance::duty_rest(busy, lock(&self.allowance).gpu_share());
            let Some(left) = want.checked_sub(rested).filter(|d| !d.is_zero() && !self.sched.is_closed()) else { return rested };
            let d = left.min(STEP);
            sleep(d);
            rested += d;
        }
    }

    /// `hello`'s `aiMemory`; an unknown value is logged and ignored.
    pub(crate) fn set_ai_memory_text(&self, text: &str) {
        match AiMemory::parse(text) {
            Some(s) => self.set_ai_memory(s),
            None => log::warn!("unknown AI memory setting {text:?} ignored"),
        }
    }

    /// `hello.profile` / `memory.profile`.
    pub fn profile_summary(&self) -> ProfileSummary {
        let total = (self.vram)().map(|v| v.total);
        let (mut s, ram_budget) = {
            let p = lock(&self.profile);
            (p.summary(total), p.ram_budget)
        };
        // `runtime.json`'s budget wins over the profile's (the GPU's; the CPU plans with RAM).
        // Within the hardware allowance's cap, as [`Self::budget`] plans.
        if let (Some(_), Some(t), None) = (self.config.vram_budget, total, ram_budget) {
            s.budget = self.budget().bytes(t);
        }
        s
    }

    /// Before a load: while the profile's limit on resident models is reached, unload the least
    /// recently used model no job holds or asked for that isn't pinned or in `protect`. Returns the ids
    /// unloaded. only models of at least [`RESIDENT_MIN`] count (`incoming`: the
    /// size of the one about to load): a small one (ECAPA, 83 MB) neither unloads a big one
    /// (Whisper, 1.6 GB) nor goes for one, so neither reloads from disk on every switch.
    /// On a small card only ([`MemoryProfile::low_end_levels`]): the 16 GB
    /// card under a small allowance and the CPU profile (whose RAM arenas `grown` never measures)
    /// count models as before.
    pub(crate) fn keep_resident_under(&self, protect: &[String], incoming: u64) -> Vec<String> {
        let (max, floor) = {
            let p = lock(&self.profile);
            (p.max_resident, if p.low_end_levels { RESIDENT_MIN } else { 0 })
        };
        let Some(max) = max else { return Vec::new() };
        if incoming < floor {
            return Vec::new();
        }
        // Nor one a running (or paused) job asked for: a job that runs two
        // models in turn (a restore chain, frame after frame) would reload both every frame.
        // What memory really allows stays `make_room`'s call.
        let mut protect = protect.to_vec();
        protect.extend(self.framed_models());
        let pinned = self.pinned();
        let counts = |m: &super::Loaded| m.bytes.saturating_add(m.grown) >= floor;
        let mut gone = Vec::new();
        loop {
            let picked = {
                let mut models = lock(&self.models);
                if models.values().filter(|m| counts(m)).count() < max.max(1) {
                    break;
                }
                let candidates = models.iter().filter(|(_, m)| counts(m)).map(|(id, m)| Candidate {
                    id,
                    last_used: m.last_used,
                    in_use: Arc::strong_count(&m.model) > 1,
                    cost: m.cost,
                    load_ms: None,
                    pinned: pinned.contains(id),
                });
                let id = memory::victim(candidates, &protect, u64::MAX).map(str::to_string);
                id.and_then(|id| models.remove(&id).map(|m| (id, m)))
            };
            let Some((id, m)) = picked else { break };
            drop(m);
            let _ = self.device.candle.synchronize();
            let line = format!("unloaded {id} before a load: this machine keeps at most {max} model(s) loaded ({})", lock(&self.profile).label);
            log::info!("{line}");
            self.evictions.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            *lock(&self.last_eviction) = Some(line);
            gone.push(id);
        }
        gone
    }

    /// Without CUDA: the RAM a nested job may take (available RAM plus what idle models outside
    /// every job's frame would give back, less the editor's share and the margin). `None`
    /// without a RAM probe or a reading.
    pub(crate) fn ram_room(&self, reclaim: u64) -> Option<u64> {
        let ram = self.ram.as_ref()?;
        let r = ram()?;
        let (share, margin) = {
            let p = lock(&self.profile);
            (p.editor_share, p.margin)
        };
        Some(r.free.saturating_add(reclaim).saturating_sub(share.saturating_add(margin)))
    }

    /// The last job the early warning named (`hello` / `memory`
    /// `overBudget`); `None` while none was over the budget.
    pub(crate) fn last_over_budget(&self) -> Option<String> {
        lock(&self.over_budget).last.clone()
    }

    /// Before a planned job: on a machine whose profile warns early, note when its planned need
    /// passes the whole budget (it would run slowly or fail late) and log it, once per command
    /// (a per-frame job would write a line per frame) unless a bigger job of it comes. Returns
    /// whether it was over.
    pub(crate) fn warn_if_over_budget(&self, cmd: &str, need: u64) -> bool {
        let (warn, label) = {
            let p = lock(&self.profile);
            (p.warn_over_budget, p.label.clone())
        };
        if !warn {
            return false;
        }
        let total = (self.vram)().map(|v| v.total);
        let budget = lock(&self.profile).budget_bytes(total);
        // `runtime.json`'s budget within the hardware allowance's cap.
        let budget = match (self.config.vram_budget, total) {
            (Some(_), Some(t)) => self.budget().bytes(t),
            _ => budget,
        };
        if budget == 0 || need <= budget {
            return false;
        }
        let line = format!("{cmd} plans {} but this machine's AI budget is {} ({label})", memory::gb_text(need), memory::gb_text(budget));
        if lock(&self.over_budget).note(cmd, need, &line) {
            log::warn!("{line}: it may run slowly or run out of memory");
        }
        true
    }
}
