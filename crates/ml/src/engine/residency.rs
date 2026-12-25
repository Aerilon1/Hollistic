//! residency: room for a model job's whole need before it starts, and what it
//! really took.
//!
//! - **Admission** ([`Engine::admit`]): a job with a [`crate::plan::Plan`] gets
//!   [`Engine::make_room`] for the plan's `need` (the weights of its models not loaded, plus its
//!   measured activation peak for its size bucket less what its loaded models already hold;
//!   [`Engine::planned_need`]) before it runs. If memory is still short it runs anyway and the
//!   log says so. The load-time room in [`Engine::model`] stays for models no plan named.
//! - **Measurement** ([`Engine::record`]): while a model job runs on the GPU a
//!   [`PeakSampler`] watches the free memory; when it ends well, its peak (the deepest dip less
//!   the weights it loaded) goes into the cost table under its models and bucket. A job inside
//!   which a nested job ran ([`super::preempt`]) isn't recorded: the sample isn't its own.
//! - **`memory`** ([`Engine::memory`]): the budget, the reserve, free and total memory, what
//!   each loaded model holds and the whole cost table.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::{Command, MemoryCost, MemoryModel, MemoryPeak, MemoryReply};

use super::{Engine, lock};
use crate::costs;
use crate::memory::{self, Bucket, PeakSampler};

/// A model job being watched ([`Engine::admit`] → [`Engine::record`]).
pub(crate) struct Watch {
    bucket: Bucket,
    sampler: PeakSampler,
    start: Instant,
    /// [`Engine::gpu_runs`] when it started (its own start counted).
    runs: u64,
    /// The plan admission made (reused for the job's retry levels).
    plan: Option<crate::plan::Plan>,
    /// [`crate::vision::onnx::new_shapes`] when it started.
    shapes: u64,
}

impl Watch {
    /// The plan admission made for the job (`None`: it has none).
    pub(crate) fn plan(&self) -> Option<&crate::plan::Plan> {
        self.plan.as_ref()
    }

    /// Keep the job's peak under `bucket` (a Whisper batch size, set while it ran).
    pub(crate) fn set_bucket(&mut self, bucket: Bucket) {
        self.bucket = bucket;
    }
}

fn ms(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

impl Engine {
    /// Before model job `cmd` runs (its frame pushed): make room for its plan's need, then watch
    /// its peak. `None` without a GPU (nothing planned, nothing watched).
    pub(crate) fn admit(&self, cmd: &Command) -> Option<Watch> {
        (self.vram)()?;
        let plan = crate::plan::plan(self, cmd);
        let bucket = plan.as_ref().map_or_else(|| crate::plan::bucket(cmd), |p| p.bucket);
        if let Some(plan) = plan.as_ref().filter(|p| p.need > 0) {
            // Never a paused job's models (the frames below this job's), nor its own.
            let mut protect = self.paused_models();
            protect.extend(plan.models.iter().cloned());
            // Say so before a job that can't fit the budget at all (small machines).
            self.warn_if_over_budget(cmd.name(), plan.need);
            self.make_room(plan.need, &protect, false);
            if let Some(v) = (self.vram)()
                && v.free < plan.need
            {
                log::warn!("GPU memory is short: {} MB wanted, {} MB free ({})", memory::mb(plan.need), memory::mb(v.free), cmd.name());
            }
        }
        let sampler = PeakSampler::start(self.vram.clone(), memory::SAMPLE_EVERY)?;
        let shapes = crate::vision::onnx::new_shapes();
        Some(Watch { bucket, sampler, start: Instant::now(), runs: self.gpu_runs.load(Ordering::SeqCst), plan, shapes })
    }

    /// Watch the job afresh (its retry, [`Engine::run_levels`]): what the failed
    /// attempt took isn't the retry's peak, nor its time.
    pub(crate) fn rewatch(&self, w: Watch) -> Option<Watch> {
        let Watch { bucket, sampler, plan, .. } = w;
        drop(sampler);
        let sampler = PeakSampler::start(self.vram.clone(), memory::SAMPLE_EVERY)?;
        let shapes = crate::vision::onnx::new_shapes();
        Some(Watch { bucket, sampler, start: Instant::now(), runs: self.gpu_runs.load(Ordering::SeqCst), plan, shapes })
    }

    /// The model job on top ended (`ok`: with a result), its frame still on the stack: note its
    /// peak for its models and bucket, and what it left allocated (or gave back) on its models.
    pub(crate) fn record(&self, w: Watch, ok: bool) {
        let Watch { bucket, sampler, start, runs, shapes, .. } = w;
        let low = sampler.finish();
        let run_ms = ms(start.elapsed());
        let after = (self.vram)();
        let nested = self.gpu_runs.load(Ordering::SeqCst) != runs;
        let used = lock(&self.job_models).last().cloned().unwrap_or_default();
        let loads = lock(&self.job_loads).last().copied().unwrap_or(0);
        if !ok || nested || used.is_empty() {
            return;
        }
        let peak = low.peak().saturating_sub(loads);
        // Memory the job left allocated besides its loads (+: an arena grew), or gave back (−).
        let delta = after.map_or(0, |a| i128::from(low.before) - i128::from(a.free) - i128::from(loads));
        let n = i128::try_from(used.len()).unwrap_or(1).max(1);
        let share = u64::try_from((delta / n).unsigned_abs()).unwrap_or(u64::MAX);
        let mut cold = false;
        {
            let mut models = lock(&self.models);
            for id in &used {
                if let Some(m) = models.get_mut(id) {
                    if !m.buckets.contains(&bucket) {
                        m.buckets.push(bucket);
                        cold = true;
                    }
                    m.grown = if delta >= 0 { m.grown.saturating_add(share) } else { m.grown.saturating_sub(share) };
                }
            }
        }
        let key = costs::job_key(&used);
        lock(&self.costs).note_peak(&key, bucket, peak, run_ms, cold, costs::now_secs());
        self.costs_changed();
        // The slowdown detector (a first run at a size, or a model's first run at a
        // new input size, picks its algorithms: not counted).
        let first = cold || crate::vision::onnx::new_shapes() != shapes;
        let total = after.map_or(0, |a| a.total);
        self.note_run(&key, bucket, run_ms, first, low.lowest, total);
        log::debug!(
            "{key} at {}: peak {} MB over its loads ({} MB) in {run_ms} ms{}",
            bucket.name(),
            memory::mb(peak),
            memory::mb(loads),
            if cold { ", first run at this size" } else { "" }
        );
    }

    /// The video memory a job running `models` at `bucket` needs beyond what is held now: the
    /// weights of those not loaded (measured, else [`Engine::expected_cost`]) plus the job's
    /// measured peak less what its loaded models' grown arenas already hold. Without a measured
    /// peak: the expected cost of those not loaded (the estimate, which leaves room for a frame).
    pub(crate) fn planned_need(&self, models: &[String], bucket: Bucket) -> u64 {
        let loaded: Vec<(String, u64)> = {
            let m = lock(&self.models);
            models.iter().filter_map(|id| m.get(id).map(|l| (id.clone(), l.grown))).collect()
        };
        let is_loaded = |id: &String| loaded.iter().any(|(l, _)| l == id);
        let (peak, weights): (Option<u64>, Vec<Option<u64>>) = {
            let t = lock(&self.costs);
            (t.peak(&costs::job_key(models), bucket).map(|p| p.bytes), models.iter().map(|id| t.weights(id)).collect())
        };
        let fresh = models.iter().zip(weights).filter(|(id, _)| !is_loaded(id));
        match peak {
            Some(p) => {
                let w = fresh.map(|(id, w)| w.unwrap_or_else(|| self.expected_cost(id))).fold(0, u64::saturating_add);
                let grown = loaded.iter().map(|(_, g)| *g).fold(0, u64::saturating_add);
                w.saturating_add(p.saturating_sub(grown))
            }
            None => fresh.map(|(id, _)| self.expected_cost(id)).fold(0, u64::saturating_add),
        }
    }

    /// Whether the cost table holds a measured peak for a job running
    /// `models` at `bucket` (a plan's first guess stands in for it until then).
    pub(crate) fn peak_measured(&self, models: &[String], bucket: Bucket) -> bool {
        lock(&self.costs).peak(&costs::job_key(models), bucket).is_some()
    }

    /// tests: record a measured peak (as a finished job does).
    #[cfg(test)]
    pub(crate) fn note_peak_for_tests(&self, models: &[String], bucket: Bucket, bytes: u64) {
        lock(&self.costs).note_peak(&costs::job_key(models), bucket, bytes, 100, true, costs::now_secs());
    }

    /// How many pieces a Whisper decode of model `key` runs at a time
    /// ([`memory::batch_size`]): the measured peaks at each batch size against the free memory less
    /// the reserve, less what the loaded model's earlier runs left allocated. `cuda`: the model is
    /// on a CUDA device (the CPU decodes one at a time).
    pub(crate) fn speech_batch(&self, key: &str, cuda: bool) -> u8 {
        let room = (self.vram)().map(|v| v.free.saturating_sub(self.reserve(v.total)));
        let grown = lock(&self.models).get(key).map_or(0, |m| m.grown);
        let peaks: Vec<(u8, u64)> = {
            let t = lock(&self.costs);
            memory::BATCHES.iter().filter_map(|&n| Bucket::batch(n).and_then(|b| t.peak(key, b)).map(|p| (n, p.bytes.saturating_sub(grown)))).collect()
        };
        // Never more than the profile allows (8 at 16 GB; 1 on a small card).
        memory::batch_size(room, |n| peaks.iter().find(|(m, _)| *m == n).map(|(_, p)| *p), cuda).min(lock(&self.profile).whisper_batch).max(1)
    }

    /// `memory`'s reply.
    pub fn memory(&self) -> MemoryReply {
        let v = (self.vram)();
        let mut loaded: Vec<MemoryModel> = lock(&self.models).iter().map(|(id, m)| MemoryModel { id: id.clone(), cost: m.cost }).collect();
        loaded.sort_by(|a, b| a.id.cmp(&b.id));
        let resident = lock(&self.resident).clone();
        let costs: Vec<MemoryCost> = lock(&self.costs)
            .models
            .iter()
            .map(|(id, m)| MemoryCost {
                id: id.clone(),
                weights: m.weights,
                load_ms: m.load_ms,
                resident: resident.get(id).copied().unwrap_or(0),
                peaks: m
                    .peaks
                    .iter()
                    .map(|(b, p)| MemoryPeak { bucket: b.name().to_string(), bytes: p.bytes, run_ms: p.run_ms, runs: p.runs, level: p.level })
                    .collect(),
            })
            .collect();
        // The reserve with the editor's share, its reason, retries and spills.
        let at = Instant::now();
        let reserve = v.map(|v| self.reserve_why(v.total, at));
        let (others_peak, oom_retries, last_oom_retry, spill) = self.pressure_report(at);
        MemoryReply {
            budget: v.map(|v| self.budget().bytes(v.total)),
            reserve: reserve.map(|(r, _)| r),
            reserve_why: reserve.map(|(_, why)| why.text()),
            spill,
            others_peak: others_peak.filter(|_| v.is_some()),
            oom_retries,
            last_oom_retry,
            free: v.map(|v| v.free),
            total: v.map(|v| v.total),
            loaded,
            costs,
            costs_file: self.costs_file.as_deref().map(super::display),
            pins: self.pin_entries(),
            profile: Some(self.profile_summary()),
            over_budget: self.last_over_budget(),
        }
    }
}
