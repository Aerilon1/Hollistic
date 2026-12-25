//! Pins, and room for preloading.
//!
//! - **Pins** ([`Engine::pin`], [`Engine::unpin`]): a feature in use (Speech Studio with Preload
//!   on, an Auto Captions run between its two requests, AI frames while they play) names the
//!   models it keeps using, with a reason. A pinned model is never unloaded to make room
//!   ([`crate::memory::Candidate::pinned`]), nor by the idle unload ([`Engine::idle_tick`]), nor
//!   by an `unload` without `force`. A pin may name a model that isn't loaded yet: it holds once
//!   the model loads. Pins whose costs (the measured weights and largest peak, else the
//!   estimate) would pass [`PIN_SHARE_PERMILLE`] of the budget are refused, so pins can't starve
//!   every other job. Free GPU Memory (`unload {force: true}`) unloads pinned models too; their
//!   pins stay and hold again on the next load.
//! - **Preloading** ([`Engine::prefetching`], [`Engine::preload_room`]): while a `preload` runs
//!   (to the end of its clean-up), room is made without unloading a model used in the last
//!   [`PRELOAD_RECENT`] (nor a pinned one): prefetch work must never cost a viewer a reload.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::{ModelError, PinEntry, PinReply, UnpinReply};

use super::{Engine, lock};
use crate::memory;

/// Pins together may plan at most this share (per mille) of the worker's budget.
pub const PIN_SHARE_PERMILLE: u64 = 500;

/// While a `preload` runs, models used this recently are never unloaded for it.
pub const PRELOAD_RECENT: Duration = Duration::from_secs(60);

/// The reason a pin without one is kept under.
const UNNAMED: &str = "unnamed";

/// Pinned model id → the reasons pinning it.
pub(crate) type Pins = BTreeMap<String, BTreeSet<String>>;

/// While held, a `preload` runs ([`Engine::prefetching`]).
pub(crate) struct Prefetching<'a>(&'a Engine);

impl Drop for Prefetching<'_> {
    fn drop(&mut self) {
        self.0.preloading.store(false, Ordering::SeqCst);
    }
}

/// `ids` trimmed, without blanks and repeats.
fn expand(ids: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for id in ids.iter().map(|i| i.trim()).filter(|i| !i.is_empty()) {
        if !out.iter().any(|o| o == id) {
            out.push(id.to_string());
        }
    }
    out
}

impl Engine {
    /// Pin `models` for `reason` (see the module docs): the ones pinned now and the ones refused.
    pub fn pin(&self, models: &[String], reason: &str) -> PinReply {
        let reason = Some(reason.trim()).filter(|r| !r.is_empty()).unwrap_or(UNNAMED).to_string();
        let held: Vec<String> = lock(&self.pins).keys().cloned().collect();
        // The profile's share (PIN_SHARE_PERMILLE at 16 GB) of its budget.
        let share = lock(&self.profile).pin_share_permille;
        let cap = (self.vram)().map(|v| self.budget().bytes(v.total) / 1000 * share);
        let mut total = held.iter().map(|id| self.pin_cost(id)).fold(0, u64::saturating_add);
        let mut reply = PinReply::default();
        for id in expand(models) {
            // Pinned already (another reason): no more memory held for it.
            if held.contains(&id) {
                reply.pinned.push(id);
                continue;
            }
            let cost = self.pin_cost(&id);
            match cap {
                Some(cap) if total.saturating_add(cost) > cap => {
                    let why = format!(
                        "pinning it would hold {} MB, past {} the budget ({} MB; {} MB pinned already)",
                        memory::mb(total.saturating_add(cost)),
                        if share == 500 { "half".to_string() } else { format!("{} % of", share / 10) },
                        memory::mb(cap),
                        memory::mb(total)
                    );
                    log::warn!("pin {id} ({reason}) refused: {why}");
                    reply.refused.push(ModelError { id, error: why });
                }
                _ => {
                    total = total.saturating_add(cost);
                    reply.pinned.push(id);
                }
            }
        }
        if !reply.pinned.is_empty() {
            let mut pins = lock(&self.pins);
            for id in &reply.pinned {
                pins.entry(id.clone()).or_default().insert(reason.clone());
            }
            drop(pins);
            log::info!("pinned {} ({reason})", reply.pinned.join(", "));
        }
        reply
    }

    /// Release the pins `reason` (`None`: every reason) holds on `models` (`None`: every model).
    /// Returns the models no reason pins any more.
    pub fn unpin(&self, models: Option<&[String]>, reason: Option<&str>) -> UnpinReply {
        let named = models.map(expand);
        let reason = reason.map(|r| Some(r.trim()).filter(|r| !r.is_empty()).unwrap_or(UNNAMED).to_string());
        let mut unpinned = Vec::new();
        let mut pins = lock(&self.pins);
        pins.retain(|id, reasons| {
            if named.as_ref().is_some_and(|n| !n.contains(id)) {
                return true;
            }
            match &reason {
                Some(r) => {
                    reasons.remove(r);
                }
                None => reasons.clear(),
            }
            if reasons.is_empty() {
                unpinned.push(id.clone());
            }
            !reasons.is_empty()
        });
        drop(pins);
        if !unpinned.is_empty() {
            log::info!("unpinned {}", unpinned.join(", "));
        }
        UnpinReply { unpinned }
    }

    /// The pinned models' ids, sorted.
    pub fn pinned(&self) -> Vec<String> {
        lock(&self.pins).keys().cloned().collect()
    }

    /// The pins as `hello` and `memory` report them.
    pub fn pin_entries(&self) -> Vec<PinEntry> {
        lock(&self.pins).iter().map(|(id, r)| PinEntry { model: id.clone(), reasons: r.iter().cloned().collect() }).collect()
    }

    /// What pinning `id` keeps from other jobs: its weights (as loaded, else as planned) plus
    /// the largest activation peak measured for it alone (or what its runs left allocated).
    pub(crate) fn pin_cost(&self, id: &str) -> u64 {
        let loaded = lock(&self.models).get(id).map(|m| (m.cost, m.grown));
        let peak = lock(&self.costs).models.get(id).and_then(|m| m.peaks.values().map(|p| p.bytes).max()).unwrap_or(0);
        let weights = loaded.map(|(c, _)| c).filter(|c| *c > 0).unwrap_or_else(|| self.expected_cost(id));
        weights.saturating_add(peak.max(loaded.map_or(0, |(_, g)| g)))
    }

    /// A `preload` runs until the guard drops (see the module docs).
    pub(crate) fn prefetching(&self) -> Prefetching<'_> {
        self.preloading.store(true, Ordering::SeqCst);
        Prefetching(self)
    }

    /// `protect`, and while a `preload` runs every model used in the last [`PRELOAD_RECENT`].
    pub(crate) fn with_prefetch_protect(&self, protect: &[String]) -> Vec<String> {
        let mut out = protect.to_vec();
        if self.preloading.load(Ordering::SeqCst) {
            let t = Instant::now();
            out.extend(lock(&self.models).iter().filter(|(_, m)| t.saturating_duration_since(m.last_used) < PRELOAD_RECENT).map(|(id, _)| id.clone()));
        }
        out
    }

    /// Room to preload `id` (a `preload` runs): idle models are unloaded as for a load, never
    /// a pinned one or one used in the last [`PRELOAD_RECENT`]. `Some(why)` when its expected
    /// cost and the reserve still don't fit; `None` when they do (and always without a GPU).
    pub(crate) fn preload_room(&self, id: &str) -> Option<String> {
        (self.vram)()?;
        let need = self.expected_cost(id);
        let protect = self.paused_models();
        self.room(need, &protect, false, "to preload a model");
        let v = (self.vram)()?;
        let reserve = self.reserve(v.total);
        (v.free < need.saturating_add(reserve)).then(|| {
            format!(
                "no room: {} MB free, {} MB wanted + {} MB reserve, and only recently used or pinned models left to unload",
                memory::mb(v.free),
                memory::mb(need),
                memory::mb(reserve)
            )
        })
    }
}
