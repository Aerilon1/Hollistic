//! AI Engine ▸ Defaults and the "Auto" model choice.
//!
//! [`resolve`] is the rule: Auto means the default of `ai.json` ([`AiSettings::default_depth`],
//! [`AiSettings::default_upscaler`], the interpolation [`AiSettings::model`]) when it is
//! installed, else the first installed model in the kind's fixed [`preference`] order, else the
//! default (with [`Why::NothingInstalled`], so the effect reports the missing model).
//! an upscaler: Classic (no AI) then, which is also always "installed" as the default.
//!
//! The installed [`Resolver`] (`effectcraft_effects::ai_auto`'s slot) answers from a snapshot of
//! the settings and the quick looks at the disk (`runtime::{depth,upscale,interp}_models_installed`)
//! taken at [`crate::install`], when the ML worker host is installed, and by [`refresh`] (the AI
//! Engine panel's Apply, the end of the Models tab's check or of a download). Nothing reads the
//! disk per frame, so a render resolves the same way frame after frame. A refresh that changes
//! what any kind resolves to moves the footage processor's epoch, so cached composites of Auto
//! instances (keyed by the depth estimator's fingerprint) are keyed anew; an unchanged one leaves
//! the fingerprints alone.

use std::sync::{Arc, Mutex, MutexGuard};

use effectcraft_effects::ai_auto::{self, AutoResolver};
pub use effectcraft_effects::ai_auto::{AutoKind, Resolved, Why};

use crate::AiSettings;
use crate::runtime::{self, Runtime};

/// The upscalers Auto falls back to: Compact and the Fast SPAN picks (about a
/// second a 1080p frame or less). The Best picks and VHS2HD (11-80 s a 1080p frame)
/// run only when picked or made the default.
pub const UPSCALE_PREFERENCE: &[&str] = &["compact", "liveaction_span", "anisd_span"];

/// The fallback order of `kind` (the default comes first anyway).
pub fn preference(kind: AutoKind) -> Vec<&'static str> {
    match kind {
        AutoKind::Upscale => UPSCALE_PREFERENCE.to_vec(), // Never a retired one; nor a slow one
        AutoKind::Interp => {
            let mut v = vec![effectcraft_ml_protocol::DEFAULT_INTERP_MODEL, "rife4.22"];
            for m in effectcraft_ml_protocol::INTERP_MODELS {
                if !v.contains(m) {
                    v.push(m);
                }
            }
            v
        }
    }
}

/// The default of `kind` in `s`.
pub fn default_of(kind: AutoKind, s: &AiSettings) -> &str {
    match kind {
        AutoKind::Upscale => &s.default_upscaler,
        AutoKind::Interp => &s.model,
    }
}

/// What Auto means for `kind` with settings `s` and the `installed` models of the kind.
pub fn resolve(kind: AutoKind, s: &AiSettings, installed: &[String]) -> Resolved {
    resolve_within(kind, s, installed, &|_| true)
}

/// [`resolve`] on a machine where only the models `fits` accepts fit the AI
/// budget: an installed default that doesn't fit gives way to the next installed model in the
/// preference order that does ([`Why::TooLarge`]); when none fits, the rule before. An explicit
/// choice never comes here (the worker warns about it instead).
pub fn resolve_within(kind: AutoKind, s: &AiSettings, installed: &[String], fits: &dyn Fn(&str) -> bool) -> Resolved {
    let default = default_of(kind, s);
    // Classic (no AI) needs no files: as the default it is always what Auto means.
    if kind == AutoKind::Upscale && effectcraft_effects::ai_upscale::is_classic_id(default) {
        return Resolved { id: default.to_string(), why: Why::Default };
    }
    if installed.iter().any(|m| m == default) {
        if !fits(default)
            && let Some(p) = preference(kind).into_iter().find(|p| *p != default && fits(p) && installed.iter().any(|m| m == p))
        {
            log::info!("Auto {kind:?}: {default} needs more memory than this machine's AI budget; using {p}");
            return Resolved { id: p.to_string(), why: Why::TooLarge { default: default.to_string() } };
        }
        return Resolved { id: default.to_string(), why: Why::Default };
    }
    if let Some(p) = preference(kind).into_iter().find(|p| fits(p) && installed.iter().any(|m| m == p)) {
        return Resolved { id: p.to_string(), why: Why::DefaultNotInstalled { default: default.to_string() } };
    }
    match preference(kind).into_iter().find(|p| installed.iter().any(|m| m == p)) {
        Some(p) => Resolved { id: p.to_string(), why: Why::DefaultNotInstalled { default: default.to_string() } },
        // No upscaler installed: Auto upscales with Classic (no AI).
        None if kind == AutoKind::Upscale => Resolved { id: effectcraft_effects::ai_upscale::CLASSIC.0.to_string(), why: Why::NothingInstalled },
        None => Resolved { id: default.to_string(), why: Why::NothingInstalled },
    }
}

/// The models of `kind` the files on disk say are installed (none without a runtime).
pub fn installed_on_disk(kind: AutoKind, rt: Option<&Runtime>) -> Vec<String> {
    let Some(rt) = rt else { return vec![] };
    match kind {
        AutoKind::Upscale => runtime::upscale_models_installed(rt),
        AutoKind::Interp => runtime::interp_models_installed(rt),
    }
}

fn index(kind: AutoKind) -> usize {
    match kind {
        AutoKind::Upscale => 0,
        AutoKind::Interp => 1,
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Snapshot {
    installed: [Vec<String>; 2],
    resolved: [Resolved; 2],
}

fn take(s: &AiSettings, rt: Option<&Runtime>) -> Snapshot {
    take_within(s, rt, host_budget())
}

/// [`take`] on a machine whose worker plans with `budget` bytes (`None`: unknown,
/// every model fits).
fn take_within(s: &AiSettings, rt: Option<&Runtime>, budget: Option<u64>) -> Snapshot {
    let installed = AutoKind::ALL.map(|k| installed_on_disk(k, rt));
    let resolved = AutoKind::ALL.map(|k| resolve_within(k, s, &installed[index(k)], &|id| fits(k, id, rt, budget)));
    Snapshot { installed, resolved }
}

/// The AI budget the running worker's memory profile reported (`None` before
/// its first `hello`, or from an older worker).
fn host_budget() -> Option<u64> {
    #[cfg(not(target_arch = "wasm32"))]
    return crate::worker::MlHost::global().and_then(|h| h.profile_budget());
    #[cfg(target_arch = "wasm32")]
    None
}

/// Whether model `id` of `kind` fits `budget`: its smallest installed form's
/// estimated memory ([`effectcraft_ml_protocol::estimate_cost`]) is within it. Unknown sizes and
/// an unknown budget fit.
fn fits(kind: AutoKind, id: &str, rt: Option<&Runtime>, budget: Option<u64>) -> bool {
    match (budget, rt.and_then(|rt| installed_bytes(kind, id, rt))) {
        (Some(b), Some(bytes)) => effectcraft_ml_protocol::estimate_cost(true, bytes) <= b,
        _ => true,
    }
}

/// The bytes of the smallest installed form of model `id` (upscale:
/// `UPSCALE_FILES` and the registry layout); `None`: not found (and
/// for interpolation, whose models are small).
pub fn installed_bytes(kind: AutoKind, id: &str, rt: &Runtime) -> Option<u64> {
    let dirs: Vec<std::path::PathBuf> = rt.frame_weights_dir.iter().cloned().chain(rt.models_dir.iter().map(|m| m.join("frame-weights"))).collect();
    let size = |file: &str| dirs.iter().find_map(|d| std::fs::metadata(file.split('/').fold(d.clone(), |p, c| p.join(c))).ok().map(|m| m.len()));
    match kind {
        AutoKind::Upscale => {
            let mut files: Vec<String> = effectcraft_ml_protocol::UPSCALE_FILES.iter().filter(|(k, _)| *k == id).map(|(_, f)| f.to_string()).collect();
            files.extend(["fp16", "fp32"].map(|p| format!("{id}/{id}-{p}.onnx")));
            files.iter().filter_map(|f| size(f)).min()
        }
        AutoKind::Interp => None,
    }
}

static SNAPSHOT: Mutex<Option<Snapshot>> = Mutex::new(None);

fn lock() -> MutexGuard<'static, Option<Snapshot>> {
    match SNAPSHOT.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

/// The process-wide ML worker host's runtime, once installed.
fn host_runtime() -> Option<Runtime> {
    #[cfg(not(target_arch = "wasm32"))]
    return crate::worker::MlHost::global().map(|h| h.runtime().clone());
    #[cfg(target_arch = "wasm32")]
    None
}

/// The resolver installed into `effectcraft_effects::ai_auto`: the snapshot's answer.
pub struct Resolver;

impl AutoResolver for Resolver {
    fn resolve(&self, kind: AutoKind) -> Option<Resolved> {
        lock().as_ref().map(|s| s.resolved[index(kind)].clone())
    }
}

/// [`crate::install`]: a snapshot with `settings` and the resolver.
pub(crate) fn install(settings: &AiSettings) {
    let snap = take(settings, host_runtime().as_ref());
    *lock() = Some(snap);
    ai_auto::set_resolver(Some(Arc::new(Resolver)));
}

/// [`crate::uninstall`]: no resolver (Auto then uses each effect's spec default).
pub(crate) fn uninstall() {
    ai_auto::set_resolver(None);
    *lock() = None;
}

/// Take the snapshot again (the models on disk may have changed) with the installed settings and
/// the ML worker host's runtime. Returns whether any kind now resolves to another model (the
/// processor's epoch then moved). Nothing happens before [`crate::install`].
pub fn refresh() -> bool {
    refresh_with(host_runtime().as_ref())
}

/// [`refresh`] with the runtime given (the host's, when it is installed; tests).
pub fn refresh_with(rt: Option<&Runtime>) -> bool {
    let Some(settings) = crate::settings() else { return false };
    let new = take(&settings, rt);
    let changed = {
        let mut g = lock();
        let Some(old) = g.as_ref() else { return false };
        let changed = old.resolved != new.resolved;
        *g = Some(new);
        changed
    };
    if changed {
        #[cfg(not(target_arch = "wasm32"))]
        crate::process::bump_epoch();
    }
    changed
}

/// The installed models of `kind` in the snapshot (none before [`crate::install`]).
pub fn installed(kind: AutoKind) -> Vec<String> {
    lock().as_ref().map(|s| s.installed[index(kind)].clone()).unwrap_or_default()
}

/// What Auto means for `kind` now (`None` before [`crate::install`]).
pub fn resolved(kind: AutoKind) -> Option<Resolved> {
    lock().as_ref().map(|s| s.resolved[index(kind)].clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    /// With no upscaler installed Auto is Classic (no AI); Classic made the default
    /// is Auto whatever is installed (it needs no files), and a settings file naming it keeps it. An
    /// installed upscaler still wins over Classic as the fallback (the order is unchanged).
    #[test]
    fn auto_upscale_falls_back_to_classic() {
        let s = AiSettings::default();
        assert_eq!(resolve(AutoKind::Upscale, &s, &[]), Resolved { id: "classic".into(), why: Why::NothingInstalled });
        assert_eq!(resolve(AutoKind::Upscale, &s, &list(&["liveaction_span"])).id, "liveaction_span");
        let classic = AiSettings { default_upscaler: "classic".into(), ..AiSettings::default() };
        for installed in [list(&[]), list(&["compact", "liveaction_span"])] {
            assert_eq!(resolve(AutoKind::Upscale, &classic, &installed), Resolved { id: "classic".into(), why: Why::Default }, "{installed:?}");
        }
        assert_eq!(resolve_within(AutoKind::Upscale, &classic, &[], &|_| false).id, "classic", "it always fits");
        assert_eq!(crate::parse_settings(Some(r#"{"defaultUpscaler": "classic"}"#)).default_upscaler, "classic");
    }

    /// Auto is the default when it is installed; else the first installed model in the preference
    /// order, naming the default; else the default with nothing installed.
    #[test]
    fn auto_resolves_the_default_then_the_preference_order() {
        let s = AiSettings::default();
        // Upscalers and interpolation.
        assert_eq!(resolve(AutoKind::Upscale, &s, &list(&["compact"])).id, "compact");
        assert_eq!(
            resolve(AutoKind::Upscale, &s, &list(&["anisd_span", "liveaction_span"])),
            Resolved { id: "liveaction_span".into(), why: Why::DefaultNotInstalled { default: "compact".into() } }
        );
        let r = AiSettings { model: "rife4.25".into(), ..AiSettings::default() };
        assert_eq!(
            resolve(AutoKind::Interp, &r, &list(&["rife4.22"])),
            Resolved { id: "rife4.22".into(), why: Why::DefaultNotInstalled { default: "rife4.25".into() } }
        );
        // Every model of each kind is in its preference list once (Video Depth Anything Large aside).
        for kind in AutoKind::ALL {
            let p = preference(kind);
            let all: &[&str] = match kind {
                AutoKind::Upscale => effectcraft_ml_protocol::OFFERED_UPSCALE_MODELS,
                AutoKind::Interp => effectcraft_ml_protocol::INTERP_MODELS,
            };
            // And the slow upscalers (Best, VHS2HD): only when picked.
            // And RealViformer (out of Auto, item 3).
            let only_picked = ["video-large", "public_realplksr", "bhi_realplksr", "animesharp4", "anisd_realplksr", "vhs2hd", "realviformer"];
            for m in all.iter().filter(|m| !only_picked.contains(m)) {
                assert_eq!(p.iter().filter(|x| *x == m).count(), 1, "{kind:?} {m}");
            }
            assert!(p.iter().all(|x| all.contains(x)), "{kind:?}: {p:?}");
        }
    }

    /// Auto never falls back to a slow upscaler (the Best picks and VHS2HD
    /// take 11-80 s a 1080p frame): with Compact
    /// missing it takes a Fast SPAN, never a slow one (nothing installed but slow ones: the
    /// default, whose render names its download), even when the default doesn't fit; a slow one
    /// made the default is used.
    #[test]
    fn auto_never_picks_a_slow_upscaler_on_its_own() {
        let s = AiSettings::default();
        let slow = ["public_realplksr", "bhi_realplksr", "animesharp4", "anisd_realplksr", "vhs2hd", "realviformer"]; // RealViformer (15 s a 1080p frame)
        for m in slow {
            assert!(effectcraft_ml_protocol::OFFERED_UPSCALE_MODELS.contains(&m), "{m}");
            assert!(!preference(AutoKind::Upscale).contains(&m), "{m} is in Auto's fallback order");
            assert_eq!(resolve(AutoKind::Upscale, &s, &list(&[m, "anisd_span"])).id, "anisd_span", "{m}");
            // Nothing Auto would pick installed: Classic (no AI).
            assert_eq!(resolve(AutoKind::Upscale, &s, &list(&[m])), Resolved { id: "classic".into(), why: Why::NothingInstalled }, "{m}");
            let too_large = resolve_within(AutoKind::Upscale, &s, &list(&["compact", m]), &|id| id != "compact");
            assert_eq!(too_large.id, "compact", "{m}: no fallback that fits is a slow one");
            let picked = AiSettings { default_upscaler: m.into(), ..AiSettings::default() };
            assert_eq!(resolve(AutoKind::Upscale, &picked, &list(&[m])), Resolved { id: m.into(), why: Why::Default }, "{m} as the default");
        }
    }
}
