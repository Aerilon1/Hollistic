//! `preload {models}`: load models ahead of time (Auto Captions' pre-warm, an AI
//! effect just applied), at the host's `prefetch` class.
//!
//! Each id goes to the modules in turn ([`MODULES`]); the first whose `preload_id` claims it
//! loads it **with that module's own session options** (upscale's tuned NHWC session, GMFSS's
//! one-thread synthesis graph, RIFE's shrinking arena): a model opened with default options would
//! be reused by the next command with the wrong ones. An id no module claims fails with "not a
//! model this worker loads"; the others still load.
//!
//! Room is made as for a load, except that nothing used in the last
//! [`crate::engine::PRELOAD_RECENT`] and nothing pinned is unloaded for it
//! ([`Engine::preload_room`]): a model that doesn't fit then fails with "no room".

use effectcraft_ml_protocol::{ModelError, PreloadParams, PreloadReply};

use crate::engine::{Engine, Job, JobError};

/// A module's claim on a load id: `None` when the id isn't one of its models; else it loads it
/// as its command would and says how that went.
pub(crate) type Claim = fn(&Engine, &Job, &str) -> Option<Result<(), JobError>>;

/// The modules that load models, asked in this order.
pub(crate) const MODULES: &[Claim] = &[
    crate::vision::interp::preload_id,
    crate::vision::upscale::preload_id,
    crate::vision::restore::preload_id,
    crate::vision::segment::preload_id,
    crate::vision::detect::preload_id,
    crate::speech::whisper::preload_id,
    crate::speech::align::preload_id,
    crate::audio::enhance::preload_id,
];

/// What `preload` answers when no module claims an id.
pub const NOT_OURS: &str = "not a model this worker loads";

/// What `preload` answers on a machine whose profile turns it off.
pub const NO_PRELOAD: &str = "not loaded ahead of time on this machine";

/// The `preload` command (the engine runs it with [`Engine::prefetching`] held).
pub fn preload(engine: &Engine, job: &Job, p: &PreloadParams) -> Result<PreloadReply, JobError> {
    preload_with(engine, job, &p.models, MODULES)
}

/// [`preload`] over `modules` (tests pass their own).
pub(crate) fn preload_with(engine: &Engine, job: &Job, ids: &[String], modules: &[Claim]) -> Result<PreloadReply, JobError> {
    let mut reply = PreloadReply::default();
    let mut seen: Vec<&str> = Vec::new();
    let n = ids.len().max(1) as f64;
    for (k, id) in ids.iter().enumerate() {
        job.check()?;
        let id = id.trim();
        if id.is_empty() || seen.contains(&id) {
            continue;
        }
        seen.push(id);
        if engine.loaded().iter().any(|l| l == id) {
            reply.already.push(id.to_string());
            continue;
        }
        job.progress(k as f64 / n, &format!("Loading {id}"));
        let failed = |error: String| ModelError { id: id.to_string(), error };
        // A small machine loads when a job needs a model, not ahead of time.
        let profile = engine.profile();
        if !profile.preload {
            reply.failed.push(failed(format!("{NO_PRELOAD} ({})", profile.label)));
            continue;
        }
        if let Some(why) = engine.preload_room(id) {
            log::info!("preload {id}: {why}");
            reply.failed.push(failed(why));
            continue;
        }
        match modules.iter().find_map(|claim| claim(engine, job, id)) {
            None => reply.failed.push(failed(NOT_OURS.to_string())),
            Some(Ok(())) => reply.loaded.push(id.to_string()),
            Some(Err(JobError::Cancelled)) => return Err(JobError::Cancelled),
            Some(Err(JobError::Failed(kind, why))) => {
                log::info!("preload {id} failed [{kind}]: {why}");
                reply.failed.push(failed(why));
            }
        }
    }
    if !reply.loaded.is_empty() {
        log::info!("preloaded {}", reply.loaded.join(", "));
    }
    Ok(reply)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::config::Config;
    use crate::testutil::engine;

    static A_LOADS: AtomicUsize = AtomicUsize::new(0);

    /// A module that loads `a*` ids (with its own "options": the value it stores).
    fn module_a(engine: &Engine, _: &Job, id: &str) -> Option<Result<(), JobError>> {
        if !id.starts_with('a') {
            return None;
        }
        Some(
            engine
                .model(id, || {
                    A_LOADS.fetch_add(1, Ordering::SeqCst);
                    Ok(("options of a".to_string(), 1))
                })
                .map(|_| ()),
        )
    }

    /// A module that claims `b*` ids and fails to load them.
    fn module_b(_: &Engine, _: &Job, id: &str) -> Option<Result<(), JobError>> {
        id.starts_with('b').then(|| Err(JobError::missing_model(format!("{id} is not downloaded"))))
    }

    /// The module that claims an id loads it, with what its own loader makes; a later command
    /// asking for it gets that same model (no second load).
    #[test]
    fn preload_uses_the_modules_loader() {
        let (e, _) = engine(Config::default(), vec![]);
        let job = e.register(1).unwrap();
        let before = A_LOADS.load(Ordering::SeqCst);
        let r = preload_with(&e, &job, &["a1".into()], &[module_b, module_a]).unwrap();
        assert_eq!((r.loaded, r.already, r.failed), (vec!["a1".to_string()], vec![], vec![]));
        assert_eq!(A_LOADS.load(Ordering::SeqCst), before + 1);
        let m: Arc<String> = e.model("a1", || Ok(("a command's own load".to_string(), 1))).unwrap();
        assert_eq!(*m, "options of a", "the command reuses the preloaded model");
        let r = preload_with(&e, &job, &["a1".into()], &[module_a]).unwrap();
        assert_eq!(r.already, ["a1"]);
        assert_eq!(A_LOADS.load(Ordering::SeqCst), before + 1);
    }

    /// An id nobody claims, or whose load fails, fails alone: the rest still load.
    #[test]
    fn an_unknown_id_fails_without_stopping_the_rest() {
        let (e, _) = engine(Config::default(), vec![]);
        let job = e.register(1).unwrap();
        let ids: Vec<String> = ["zzz", "b1", "a2", " ", "a2"].iter().map(|s| s.to_string()).collect();
        let r = preload_with(&e, &job, &ids, &[module_a, module_b]).unwrap();
        assert_eq!(r.loaded, ["a2"]);
        assert_eq!(r.failed.iter().map(|f| (f.id.as_str(), f.error.as_str())).collect::<Vec<_>>(), [("zzz", NOT_OURS), ("b1", "b1 is not downloaded")]);
        assert_eq!(e.loaded(), ["a2"]);
    }

    /// A cancelled preload stops (the job ends `cancelled`).
    #[test]
    fn a_cancelled_preload_stops() {
        let (e, _) = engine(Config::default(), vec![]);
        let job = e.register(1).unwrap();
        e.cancel(1);
        assert_eq!(preload_with(&e, &job, &["a3".into()], &[module_a]).err(), Some(JobError::Cancelled));
        assert!(e.loaded().is_empty());
    }

    /// Every module's claim: the frame and speech modules claim only their own ids (without ONNX
    /// Runtime or the files a claimed id fails to load, but it is claimed), and the real module
    /// list answers "not a model this worker loads" for anything else.
    #[test]
    fn modules_claim_only_their_own_ids() {
        let (e, _) = engine(Config::default(), vec![]);
        let job = e.register(1).unwrap();
        let claims = |id: &str| MODULES.iter().filter(|c| c(&e, &job, id).is_some()).count();
        for id in [
            "rife4.25-fp16",
            "rife4.25-ens-s0.5-fp32", // A kept model (4.25-lite is deleted)
            "compact-fp16",
            "scunet-fp32",
            "isnet-anime-fp16",
            "yolov9-s-fp32",
            "whisper-large-v3-turbo",
            "mms-fa",
        ] {
            assert_eq!(claims(id), 1, "{id}: claimed by exactly one module");
        }
        // A deleted RIFE version's export is no module's either.
        for id in ["", "whisper-large-v3-turbo-tokenizer", "rife4.25", "flownets", "ecapa-voxceleb", "depth-v2-small", "rife4.25-lite-ens-s0.5-fp32"] {
            assert_eq!(claims(id), 0, "{id}: no module's");
        }
        let r = preload(&e, &job, &PreloadParams { models: vec!["nothing-we-know".into()] }).unwrap();
        assert_eq!(r.failed.iter().map(|f| f.error.as_str()).collect::<Vec<_>>(), [NOT_OURS]);
    }
}
