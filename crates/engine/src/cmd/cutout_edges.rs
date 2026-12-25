//! `cutout.refineEdges`: the
//! soft alphas of every frame of a Remove Background's span made in a background job (Window ▸
//! Progress, per-frame progress, Cancel), as the Freeze renders its frames: each frame is
//! rendered through the effect inside `autocutout::edges::refining`, which makes a missing soft
//! alpha there and then (the matting model through the worker) and keeps it in the render cache.
//! The viewer showed the Hard edge ("Refining edges…") until then. What a frame read under
//! a failed AI step made is forgotten and the job fails naming the step. A submodule of
//! `cutout_out.rs` (its frame list, progress step and job kind).

use effectcraft_effects::autocutout::edges::{MATTE_MODEL, refining};

use super::*;

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "cutout.refineEdges",
        "Refine Remove Background Edges",
        [],
        None,
        "{layer?, effect?, range?: [from, to] (source frames; default the span), wait?}: makes the soft edges (Edge Mode Soft, Refine Edge strokes) of every frame with the matting model and keeps them in the render cache; the viewer shows the Hard edge until a frame's is made (a background job unless `wait`; no undo step)",
        has_comp,
        refine
    )]
}

fn refine(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "cutout.refineEdges";
    let (cid, lid, uid, _) = existing(s, p, cmd)?;
    if crate::cutout_job::refine_progress(uid).is_some() {
        return Ok(json!({"layer": lid.0, "effect": uid, "running": true}));
    }
    let frames = frames(s, cid, lid, uid, range_p(p, cmd)?, cmd)?;
    let layer = s.project.comp(cid).and_then(|c| c.layer(lid)).ok_or(EngineError::NoComp)?.clone();
    let k = crate::effect_frame::effect_index(&layer, uid).ok_or_else(|| bad(cmd, "the Remove Background effect is gone"))?;
    let (project, footage, expr) = (s.project.clone(), s.footage.clone(), s.expr.clone());
    let wait = b_p(p, "wait").unwrap_or(false);
    let name = layer.name.clone();
    let n = frames.len() as u64;
    let running = crate::cutout_job::refine_started(uid, n);
    s.spawn_task(JOB_KIND, format!("Refine Edges: {name}"), wait, move |ctl| {
        let _running = running;
        let comp = project.comp(cid).ok_or("the composition is gone")?;
        let mut r = Renderer::new(&project, footage.as_ref(), RenderOpts::default());
        r.expr = expr.as_deref();
        let (r, expr) = (&r, expr.as_deref());
        let ai = effectcraft_render::ai::Analysis::new("Refine Remove Background edges");
        let done = AtomicU64::new(0);
        let made: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(vec![]);
        let per: Vec<std::result::Result<(), String>> = frames
            .par_iter()
            .map(|(f, t)| {
                if ctl.cancelled() {
                    return Err(cancelled());
                }
                let (got, keys) = ai.run(|| refining(|| crate::effect_frame::effect_frame(r, &project, cid, comp, &layer, *t, k + 1, expr)));
                made.lock().unwrap_or_else(PoisonError::into_inner).extend(keys);
                got.ok_or_else(|| format!("source frame {f} couldn't be rendered"))?;
                crate::cutout_job::refine_step(uid);
                if !step(ctl, &done, n, "Refining edges") {
                    return Err(cancelled());
                }
                Ok(())
            })
            .collect();
        // The matting network goes once the pass is over (pins kept).
        if let Some(m) = effectcraft_render::cutout_model::model() {
            m.matte_release(MATTE_MODEL);
        }
        let made = made.into_inner().unwrap_or_else(PoisonError::into_inner);
        // Nothing made from a frame read under a failed AI step is kept.
        if let Some(why) = ai.ticket().first_failure() {
            effectcraft_render::cutout_store::forget_soft(&made);
            let why = format!("{why}; no edge was kept");
            crate::cutout_job::refine_failed(uid, &why);
            return Err(why);
        }
        if ctl.cancelled() {
            crate::cutout_job::refine_failed(uid, "cancelled"); // No job is coming: not "Refining edges…" for ever
            return Err(cancelled());
        }
        if let Some(why) = per.into_iter().find_map(std::result::Result::err) {
            crate::cutout_job::refine_failed(uid, &why);
            return Err(why);
        }
        let refined = made.len();
        let apply: crate::jobs::Apply = Box::new(move |_s: &mut Session| {
            Ok(json!({"layer": lid.0, "effect": uid, "frames": n, "refined": refined, "toast": format!("Refined the edges of “{name}”")}))
        });
        Ok(apply)
    })
}
