//! W6 `cutout-and-fill`'s check: `cutout_iou`, Remove Background's masks on every source
//! frame the layer shows against the generator's alpha (its foreground palette colours, read from
//! the frame's own pixels: `standins::palette_plane`).
//!
//! `args`: `{comp, layer, mean?: 0.9, min?: 0.8}`. A frame without its own mask scores 0. The
//! masks come from the store (`render::cutout_store`), so the check also says the store kept
//! every propagated frame (and the export's pre-stage filled what the job didn't).

use effectcraft_effects::autocutout::{self as ac, Mask};
use effectcraft_engine::project::LayerId;
use effectcraft_render::{EvalCtx, LayerDepthHost, RenderOpts, Renderer};
use serde_json::{Value, json};

use crate::standins::palette_plane;
use crate::workflow::{Check, HookCtx};

const NAME: &str = "cutout_iou";

fn fail(detail: impl Into<String>) -> Vec<Check> {
    vec![Check::structure(NAME, false, detail)]
}

/// The IoU of `mask` (sampled at the frame's size) and the foreground `truth` (`w × h`).
pub fn iou(mask: &Mask, truth: &[bool], w: usize, h: usize) -> f64 {
    let (mut i, mut u) = (0u64, 0u64);
    for y in 0..h {
        for x in 0..w {
            // The mask under the frame pixel's centre.
            let (mx, my) = ((2 * x + 1) * mask.w / (2 * w.max(1)), (2 * y + 1) * mask.h / (2 * h.max(1)));
            let m = mask.matte.get(my * mask.w + mx).is_some_and(|v| *v >= 128);
            let t = truth.get(y * w + x).copied().unwrap_or(false);
            i += u64::from(m && t);
            u += u64::from(m || t);
        }
    }
    if u == 0 { 1.0 } else { i as f64 / u as f64 }
}

/// See the module docs.
pub fn cutout_iou(cx: &mut HookCtx<'_>) -> Vec<Check> {
    let (want_mean, want_min) = (cx.args.get("mean").and_then(Value::as_f64).unwrap_or(0.9), cx.args.get("min").and_then(Value::as_f64).unwrap_or(0.8));
    let Some(s) = cx.backend.session() else { return fail("not a headless session") };
    let Ok(cid) = s.resolve_comp(cx.args.get("comp")) else { return fail("args.comp: the comp with the cut-out layer") };
    let Some(lid) = cx.args.get("layer").and_then(Value::as_u64).map(LayerId) else { return fail("args.layer: the cut-out layer's id") };
    let Some(comp) = s.project.comp(cid) else { return fail("no such comp") };
    let Some(layer) = comp.layer(lid) else { return fail("no such layer") };
    let Some(g) = layer.effects().and_then(|f| f.groups().find(|g| g.match_id == ac::ID)) else { return fail("the layer has no Remove Background") };
    let inp = match effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, g.uid, s.time_of(cid), None) {
        Ok(i) => i,
        Err(e) => return fail(e),
    };
    let mut r = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default());
    r.expr = s.expr.as_deref();
    let ctx = EvalCtx { expr: s.expr.as_deref(), ..EvalCtx::new(&s.project, cid, comp, s.time_of(cid)) };
    let host = LayerDepthHost::new(&r, ctx, layer);
    let mut ious: Vec<(i64, f64)> = vec![];
    for f in inp.span[0]..=inp.span[1] {
        let Some(img) = effectcraft_render::ai::locally(|| effectcraft_effects::EffectHost::source_pixels(&host, f)) else {
            return fail(format!("source frame {f} couldn't be read"));
        };
        let (w, h) = (img.width as usize, img.height as usize);
        let truth: Vec<bool> = img.data.iter().map(|p| palette_plane(p) == Some(true)).collect();
        let req = ac::requests(&inp.data, inp.stamp, f, inp.model).into_iter().next();
        let v = match req.and_then(|r| effectcraft_render::cutout_store::mask(&r)) {
            Some(m) => iou(&m, &truth, w, h),
            None => 0.0,
        };
        ious.push((f, v));
    }
    if ious.is_empty() {
        return fail("the layer shows no source frame");
    }
    let mean = ious.iter().map(|x| x.1).sum::<f64>() / ious.len() as f64;
    let (worst_f, worst) = ious.iter().copied().fold((0, 1.0), |a, b| if b.1 < a.1 { b } else { a });
    let missing = ious.iter().filter(|x| x.1 == 0.0).count();
    let detail = json!({"frames": ious.len(), "mean": mean, "worst": worst, "worstFrame": worst_f, "noMask": missing}).to_string();
    vec![
        Check::structure(format!("{NAME}: mean IoU ≥ {want_mean}"), mean >= want_mean, detail.clone()),
        Check::structure(format!("{NAME}: every frame ≥ {want_min}"), worst >= want_min, detail),
    ]
}

// ---------------------------------------------------------------- W6 J&F

const JF: &str = "cutout_jf";

/// `mask` sampled at a `w × h` frame's pixel centres (as [`iou`] samples it), as a binary mask.
pub fn sampled(mask: &Mask, w: usize, h: usize) -> Vec<bool> {
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (mx, my) = ((2 * x + 1) * mask.w / (2 * w.max(1)), (2 * y + 1) * mask.h / (2 * h.max(1)));
            mask.matte.get(my * mask.w + mx).is_some_and(|v| *v >= 128)
        })
        .collect()
}

/// One source frame the layer shows: its index, its mask at the frame's pixels (none: empty),
/// the generator's alpha, the frame's width and height.
type Frame = (i64, Vec<bool>, Vec<bool>, usize, usize);

/// Every source frame the layer `args` names shows ([`Frame`]) and the comp's frame rate.
fn frames_of(cx: &mut HookCtx<'_>) -> Result<(Vec<Frame>, f64), String> {
    let s = cx.backend.session().ok_or("not a headless session")?;
    let cid = s.resolve_comp(cx.args.get("comp")).map_err(|_| "args.comp: the comp with the cut-out layer")?;
    let lid = cx.args.get("layer").and_then(Value::as_u64).map(LayerId).ok_or("args.layer: the cut-out layer's id")?;
    let comp = s.project.comp(cid).ok_or("no such comp")?;
    let layer = comp.layer(lid).ok_or("no such layer")?;
    let g = layer.effects().and_then(|f| f.groups().find(|g| g.match_id == ac::ID)).ok_or("the layer has no Remove Background")?;
    let inp = effectcraft_engine::cutout_job::inputs(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, g.uid, s.time_of(cid), None)?;
    let mut r = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default());
    r.expr = s.expr.as_deref();
    let ctx = EvalCtx { expr: s.expr.as_deref(), ..EvalCtx::new(&s.project, cid, comp, s.time_of(cid)) };
    let host = LayerDepthHost::new(&r, ctx, layer);
    let mut out = vec![];
    for f in inp.span[0]..=inp.span[1] {
        let img =
            effectcraft_render::ai::locally(|| effectcraft_effects::EffectHost::source_pixels(&host, f)).ok_or(format!("source frame {f} couldn't be read"))?;
        let (w, h) = (img.width as usize, img.height as usize);
        let truth: Vec<bool> = img.data.iter().map(|p| palette_plane(p) == Some(true)).collect();
        let req = ac::requests(&inp.data, inp.stamp, f, inp.model).into_iter().next();
        let pred = req.and_then(|r| effectcraft_render::cutout_store::mask(&r)).map_or_else(|| vec![false; w * h], |m| sampled(&m, w, h));
        out.push((f, pred, truth, w, h));
    }
    Ok((out, comp.frame_rate.as_f64()))
}

/// W6's `cutout_jf` (handoff ruling 10): the masks' mean J&F (DAVIS's J and F,
/// `autocutout::score`) against the generator's alpha reaches `target` (0.95) within `clicks` (3)
/// scripted clicks, the workflow's pick counting as the first: while it falls short, the scripted
/// user clicks the centre of the worst frame's largest error region (`cutout.point`, positive on
/// missed foreground) and propagates again. Source frame f shows at comp frame f (the layer starts
/// at 0 at the clip's rate, as W6's does). CPU tier: the stand-in model's masks are the
/// generator's own, so this checks the plumbing; the GPU tier measures SAM 2.1.
pub fn cutout_jf(cx: &mut HookCtx<'_>) -> Vec<Check> {
    let target = cx.args.get("target").and_then(Value::as_f64).unwrap_or(0.95);
    let max = cx.args.get("clicks").and_then(Value::as_u64).unwrap_or(3) as usize;
    let (comp, layer) = (cx.args.get("comp").cloned().unwrap_or(Value::Null), cx.args.get("layer").cloned().unwrap_or(Value::Null));
    let fail = |d: String| vec![Check::structure(JF, false, d)];
    let mut clicks = 1usize;
    let mut added = vec![];
    loop {
        let (frames, fps) = match frames_of(cx) {
            Ok(f) => f,
            Err(e) => return fail(e),
        };
        let per: Vec<(i64, f64)> = frames.iter().map(|(f, p, t, w, h)| (*f, ac::score::score(p, t, *w, *h).jf())).collect();
        if per.is_empty() {
            return fail("the layer shows no source frame".into());
        }
        let mean = per.iter().map(|x| x.1).sum::<f64>() / per.len() as f64;
        let (worst_f, worst) = per.iter().copied().fold((0, f64::MAX), |a, b| if b.1 < a.1 { b } else { a });
        let done = mean >= target;
        if done || clicks >= max {
            let detail = json!({"frames": per.len(), "jf": mean, "worst": worst, "worstFrame": worst_f, "clicks": clicks, "added": added}).to_string();
            return vec![Check::structure(format!("{JF}: J&F ≥ {target} within {max} clicks"), done, detail)];
        }
        let Some((f, p, t, w, h)) = frames.iter().find(|x| x.0 == worst_f) else { return fail("no worst frame".into()) };
        let Some(c) = ac::score::next_click(p, t, *w, *h) else { return fail(format!("frame {f} scores {worst} with no error to click")) };
        let time = (*f as f64 + 0.5) / fps.max(1e-9);
        let q = json!({"comp": comp, "layer": layer, "time": time, "x": c.x, "y": c.y, "positive": c.positive, "wait": true});
        if let Err(e) =
            cx.backend.exec("cutout.point", q).and_then(|_| cx.backend.exec("cutout.propagate", json!({"comp": comp, "layer": layer, "wait": true})))
        {
            return fail(format!("the scripted click failed: {e}"));
        }
        added.push(json!({"frame": f, "x": c.x, "y": c.y, "positive": c.positive}));
        clicks += 1;
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// The J&F check samples the mask as the IoU does.
    #[test]
    fn the_jf_check_samples_the_mask_as_the_iou_does() {
        let mask = Mask { w: 4, h: 2, matte: vec![255, 255, 0, 0, 255, 255, 0, 0], ..Default::default() };
        assert_eq!(sampled(&mask, 2, 2), [true, false, true, false]);
        assert_eq!(sampled(&Mask::default(), 2, 1), [false, false]);
    }

    #[test]
    fn the_iou_samples_the_mask_at_the_frames_size() {
        let mask = Mask { w: 4, h: 2, matte: vec![255, 255, 0, 0, 255, 255, 0, 0], ..Default::default() };
        let truth = vec![true, false, true, false];
        assert!((iou(&mask, &truth, 2, 2) - 1.0).abs() < 1e-9);
        assert!((iou(&mask, &[false, true, false, true], 2, 2)).abs() < 1e-9);
        assert!((iou(&Mask::default(), &[false; 4], 2, 2) - 1.0).abs() < 1e-9);
    }
}
