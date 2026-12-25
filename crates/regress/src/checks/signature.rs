//! The check of `signature-looks`: a
//! comp's frames come out the same whatever order they are asked for in and from however many
//! threads, which is what the time-dependent signature effects (Flicker, Jolt, Bokeh Blur's grain,
//! Radiant Glow's pyramid) must keep. The kit's `determinism` (`gpu/src/tests_fx_sig.rs`) does the
//! same for the effect alone; this runs it through the real session, layer cache and renderer.

use image::RgbaImage;
use serde_json::Value;

use super::fail;
use crate::workflow::{Check, HookCtx};

const NAME: &str = "determinism";

/// A deterministic permutation of `0..n` (the kit's).
fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    let mut s = seed | 1;
    for i in (1..n).rev() {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        v.swap(i, (s >> 33) as usize % (i + 1));
    }
    v
}

/// `{"hook": "determinism", "args": {comp?, threads?: true}}`: the checkpoint's sampled frames
/// (rendered in order, by the checkpoint) are rendered again from an empty layer cache
/// - in a fixed shuffled order, and
/// - with `threads` (default true), on 4 threads that each take every fourth frame, again from an
///   empty layer cache,
///
/// and every render must equal the in-order one byte for byte. The GPU tier passes
/// `threads: false`: the compositor's device is shared and frames are rendered one at a time
/// there, so the threaded part is the CPU tier's.
pub fn determinism(cx: &mut HookCtx<'_>) -> Vec<Check> {
    if cx.render.sampled.len() < 2 {
        return fail(NAME, "the checkpoint samples fewer than two frames (render.frames)");
    }
    let threads = cx.args.get("threads").and_then(Value::as_bool).unwrap_or(true);
    let comp_arg = cx.args.get("comp").cloned();
    let want: Vec<(i64, &RgbaImage)> = cx.render.sampled.iter().map(|(f, img)| (*f, img)).collect();
    let Some(s) = cx.backend.session() else { return fail(NAME, "not a headless session") };
    let Ok(cid) = s.resolve_comp(comp_arg.as_ref()) else { return fail(NAME, "args.comp: a comp") };
    let Some(fr) = s.project.comp(cid).map(|c| c.frame_rate) else { return fail(NAME, "no such comp") };
    let s: &effectcraft_engine::Session = s;
    let render = |k: i64| -> Result<RgbaImage, String> {
        let (w, h, px) = s.render_rgba8(cid, fr.tick_of(k), 0).map_err(|e| format!("render frame {k}: {e}"))?;
        RgbaImage::from_raw(w, h, px).ok_or_else(|| format!("render frame {k}: bad buffer"))
    };
    let mut out = vec![];

    // Another order.
    s.layer_cache.clear();
    let mut detail = String::new();
    for i in shuffled(want.len(), 0x5eed) {
        let (f, img) = want[i];
        match render(f) {
            Ok(again) if again == *img => {}
            Ok(_) => {
                detail = format!("frame {f} rendered in another order differs from the in-order render");
                break;
            }
            Err(e) => return fail(NAME, e),
        }
    }
    out.push(Check::structure(
        "determinism: random order",
        detail.is_empty(),
        if detail.is_empty() { format!("{} frames byte-equal", want.len()) } else { detail },
    ));

    // Other threads.
    if threads {
        s.layer_cache.clear();
        let want = &want;
        let render = &render;
        let results: Vec<Result<Option<i64>, String>> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..4usize)
                .map(|k| {
                    sc.spawn(move || -> Result<Option<i64>, String> {
                        for (f, img) in want.iter().skip(k).step_by(4) {
                            if render(*f)? != **img {
                                return Ok(Some(*f));
                            }
                        }
                        Ok(None)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("a render thread panicked".to_string()))).collect()
        });
        let mut detail = String::new();
        for r in results {
            match r {
                Ok(None) => {}
                Ok(Some(f)) => {
                    detail = format!("frame {f} rendered on a thread differs from the in-order render");
                    break;
                }
                Err(e) => {
                    detail = e;
                    break;
                }
            }
        }
        out.push(Check::structure(
            "determinism: 4 threads",
            detail.is_empty(),
            if detail.is_empty() { format!("{} frames byte-equal", want.len()) } else { detail },
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::refs::Dirs;
    use crate::workflow::Workflow;

    /// Flicker (time dependent, seeded per frame) on a solid: the frames come out the same in any
    /// order and from other threads, so both determinism checks pass; and one of the checks is
    /// the threaded one unless `threads` is off.
    #[test]
    fn a_time_dependent_effect_is_deterministic_in_order_and_on_threads() {
        let text = |threads: bool| {
            format!(
                r##"{{"steps": [
              {{"cmd": "comp.new", "params": {{"name": "C", "width": 64, "height": 36, "frameRate": 24, "duration": 0.5}}, "as": "comp"}},
              {{"cmd": "layer.newSolid", "params": {{"comp": "$comp.comp", "name": "S", "color": "#808080"}}, "as": "layer"}},
              {{"cmd": "effect.apply", "params": {{"comp": "$comp.comp", "layers": ["$layer.layer"], "effect": "ec.stylize.flicker"}}}},
              {{"checkpoint": "motion", "render": {{"comp": "$comp.comp", "frames": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]}},
                "checks": [{{"hook": "determinism", "args": {{"comp": "$comp.comp", "threads": {threads}}}}}]}}
            ]}}"##
            )
        };
        for (threads, checks) in [(true, 2), (false, 1)] {
            let wf = Workflow::parse("determinism-fixture", &text(threads)).unwrap();
            let runner = crate::hooks::runner().unwrap();
            let r = runner.run(&wf, &Dirs::scratch("determinism-fixture"));
            assert!(r.error.is_none(), "{:?}", r.error);
            let c = &r.checkpoints[0];
            let ours: Vec<_> = c.checks.iter().filter(|k| k.name.starts_with("determinism")).collect();
            assert_eq!(ours.len(), checks, "{:?}", c.checks);
            assert!(ours.iter().all(|k| k.pass), "{:?}", ours.iter().map(|k| (&k.name, &k.detail)).collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_single_sampled_frame_is_refused() {
        let text = r##"{"steps": [
          {"cmd": "comp.new", "params": {"name": "C", "width": 16, "height": 9, "frameRate": 24, "duration": 0.5}, "as": "comp"},
          {"checkpoint": "one", "render": {"comp": "$comp.comp", "frames": [0]}, "checks": [{"hook": "determinism", "args": {"comp": "$comp.comp"}}]}
        ]}"##;
        let wf = Workflow::parse("determinism-one", text).unwrap();
        let runner = crate::hooks::runner().unwrap();
        let r = runner.run(&wf, &Dirs::scratch("determinism-one"));
        let k = r.checkpoints[0].checks.iter().find(|k| k.name == "determinism").expect("the refusal");
        assert!(!k.pass && k.detail.contains("fewer than two"), "{}", k.detail);
    }
}
