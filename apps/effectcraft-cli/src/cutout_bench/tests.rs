//! The bench's metrics, scripted user, report and data folder (no model needed).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::metrics::{self, Mask};
use super::policy::{self, Subject};
use super::report::{self, Row};
use super::*;

/// A `w × h` mask of discs `(cx, cy, r)`.
fn discs(w: usize, h: usize, d: &[(f32, f32, f32)]) -> Mask {
    let on = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
            d.iter().any(|(cx, cy, r)| (x - cx).hypot(y - cy) <= *r)
        })
        .collect();
    Mask { w, h, on }
}

#[test]
fn jf_of_a_mask_is_one_against_itself_and_its_complement_has_no_region_in_common() {
    let m = discs(80, 60, &[(30.0, 30.0, 15.0)]);
    let s = metrics::frame_score(&m, &m);
    assert_eq!((s.j, s.f, s.jf()), (1.0, 1.0, 1.0));
    let inv = Mask { on: m.on.iter().map(|v| !v).collect(), ..m.clone() };
    assert_eq!(metrics::frame_score(&inv, &m).j, 0.0);
    assert_eq!(metrics::frame_score(&Mask::empty(80, 60), &m).jf(), 0.0, "nothing found");
    assert_eq!(metrics::clip_score(&[m.clone(), Mask::empty(80, 60)], &[m.clone(), m.clone()]), (0.5, 0.5, 0.5));
    // The curve's helpers.
    let c = [0.5, 0.9, 0.96];
    assert_eq!((metrics::jf_at(&c, 1), metrics::jf_at(&c, 3), metrics::jf_at(&c, 20)), (0.5, 0.96, 0.96));
    assert_eq!((metrics::actions_to(&c, 0.95), metrics::actions_to(&c, 0.99)), (Some(3), None));
}

/// A perfect stand-in model: each positive click selects the ground truth's connected part under
/// it on every frame (perfect propagation); a negative one removes it.
struct Perfect {
    truths: Vec<Mask>,
    picked: Vec<(f32, f32, bool, usize)>,
}

impl Perfect {
    fn part(m: &Mask, x: f32, y: f32) -> Vec<bool> {
        let (w, h) = (m.w, m.h);
        let mut out = vec![false; w * h];
        let start = (y as usize).min(h - 1) * w + (x as usize).min(w - 1);
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            if out[i] || !m.on[i] {
                continue;
            }
            out[i] = true;
            let (px, py) = (i % w, i / w);
            if px > 0 {
                stack.push(i - 1);
            }
            if px + 1 < w {
                stack.push(i + 1);
            }
            if py > 0 {
                stack.push(i - w);
            }
            if py + 1 < h {
                stack.push(i + w);
            }
        }
        out
    }
}

impl Subject for Perfect {
    fn act(&mut self, gt: usize, c: &Click) -> Result<bool, String> {
        self.picked.push((c.x, c.y, c.positive, gt));
        Ok(true)
    }
    fn masks(&mut self) -> Result<Vec<Mask>, String> {
        Ok(self
            .truths
            .iter()
            .map(|t| {
                let mut on = vec![false; t.w * t.h];
                for (x, y, pos, gt) in &self.picked {
                    let part = Perfect::part(&self.truths[*gt], *x, *y);
                    for (o, p) in on.iter_mut().zip(&part) {
                        if *p {
                            *o = *pos;
                        }
                    }
                }
                Mask { w: t.w, h: t.h, on: on.iter().zip(&t.on).map(|(a, b)| *a && *b).collect() }
            })
            .collect())
    }
}

#[test]
fn the_scripted_user_converges_on_a_disc_in_three_clicks_with_a_perfect_model() {
    let truths = vec![discs(96, 64, &[(40.0, 32.0, 14.0)]); 3];
    let mut p = Perfect { truths: truths.clone(), picked: vec![] };
    let run = policy::run(&mut p, &truths, metrics::TARGET, metrics::MAX_ACTIONS);
    assert!(run.curve.len() <= 3 && *run.curve.last().unwrap() >= 0.95, "{run:?}");
    assert!(p.picked[0].2, "the first click adds");
    // Two separate parts: one click each.
    let truths = vec![discs(96, 64, &[(25.0, 32.0, 12.0), (70.0, 32.0, 10.0)]); 2];
    let mut p = Perfect { truths: truths.clone(), picked: vec![] };
    let run = policy::run(&mut p, &truths, metrics::TARGET, metrics::MAX_ACTIONS);
    assert_eq!(run.curve.len(), 2, "{run:?}");
    assert!(run.curve[0] < 0.95 && run.curve[1] >= 0.95);
    assert_eq!((run.seconds.len(), run.stopped), (2, None));
    assert_eq!(metrics::actions_to(&run.curve, metrics::TARGET), Some(2));
}

/// A method that takes one prompt only (as Object Matte's point).
struct OneShot;

impl Subject for OneShot {
    fn act(&mut self, _: usize, _: &Click) -> Result<bool, String> {
        Ok(false)
    }
    fn masks(&mut self) -> Result<Vec<Mask>, String> {
        Ok(vec![Mask::empty(10, 10)])
    }
}

#[test]
fn a_method_that_takes_no_more_prompts_stops_the_run() {
    let truths = vec![discs(10, 10, &[(5.0, 5.0, 3.0)])];
    let run = policy::run(&mut OneShot, &truths, metrics::TARGET, metrics::MAX_ACTIONS);
    assert_eq!(run.curve, [0.0]);
    assert!(run.stopped.is_some());
}

#[test]
fn the_report_header_is_stable_and_the_acceptance_rule_reads_the_runs() {
    assert_eq!(
        report::HEADER,
        "| clip | kind | method | J&F@1 | J&F@3 | J&F@5 | J&F@20 | J&F (area) | actions to 0.95 | seconds | seconds to 0.95 |\n|---|---|---|---|---|---|---|---|---|---|---|"
    );
    assert_eq!(report::table(&[]), report::HEADER);
    let row = |clip: &str, method: &'static str, curve: Vec<f64>, secs: f64| Row {
        clip: clip.into(),
        kind: "animation".into(),
        method,
        run: policy::Run { seconds: vec![secs; curve.len()], curve, ..Default::default() },
    };
    let rows = vec![
        row("a", "roto2", vec![0.6, 0.8], 2.0),
        row("a", "roto3", vec![0.7, 0.9], 2.0),
        row("a", "objectmatte", vec![0.8], 1.0),
        row("a", "autocutout", vec![0.9, 0.97], 1.0),
    ];
    let t = report::table(&rows);
    assert!(t.contains("| a | animation | autocutout | 0.900 | 0.970 | 0.970 | 0.970 |"), "{t}");
    assert!(t.lines().last().unwrap().ends_with("| 2 | 2.0 | 2.0 |"), "{t}");
    let (ok, lines) = report::acceptance(&rows).unwrap();
    assert!(ok, "{lines:?}");
    // Roto 3.0 finishing first fails it.
    let mut slow = rows.clone();
    slow[1] = row("a", "roto3", vec![0.96], 0.5);
    assert!(!report::acceptance(&slow).unwrap().0);
    // Without Roto Brush rows it isn't judged.
    assert!(report::acceptance(&rows[2..]).is_none());
    // Nor without Object Matte (not "not met"), nor when a baseline failed:
    // a crashed run's empty curve is no result Remove Background beat.
    let no_om: Vec<Row> = rows.iter().filter(|r| r.method != "objectmatte").cloned().collect();
    assert!(report::acceptance(&no_om).is_none());
    assert!(report::markdown(&no_om).contains("not judged"));
    let mut crashed = rows.clone();
    crashed[1].run = policy::Run { failed: true, stopped: Some("roto.stroke: no".into()), ..Default::default() };
    assert!(report::acceptance(&crashed).is_none(), "a failed Roto Brush 3.0 can't pass the rule");
    assert!(report::markdown(&rows).contains("**Acceptance: passed**"));
    assert_eq!(report::json(&rows, "D:/b")["rows"][3]["actionsTo"], 2);
}

/// The bench runs Roto Brush 2.0 / 3.0 and Object Matte on the model the app's
/// Settings chose: a headless session loads none by itself, so they all ran on the classic engine.
#[test]
fn the_bench_uses_the_roto_model_settings_chose() {
    let classical = "classical";
    assert_eq!(chosen_roto_model(None), classical);
    assert_eq!(chosen_roto_model(Some("not json")), classical);
    let animation = effectcraft_effects::ai_matte::ANIMATION_MATTE.id;
    assert_eq!(chosen_roto_model(Some(&format!(r#"{{"roto": {{"model": "{animation}"}}}}"#))), animation);
    let mut s = effectcraft_host::session();
    effectcraft_effects::roto::set_model(None);
    use_roto_model(&mut s, animation).unwrap();
    let active = effectcraft_effects::roto::installed_model().map(|m| m.info().id);
    use_roto_model(&mut s, classical).unwrap();
    let classic = effectcraft_effects::roto::installed_model().map(|m| m.info().id);
    assert_eq!((active, classic), (Some(animation), None));
    assert!(use_roto_model(&mut s, "no-such-model").is_err());
}

#[test]
fn the_options_and_the_data_folder() {
    let a =
        Args::parse(["cutout-bench", "run", "--data", "D:/b", "--methods", "roto3,autocutout", "--out", "o"].iter().map(|s| s.to_string()).collect()).unwrap();
    assert_eq!(a.pos, ["cutout-bench", "run"]);
    assert_eq!(parse_methods(a.opt("--methods")).unwrap(), ["roto3", "autocutout"]);
    assert_eq!(parse_methods(None).unwrap(), METHODS);
    assert!(parse_methods(Some("roto9")).is_err());
    assert_eq!(data_dir(Some("D:/b"), None).unwrap(), PathBuf::from("D:/b"));
    assert_eq!(data_dir(None, Some(Path::new("M"))).unwrap(), Path::new("M").join("bench").join("cutout"));
    assert!(data_dir(None, None).is_err());
}

#[test]
fn a_clip_folder_reads_its_frames_and_ground_truth() {
    let dir = std::env::temp_dir().join(format!("ec-cutout-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let clip = dir.join("shot1");
    std::fs::create_dir_all(clip.join("gt")).unwrap();
    for i in 0..3 {
        image::RgbImage::from_pixel(8, 4, image::Rgb([i * 40, 0, 0])).save(clip.join(format!("f{i:04}.png"))).unwrap();
    }
    // Frame 1's matte: the left half white (grey PNG); frame 2's: alpha.
    image::GrayImage::from_fn(8, 4, |x, _| image::Luma([if x < 4 { 255 } else { 0 }])).save(clip.join("gt").join("00001.png")).unwrap();
    image::RgbaImage::from_fn(8, 4, |x, _| image::Rgba([0, 0, 0, if x >= 6 { 255 } else { 0 }])).save(clip.join("gt").join("00002.png")).unwrap();
    std::fs::write(clip.join("clip.json"), r#"{"kind": "animation", "fps": 12}"#).unwrap();
    let clips = load_clips(&dir).unwrap();
    let c = &clips[0];
    assert_eq!((c.name.as_str(), c.kind.as_str(), c.fps, c.frames.len(), c.size), ("shot1", "animation", 12.0, 3, (8, 4)));
    assert_eq!(c.truths.iter().map(|t| t.0).collect::<Vec<_>>(), [1, 2]);
    assert_eq!(c.truths[0].1.on.iter().filter(|v| **v).count(), 16);
    assert_eq!(c.truths[1].1.on.iter().filter(|v| **v).count(), 8);
    // A matte past the clip is refused.
    image::GrayImage::new(8, 4).save(clip.join("gt").join("00009.png")).unwrap();
    assert!(load_clips(&dir).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The stand-in SAM for the engine test: the mask is the frame's red part, whatever the prompt.
struct RedSam;

impl effectcraft_render::cutout_model::CutoutModel for RedSam {
    fn embed(&self, _: &str, f: &effectcraft_raster::Image, _: u64, _: bool) -> Result<effectcraft_render::cutout_store::Embedding, String> {
        Ok(effectcraft_render::cutout_store::Embedding {
            top: f.data.iter().map(|p| p[0]).collect(),
            high_res_0: vec![f.width as f32, f.height as f32],
            high_res_1: vec![],
        })
    }
    fn decode(
        &self,
        _: &str,
        e: &effectcraft_render::cutout_store::Embedding,
        _: u64,
        (w, h): (u32, u32),
        _: &effectcraft_render::cutout_model::Decode,
        _: bool,
    ) -> Result<effectcraft_render::cutout_model::Decoded, String> {
        let (ew, eh) = (e.high_res_0[0] as usize, e.high_res_0[1] as usize);
        let (w, h) = (w as usize, h as usize);
        let matte = (0..w * h).map(|i| if e.top[(i / w) * eh / h * ew + (i % w) * ew / w] > 0.5 { 255 } else { 0 }).collect();
        Ok(effectcraft_render::cutout_model::Decoded {
            mask: effectcraft_effects::autocutout::Mask { w, h, matte, ..Default::default() },
            logits: vec![0.0; 256 * 256],
            iou: 1.0,
        })
    }
}

/// The engine methods run end to end on a synthetic clip (a red disc drifting over grey): Auto
/// Cutout through a stand-in model, Roto Brush 3.0 and Object Matte on their classic engines.
#[test]
fn the_engine_methods_run_on_a_synthetic_clip() {
    let dir = std::env::temp_dir().join(format!("ec-cutout-bench-engine-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let clip_dir = dir.join("disc");
    std::fs::create_dir_all(clip_dir.join("gt")).unwrap();
    let (w, h) = (64u32, 48u32);
    let inside = |f: u32, x: u32, y: u32| (x as f32 + 0.5 - (24.0 + 2.0 * f as f32)).hypot(y as f32 + 0.5 - 24.0) <= 10.0;
    for f in 0..4 {
        image::RgbImage::from_fn(w, h, |x, y| if inside(f, x, y) { image::Rgb([230, 40, 40]) } else { image::Rgb([90, 90, 90]) })
            .save(clip_dir.join(format!("f{f:04}.png")))
            .unwrap();
    }
    for f in [0u32, 3] {
        image::GrayImage::from_fn(w, h, |x, y| image::Luma([if inside(f, x, y) { 255 } else { 0 }]))
            .save(clip_dir.join("gt").join(format!("{f:05}.png")))
            .unwrap();
    }
    let clips = load_clips(&dir).unwrap();
    let clip = &clips[0];
    let truths: Vec<Mask> = clip.truths.iter().map(|(_, m)| m.clone()).collect();
    effectcraft_render::cutout_model::set_model(Some(std::sync::Arc::new(RedSam)));
    let mut runs = vec![];
    for m in ["autocutout", "roto3", "roto4", "objectmatte"] {
        let mut subject = EngineSubject::new(effectcraft_host::session(), clip, m).unwrap();
        runs.push((m, policy::run(&mut subject, &truths, metrics::TARGET, 3)));
        // The method really runs the version it is named after.
        if m == "roto4" {
            let comp = subject.s.project.comp(subject.comp).unwrap();
            let layer = comp.layers.iter().find(|l| l.id.0 == subject.layer).unwrap();
            let version = layer.props.find_group(subject.effect.unwrap()).and_then(|g| g.get("version")).map(|p| format!("{:?}", p.value));
            assert_eq!(version.as_deref(), Some("Enum(3)"));
        }
    }
    effectcraft_render::cutout_model::set_model(None);
    let _ = std::fs::remove_dir_all(&dir);
    for (m, r) in &runs {
        assert!(!r.curve.is_empty() && !r.stopped.as_deref().is_some_and(|s| s.contains(':')), "{m}: {r:?}");
    }
    assert!(runs[0].1.curve.last().is_some_and(|v| *v >= 0.9), "Remove Background with a perfect model: {:?}", runs[0].1);
}
