//! Hollistic (warp reuse): a Warp Stabilizer keeps the frames it analysed when its clip's range
//! changes. A shorter trim needs no tracking at all; a longer one (a trim, a transition's handles)
//! tracks only the new frames; Undo back to the analysed clip stops the job the extension started.
//! Synthetic shaky footage (a textured frame under a jittering pan), small enough to analyse in a
//! second; the footage can be held to keep a job running.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_effects::warp_stab::{self, ANALYSIS};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, ItemId, LayerId, Uid};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::warp::WarpProgress;
use effectcraft_engine::{Event, Session};

const W: u32 = 160;
const H: u32 = 120;
const FPS: u32 = 25;

fn texture(x: f64, y: f64) -> f32 {
    let mut v = 0.0f64;
    let mut s: u32 = 0x85eb_ca6b;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        (s % 10_000) as f64 / 10_000.0
    };
    for _ in 0..6 {
        let ang = rnd() * std::f64::consts::TAU;
        let period = 9.0 + rnd() * 25.0;
        let phase = rnd() * std::f64::consts::TAU;
        let k = std::f64::consts::TAU / period;
        v += (k * (x * ang.cos() + y * ang.sin()) + phase).sin() * (0.4 + rnd()) * 0.1;
    }
    (0.5 + v).clamp(0.0, 1.0) as f32
}

/// Source frame `f`: a slow pan plus jitter.
fn shaky(f: u32) -> Image {
    let c = [0.8 * f as f64 + ((f * 7919) % 9) as f64 - 4.0, 0.4 * f as f64 + ((f * 104_729) % 7) as f64 - 3.0];
    let mut img = Image::new(W, H);
    for y in 0..H {
        for x in 0..W {
            let v = texture(x as f64 + 0.5 + c[0], y as f64 + 0.5 + c[1]);
            img.set(x, y, [v, v * 0.9, v * 0.8, 1.0]);
        }
    }
    img
}

/// The footage by source frame (cached). While `hold` is on, every frame not read before waits
/// (up to 30 s), so a job started then keeps running.
#[derive(Default)]
struct Shaky {
    frames: Mutex<HashMap<u32, Arc<Image>>>,
    hold: AtomicBool,
}

impl FootageSource for Shaky {
    fn frame(&self, _: ItemId, _: &Footage, t: Tick) -> Option<Arc<Image>> {
        let f = (t.seconds() * FPS as f64).round().max(0.0) as u32;
        if let Some(img) = self.frames.lock().unwrap().get(&f) {
            return Some(img.clone());
        }
        let t0 = std::time::Instant::now();
        while self.hold.load(Ordering::Relaxed) && t0.elapsed().as_secs() < 30 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        Some(self.frames.lock().unwrap().entry(f).or_insert_with(|| Arc::new(shaky(f))).clone())
    }
}

/// `*.mp4`: 8 s of shaky picture at 25 fps.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: W,
            height: H,
            frame_rate: FrameRate::new(FPS as i64, 1),
            duration: Tick::from_seconds_f64(8.0),
            has_video: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A sequence with the shaky footage imported.
fn session() -> (Session, Arc<Shaky>, u64) {
    let shaky = Arc::new(Shaky::default());
    let mut s = Session { importer: Some(Arc::new(Media)), footage: shaky.clone(), ..Default::default() };
    s.execute("project.setup", json!({"name": "Ride", "width": W, "height": H, "frameRate": FPS, "duration": 20})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/ride.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    (s, shaky, item)
}

/// A clip of source seconds `in_s..out_s` at `time` on V1.
fn clip(s: &mut Session, item: u64, time: f64, in_s: f64, out_s: f64) -> LayerId {
    let r = s.execute("clip.add", json!({"item": item, "lane": 0, "time": time, "in": in_s, "out": out_s})).unwrap();
    LayerId(r["layer"].as_u64().unwrap())
}

/// The one-click Stabilize, analysed before it returns.
fn stabilize(s: &mut Session, clip: LayerId) -> Uid {
    let r = s.execute_checked("track.warpStabilizer", json!({"layer": clip.0, "wait": true})).unwrap();
    r["effect"].as_u64().unwrap()
}

fn stored(s: &Session, clip: LayerId, fx: Uid) -> String {
    let g = s.active_comp().unwrap().layer(clip).unwrap().props.find_group(fx).unwrap();
    match g.get(ANALYSIS).map(|p| &p.value) {
        Some(KV::Str(j)) => j.clone(),
        _ => String::new(),
    }
}

fn status(s: &mut Session, clip: LayerId, fx: Uid) -> Value {
    s.execute("warp.status", json!({"layer": clip.0, "effect": fx})).unwrap()
}

/// The frames `new` shares with `old` (by layer time) have the same motion; returns how many.
/// Old frame 0 had no frame before it, so its motion in `new` may be a new one.
fn same_motion(old: &str, new: &str) -> usize {
    let (old, new) = (warp_stab::parsed(old).unwrap(), warp_stab::parsed(new).unwrap());
    assert!((old.frame_duration - new.frame_duration).abs() < 1e-9, "{} vs {}", old.frame_duration, new.frame_duration);
    let mut n = 0;
    for (k, m) in new.frames.iter().enumerate().skip(1) {
        let j = ((new.start + k as f64 * new.frame_duration - old.start) / old.frame_duration).round();
        if j >= 1.0 && (j as usize) < old.frames.len() {
            assert_eq!(m, &old.frames[j as usize], "new frame {k} = old frame {j}");
            n += 1;
        }
    }
    n
}

/// Start the next queued analysis with the footage held, read its progress, then let it finish
/// (and land). `None` when nothing was queued.
fn run_next(s: &mut Session, shaky: &Shaky) -> Option<WarpProgress> {
    shaky.hold.store(true, Ordering::Relaxed);
    s.poll_warp(true);
    let p = s.warp_job.as_ref().map(|j| j.progress());
    shaky.hold.store(false, Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    while s.warp_job.is_some() {
        assert!(t0.elapsed().as_secs() < 120, "the analysis never finished");
        std::thread::sleep(std::time::Duration::from_millis(2));
        s.poll_warp(false);
    }
    p
}

fn toasts(s: &mut Session) -> Vec<String> {
    s.events
        .drain(..)
        .filter_map(|e| match e {
            Event::Toast { message, .. } => Some(message),
            _ => None,
        })
        .collect()
}

/// (a) A shorter trim keeps the analysis of the frames still shown: no job, the same motion.
#[test]
fn a_shorter_trim_keeps_the_analysis_without_a_job() {
    let (mut s, _, item) = session();
    let a = clip(&mut s, item, 0.0, 1.0, 3.0);
    let fx = stabilize(&mut s, a);
    let full = stored(&s, a, fx);
    assert_eq!(status(&mut s, a, fx)["frames"], 50);

    s.execute_checked("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": -0.4})).unwrap();
    let st = status(&mut s, a, fx);
    assert_eq!((st["analyzed"].clone(), st["pending"].clone(), st["running"].clone()), (json!(true), json!(false), json!(false)), "{st}");
    assert_eq!(st["frames"], 40);
    assert!(st["warp"].is_array(), "it stabilizes: {st}");
    assert!(s.warp_job.is_none() && s.warp_pending.is_empty());
    assert_eq!(same_motion(&full, &stored(&s, a, fx)), 39);

    // The head too: the first frame left has no motion into it.
    s.execute_checked("clip.trim", json!({"layers": [a.0], "edge": "in", "delta": 0.2})).unwrap();
    let st = status(&mut s, a, fx);
    assert_eq!((st["analyzed"].clone(), st["frames"].clone()), (json!(true), json!(35)), "{st}");
    assert!(s.warp_job.is_none() && s.warp_pending.is_empty());
    let cut = stored(&s, a, fx);
    assert_eq!(same_motion(&full, &cut), 34);
    assert_eq!(warp_stab::parsed(&cut).unwrap().frames[0].features, 0, "frame 0's motion is the identity");

    // Undo brings back the whole analysis; dragging the trim back out needs no tracking either
    // (the analysis it replaced is kept).
    assert!(s.undo());
    assert_eq!(status(&mut s, a, fx)["frames"], 40);
    s.execute_checked("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 0.4})).unwrap();
    let st = status(&mut s, a, fx);
    assert_eq!((st["analyzed"].clone(), st["frames"].clone()), (json!(true), json!(50)), "{st}");
    assert_eq!(same_motion(&full, &stored(&s, a, fx)), 49);
    assert!(s.warp_job.is_none() && s.warp_pending.is_empty());
}

/// (b) A longer trim tracks only the new frames (and the old frame beside them); the old frames
/// keep their motion.
#[test]
fn a_longer_trim_tracks_only_the_new_frames() {
    let (mut s, shaky, item) = session();
    let a = clip(&mut s, item, 1.0, 1.0, 3.0);
    let fx = stabilize(&mut s, a);
    let full = stored(&s, a, fx);

    s.execute_checked("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 0.2})).unwrap();
    let st = status(&mut s, a, fx);
    assert_eq!((st["analyzed"].clone(), st["pending"].clone()), (json!(false), json!(true)), "{st}");
    let p = run_next(&mut s, &shaky).expect("a job started");
    assert_eq!((p.total, p.reused, p.new_frames), (6, 50, 5), "{p:?}");
    assert_eq!(p.banner(), "Analyzing 5 new frames in background (step 1 of 2): 0%");
    let st = status(&mut s, a, fx);
    assert_eq!((st["analyzed"].clone(), st["frames"].clone()), (json!(true), json!(55)), "{st}");
    assert_eq!(same_motion(&full, &stored(&s, a, fx)), 49);
    assert!(toasts(&mut s).iter().any(|t| t.contains("analysed 5 new frame(s)") && t.contains("kept 50")));

    // And at the head: the motion into the old first frame is new, the rest is kept.
    let longer = stored(&s, a, fx);
    s.execute_checked("clip.trim", json!({"layers": [a.0], "edge": "in", "delta": -0.12})).unwrap();
    let p = run_next(&mut s, &shaky).expect("a job started");
    assert_eq!((p.total, p.reused, p.new_frames), (4, 55, 3), "{p:?}");
    assert_eq!(status(&mut s, a, fx)["frames"], 58);
    assert_eq!(same_motion(&longer, &stored(&s, a, fx)), 54);
    assert!(s.warp_pending.is_empty());
}

/// (c) A dissolve made from both clips' handles (Ripple off) extends both stabilized clips by a
/// few frames: each job tracks only those.
#[test]
fn transition_handles_track_only_the_handle_frames() {
    let (mut s, shaky, item) = session();
    let a = clip(&mut s, item, 0.0, 1.0, 2.0);
    let b = clip(&mut s, item, 1.0, 1.0, 2.0); // a copy of the same shot after it
    let (fa, fb) = (stabilize(&mut s, a), stabilize(&mut s, b));
    let (old_a, old_b) = (stored(&s, a, fa), stored(&s, b, fb));

    s.execute_checked("clip.transition", json!({"layer": b.0, "kind": "dissolve", "length": 0.4, "ripple": false})).unwrap();
    let ext_a = (s.active_comp().unwrap().layer(a).unwrap().out_point - Tick::from_seconds_f64(1.0)).seconds();
    assert!(ext_a > 0.1, "the outgoing clip uses its tail handle: {ext_a}");
    for (l, f) in [(a, fa), (b, fb)] {
        let st = status(&mut s, l, f);
        assert_eq!((st["analyzed"].clone(), st["pending"].clone()), (json!(false), json!(true)), "{st}");
    }
    let mut totals = vec![];
    while let Some(p) = run_next(&mut s, &shaky) {
        assert_eq!(p.reused, 25, "{p:?}");
        assert!(p.total <= 6 && p.new_frames == p.total - 1, "only the handle frames: {p:?}");
        totals.push(p.total);
    }
    assert_eq!(totals.len(), 2, "one short job per clip");
    for (l, f, old) in [(a, fa, &old_a), (b, fb, &old_b)] {
        let st = status(&mut s, l, f);
        assert_eq!(st["analyzed"], true, "{st}");
        assert_eq!(st["frames"].as_u64().unwrap(), 25 + totals[0].max(totals[1]) - 1, "{st}");
        assert!(same_motion(old, &stored(&s, l, f)) >= 24);
    }
}

/// (d) Undo after a longer trim brings the analysed clip back and stops the job the trim queued;
/// Redo queues it again, still only the new frames.
#[test]
fn undo_after_a_longer_trim_stops_the_stale_job() {
    let (mut s, shaky, item) = session();
    let a = clip(&mut s, item, 0.0, 1.0, 3.0);
    let fx = stabilize(&mut s, a);
    let full = stored(&s, a, fx);
    s.execute_checked("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 0.2})).unwrap();

    shaky.hold.store(true, Ordering::Relaxed);
    assert!(s.poll_warp(true));
    assert!(s.is_warp_analyzing());
    toasts(&mut s);
    s.execute_checked("edit.undo", json!({})).unwrap();
    let st = status(&mut s, a, fx);
    assert_eq!((st["analyzed"].clone(), st["frames"].clone(), st["pending"].clone()), (json!(true), json!(50), json!(false)), "{st}");
    assert!(s.warp_job.as_ref().unwrap().shared.cancel.load(Ordering::Relaxed), "the stale job is stopped");
    shaky.hold.store(false, Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    while s.warp_job.is_some() {
        assert!(t0.elapsed().as_secs() < 60);
        std::thread::sleep(std::time::Duration::from_millis(2));
        s.poll_warp(true);
    }
    assert!(!s.is_warp_analyzing() && s.warp_pending.is_empty(), "nothing else starts");
    assert_eq!(stored(&s, a, fx), full, "the analysis is the one the clip had");
    assert!(toasts(&mut s).iter().any(|t| t.contains("stopped the analysis")));

    s.execute_checked("edit.redo", json!({})).unwrap();
    assert_eq!(status(&mut s, a, fx)["pending"], true, "redo queues the longer clip again");
    let p = run_next(&mut s, &shaky).expect("a job started");
    assert_eq!((p.total, p.new_frames), (6, 5), "{p:?}");
    assert_eq!(status(&mut s, a, fx)["frames"], 55);
}

/// The AI restorer returns nothing (missing/broken): no upscaled frames come.
struct Broken;
impl effectcraft_effects::ai_filters::Restorer for Broken {
    fn fingerprint(&self) -> u64 {
        2016
    }
    fn restore(&self, _: &str, _: &std::collections::BTreeMap<String, f64>, _: &Image) -> Option<Image> {
        None
    }
    fn upscale(&self, _: &str, _: u8, _: &Image) -> Option<Image> {
        None
    }
}

/// The AI restorer, installed: returns an upscaled black/blank frame of the requested size.
struct Installed;
impl effectcraft_effects::ai_filters::Restorer for Installed {
    fn fingerprint(&self) -> u64 {
        20161
    }
    fn restore(&self, _: &str, _: &std::collections::BTreeMap<String, f64>, _: &Image) -> Option<Image> {
        None
    }
    fn upscale(&self, _: &str, factor: u8, img: &Image) -> Option<Image> {
        let f = u32::from(factor);
        Some(Image::new(img.width * f, img.height * f))
    }
}

#[test]
fn a_reused_analysis_keeps_its_seeds_ai_warning() {
    use effectcraft_effects::{ai_filters, ai_upscale};
    let _turn = effectcraft_engine::test_support::depth_turn();
    ai_upscale::purge();
    ai_filters::set_restorer(Some(Arc::new(Broken)));
    let (mut s, shaky, item) = session();
    let a = clip(&mut s, item, 0.0, 1.0, 3.0);
    s.execute_checked("effect.apply", json!({"layers": [a.0], "effect": ai_upscale::ID})).unwrap();
    s.execute_checked("prop.set", json!({"layer": a.0, "path": "effects/#1/model", "value": 1})).unwrap();
    s.execute_checked("prop.set", json!({"layer": a.0, "path": "effects/#1/scale", "value": 0})).unwrap();
    let fx = stabilize(&mut s, a);
    let w = status(&mut s, a, fx)["warning"].as_str().unwrap_or_default().to_string();
    assert!(w.contains("AI Upscale"), "the first analysis warns: {w}");
    toasts(&mut s);

    ai_filters::set_restorer(Some(Arc::new(Installed)));
    s.execute_checked("clip.trim", json!({"layers": [a.0], "edge": "out", "delta": 0.2})).unwrap();
    let p = run_next(&mut s, &shaky).expect("a job started");
    assert_eq!((p.reused, p.new_frames), (50, 5), "{p:?}");
    let st = status(&mut s, a, fx);
    ai_filters::set_restorer(None);
    assert_eq!(st["analyzed"], true, "{st}");
    assert_eq!(st["warning"].as_str(), Some(w.as_str()), "the kept frames were read without the AI step: {st}");
    let t = toasts(&mut s);
    assert!(t.iter().any(|t| t.contains("AI Upscale")), "the finished toast warns: {t:?}");
}

#[test]
fn an_unrelated_undo_keeps_a_reanalysis_running() {
    let (mut s, shaky, item) = session();
    let a = clip(&mut s, item, 0.0, 1.0, 3.0);
    let fx = stabilize(&mut s, a);
    s.execute_checked("prop.set", json!({"layer": a.0, "path": "transform/opacity", "value": 50})).unwrap();
    shaky.frames.lock().unwrap().clear();
    s.layer_cache.clear();
    shaky.hold.store(true, Ordering::Relaxed);
    s.execute_checked("warp.analyze", json!({"layer": a.0, "effect": fx})).unwrap();
    assert!(s.is_warp_analyzing());
    toasts(&mut s);
    s.execute_checked("edit.undo", json!({})).unwrap();
    let cancelled = s.warp_job.as_ref().is_some_and(|j| j.shared.cancel.load(Ordering::Relaxed));
    shaky.hold.store(false, Ordering::Relaxed);
    assert!(!cancelled, "the re-analysis goes on");
    let t0 = std::time::Instant::now();
    while s.warp_job.is_some() {
        assert!(t0.elapsed().as_secs() < 60);
        std::thread::sleep(std::time::Duration::from_millis(2));
        s.poll_warp(false);
    }
    let t = toasts(&mut s);
    assert!(t.iter().any(|t| t.contains("analysed 50 frame(s)")), "{t:?}");
    assert_eq!(status(&mut s, a, fx)["analyzed"], true);
}
