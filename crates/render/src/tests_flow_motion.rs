//! Analyze Motion's in-order run ([`super::measure`]): the next pair's seed made on
//! another thread gives the same fields as one pair at a time, and it starts before the current
//! pair's work ends.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use effectcraft_effects::flow_lib::{Backend, CpuEstimator, Estimator, PairId};
use effectcraft_effects::flow_retime::Quality;
use effectcraft_effects::flow_retime::classic::PairFrames;
use effectcraft_flow::{FlowField, Seed};

use super::measure;
use crate::Image;

const FRAMES: i64 = 7;

/// Frame `k`: blocks of noise panning 2 px right a frame, 96 × 64 (enough corners for the seed).
fn pan(k: i64) -> Image {
    let mut img = Image::new(96, 64);
    for y in 0..64u32 {
        for x in 0..96u32 {
            let (bx, by) = ((x as i64 - 2 * k).div_euclid(4), (y as i64).div_euclid(4));
            let h = (bx.wrapping_mul(73_856_093) ^ by.wrapping_mul(19_349_663)).rem_euclid(1000) as f32 / 1000.0;
            img.set(x, y, [h, 0.5 * h + 0.2, 1.0 - h, 1.0]);
        }
    }
    img
}

/// RAM pairs of `source`.
struct Frames {
    source: u64,
}

impl PairFrames for Frames {
    fn pair(&self, a: i64, b: i64) -> (PairId, Option<(u32, u32)>) {
        (PairId { source: self.source, a: a as u64, b: b as u64, disk: false }, None)
    }
    fn pixels(&self, k: i64) -> Option<Arc<Image>> {
        (0..FRAMES).contains(&k).then(|| Arc::new(pan(k)))
    }
}

/// The CPU estimator, logging its calls ("seed k", "start k seeded?", "end k" for the pair from
/// frame k) and the fields it made. `wait`: a pair's work doesn't end before the next pair's seed
/// has started (up to two seconds), so the order shows whether the run overlaps.
struct Recorder {
    wait: bool,
    log: Mutex<Vec<String>>,
    fields: Mutex<Vec<(i64, FlowField)>>,
}

impl Recorder {
    fn new(wait: bool) -> Arc<Recorder> {
        Arc::new(Recorder { wait, log: Mutex::new(vec![]), fields: Mutex::new(vec![]) })
    }
    fn say(&self, s: String) {
        self.log.lock().unwrap().push(s);
    }
    fn has(&self, s: &str) -> bool {
        self.log.lock().unwrap().iter().any(|l| l == s)
    }
    fn at(&self, s: &str) -> usize {
        self.log.lock().unwrap().iter().position(|l| l == s).unwrap_or_else(|| panic!("{s} never happened"))
    }
}

fn id(img: &Image) -> i64 {
    (0..FRAMES).find(|k| pan(*k).data == img.data).unwrap_or(-1)
}

impl Estimator for Recorder {
    fn backend(&self) -> Backend {
        Backend::Cpu
    }
    fn good(&self, a: &Image, b: &Image) -> Option<(FlowField, Backend)> {
        self.good_seeded(a, b, None)
    }
    fn seed(&self, a: &Image, b: &Image) -> Option<Seed> {
        self.say(format!("seed {}", id(a)));
        CpuEstimator.seed(a, b)
    }
    fn good_seeded(&self, a: &Image, b: &Image, seed: Option<Seed>) -> Option<(FlowField, Backend)> {
        let k = id(a);
        self.say(format!("start {k} {}", if seed.is_some() { "seeded" } else { "plain" }));
        let r = CpuEstimator.good_seeded(a, b, seed);
        if self.wait && k + 2 < FRAMES {
            let until = Instant::now() + Duration::from_secs(2);
            while !self.has(&format!("seed {}", k + 1)) && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        self.say(format!("end {k}"));
        if let Some((f, _)) = &r {
            self.fields.lock().unwrap().push((k, f.clone()));
        }
        r
    }
}

fn pairs() -> Vec<(i64, i64)> {
    (0..FRAMES - 1).map(|k| (k, k + 1)).collect()
}

/// Six pairs with and without the overlap: the same fields bit for bit; with it, pair k+1's seed
/// starts before pair k's work ends and pair k+1 uses it.
#[test]
fn the_overlap_gives_the_same_fields_and_seeds_ahead() {
    // Flow computations bump `flow_lib::computed()`, which `tests_depth_flow` counts: one at a time.
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let plain = Recorder::new(false);
    let est: Arc<dyn Estimator> = plain.clone();
    let n = measure(&Frames { source: 0x1225_0001 }, &pairs(), Quality::Good, effectcraft_flow::Prep::None, &|_, _| None, &est, &|_, _| true, false).unwrap();
    assert_eq!(n, 6);
    assert!(!plain.log.lock().unwrap().iter().any(|l| l.starts_with("seed")), "no seed made ahead without the overlap");
    let ahead = Recorder::new(true);
    let est: Arc<dyn Estimator> = ahead.clone();
    let n = measure(&Frames { source: 0x1225_0002 }, &pairs(), Quality::Good, effectcraft_flow::Prep::None, &|_, _| None, &est, &|_, _| true, true).unwrap();
    assert_eq!(n, 6);
    let (one, two) = (plain.fields.lock().unwrap().clone(), ahead.fields.lock().unwrap().clone());
    assert_eq!(one.len(), 6);
    assert_eq!(one, two, "the same fields, pair by pair");
    assert!(one.iter().any(|(_, f)| f.fw.iter().any(|v| v[0].abs() > 0.5)), "the pan was measured");
    // Pair 1's seed thread starts before pair 0 computes, so "seed 1" may be
    // logged before "start 0 plain": check that pair 0 ran unseeded, not its place in the log
    // (and that no seed was made ahead for it, which the log place also caught).
    assert!(
        ahead.has("start 0 plain") && !ahead.has("start 0 seeded") && !ahead.has("seed 0"),
        "the first pair makes its own seed: {:?}",
        ahead.log.lock().unwrap()
    );
    for k in 1..FRAMES - 1 {
        assert!(
            ahead.at(&format!("seed {k}")) < ahead.at(&format!("end {}", k - 1)),
            "pair {k}'s seed starts before pair {} ends: {:?}",
            k - 1,
            ahead.log.lock().unwrap()
        );
        ahead.at(&format!("start {k} seeded"));
    }
}

/// A cancelled run stops (and joins the seed it started).
#[test]
fn a_cancelled_run_stops() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let r = Recorder::new(false);
    let est: Arc<dyn Estimator> = r.clone();
    let err = measure(&Frames { source: 0x1225_0003 }, &pairs(), Quality::Good, effectcraft_flow::Prep::None, &|_, _| None, &est, &|done, _| done < 2, true)
        .unwrap_err();
    assert_eq!(err, super::CANCELLED);
    assert_eq!(r.fields.lock().unwrap().len(), 2);
}

// ---------------------------------------------------------------- guided pairs

/// File frame `k` of [`guided_project`]'s clip: [`pan`] at 240 × 120.
struct Pan;

impl crate::FootageSource for Pan {
    fn frame(&self, _: effectcraft_project::ItemId, f: &effectcraft_project::Footage, t: effectcraft_time::Tick) -> Option<Arc<Image>> {
        let k = f.frame_rate.frame_at(t);
        let small = pan(k);
        let mut img = Image::new(f.width, f.height);
        for y in 0..f.height {
            for x in 0..f.width {
                img.set(x, y, small.get(i64::from(x % 96), i64::from(y % 64)));
            }
        }
        Some(Arc::new(img))
    }
}

/// A 48 fps comp with a 6-frame 24 fps clip under Flow Retime ▸ Cel Synth (every frame a drawing,
/// Good, no Tracking Prep, Segment Anchors and Auto Rigidity off); `guided`: guide point 1 keyed
/// from (60, 60) to (120, 60) over the clip. Returns the comp, the layer and the instance.
fn guided_project(
    guided: bool,
    path: &str,
) -> (effectcraft_project::Project, effectcraft_project::ItemId, effectcraft_project::LayerId, effectcraft_project::Uid) {
    use effectcraft_effects::flow_retime;
    use effectcraft_keyframe::{Keyframe, Value};
    use effectcraft_project::build::{self, Ids};
    use effectcraft_project::{AlphaMode, BitDepth, Comp, Footage, FootageKind, ItemKind, LayerSource, Project};
    use effectcraft_time::{FrameRate, Tick};
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(240, 120, FrameRate::new(48, 1), Tick::from_seconds_f64(0.25));
    let cid = p.add_item("Comp", effectcraft_color::Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let clip = Footage {
        path: path.into(),
        kind: FootageKind::Video,
        width: 240,
        height: 120,
        pixel_aspect: 1.0,
        frame_rate: FrameRate::FPS_24,
        duration: Tick::from_seconds_f64(0.25),
        has_video: true,
        alpha: AlphaMode::Ignore,
        loop_count: 1,
        ..Default::default()
    };
    let fid = p.add_item("clip", effectcraft_color::Label::Aqua, None, ItemKind::Footage(clip));
    let l = build::layer(&mut p, &comp, "clip", LayerSource::Footage { item: fid }, (240, 120), None);
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    let spec = flow_retime::spec().unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [240.0, 120.0]);
    p.next_id = next;
    let off = [
        ("trackingPrep", Value::Enum(0)),
        ("drawings", Value::Enum(0)),
        ("interp", Value::Enum(flow_retime::CEL_SYNTH)),
        ("quality", Value::Enum(1)),
        ("autoRigidity", Value::Scalar(0.0)),
        (flow_retime::SEGMENT_ANCHORS, Value::Bool(false)),
    ];
    for (k, v) in off {
        g.get_mut(k).unwrap().value = v;
    }
    if guided {
        g.prop_mut("guides/point1On").unwrap().value = Value::Bool(true);
        g.prop_mut("guides/point1").unwrap().keys =
            vec![Keyframe::new(Tick::ZERO, Value::Vec2([60.0, 60.0])), Keyframe::new(Tick::from_seconds_f64(0.25), Value::Vec2([120.0, 60.0]))];
    }
    let uid = g.uid;
    p.comp_mut(cid).unwrap().layer_mut(id).unwrap().props.sub_mut("effects").unwrap().children.insert(0, g.into());
    (p, cid, id, uid)
}

/// With a guide on, Analyze Motion measures the guided pairs the render
/// reads: the in-between of drawings 0 → 1 rendered after it computes no flow, and the Warp Fix
/// pin view finds the pair's flow (`cached`, not a zero field). Without a guide the same holds
/// for the unguided entries, as before.
#[test]
fn analyze_motion_and_the_pin_view_use_the_guided_pairs() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    crate::ai::set_interpolator(None);
    for (guided, path) in [(true, "flow-motion-3200-guided.mov"), (false, "flow-motion-3200-plain.mov")] {
        effectcraft_effects::flow_retime::classic::clear_cache();
        let (p, cid, lid, uid) = guided_project(guided, path);
        let g = p.comp(cid).unwrap().layer(lid).unwrap().effects().unwrap().groups().next().unwrap().clone();
        let ctx = crate::EvalCtx::new(&p, cid, p.comp(cid).unwrap(), effectcraft_time::Tick::ZERO);
        assert_eq!(effectcraft_effects::flow_retime::settings(&super::params_of(&ctx, p.comp(cid).unwrap().layer(lid).unwrap(), &g)).guides.is_some(), guided);
        let rep = super::analyse(&p, &Pan, cid, lid, uid, &|_, _| true).unwrap();
        assert!(rep.pairs >= 5 && rep.cached == rep.pairs && rep.computed > 0, "guided {guided}: {rep:?}");
        let before = flow_lib_computed();
        let cache = crate::LayerCache::default();
        let mut r = crate::Renderer::new(&p, &Pan, crate::RenderOpts::default());
        r.cache = Some(&cache);
        r.comp_frame(cid, effectcraft_time::FrameRate::new(48, 1).tick_of(1)); // drawings 0 → 1
        assert_eq!(flow_lib_computed(), before, "guided {guided}: the render found Analyze Motion's flow");
        let pins = super::fix_pin_view(&p, &Pan, cid, lid, uid, 0, 1).unwrap();
        assert!(pins.cached, "guided {guided}: the pin view's draft look-up hits");
        assert!(pins.fw.iter().any(|v| v[0].abs() > 0.5), "guided {guided}: the pan's flow, not a zero field");
    }
}

fn flow_lib_computed() -> u64 {
    effectcraft_effects::flow_lib::computed()
}
