//! Flow Retime's classic flow for live action:
//! the Motion Sensitivity and Tracking Prep ▸ Contrast parameters, Quality ▸ Draft on an estimator
//! that runs DIS on the GPU (its own key; the CPU's block Draft keeps the key it had).

use std::sync::{Arc, Mutex};

use effectcraft_effects::Params;
use effectcraft_effects::flow_lib::{self, Backend, CpuEstimator, Estimator, FlowReq, PairId};
use effectcraft_effects::flow_retime::classic::{self, PairFrames};
use effectcraft_effects::flow_retime::{self, ID, Quality, settings};
use effectcraft_flow::{FlowField, FlowOpts, Prep};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;

fn new_params(set: &[(&str, Value)]) -> Params {
    let Some(s) = effectcraft_effects::find(ID) else { panic!("Flow Retime is registered") };
    let mut p = Params { values: s.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
    for (k, v) in set {
        p.values.insert((*k).to_string(), v.clone());
    }
    p
}

/// Items 3, 4: Motion Sensitivity (missing in older instances: 50, the flow as it was) and Tracking
/// Prep ▸ Contrast reach the flow's prep; Draft drops the anchors, keeps the sensitivity.
#[test]
fn motion_sensitivity_and_contrast_reach_the_prep() {
    assert_eq!(flow_retime::TRACKING_PREPS[flow_retime::TRACKING_PREP_CONTRAST as usize], "Contrast");
    assert_eq!(settings(&Params::default()).prep, Prep::None, "an instance saved before 1250");
    assert_eq!(settings(&new_params(&[])).prep.sensitivity(), 0, "the default");
    let s = settings(&new_params(&[(flow_retime::MOTION_SENSITIVITY, Value::Scalar(80.0))]));
    assert_eq!(s.prep.sensitivity(), 30);
    assert_eq!(s.prep.base(), Prep::Lines, "new instances' Tracking Prep, its kind unchanged");
    assert!(s.prep.anchored());
    let s = settings(&new_params(&[(flow_retime::MOTION_SENSITIVITY, Value::Scalar(f64::NAN))]));
    assert_eq!(s.prep.sensitivity(), 0, "not a number: the default");
    let c = settings(&new_params(&[("trackingPrep", Value::Enum(3)), (flow_retime::SEGMENT_ANCHORS, Value::Bool(false))]));
    assert_eq!(c.prep, Prep::Contrast);
    let d = settings(&new_params(&[("trackingPrep", Value::Enum(3)), ("quality", Value::Enum(0)), (flow_retime::MOTION_SENSITIVITY, Value::Scalar(10.0))]));
    assert_eq!((d.quality, d.prep.base(), d.prep.anchored(), d.prep.sensitivity()), (Quality::Draft, Prep::Contrast, false, -40));
    // Shown with Motion Weighted / Cel Synth (as Auto Rigidity), not with Neural.
    let e = |interp: u32| move |k: &str| if k == "interp" { interp } else { 0 };
    assert!(flow_retime::shown(flow_retime::MOTION_SENSITIVITY, &e(flow_retime::MOTION_WEIGHTED)));
    assert!(!flow_retime::shown(flow_retime::MOTION_SENSITIVITY, &e(flow_retime::NEURAL)));
}

/// An estimator that runs any options "on the GPU" (computed by the CPU reference) and records them.
#[derive(Default)]
struct FakeGpu {
    asked: Mutex<Vec<FlowOpts>>,
}

impl Estimator for FakeGpu {
    fn backend(&self) -> Backend {
        Backend::Gpu
    }
    fn good(&self, a: &Image, b: &Image) -> Option<(FlowField, Backend)> {
        self.good_with(a, b, &FlowOpts::good(), None)
    }
    fn backend_with(&self, _: &FlowOpts) -> Backend {
        Backend::Gpu
    }
    fn good_with(&self, a: &Image, b: &Image, opts: &FlowOpts, _: Option<effectcraft_flow::Seed>) -> Option<(FlowField, Backend)> {
        self.asked.lock().unwrap().push(*opts);
        effectcraft_flow::estimate(a, b, opts).ok().map(|f| (f, Backend::Gpu))
    }
}

/// Two frames of a texture moving 3 px right (virtual drawings 0, 1 of source `source`).
struct Pan {
    source: u64,
    frames: [Arc<Image>; 2],
}

fn pan(source: u64) -> Pan {
    let tex = |x: f64, y: f64| (0.5 + 0.25 * (x * 0.31 + y * 0.11).sin() + 0.15 * (x * 0.07 - y * 0.23).cos()) as f32;
    let img = |dx: f64| {
        let mut i = Image::new(96, 64);
        for y in 0..64u32 {
            for x in 0..96u32 {
                let v = tex(f64::from(x) + 0.5 - dx, f64::from(y) + 0.5);
                i.set(x, y, [v, v, v, 1.0]);
            }
        }
        Arc::new(i)
    };
    Pan { source, frames: [img(0.0), img(3.0)] }
}

impl PairFrames for Pan {
    fn pair(&self, a: i64, b: i64) -> (PairId, Option<(u32, u32)>) {
        (PairId { source: self.source, a: a as u64, b: b as u64, disk: false }, None)
    }
    fn pixels(&self, k: i64) -> Option<Arc<Image>> {
        self.frames.get(usize::try_from(k).ok()?).cloned()
    }
}

/// Item 2: Draft with an estimator that runs DIS on the GPU asks it for `FlowOpts::draft` (the
/// prep's structure and sensitivity, no anchors) and keys the field by those options and the GPU;
/// without one (the CPU's estimator) Draft is the block matching under the key it had in earlier versions.
#[test]
fn draft_runs_the_coarse_dis_where_the_estimator_has_a_gpu() {
    let prep = Prep::Contrast.with_sensitivity(10);
    // The CPU: the earlier request and backend, the block field.
    let (req, want) = flow_lib::req_for(&CpuEstimator, Quality::Draft, prep, Some((96, 64)));
    assert_eq!((req, want), (FlowReq::new(Quality::Draft, Some((96, 64))), Backend::Cpu));
    let cpu = pan(0x2150_0001);
    let (f, swapped) = classic::pair_flow_prep(&cpu, 0, 1, Quality::Draft, prep, &CpuEstimator, false).unwrap();
    assert!(!swapped);
    let block = effectcraft_flow::estimate_draft(&cpu.frames[0], &cpu.frames[1]).unwrap();
    assert!(f.field.fw == block.pack().unpack().fw, "the CPU's Draft is the block matching");
    // The GPU: Draft's DIS options asked, keyed apart from Good and from the CPU's Draft.
    let gpu = FakeGpu::default();
    let (req, want) = flow_lib::req_for(&gpu, Quality::Draft, prep, Some((96, 64)));
    assert_eq!((req.opts_hash, want), (FlowOpts::draft(prep).hash(), Backend::Gpu));
    assert_ne!(req.opts_hash, FlowReq::prepped(Quality::Good, prep, Some((96, 64))).opts_hash);
    let src = pan(0x2150_0002);
    let (f, _) = classic::pair_flow_prep(&src, 0, 1, Quality::Draft, prep, &gpu, false).unwrap();
    assert_eq!(gpu.asked.lock().unwrap().as_slice(), &[FlowOpts::draft(prep)]);
    let mean_dx = f.field.fw.iter().map(|v| f64::from(v[0])).sum::<f64>() / f.field.fw.len() as f64;
    assert!((mean_dx - 3.0).abs() < 0.5, "Draft's DIS finds the pan: {mean_dx}");
    assert!(classic::has_flow(&src, 0, 1, Quality::Draft, prep, &gpu));
    assert!(!classic::has_flow(&src, 0, 1, Quality::Draft, prep, &CpuEstimator), "the CPU's Draft is another entry");
    // A draft render (scrub) only looks it up: no second estimate.
    assert!(classic::pair_flow_prep(&src, 0, 1, Quality::Draft, prep, &gpu, true).is_some());
    assert_eq!(gpu.asked.lock().unwrap().len(), 1);
}

/// [`Pan`]'s frames as footage frames 0, 1 of a file whose frame identities are `ids` (a hash of
/// the file's path and modified time: either order).
struct Footage {
    pan: Pan,
    ids: [u64; 2],
}

impl PairFrames for Footage {
    fn pair(&self, a: i64, b: i64) -> (PairId, Option<(u32, u32)>) {
        let sf = |k: i64| {
            let frame = *self.ids.get(usize::try_from(k).ok()?)?;
            Some(effectcraft_effects::source_frame::SourceFrame {
                source: self.pan.source,
                index: k,
                frame,
                size: (96, 64),
                comp: false,
                frames: 2,
                linear: false,
                space: None,
            })
        };
        classic::pair_of(sf(a), sf(b), 0, a, b)
    }
    fn pixels(&self, k: i64) -> Option<Arc<Image>> {
        self.pan.pixels(k)
    }
}

/// A footage pair's field runs from its earlier file frame whatever its frames'
/// identities: ordering by them (a hash of the file's path and modified time) changed the
/// in-betweens when the footage was regenerated (regress `flow-live-action`, 2026-11-11).
#[test]
fn footage_pairs_run_in_file_order_whatever_their_identities() {
    let field = |source: u64, ids: [u64; 2]| {
        let src = Footage { pan: pan(source), ids };
        let (f, swapped) = classic::pair_flow(&src, 0, 1, Quality::Good, &CpuEstimator, false).unwrap();
        let (_, back) = classic::pair_flow(&src, 1, 0, Quality::Good, &CpuEstimator, false).unwrap();
        assert!(back, "the reverse pair reuses the field, swapped");
        (f, swapped)
    };
    let (up, up_swapped) = field(0x2150_f001, [0x10, 0x20]);
    let (down, down_swapped) = field(0x2150_f002, [0x20, 0x10]);
    assert!(!up_swapped && !down_swapped, "frame 0 to frame 1 in both");
    assert!(up.field.fw == down.field.fw, "the same field, so the same in-betweens");
    // The key still moves with the frames' identities (a regenerated frame is measured again).
    let p = |ids: [u64; 2]| Footage { pan: pan(0x2150_f003), ids }.pair(0, 1).0;
    assert_ne!(p([0x10, 0x20]), p([0x10, 0x21]));
    assert!(Footage { pan: pan(0x2150_f003), ids: [0x10, 0x20] }.pair(1, 0).0.ordered().2, "1 to 0: swapped");
}
