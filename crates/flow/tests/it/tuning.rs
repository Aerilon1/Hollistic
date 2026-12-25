//! `flow::Tuning` and the fail-safe hold's new settings.

use effectcraft_flow::failsafe::{hold_mask, hold_mask_with};
use effectcraft_flow::{FlowField, FlowOpts, HoldRule, OccOpts, Prep, SynthOpts, Tuning, cel_synth};
use effectcraft_raster::Image;

/// The defaults are what the stages use (frozen by the sweeps): the Good flow with the strict
/// round trip, Tracking Prep ▸ Lines for new instances, Cel Synth's 0.35 hold by the splats'
/// agreement with its dilation, Line Layer and Palette Snap ΔE 12.
#[test]
fn tuning_defaults_match_the_stages() {
    let t = Tuning::default();
    assert_eq!(t, Tuning::DEFAULT);
    assert_eq!(t.flow_opts(), FlowOpts::prepped(Prep::Lines));
    assert_eq!(t.flow_opts_for(Prep::None), FlowOpts::good());
    assert_eq!(FlowOpts::good().occ, OccOpts::on());
    assert_eq!(t.flow_opts_for(Prep::Lines), FlowOpts::prepped(Prep::Lines));
    for k in [1.0, 2.0, 0.5] {
        let o = t.synth_opts(k);
        assert_eq!(o, SynthOpts::scaled(0.35, k).with_cel(true, 12.0));
        assert_eq!((o.hold_rule, o.hold_dilate), (HoldRule::Disagreement, true));
    }
    assert_eq!((SynthOpts::default().hold_below, SynthOpts::default().hold_rule), (0.35, HoldRule::Disagreement));
    // A patch over the defaults: the plain occlusion rule for a flow without Lines.
    let s = t.with(&serde_json::json!({"strictOcc": false, "trackingPrep": "None", "holdRule": "confidence", "holdBelow": 0.1})).unwrap();
    assert_eq!(s.flow_opts().occ, OccOpts::default());
    assert_ne!(s.flow_opts().hash(), FlowOpts::good().hash());
    assert_eq!((s.synth_opts(1.0).hold_rule, s.synth_opts(1.0).hold_below), (HoldRule::Confidence, 0.1));
    assert_eq!(s.flow_opts_for(Prep::Lines), FlowOpts::prepped(Prep::Lines), "Lines has the strict rule anyway");
    let e = t.with(&serde_json::json!({"holdBelw": 0.1})).unwrap_err();
    assert!(e.contains("holdBelw"), "{e}");
}

/// Without the dilation only the low tile is held (its seam still feathers).
#[test]
fn the_hold_without_dilation_keeps_to_its_tile() {
    let mut f = FlowField::zero(96, 64);
    for y in 16..32 {
        for x in 32..48 {
            f.conf[y * 96 + x] = 0.1;
            f.conf_bw[y * 96 + x] = 0.2;
        }
    }
    let m = hold_mask_with(&f, 0.35, 16, 6.0, false).unwrap();
    let at = |x: usize, y: usize| m[y * 96 + x];
    assert_eq!(at(40, 24), 1.0);
    assert_eq!(at(17, 1), 0.0, "no dilation");
    assert!(at(50, 24) > 0.0 && at(50, 24) < 1.0, "the seam: {}", at(50, 24));
    assert_eq!(hold_mask_with(&f, 0.35, 16, 6.0, true), hold_mask(&f, 0.35, 16, 6.0));
}

fn textured(w: u32, h: u32, dx: f64) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let (px, py) = (f64::from(x) + 0.5 - dx, f64::from(y) + 0.5);
            let v = (0.5 + 0.4 * (px * 0.45).sin() * (py * 0.37).cos()) as f32;
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    img
}

/// A field that is confident but wrong (no motion where the picture moves 4 px): the confidence
/// rule holds nothing, the disagreement rule holds the nearer drawing; a right field holds
/// nothing either way.
#[test]
fn the_disagreement_rule_holds_where_the_splats_differ() {
    let (w, h) = (96u32, 64u32);
    let (a, b) = (textured(w, h, 0.0), textured(w, h, 4.0));
    let wrong = FlowField::zero(w as usize, h as usize);
    let conf = SynthOpts { hold_below: 0.35, hold_rule: HoldRule::Confidence, ..SynthOpts::default() };
    let dis = SynthOpts { hold_rule: HoldRule::Disagreement, ..conf };
    let t = 0.3;
    assert_ne!(cel_synth(&a, &b, &wrong, t, &conf), a, "a confident field is never held by its confidence");
    assert_eq!(cel_synth(&a, &b, &wrong, t, &dis), a, "every tile's splats disagree: the nearer drawing");
    let mut right = FlowField::zero(w as usize, h as usize);
    right.fw.fill([4.0, 0.0]);
    right.bw.fill([-4.0, 0.0]);
    let held = cel_synth(&a, &b, &right, t, &dis);
    assert_eq!(held, cel_synth(&a, &b, &right, t, &conf), "agreeing splats: nothing held");
    assert_ne!(held, a);
}

/// The camera fix (`global_motion` re-judges a half-size rejection at full
/// size) moves the smear / dissolve tests' and the regions' cameras, so the drawings analysis key
/// (`render::flow_drawings`, which holds these versions, not `FLOW_VERSION`) moves with it: a
/// cached analysis made by the old camera search is not served.
#[test]
fn the_camera_fix_moves_the_drawings_analysis_versions() {
    assert_eq!((effectcraft_flow::EVENTS_VERSION, effectcraft_flow::REGIONS_VERSION), (3, 3));
    assert_eq!(effectcraft_flow::FLOW_VERSION, 6, "default contrast-normalized structure, alpha 52, bg_lead 925 version");
}
