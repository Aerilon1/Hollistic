//! Warp Fix's model, resolution, propagation and behaviours.

use super::*;
use crate::matching::tests::{at as seg_at, cel_frame};
use crate::matching::{MatchOpts, match_segments};
use crate::segments::{Cel, CelOpts, cel};
use crate::warp_detect::tests::{BG, BLUE, RED, field, post_scene};
use effectcraft_raster::Image;

fn fix(behaviour: Behaviour, seeds: &[[f32; 2]]) -> Fix {
    Fix {
        id: 1,
        seed_drawing: 0,
        seeds: seeds.iter().map(|p| Seed { point: *p, add: true }).collect(),
        behaviour,
        range: None,
        pins: vec![],
        match_overrides: vec![],
        outline: None,
    }
}

fn pixels(seg: &Segments, region: &[u32]) -> Vec<bool> {
    seg.labels.iter().map(|l| region.contains(l)).collect()
}

fn iou(a: &[bool], b: &[bool]) -> f64 {
    let i = a.iter().zip(b).filter(|(x, y)| **x && **y).count() as f64;
    let u = a.iter().zip(b).filter(|(x, y)| **x || **y).count() as f64;
    if u == 0.0 { 1.0 } else { i / u }
}

#[test]
fn fixes_round_trip_as_json() {
    let mut f = fix(Behaviour::Rigid, &[[10.5, 20.0]]);
    f.range = Some((4, 12));
    f.seeds.push(Seed { point: [3.0, 4.0], add: false });
    f.pins.push(Pin { drawing: 4, point: [1.0, 2.0], to: [3.0, 4.0] });
    let all =
        Fixes { version: FIXES_FORMAT, list: Behaviour::ALL.iter().enumerate().map(|(k, b)| Fix { id: k as u32 + 1, behaviour: *b, ..f.clone() }).collect() };
    let back = Fixes::parse(&all.to_json()).unwrap_or_default();
    assert_eq!(back, all);
    assert!(all.to_json().contains("\"behaviour\":\"followCamera\"") && all.to_json().contains("\"seedDrawing\":0"), "{}", all.to_json());
    assert_eq!(all.next_id(), Behaviour::ALL.len() as u32 + 1);
    assert_eq!(Fixes::parse("").map(|f| f.list.len()), Ok(0));
    // A seed without `add` adds.
    let one = Fixes::parse(r#"{"version":1,"list":[{"id":7,"seedDrawing":3,"seeds":[{"point":[1,2]}],"behaviour":"hold"}]}"#).unwrap_or_default();
    assert_eq!(one.list[0].seeds[0], Seed { point: [1.0, 2.0], add: true });
    assert_eq!(one.get(7).map(|f| f.behaviour), Some(Behaviour::Hold));
}

#[test]
fn an_unknown_behaviour_loads_as_hold() {
    let f = Fixes::parse(r#"{"version":1,"list":[{"id":1,"seedDrawing":0,"seeds":[],"behaviour":"levitate"}]}"#).unwrap_or_default();
    assert_eq!(f.list.len(), 1);
    assert_eq!(f.list[0].behaviour, Behaviour::Hold);
}

#[test]
fn the_format_version_is_checked() {
    assert!(Fixes::parse(r#"{"version":2,"list":[]}"#).is_err(), "a later format isn't read");
    assert!(Fixes::parse(r#"{"version":0,"list":[]}"#).is_err());
    assert!(Fixes::parse("{not json").is_err());
    assert!(Fixes::parse(r#"{"version":1}"#).is_ok());
}

/// The hashes: the solve's moves with the behaviour, the seeds and the pins, not the range; the
/// region's with the seeds and the range.
#[test]
fn the_hashes_follow_what_they_key() {
    let a = fix(Behaviour::Rigid, &[[10.0, 20.0]]);
    let mut ranged = a.clone();
    ranged.range = Some((0, 5));
    assert_eq!(a.hash(), ranged.hash());
    assert_ne!(a.region_hash(), ranged.region_hash());
    assert_ne!(a.hash(), fix(Behaviour::Affine, &[[10.0, 20.0]]).hash());
    assert_ne!(a.hash(), fix(Behaviour::Rigid, &[[11.0, 20.0]]).hash());
    assert_eq!(a.region_hash(), fix(Behaviour::Affine, &[[10.0, 20.0]]).region_hash());
    assert_ne!(FixOpts::default().hash(), FixOpts { band: 8.0, ..FixOpts::default() }.hash());
}

/// Add seeds union their segments, the others subtract; a seed on a line takes the nearest
/// segment; a seed outside the frame picks nothing.
#[test]
fn seeds_resolve_to_segments() {
    let img = cel_frame(320, 240, BG, &[([100.0, 120.0, 40.0, 30.0, 0.0], BLUE), ([220.0, 120.0, 40.0, 30.0, 0.0], RED)]);
    let c = cel(&img, &CelOpts::default());
    let (blue, red) = (seg_at(&c.segments, 100, 120), seg_at(&c.segments, 220, 120));
    let seeds = |v: &[([f32; 2], bool)]| v.iter().map(|(p, add)| Seed { point: *p, add: *add }).collect::<Vec<_>>();
    assert_eq!(resolve(&c.segments, &seeds(&[([100.0, 120.0], true)]), [1.0, 1.0]), vec![blue]);
    let both = resolve(&c.segments, &seeds(&[([100.0, 120.0], true), ([220.0, 120.0], true)]), [1.0, 1.0]);
    assert_eq!(both, {
        let mut v = vec![blue, red];
        v.sort_unstable();
        v
    });
    assert_eq!(resolve(&c.segments, &seeds(&[([100.0, 120.0], true), ([220.0, 120.0], true), ([221.0, 121.0], false)]), [1.0, 1.0]), vec![blue]);
    // The blue cel's outline (its left edge at x ≈ 60): the seed lands on the line.
    let line_x = (40..80).find(|x| c.segments.labels[120 * 320 + x] == LINE);
    let Some(lx) = line_x else { panic!("an outline on row 120") };
    let got = segment_at(&c.segments, [lx as f32 + 0.5, 120.5]);
    assert!(got.is_some_and(|g| g != LINE), "a line seed takes a segment ({got:?})");
    assert_eq!(resolve(&c.segments, &seeds(&[([-5.0, 3.0], true)]), [1.0, 1.0]), Vec::<u32>::new());
    // Seeds in source pixels at half the working size.
    assert_eq!(resolve(&c.segments, &seeds(&[([200.0, 240.0], true)]), [0.5, 0.5]), vec![blue]);
}

/// A fix resolves to the same subject after a re-analysis: other quantiser settings and another
/// working size (the seeds are scaled) give the same pixels within 2 % IoU.
#[test]
fn fixes_survive_reanalysis() {
    let shapes = [([140.0, 120.0, 50.0, 35.0, 15.0], BLUE), ([240.0, 100.0, 30.0, 45.0, -10.0], RED)];
    let img = cel_frame(360, 240, BG, &shapes);
    let seeds = [Seed { point: [140.0, 120.0], add: true }];
    let base = cel(&img, &CelOpts::default());
    let r0 = resolve(&base.segments, &seeds, [1.0, 1.0]);
    assert!(!r0.is_empty());
    let px0 = pixels(&base.segments, &r0);
    let quant = CelOpts { quant: crate::quantize::QuantOpts { merge_de: 7.0, max_colours: 24 }, ..CelOpts::default() };
    let other = cel(&img, &quant);
    let r1 = resolve(&other.segments, &seeds, [1.0, 1.0]);
    let v = iou(&px0, &pixels(&other.segments, &r1));
    assert!(v >= 0.98, "another quantiser: IoU {v}");
    // Half the working size: the same subject, compared at the half grid.
    let half = cel_frame(180, 120, BG, &shapes.map(|([x, y, rx, ry, a], c)| ([x / 2.0, y / 2.0, rx / 2.0, ry / 2.0, a], c)));
    let small = cel(&half, &CelOpts::default());
    let r2 = resolve(&small.segments, &seeds, [0.5, 0.5]);
    let down: Vec<bool> = (0..180 * 120).map(|i| px0[(i / 180) * 2 * 360 + (i % 180) * 2]).collect();
    let v = iou(&down, &pixels(&small.segments, &r2));
    assert!(v >= 0.95, "half size: IoU {v} (the outline's share of the pixels doubles)");
}

/// A moving cel over a synthetic shot: drawings 0..8 with a cut at 5 (the cel jumps and turns red
/// after it): the region seeded on drawing 2 propagates over 0..=4, and a trimmed range stops it.
#[test]
fn a_region_propagates_until_the_cut() {
    let frame = |k: i64| {
        let (col, x) = if k < 5 { (BLUE, 60.0 + 20.0 * k as f64) } else { (RED, 300.0 - 10.0 * k as f64) };
        cel_frame(360, 240, BG, &[([x, 120.0, 30.0, 25.0, 0.0], col)])
    };
    let cels: Vec<Cel> = (0..8).map(|k| cel(&frame(k), &CelOpts::default())).collect();
    let drawings: Vec<i64> = (0..8).collect();
    let mo = MatchOpts::on();
    let step = |a: i64, b: i64, r: &[u32]| {
        let (ca, cb) = (cels.get(a as usize)?, cels.get(b as usize)?);
        let pairs = match_segments(&ca.segments, &cb.segments, None, &mo);
        Some(carry(&ca.segments, &cb.segments, &pairs, mo.gate, r))
    };
    let seed = resolve(&cels[2].segments, &[Seed { point: [100.0, 120.0], add: true }], [1.0, 1.0]);
    let regions = propagate(&drawings, 2, seed.clone(), &[5], None, step);
    assert_eq!(regions.iter().map(|r| r.0).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4], "{regions:?}");
    for (d, r) in &regions {
        let x = (60 + 20 * d) as usize;
        assert_eq!(r, &vec![seg_at(&cels[*d as usize].segments, x, 120)], "drawing {d}: the cel");
    }
    assert_eq!(covered_pairs(&regions), vec![(0, 1), (1, 2), (2, 3), (3, 4)]);
    let trimmed = propagate(&drawings, 2, seed.clone(), &[5], Some((1, 3)), step);
    assert_eq!(covered_pairs(&trimmed), vec![(1, 2), (2, 3)]);
    // Without the cut it still stops: nothing blue left to match after drawing 4.
    let free = propagate(&drawings, 2, seed.clone(), &[], None, step);
    assert_eq!(free.last().map(|r| r.0), Some(4), "{free:?}");
    // A seed drawing outside the range, or an empty region: nothing.
    assert!(propagate(&drawings, 2, seed, &[], Some((3, 4)), step).is_empty());
    assert!(propagate(&drawings, 2, vec![], &[], None, step).is_empty());
}

/// Follow camera: the post bent by the passing cel (`post_scene`) stands still again (the camera
/// doesn't move), and the cel keeps its flow.
#[test]
fn follow_camera_straightens_a_bent_post() {
    let (ca, cb, f, [w, _]) = post_scene();
    let post_a = seg_at(&ca.segments, 200, 120);
    let post_b = seg_at(&cb.segments, 200, 120);
    let pairs = match_segments(&ca.segments, &cb.segments, None, &MatchOpts::on());
    let before = f.fw[70 * w + 200][0];
    assert!(before.abs() > 5.0, "the post is dragged: {before}");
    let fx = [PairFix { behaviour: Behaviour::FollowCamera, region_a: &[post_a], region_b: &[post_b], hash: 1 }];
    let (g, done) = apply(&f, &ca.segments, &cb.segments, &pairs, &fx, &FixOpts::default(), None);
    assert_eq!(done.len(), 1);
    assert!(g.fw[70 * w + 200][0].abs() < 0.5, "the post stands still: {:?}", g.fw[70 * w + 200]);
    assert!(g.bw[70 * w + 200][0].abs() < 0.5, "and backwards: {:?}", g.bw[70 * w + 200]);
    assert_eq!(g.fw[70 * w + 150], f.fw[70 * w + 150], "the cel keeps its flow");
}

/// Rigid: a prop whose flow wobbles (±3 px across it around a 12 px move) moves as one piece.
#[test]
fn rigid_moves_a_wobbling_prop_as_one() {
    let (w, h) = (320usize, 240usize);
    let a = cel_frame(w as u32, h as u32, BG, &[([150.0, 120.0, 40.0, 30.0, 0.0], BLUE)]);
    let b = cel_frame(w as u32, h as u32, BG, &[([162.0, 120.0, 40.0, 30.0, 0.0], BLUE)]);
    let (ca, cb) = (cel(&a, &CelOpts::default()), cel(&b, &CelOpts::default()));
    let (pa, pb) = (seg_at(&ca.segments, 150, 120), seg_at(&cb.segments, 162, 120));
    let wob = |i: usize| 3.0 * ((i % w) as f32 * 0.3).sin();
    let f = field(
        w,
        h,
        |i| if ca.segments.labels[i] == pa { [12.0 + wob(i), wob(i + 7)] } else { [0.0; 2] },
        |i| if cb.segments.labels[i] == pb { [-12.0, 0.0] } else { [0.0; 2] },
    );
    let pairs = match_segments(&ca.segments, &cb.segments, None, &MatchOpts::on());
    let fx = [PairFix { behaviour: Behaviour::Rigid, region_a: &[pa], region_b: &[pb], hash: 2 }];
    let (g, done) = apply(&f, &ca.segments, &cb.segments, &pairs, &fx, &FixOpts::default(), None);
    assert!(done.first().and_then(|d| d.model).is_some(), "{done:?}");
    let inside: Vec<usize> = (0..w * h).filter(|i| ca.segments.labels[*i] == pa).collect();
    let worst = inside.iter().map(|i| (g.fw[*i][0] - 12.0).abs().max(g.fw[*i][1].abs())).fold(0.0f32, f32::max);
    assert!(worst < 0.5, "one piece: worst {worst} px off the move");
    // Affine fits it too.
    let fx = [PairFix { behaviour: Behaviour::Affine, ..fx[0] }];
    let (g, _) = apply(&f, &ca.segments, &cb.segments, &pairs, &fx, &FixOpts::default(), None);
    let worst = inside.iter().map(|i| (g.fw[*i][0] - 12.0).abs().max(g.fw[*i][1].abs())).fold(0.0f32, f32::max);
    assert!(worst < 0.75, "affine: worst {worst}");
}

/// Exclude on the passing cel of `post_scene`: it can't drag the post (its neighbour) any more, and
/// it keeps its own 100 px flow.
#[test]
fn exclude_stops_a_fast_region_dragging_its_neighbour() {
    let (ca, cb, f, [w, h]) = post_scene();
    let (cel_a, cel_b) = (seg_at(&ca.segments, 150, 70), seg_at(&cb.segments, 250, 70));
    let pairs = match_segments(&ca.segments, &cb.segments, None, &MatchOpts::on());
    let near_post = 70 * w + 197;
    assert!(f.fw[near_post][0].abs() > 3.0, "dragged before: {:?}", f.fw[near_post]);
    let fx = [PairFix { behaviour: Behaviour::Exclude, region_a: &[cel_a], region_b: &[cel_b], hash: 3 }];
    let (g, _) = apply(&f, &ca.segments, &cb.segments, &pairs, &fx, &FixOpts::default(), None);
    assert!(g.fw[near_post][0].abs() < 1.0, "the post isn't dragged: {:?}", g.fw[near_post]);
    let dragged = (0..w * h).filter(|i| ca.segments.labels[*i] != cel_a && ca.segments.labels[*i] != LINE && g.fw[*i][0].abs() > 1.0).count();
    assert!(dragged < 50, "{dragged} pixels outside the cel still move");
    assert_eq!(g.fw[70 * w + 150], f.fw[70 * w + 150], "the cel keeps its own flow");
    assert!(g.bw[70 * w + 197][0].abs() < 1.0, "backwards too: {:?}", g.bw[70 * w + 197]);
}

/// Exclude with the structure images refines the band and stays deterministic.
#[test]
fn exclude_refines_with_the_structure_images() {
    let (w, h) = (360usize, 240usize);
    let post = ([200.0, 120.0, 7.0, 90.0, 0.0], RED);
    let a = cel_frame(w as u32, h as u32, BG, &[post, ([150.0, 70.0, 36.0, 36.0, 0.0], BLUE)]);
    let b = cel_frame(w as u32, h as u32, BG, &[post, ([250.0, 70.0, 36.0, 36.0, 0.0], BLUE)]);
    let (ca, cb, f, _) = post_scene();
    let so = crate::structure::StructureOpts::default();
    let (sa, sb) = (crate::structure::structure(&a, &so), crate::structure::structure(&b, &so));
    let wts = so.weights();
    let pairs = match_segments(&ca.segments, &cb.segments, None, &MatchOpts::on());
    let fx = [PairFix { behaviour: Behaviour::Exclude, region_a: &[seg_at(&ca.segments, 150, 70)], region_b: &[seg_at(&cb.segments, 250, 70)], hash: 3 }];
    let (g1, _) = apply(&f, &ca.segments, &cb.segments, &pairs, &fx, &FixOpts::default(), Some((&sa, &sb, &wts)));
    let (g2, _) = apply(&f, &ca.segments, &cb.segments, &pairs, &fx, &FixOpts::default(), Some((&sa, &sb, &wts)));
    assert_eq!(g1, g2);
    assert!(g1.fw[70 * w + 197][0].abs() < 1.0, "{:?}", g1.fw[70 * w + 197]);
    let _ = h;
}

/// Hold and Cross-fade change no flow (bit for bit); their mask covers both drawings' region and
/// its outline, and falls off beyond.
#[test]
fn mask_behaviours_change_no_flow() {
    let (ca, cb, f, [w, _]) = post_scene();
    let (cel_a, cel_b) = (seg_at(&ca.segments, 150, 70), seg_at(&cb.segments, 250, 70));
    let pairs = match_segments(&ca.segments, &cb.segments, None, &MatchOpts::on());
    for b in [Behaviour::Hold, Behaviour::Crossfade] {
        let fx = [PairFix { behaviour: b, region_a: &[cel_a], region_b: &[cel_b], hash: 4 }];
        let (g, done) = apply(&f, &ca.segments, &cb.segments, &pairs, &fx, &FixOpts::default(), None);
        assert!(done.is_empty() && g == f, "{b:?}");
    }
    let Some(m) = mask(&ca.segments, &cb.segments, &[cel_a], &[cel_b], 3.0, 3.0) else { panic!("a mask") };
    let at = |x: usize, y: usize| m.weights[y * w + x];
    assert_eq!((at(150, 70), at(250, 70)), (255, 255), "both drawings' cel");
    assert_eq!(at(150 - 37, 70), 255, "the outline");
    assert_eq!(at(10, 200), 0, "the background");
    assert!(mask(&ca.segments, &cb.segments, &[], &[], 3.0, 3.0).is_none());
}

/// Soft: a bar whose flow bends it smoothly but wobbles at a few pixels' period (a solver's
/// melting) bends with the smooth part: the error to the bend at least halves.
#[test]
fn soft_bends_without_melting() {
    let (w, h) = (360usize, 220usize);
    let a = cel_frame(w as u32, h as u32, BG, &[([180.0, 110.0, 110.0, 16.0, 0.0], BLUE)]);
    let ca = cel(&a, &CelOpts::default());
    let bar = seg_at(&ca.segments, 180, 110);
    let bend = |x: f64| [0.0f32, (0.0016 * (x - 180.0).powi(2)) as f32];
    let wob = |i: usize| 3.0 * (((i % w) as f32) * 1.3).sin() * (((i / w) as f32) * 0.9).cos();
    let f = field(
        w,
        h,
        |i| {
            if ca.segments.labels[i] == bar {
                let b = bend((i % w) as f64 + 0.5);
                [b[0] + wob(i), b[1] - wob(i + 3)]
            } else {
                [0.0; 2]
            }
        },
        |_| [0.0; 2],
    );
    let fx = [PairFix { behaviour: Behaviour::Soft, region_a: &[bar], region_b: &[], hash: 5 }];
    let (g, done) = apply(&f, &ca.segments, &ca.segments, &[], &fx, &FixOpts::default(), None);
    assert_eq!(done.len(), 1);
    let err = |v: &FlowField| {
        let px: Vec<usize> = (0..w * h).filter(|i| ca.segments.labels[*i] == bar).collect();
        px.iter()
            .map(|i| {
                let b = bend((i % w) as f64 + 0.5);
                f64::from((v.fw[*i][0] - b[0]).hypot(v.fw[*i][1] - b[1]))
            })
            .sum::<f64>()
            / px.len() as f64
    };
    let (before, after) = (err(&f), err(&g));
    println!("soft: mean error {before:.3} -> {after:.3} px");
    assert!(after < 0.5 * before && after < 1.0, "mean error {before} → {after} px");
    assert!(g.fw[110 * w + 280][1] > 12.0, "the tip still bends: {:?}", g.fw[110 * w + 280]);
}

/// In front: a cel passing in front of a pole that the auto result smears behind it (the cel's
/// flow is unconfident, so the pole wins the splat) is fixed by In front on the cel: the overlap
/// is the ground truth within 30 dB.
#[test]
fn in_front_puts_the_cel_over_the_pole() {
    let (w, h) = (320usize, 240usize);
    let pole = ([160.0, 120.0, 6.0, 200.0, 0.0], RED);
    let disk = |x: f64| ([x, 120.0, 25.0, 25.0, 0.0], BLUE);
    let (a, b, gt) = (
        cel_frame(w as u32, h as u32, BG, &[pole, disk(100.0)]),
        cel_frame(w as u32, h as u32, BG, &[pole, disk(220.0)]),
        cel_frame(w as u32, h as u32, BG, &[pole, disk(160.0)]),
    );
    let on = |i: usize, cx: f64| ((i % w) as f64 + 0.5 - cx).hypot((i / w) as f64 + 0.5 - 120.0) <= 25.0 * (1.0 + 2.0 / 25.0);
    let mut f = field(w, h, |i| if on(i, 100.0) { [120.0, 0.0] } else { [0.0; 2] }, |i| if on(i, 220.0) { [-120.0, 0.0] } else { [0.0; 2] });
    for i in 0..w * h {
        if on(i, 100.0) {
            f.conf[i] = 0.2;
        }
        if on(i, 220.0) {
            f.conf_bw[i] = 0.2;
        }
    }
    let (ca, cb) = (cel(&a, &CelOpts::default()), cel(&b, &CelOpts::default()));
    let (da, db) = (seg_at(&ca.segments, 100, 120), seg_at(&cb.segments, 220, 120));
    let opts = crate::synth::SynthOpts { hold_below: 0.0, ..crate::synth::SynthOpts::default() };
    let overlap: Vec<usize> = (0..w * h).filter(|i| on(*i, 160.0) && ((i % w) as f64 - 160.0).abs() < 5.0).collect();
    let psnr = |out: &Image| {
        let mse =
            overlap.iter().map(|i| (0..3).map(|c| f64::from(out.data[*i][c] - gt.data[*i][c]).powi(2)).sum::<f64>() / 3.0).sum::<f64>() / overlap.len() as f64;
        10.0 * (1.0 / mse.max(1e-12)).log10()
    };
    let auto = crate::synth::cel_synth(&a, &b, &f, 0.5, &opts);
    let fx = [PairFix { behaviour: Behaviour::InFront, region_a: &[da], region_b: &[db], hash: 6 }];
    let Some(z) = depth(&ca.segments, &cb.segments, &fx, 2.5) else { panic!("a depth override") };
    assert_eq!(apply(&f, &ca.segments, &cb.segments, &[], &fx, &FixOpts::default(), None).0, f, "no flow change");
    let fixed = crate::synth::cel_synth_z(&a, &b, &f, 0.5, &opts, None, Some(&z));
    let (before, after) = (psnr(&auto), psnr(&fixed));
    println!("in front: overlap {before:.1} -> {after:.1} dB");
    assert!(before < 20.0, "the auto result smears the cel behind the pole: {before} dB");
    assert!(after >= 30.0, "In front: {after} dB");
    // Behind on the pole does the same; no depth fix: the plain synthesis, bit for bit.
    let (pa, pb) = (seg_at(&ca.segments, 160, 30), seg_at(&cb.segments, 160, 30));
    let fx = [PairFix { behaviour: Behaviour::Behind, region_a: &[pa], region_b: &[pb], hash: 7 }];
    let Some(z) = depth(&ca.segments, &cb.segments, &fx, 2.5) else { panic!("a depth override") };
    assert!(psnr(&crate::synth::cel_synth_z(&a, &b, &f, 0.5, &opts, None, Some(&z))) >= 30.0, "Behind on the pole");
    assert_eq!(crate::synth::cel_synth_z(&a, &b, &f, 0.5, &opts, None, None), auto);
    assert!(depth(&ca.segments, &cb.segments, &[PairFix { behaviour: Behaviour::Rigid, ..fx[0] }], 2.5).is_none());
}

/// The behaviours round-trip by name and sort into flow / mask / depth.
#[test]
fn the_new_behaviours_have_names_and_kinds() {
    for (b, n) in [(Behaviour::Soft, "soft"), (Behaviour::InFront, "inFront"), (Behaviour::Behind, "behind")] {
        assert_eq!((b.name(), Behaviour::from_name(n)), (n, Some(b)));
    }
    assert!(Behaviour::Soft.changes_flow() && !Behaviour::InFront.changes_flow() && Behaviour::Behind.is_depth() && !Behaviour::Behind.is_mask());
}

/// Regression (found by the fix scenarios): a cel whose flow is dragged to a coherent but
/// wrong motion (8 px where its match moved 40 px) fitted that motion; Rigid, Affine and Soft now
/// take the segment match's motion when it lands more of the cel in its match.
#[test]
fn rigid_follows_the_match_over_a_dragged_flow() {
    let (w, h) = (320usize, 240usize);
    let a = cel_frame(w as u32, h as u32, BG, &[([120.0, 120.0, 30.0, 30.0, 0.0], BLUE)]);
    let b = cel_frame(w as u32, h as u32, BG, &[([160.0, 120.0, 30.0, 30.0, 0.0], BLUE)]);
    let (ca, cb) = (cel(&a, &CelOpts::default()), cel(&b, &CelOpts::default()));
    let (pa, pb) = (seg_at(&ca.segments, 120, 120), seg_at(&cb.segments, 160, 120));
    let f = field(w, h, |i| if ca.segments.labels[i] == pa { [8.0, 0.0] } else { [0.0; 2] }, |_| [0.0; 2]);
    let pairs = match_segments(&ca.segments, &cb.segments, None, &MatchOpts::on());
    assert!(pairs.iter().any(|p| (p.a, p.b) == (pa, pb)), "matched");
    for b in [Behaviour::Rigid, Behaviour::Affine, Behaviour::Soft] {
        let fx = [PairFix { behaviour: b, region_a: &[pa], region_b: &[pb], hash: 8 }];
        let (g, _) = apply(&f, &ca.segments, &cb.segments, &pairs, &fx, &FixOpts::default(), None);
        let v = g.fw[120 * w + 120];
        assert!((v[0] - 40.0).abs() < 1.5 && v[1].abs() < 1.5, "{b:?}: {v:?}");
    }
}

/// Regression (found by the fix scenarios): Exclude re-solved the region's own outline with
/// its neighbours (the outline stayed behind, a ghost stroke); the outline now moves with it.
#[test]
fn exclude_keeps_the_outline_with_its_region() {
    let (ca, cb, f, [w, _]) = post_scene();
    let (cel_a, cel_b) = (seg_at(&ca.segments, 150, 70), seg_at(&cb.segments, 250, 70));
    let fx = [PairFix { behaviour: Behaviour::Exclude, region_a: &[cel_a], region_b: &[cel_b], hash: 3 }];
    let (g, _) = apply(&f, &ca.segments, &cb.segments, &[], &fx, &FixOpts::default(), None);
    // Row 70 crosses the cel's outline on the left (x ≈ 114).
    let line: Vec<usize> = (100..130).filter(|x| ca.segments.labels[70 * w + x] == LINE).collect();
    assert!(!line.is_empty());
    for x in line {
        let (a, b) = (f.fw[70 * w + x][0], g.fw[70 * w + x][0]);
        assert!((b - a).abs() < 1e-3 || b > 50.0, "outline pixel {x}: {a} → {b}");
    }
}

/// Regression: a flow fix that couldn't move its region (Rigid on the post, which
/// has no match in B and no confident flow) was vouched for anyway (`FixOpts::trust`) whenever
/// another fix on the pair applied: its unfixed pixels got confidence 0.9, so Hold Below
/// Confidence no longer held them back. They now keep their own.
#[test]
fn a_fix_that_moved_nothing_is_not_trusted() {
    let (ca, cb, mut f, [w, _]) = post_scene();
    let (cel_a, cel_b) = (seg_at(&ca.segments, 150, 70), seg_at(&cb.segments, 250, 70));
    let post_a = seg_at(&ca.segments, 200, 120);
    for (c, l) in f.conf.iter_mut().zip(&ca.segments.labels) {
        if *l == post_a {
            *c = 0.2;
        }
    }
    let pairs = match_segments(&ca.segments, &cb.segments, None, &MatchOpts::on());
    let fx = [
        PairFix { behaviour: Behaviour::Exclude, region_a: &[cel_a], region_b: &[cel_b], hash: 3 },
        PairFix { behaviour: Behaviour::Rigid, region_a: &[post_a], region_b: &[], hash: 5 },
    ];
    let (g, done) = apply(&f, &ca.segments, &cb.segments, &pairs, &fx, &FixOpts::default(), None);
    assert_eq!(done.iter().map(|d| d.index).collect::<Vec<_>>(), vec![0], "only Exclude applied: {done:?}");
    assert_eq!(g.conf[120 * w + 200], 0.2, "the post isn't vouched for");
}

// ---------------------------------------------------------------- the viewer tool

const SKIN: [f32; 3] = [0.95, 0.75, 0.6];
const SHIRT: [f32; 3] = [0.3, 0.7, 0.35];
const PANTS: [f32; 3] = [0.35, 0.3, 0.6];

/// A character of five cels (two arms, a body, legs, a head; each drawn over the last with its
/// outline) at `(x, y)` on the flat background.
fn character(x: f64, y: f64) -> Image {
    cel_frame(
        320,
        240,
        BG,
        &[
            ([x - 42.0, y + 10.0, 12.0, 34.0, 25.0], SKIN),
            ([x + 42.0, y + 10.0, 12.0, 34.0, -25.0], SKIN),
            ([x, y + 62.0, 26.0, 26.0, 0.0], PANTS),
            ([x, y + 10.0, 34.0, 44.0, 0.0], SHIRT),
            ([x, y - 50.0, 24.0, 22.0, 0.0], RED),
        ],
    )
}

/// Grow from the head of a character that moved 10 px right and 4 px down over a still background:
/// the whole character (its five cels), not the background.
#[test]
fn grow_takes_the_whole_character_but_not_the_background() {
    let (ca, cb) = (cel(&character(150.0, 110.0), &CelOpts::default()), cel(&character(160.0, 114.0), &CelOpts::default()));
    let s = &ca.segments;
    let pairs = match_segments(s, &cb.segments, None, &MatchOpts::on());
    let (head, body, legs) = (seg_at(s, 150, 60), seg_at(s, 150, 120), seg_at(s, 150, 180));
    let (left, right) = (seg_at(s, 108, 125), seg_at(s, 192, 125));
    let bg = seg_at(s, 10, 10);
    let all: BTreeSet<u32> = [head, body, legs, left, right].into_iter().collect();
    assert_eq!(all.len(), 5, "five cels: {all:?}");
    assert!(!all.contains(&bg) && !all.contains(&LINE));
    let grown = grow(s, &cb.segments, &pairs, &[head]);
    assert!(all.iter().all(|c| grown.contains(c)), "the whole character: {grown:?} of {all:?}");
    assert!(!grown.contains(&bg), "not the background: {grown:?}");
    // Grow from the background stays on it (the character moves its own way).
    assert!(!grow(s, &cb.segments, &pairs, &[bg]).iter().any(|c| all.contains(c)));
    assert!(grow(s, &cb.segments, &pairs, &[]).is_empty());
    // A region nothing matched grows by nothing.
    assert_eq!(grow(s, &cb.segments, &[], &[head]), vec![head]);
}

/// A match override makes the region's match the segment clicked in the next drawing: two
/// same-coloured cels that trade places; the override sends the left one's region to the cel the
/// user named, both ways, and is ignored on other pairs.
#[test]
fn a_match_override_makes_the_region_match_the_clicked_segment() {
    let a = cel_frame(320, 240, BG, &[([100.0, 120.0, 30.0, 25.0, 0.0], BLUE), ([220.0, 120.0, 30.0, 25.0, 0.0], BLUE)]);
    let b = cel_frame(320, 240, BG, &[([106.0, 120.0, 30.0, 25.0, 0.0], BLUE), ([226.0, 120.0, 30.0, 25.0, 0.0], BLUE)]);
    let (ca, cb) = (cel(&a, &CelOpts::default()), cel(&b, &CelOpts::default()));
    let mo = MatchOpts::on();
    let pairs = match_segments(&ca.segments, &cb.segments, None, &mo);
    let (left_a, left_b, right_b) = (seg_at(&ca.segments, 100, 120), seg_at(&cb.segments, 106, 120), seg_at(&cb.segments, 226, 120));
    assert_eq!(carry(&ca.segments, &cb.segments, &pairs, mo.gate, &[left_a]).region, vec![left_b], "the matching's own answer");
    // Source pixels at twice the cels' size (scale 0.5).
    let o = [MatchOverride { drawing: 3, a: [200.0, 240.0], b: [452.0, 240.0] }];
    let fixed = with_overrides(&ca.segments, &cb.segments, &pairs, &o, 3, 4, [0.5, 0.5]);
    let carried = carry(&ca.segments, &cb.segments, &fixed, mo.gate, &[left_a]);
    assert_eq!(carried.region, vec![right_b], "the override's segment");
    assert!(carried.confidence >= MIN_CONFIDENCE && carried.area_share >= MIN_AREA_SHARE, "{carried:?}");
    assert_eq!(fixed.iter().filter(|p| p.b == right_b).count(), 1, "the clicked segment has one match");
    // Backward (drawing 4 to 3): the override read the other way.
    let back_pairs = match_segments(&cb.segments, &ca.segments, None, &mo);
    let back = with_overrides(&cb.segments, &ca.segments, &back_pairs, &o, 4, 3, [0.5, 0.5]);
    assert_eq!(carry(&cb.segments, &ca.segments, &back, mo.gate, &[right_b]).region, vec![left_a]);
    // Another pair: untouched.
    assert_eq!(with_overrides(&ca.segments, &cb.segments, &pairs, &o, 5, 6, [0.5, 0.5]), pairs);
}

/// Match overrides round-trip as `matchOverrides`, move both hashes, and a fix without any keeps
/// the hashes it had in earlier versions.
#[test]
fn match_overrides_round_trip_and_key_the_fix() {
    let a = fix(Behaviour::Rigid, &[[10.0, 20.0]]);
    let mut o = a.clone();
    o.match_overrides.push(MatchOverride { drawing: 0, a: [10.0, 20.0], b: [30.0, 20.0] });
    let json = Fixes { version: FIXES_FORMAT, list: vec![o.clone()] }.to_json();
    assert!(json.contains("\"matchOverrides\":[{\"drawing\":0"), "{json}");
    assert_eq!(Fixes::parse(&json).map(|f| f.list), Ok(vec![o.clone()]));
    assert!(!Fixes { version: FIXES_FORMAT, list: vec![a.clone()] }.to_json().contains("matchOverrides"));
    assert_ne!(a.hash(), o.hash());
    assert_ne!(a.region_hash(), o.region_hash());
    // The earlier hashes of a plain fix (FNV of the same fields): unchanged.
    let mut h = Fnv::new();
    h.str("ec.flow.fix.region");
    h.u64(0);
    h.u64(1);
    for v in [10.0f32, 20.0] {
        h.f32(v);
    }
    h.u64(1);
    h.u64(0);
    assert_eq!(a.region_hash(), h.0);
}

/// Two pins on a Rigid region rotate it as the ground truth, whatever the flow said;
/// the same pins on Follow camera are ignored.
#[test]
fn two_pins_on_a_rigid_region_rotate_it_as_the_ground_truth() {
    let (w, h) = (320usize, 240usize);
    let a = cel_frame(w as u32, h as u32, BG, &[([150.0, 120.0, 40.0, 30.0, 0.0], BLUE)]);
    let b = cel_frame(w as u32, h as u32, BG, &[([150.0, 120.0, 40.0, 30.0, 10.0], BLUE)]);
    let (ca, cb) = (cel(&a, &CelOpts::default()), cel(&b, &CelOpts::default()));
    let (pa, pb) = (seg_at(&ca.segments, 150, 120), seg_at(&cb.segments, 150, 120));
    // The flow says it stands still.
    let f = field(w, h, |_| [0.0; 2], |_| [0.0; 2]);
    let pairs = match_segments(&ca.segments, &cb.segments, None, &MatchOpts::on());
    let ang = 10f64.to_radians();
    let gt = |p: [f64; 2]| {
        let d = [p[0] - 150.0, p[1] - 120.0];
        [150.0 + d[0] * ang.cos() - d[1] * ang.sin(), 120.0 + d[0] * ang.sin() + d[1] * ang.cos()]
    };
    let pins = vec![vec![PinPx { a: [120.0, 110.0], b: gt([120.0, 110.0]) }, PinPx { a: [180.0, 130.0], b: gt([180.0, 130.0]) }]];
    let fx = [PairFix { behaviour: Behaviour::Rigid, region_a: &[pa], region_b: &[pb], hash: 3 }];
    let (g, done) = apply_pinned(&f, &ca.segments, &cb.segments, &pairs, &fx, &pins, &FixOpts::default(), None);
    assert!(done.first().and_then(|d| d.model).is_some(), "{done:?}");
    let inside: Vec<usize> = (0..w * h).filter(|i| ca.segments.labels[*i] == pa).collect();
    let worst = inside
        .iter()
        .map(|i| {
            let p = [(i % w) as f64 + 0.5, (i / w) as f64 + 0.5];
            let q = gt(p);
            (f64::from(g.fw[*i][0]) - (q[0] - p[0])).hypot(f64::from(g.fw[*i][1]) - (q[1] - p[1]))
        })
        .fold(0.0f64, f64::max);
    assert!(worst < 0.05, "rotated as the ground truth: worst {worst} px off");
    // Follow camera ignores them (the flow's own camera: standing still).
    let fx = [PairFix { behaviour: Behaviour::FollowCamera, ..fx[0] }];
    let (g, _) = apply_pinned(&f, &ca.segments, &cb.segments, &pairs, &fx, &pins, &FixOpts::default(), None);
    assert!(inside.iter().all(|i| g.fw[*i] == [0.0, 0.0]));
}

/// A pin-only fix (no region on the pair) corrects the flow around its pin, both
/// directions, and leaves the rest bit for bit.
#[test]
fn a_pin_only_fix_corrects_the_flow_around_its_pin() {
    let (w, h) = (320usize, 240usize);
    let img = cel_frame(w as u32, h as u32, BG, &[([150.0, 120.0, 40.0, 30.0, 0.0], BLUE)]);
    let c = cel(&img, &CelOpts::default());
    let f = field(w, h, |_| [2.0, 0.0], |_| [-2.0, 0.0]);
    let fx = [PairFix { behaviour: Behaviour::Soft, region_a: &[], region_b: &[], hash: 4 }];
    let pins = vec![vec![PinPx { a: [60.5, 60.5], b: [70.5, 64.5] }]];
    let (g, done) = apply_pinned(&f, &c.segments, &c.segments, &[], &fx, &pins, &FixOpts::default(), None);
    assert_eq!(done.len(), 1);
    let i = 60 * w + 60;
    assert!((g.fw[i][0] - 10.0).abs() < 1e-3 && (g.fw[i][1] - 4.0).abs() < 1e-3, "{:?}", g.fw[i]);
    let j = 64 * w + 70;
    assert!((g.bw[j][0] + 10.0).abs() < 0.05 && (g.bw[j][1] + 4.0).abs() < 0.05, "backward: {:?}", g.bw[j]);
    assert!(g.conf[i] >= FixOpts::default().trust, "vouched for");
    assert_eq!(g.fw[230 * w + 310], f.fw[230 * w + 310], "far away: untouched");
    let (none, done) = apply_pinned(&f, &c.segments, &c.segments, &[], &fx, &[], &FixOpts::default(), None);
    assert!(done.is_empty() && none.fw == f.fw, "no pins, no region: nothing");
}

/// The loose outline is part of the fix and keys it; a fix without one keeps its keys.
#[test]
fn the_outline_round_trips_and_keys_the_fix() {
    let a = fix(Behaviour::Rigid, &[[10.0, 20.0]]);
    let mut o = a.clone();
    o.outline = Some(vec![[1.0, 2.0], [30.0, 2.0], [15.0, 40.0]]);
    let json = Fixes { version: FIXES_FORMAT, list: vec![o.clone()] }.to_json();
    assert!(json.contains("\"outline\":[[1.0,2.0]"), "{json}");
    assert_eq!(Fixes::parse(&json).map(|f| f.list), Ok(vec![o.clone()]));
    assert!(!Fixes { version: FIXES_FORMAT, list: vec![a.clone()] }.to_json().contains("outline"));
    assert_ne!(a.hash(), o.hash());
    assert_ne!(a.region_hash(), o.region_hash());
}
