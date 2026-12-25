//! Warp Fix through the flow library: stored fixes, resolution over a shot, the
//! fixed fields' keys and the masks.

use std::sync::Arc;

use effectcraft_flow::FlowField;

use super::*;
use crate::Image;
use crate::flow_lib::PairId;

/// A shot of `n` drawings: a blue cel moving 12 px a drawing from x 40 (`source`: a fresh id per
/// test).
struct Frames {
    source: u64,
    imgs: Vec<Arc<Image>>,
}

impl PairFrames for Frames {
    fn pair(&self, a: i64, b: i64) -> (PairId, Option<(u32, u32)>) {
        (PairId { source: self.source, a: a as u64, b: b as u64, disk: false }, Some((320, 240)))
    }
    fn pixels(&self, k: i64) -> Option<Arc<Image>> {
        self.imgs.get(usize::try_from(k).ok()?).cloned()
    }
}

fn x_of(k: i64) -> f64 {
    40.0 + 12.0 * k as f64
}

/// A flat cel: background, an ellipse at `c` with a dark outline, and a still red post at x 280.
fn cel_at(c: [f64; 2]) -> Image {
    let (w, h) = (320u32, 240u32);
    let mut img = Image::filled(w, h, [0.9, 0.85, 0.6, 1.0]);
    for y in 0..h {
        for x in 0..w {
            let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
            let d = ((px - c[0]) / 30.0).hypot((py - c[1]) / 24.0);
            let post = ((px - 290.0) / 6.0).hypot((py - 120.0) / 80.0);
            let paint = |d: f64, col: [f32; 3]| if d > 1.0 { [0.08, 0.08, 0.09] } else { col };
            if d <= 1.07 {
                let p = paint(d, [0.2, 0.35, 0.85]);
                img.set(x, y, [p[0], p[1], p[2], 1.0]);
            } else if post <= 1.3 {
                let p = paint(post, [0.85, 0.25, 0.2]);
                img.set(x, y, [p[0], p[1], p[2], 1.0]);
            }
        }
    }
    img
}

fn frames(source: u64, n: i64) -> Frames {
    Frames { source, imgs: (0..n).map(|k| Arc::new(cel_at([x_of(k), 120.0]))).collect() }
}

fn set(list: Vec<Fix>) -> Set {
    Set { fixes: Fixes { list, ..Fixes::default() }, key: String::new() }
}

fn on_cel(id: u32, drawing: i64, behaviour: Behaviour, range: Option<(i64, i64)>) -> Fix {
    Fix {
        id,
        seed_drawing: drawing,
        seeds: vec![Seed { point: [x_of(drawing) as f32, 120.0], add: true }],
        behaviour,
        range,
        pins: vec![],
        match_overrides: vec![],
        outline: None,
    }
}

/// A field where the cel's pixels wobble around its 12 px move (A's grid) and everything else
/// stands still.
fn wobbly(src: &Frames, a: i64) -> Arc<PairFlow> {
    let (w, h) = (320usize, 240usize);
    let mut f = FlowField::zero(w, h);
    let cx = x_of(a);
    let inside = |i: usize, cx: f64| ((i % w) as f64 + 0.5 - cx).hypot(((i / w) as f64 + 0.5 - 120.0) * 30.0 / 24.0) < 30.0;
    f.fw = (0..w * h).map(|i| if inside(i, cx) { [12.0 + 3.0 * ((i % w) as f32 * 0.4).sin(), 2.0 * ((i / w) as f32 * 0.3).cos()] } else { [0.0; 2] }).collect();
    f.bw = (0..w * h).map(|i| if inside(i, cx + 12.0) { [-12.0, 0.0] } else { [0.0; 2] }).collect();
    let _ = src;
    Arc::new(PairFlow { field: f, dissimilarity: 0.05 })
}

#[test]
fn stored_fixes_are_read_from_the_parameters() {
    let mut pr = Params::default();
    assert_eq!(stored(&pr), Stored::None);
    pr.values.insert(FIXES.into(), Value::Str(set(vec![on_cel(1, 0, Behaviour::Rigid, None)]).fixes.to_json()));
    pr.values.insert(FIXES_KEY.into(), Value::Str(key_for(42)));
    let Stored::Fixes(s) = stored(&pr) else { panic!("fixes") };
    assert_eq!(s.fixes.list.len(), 1);
    assert!(s.made_for(Some(42)) && s.made_for(None) && !s.made_for(Some(43)), "made for its own source only");
    pr.values.insert(FIXES.into(), Value::Str(r#"{"version":9,"list":[]}"#.into()));
    assert!(matches!(stored(&pr), Stored::Unreadable(_)));
    assert!(from_params(&pr).is_none());
    pr.values.insert(FIXES.into(), Value::Str(r#"{"version":1,"list":[]}"#.into()));
    assert_eq!(stored(&pr), Stored::None, "an empty list is no fixes");
}

#[test]
fn the_source_key_is_hex() {
    assert_eq!(key_for(0xab), "00000000000000ab");
}

/// A fix seeded on drawing 12, trimmed to 10..14: only pairs 10-14 are solved (four of them),
/// every other pair keeps its own field (the same `Arc`, nothing solved); asking again hits the
/// cache; a draft never solves.
#[test]
fn a_fix_resolves_only_its_own_pairs() {
    // The flow library is process-wide: its tests' turn (it starts empty).
    let _t = crate::flow_lib::tests::turn();
    let src = frames(0x1320_0001, 20);
    let shot = Shot::of(&DrawingsState::EveryFrame, 20);
    let s = set(vec![on_cel(1, 12, Behaviour::Rigid, Some((10, 14)))]);
    let r = resolve(&src, &shot, &s.fixes.list[0]);
    assert_eq!(r.covered(), vec![(10, 11), (11, 12), (12, 13), (13, 14)], "{:?}", r.regions);
    let before = solved();
    let mut changed = vec![];
    for a in 0..19 {
        let base = wobbly(&src, a);
        let got = fixed_flow(&src, &shot, &s, a, a + 1, base.clone(), false);
        if !Arc::ptr_eq(&got, &base) {
            changed.push(a);
            let i = 120 * 320 + x_of(a) as usize;
            assert!((got.field.fw[i][0] - 12.0).abs() < 0.5 && got.field.fw[i][1].abs() < 0.5, "pair {a}: rigid {:?}", got.field.fw[i]);
        }
    }
    assert_eq!(changed, vec![10, 11, 12, 13]);
    assert_eq!(solved() - before, 4, "four pairs solved");
    // Again: every fixed field from the cache.
    for a in 10..14 {
        let base = wobbly(&src, a);
        assert!(!Arc::ptr_eq(&fixed_flow(&src, &shot, &s, a, a + 1, base.clone(), false), &base));
    }
    assert_eq!(solved() - before, 4, "nothing solved twice");
    // A draft with another fix: the pair's own field, nothing solved.
    let other = set(vec![on_cel(1, 12, Behaviour::Affine, Some((10, 14)))]);
    let base = wobbly(&src, 11);
    assert!(Arc::ptr_eq(&fixed_flow(&src, &shot, &other, 11, 12, base.clone(), true), &base));
    assert_eq!(solved() - before, 4);
}

/// Hold changes no flow: no pair is solved, every field is the pair's own; its mask covers the
/// cel in both drawings and [`apply_masks`] shows the nearer drawing there.
#[test]
fn hold_doesnt_recompute_flow() {
    let _t = crate::flow_lib::tests::turn();
    let src = frames(0x1320_0002, 8);
    let shot = Shot::of(&DrawingsState::EveryFrame, 8);
    let s = set(vec![on_cel(1, 3, Behaviour::Hold, None)]);
    let before = solved();
    for a in 0..7 {
        let base = wobbly(&src, a);
        assert!(Arc::ptr_eq(&fixed_flow(&src, &shot, &s, a, a + 1, base.clone(), false), &base));
    }
    assert_eq!(solved(), before, "Hold solves nothing");
    let m = masks(&src, &shot, &s, 3, 4);
    assert_eq!(m.len(), 1);
    let (w, h) = (320.0, 240.0);
    assert!(m[0].1.at(x_of(3) / w, 120.0 / h) > 0.99 && m[0].1.at(x_of(4) / w, 120.0 / h) > 0.99);
    assert!(m[0].1.at(290.0 / w, 120.0 / h) < 0.01, "the post isn't held");
    let buf = |img: Image| Buf { img, offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 };
    let (out, near, fade) = (buf(Image::filled(320, 240, [1.0; 4])), buf((*src.imgs[3]).clone()), buf(Image::filled(320, 240, [0.0; 4])));
    let got = apply_masks(out, &m, &near, &fade);
    let i = 120 * 320 + x_of(3) as usize;
    assert_eq!(got.img.data[i], near.img.data[i], "the held region is the nearer drawing");
    assert_eq!(got.img.data[120 * 320 + 200], [1.0; 4], "outside it the in-between stays");
}

/// Resolution is memoised: a second ask computes nothing; another shot (a re-analysis) resolves
/// again to the same subject.
#[test]
fn resolution_is_memoised_by_the_shot() {
    let src = frames(0x1320_0003, 10);
    let f = on_cel(1, 4, Behaviour::Rigid, None);
    let every = Shot::of(&DrawingsState::EveryFrame, 10);
    let n = resolved();
    let a = resolve(&src, &every, &f);
    let b = resolve(&src, &every, &f);
    assert!(Arc::ptr_eq(&a, &b) && resolved() == n + 1);
    let twos = Shot { drawings: vec![0, 2, 4, 6, 8], cuts: vec![6] };
    let c = resolve(&src, &twos, &f);
    assert_eq!(resolved(), n + 2);
    assert_eq!(c.covered(), vec![(0, 2), (2, 4)], "the cut at 6 stops it");
    assert_eq!(c.region(4), a.region(4), "the same subject");
}

/// The speed bench (item 8; ignored: `cargo test -p effectcraft-effects --profile gate --lib
/// flow_retime_fix_bench -- --ignored --nocapture`): solving one fixed 1080p pair per behaviour
/// (cels cached, the base field given: what a fix's re-solve costs on top of the cached flow),
/// interleaved with the unfixed path (the base field handed back), 5 rounds, the median.
#[test]
#[ignore = "bench: prints timings, run with --ignored --nocapture"]
fn flow_retime_fix_bench() {
    let _t = crate::flow_lib::tests::turn();
    let (w, h) = (1920u32, 1080u32);
    let big = |c: [f64; 2]| {
        let mut img = Image::filled(w, h, [0.9, 0.85, 0.6, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let d = ((px - c[0]) / 180.0).hypot((py - c[1]) / 140.0);
                let post = ((px - 1500.0) / 30.0).hypot((py - 540.0) / 400.0);
                let paint = |d: f64, col: [f32; 3]| if d > 1.0 { [0.08, 0.08, 0.09] } else { col };
                if d <= 1.02 {
                    let p = paint(d, [0.2, 0.35, 0.85]);
                    img.set(x, y, [p[0], p[1], p[2], 1.0]);
                } else if post <= 1.08 {
                    let p = paint(post, [0.85, 0.25, 0.2]);
                    img.set(x, y, [p[0], p[1], p[2], 1.0]);
                }
            }
        }
        Arc::new(img)
    };
    struct Big(Vec<Arc<Image>>);
    impl PairFrames for Big {
        fn pair(&self, a: i64, b: i64) -> (PairId, Option<(u32, u32)>) {
            (PairId { source: 0x1320_b0b0, a: a as u64, b: b as u64, disk: false }, Some((1920, 1080)))
        }
        fn pixels(&self, k: i64) -> Option<Arc<Image>> {
            self.0.get(usize::try_from(k).ok()?).cloned()
        }
    }
    let src = Big(vec![big([700.0, 540.0]), big([780.0, 540.0])]);
    let shot = Shot::of(&DrawingsState::EveryFrame, 2);
    let mut f = FlowField::zero(1920, 1080);
    let inside = |i: usize, cx: f64| ((i % 1920) as f64 + 0.5 - cx).hypot(((i / 1920) as f64 + 0.5 - 540.0) * 180.0 / 140.0) < 190.0;
    f.fw = (0..1920 * 1080).map(|i| if inside(i, 700.0) { [80.0 + 2.0 * ((i % 1920) as f32 * 0.05).sin(), 0.0] } else { [0.0; 2] }).collect();
    f.bw = (0..1920 * 1080).map(|i| if inside(i, 780.0) { [-80.0, 0.0] } else { [0.0; 2] }).collect();
    let base = Arc::new(PairFlow { field: f, dissimilarity: 0.05 });
    let seed = |b: Behaviour| {
        set(vec![Fix {
            id: 1,
            seed_drawing: 0,
            seeds: vec![Seed { point: [700.0, 540.0], add: true }],
            behaviour: b,
            range: None,
            pins: vec![],
            match_overrides: vec![],
            outline: None,
        }])
    };
    let _ = crate::flow_cels::cel(&src, 0, &CelOpts::default());
    let _ = crate::flow_cels::cel(&src, 1, &CelOpts::default());
    for b in [Behaviour::FollowCamera, Behaviour::Rigid, Behaviour::Affine, Behaviour::Exclude, Behaviour::Soft, Behaviour::Hold] {
        let s = seed(b);
        let (mut fixed, mut plain) = (vec![], vec![]);
        for _ in 0..5 {
            crate::flow_lib::purge();
            let t = std::time::Instant::now();
            let got = fixed_flow(&src, &shot, &s, 0, 1, base.clone(), false);
            fixed.push(t.elapsed().as_secs_f64() * 1000.0);
            assert!(b.is_mask() == Arc::ptr_eq(&got, &base));
            let t = std::time::Instant::now();
            let _ = fixed_flow(&src, &shot, &set(vec![]), 0, 1, base.clone(), false);
            plain.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        println!("flow_retime_fix_bench {:<13} fixed {:>8.1} ms, unfixed {:>6.2} ms (median of 5)", b.name(), med(&mut fixed), med(&mut plain));
    }
}

/// A pin-only fix (no seeds) covers its pin's pair and nothing else: that pair's
/// field lands the pin's point where it was pinned, every other pair keeps its own field.
#[test]
fn a_pin_only_fix_covers_its_pair() {
    let _t = crate::flow_lib::tests::turn();
    let src = frames(0x1340_0001, 10);
    let shot = Shot::of(&DrawingsState::EveryFrame, 10);
    let pin = Pin { drawing: 5, point: [200.5, 60.5], to: [208.5, 66.5] };
    let f = Fix { seeds: vec![], pins: vec![pin], behaviour: Behaviour::Soft, ..on_cel(1, 5, Behaviour::Soft, None) };
    let s = set(vec![f.clone()]);
    let mut changed = vec![];
    for a in 0..9 {
        let base = wobbly(&src, a);
        let got = fixed_flow(&src, &shot, &s, a, a + 1, base.clone(), false);
        if !Arc::ptr_eq(&got, &base) {
            changed.push(a);
            let v = got.field.fw[60 * 320 + 200];
            assert!((v[0] - 8.0).abs() < 1e-2 && (v[1] - 6.0).abs() < 1e-2, "{v:?}");
        }
    }
    assert_eq!(changed, vec![5]);
    assert!(pins_cover(&f, &shot, 6, 5) && !pins_cover(&f, &shot, 4, 5));
    assert!(steers(&src, &shot, &s, 5, 6), "a flow fix covers it");
    // With seeds the pins go to the region's fit, not the pair's coverage.
    assert!(!pins_cover(&Fix { pins: vec![pin], ..on_cel(2, 5, Behaviour::Rigid, None) }, &shot, 5, 6));
}

/// A loose outline around the cel picks its segment (as a click on it does) and
/// covers the pairs a click does; its outline's lines are no free part (they are within 6 px of
/// the background: its border wins).
#[test]
fn a_loose_outline_picks_the_cel_and_covers_its_drawing() {
    let src = frames(0x1340_0002, 10);
    let shot = Shot::of(&DrawingsState::EveryFrame, 10);
    let c = [x_of(4), 120.0];
    let poly: Vec<[f32; 2]> = (0..40)
        .map(|k| {
            let t = f64::from(k) / 40.0 * std::f64::consts::TAU;
            let r = 1.0 + 0.12 * (3.0 * t).sin();
            [(c[0] + 38.0 * r * t.cos()) as f32, (c[1] + 31.0 * r * t.sin()) as f32]
        })
        .collect();
    let lasso = Fix { seeds: vec![], outline: Some(poly), ..on_cel(1, 4, Behaviour::Rigid, None) };
    let r = resolve(&src, &shot, &lasso);
    let clicked = resolve(&src, &shot, &on_cel(1, 4, Behaviour::Rigid, None));
    assert_eq!(r.region(4), clicked.region(4), "the same cel");
    assert_eq!(r.outline_on, None, "no free part");
    assert_eq!(r.covered(), clicked.covered());
    assert!(r.covered().contains(&(4, 5)));
}

/// The free part is labelled on the drawing the stroke was drawn on, and the stroke
/// moved by the flow on the other one; a fix without a free part labels nothing.
#[test]
fn a_free_part_is_labelled_and_follows_the_flow() {
    let (w, h) = (60usize, 40usize);
    let seg = Segments { w, h, labels: vec![LINE; w * h], segments: vec![] };
    let mut field = FlowField::zero(w, h);
    field.fw = vec![[5.0, 0.0]; w * h];
    let poly = vec![[10.0f32, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]];
    let f = Fix { seeds: vec![], outline: Some(poly), ..on_cel(1, 0, Behaviour::Rigid, None) };
    let r = Arc::new(Resolved { regions: vec![(0, vec![]), (1, vec![])], outline_on: Some(0) });
    let fixes = vec![(f, r)];
    let Some(l) = labelled(&fixes, &seg, &seg, 0, 1, Some([1.0, 1.0]), Some(&field)) else { panic!("a free part") };
    let (ra, rb) = &l.regions[0];
    assert_eq!((ra.len(), rb.len()), (1, 1));
    let id = ra[0];
    assert_ne!(id, LINE);
    assert_eq!(l.sa.labels[15 * w + 12], id);
    assert_eq!(l.sa.labels[15 * w + 22], LINE);
    assert_eq!(l.sb.labels[15 * w + 22], id, "moved 5 px right in B");
    assert_eq!(l.sb.labels[15 * w + 12], LINE);
    let plain = vec![(on_cel(1, 0, Behaviour::Rigid, None), Arc::new(Resolved::default()))];
    assert!(labelled(&plain, &seg, &seg, 0, 1, Some([1.0, 1.0]), Some(&field)).is_none());
}

/// A loose outline with a free part covers the pairs of its drawing, not across a
/// cut nor past the range, what propagation found kept.
#[test]
fn a_free_part_covers_the_pairs_of_its_drawing() {
    let shot = Shot { drawings: vec![0, 2, 4, 6], cuts: vec![6] };
    assert_eq!(with_stroke_pairs(vec![], &shot, 2, None), vec![(0, vec![]), (2, vec![]), (4, vec![])]);
    assert_eq!(with_stroke_pairs(vec![], &shot, 4, None), vec![(2, vec![]), (4, vec![])], "the cut at 6");
    assert_eq!(with_stroke_pairs(vec![(2, vec![5]), (4, vec![5])], &shot, 2, Some((2, 6))), vec![(2, vec![5]), (4, vec![5])], "the range, the regions kept");
    assert_eq!(with_stroke_pairs(vec![], &shot, 3, None), vec![], "not a drawing of the shot");
}
