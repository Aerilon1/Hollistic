//! The warp records and Auto Rigidity through the flow library.

use std::sync::Arc;

use super::*;
use crate::Image;
use crate::flow_lib::PairId;

/// Two drawings: 0 and 1 (a cel at x 90 and at x 210), `source` a fresh id per test.
struct Frames {
    source: u64,
    imgs: [Arc<Image>; 2],
}

impl PairFrames for Frames {
    fn pair(&self, a: i64, b: i64) -> (PairId, Option<(u32, u32)>) {
        (PairId { source: self.source, a: a as u64, b: b as u64, disk: false }, Some((320, 240)))
    }
    fn pixels(&self, k: i64) -> Option<Arc<Image>> {
        self.imgs.get(usize::try_from(k).ok()?).cloned()
    }
}

/// A flat cel: background, an ellipse of `rx × ry` at `c` with a 2 px dark outline.
fn cel_at(c: [f64; 2]) -> Image {
    let (w, h) = (320u32, 240u32);
    let mut img = Image::filled(w, h, [0.9, 0.85, 0.6, 1.0]);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = ((x as f64 + 0.5 - c[0]) / 50.0, (y as f64 + 0.5 - c[1]) / 40.0);
            let d = u.hypot(v);
            if d <= 1.05 {
                let p = if d > 1.0 { [0.08, 0.08, 0.09] } else { [0.2, 0.35, 0.85] };
                img.set(x, y, [p[0], p[1], p[2], 1.0]);
            }
        }
    }
    img
}

fn frames(source: u64) -> Frames {
    Frames { source, imgs: [Arc::new(cel_at([90.0, 120.0])), Arc::new(cel_at([210.0, 120.0]))] }
}

/// The pair's field: the cel's top quarter jumps 120 px with it, the rest stays (a tear).
fn torn() -> Arc<PairFlow> {
    let (w, h) = (320usize, 240usize);
    let inside = |i: usize, cx: f64| ((i % w) as f64 + 0.5 - cx).hypot(((i / w) as f64 + 0.5 - 120.0) * 50.0 / 40.0) < 54.0;
    let tear = |y: f32| 120.0 * (1.0 - (y - 104.0) / 8.0).clamp(0.0, 1.0);
    let mut f = FlowField::zero(w, h);
    f.fw = (0..w * h).map(|i| if inside(i, 90.0) { [tear((i / w) as f32 + 0.5), 0.0] } else { [0.0; 2] }).collect();
    f.bw = (0..w * h).map(|i| if inside(i, 210.0) { [-120.0, 0.0] } else { [0.0; 2] }).collect();
    Arc::new(PairFlow { field: f, dissimilarity: 0.1 })
}

/// A torn pair scores high, Auto Rigidity replaces the cel and the synthesis gets its field; the
/// second request computes nothing; a draft without records gets the pair's own field.
#[test]
fn a_torn_pair_is_scored_and_fixed_once() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let src = frames(0x1280_0001);
    let base = torn();
    assert!(cached(&src, 0, 1, &base, 50.0) == (None, None), "nothing measured yet");
    let d = analyse(&src, 0, 1, base.clone(), 50.0, true);
    assert!(Arc::ptr_eq(&d.flow, &base) && d.warp.is_none(), "a draft only looks up");
    let n = analysed();
    let r = analyse(&src, 0, 1, base.clone(), 50.0, false);
    assert_eq!(analysed(), n + 1);
    let warp = r.warp.clone().unwrap_or_else(|| panic!("no warp"));
    let rigid = r.rigid.clone().unwrap_or_else(|| panic!("no rigidity"));
    assert!(warp.score > 0.5 && !rigid.fixed.is_empty() && rigid.after <= 0.5 * warp.score, "{warp:?} {rigid:?}");
    assert!(!Arc::ptr_eq(&r.flow, &base), "the synthesis gets Auto Rigidity's field");
    let again = analyse(&src, 0, 1, base.clone(), 50.0, false);
    assert_eq!(analysed(), n + 1, "served from the records");
    assert!(Arc::ptr_eq(&again.flow, &r.flow));
    // A draft now gets the fixed field; `cached` sees both records; another strength is another record.
    assert!(Arc::ptr_eq(&analyse(&src, 0, 1, base.clone(), 50.0, true).flow, &r.flow));
    assert_eq!(cached(&src, 0, 1, &base, 50.0), (Some(warp.clone()), Some(rigid)));
    assert_eq!(cached(&src, 0, 1, &base, 80.0).1, None);
    // Reverse order: the same pair.
    assert_eq!(cached(&src, 1, 0, &base, 50.0).0, Some(warp));
}

/// Auto Rigidity 0: the pair is still scored (the strip's ticks), its own field synthesises.
#[test]
fn zero_strength_scores_but_keeps_the_field() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let src = frames(0x1280_0002);
    let base = torn();
    let r = analyse(&src, 0, 1, base.clone(), 0.0, false);
    assert!(Arc::ptr_eq(&r.flow, &base));
    assert!(r.warp.is_some_and(|w| w.score > 0.5) && r.rigid.is_none());
}

#[test]
fn records_round_trip() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    let w = WarpRec { score: 0.72, worst: vec![3, 9] };
    let (s, ids) = decode(&encode_warp(&w)).unwrap_or_default();
    assert_eq!(WarpRec { score: s, worst: ids }, w);
    let r = RigidRec { fixed: vec![], after: 0.1 };
    assert_eq!(decode(&encode_rigid(&r)), Some((0.1, vec![])));
    assert_eq!(decode(&[1, 0, 0]), None);
    assert_eq!(decode(&[9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), None, "another version");
}

/// The strip's index: what `note` saw, per source, quality and prep; `fixed` only at its strength.
#[test]
fn the_index_lists_the_measured_pairs() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    use crate::flow_retime::Quality;
    use effectcraft_flow::Prep;
    let src = frames(0x1280_0003);
    let r = analyse(&src, 0, 1, torn(), 50.0, false);
    note(0x1280_0003, Quality::Good, Prep::None, 1, 0, 50.0, &r);
    let rows = rows(0x1280_0003, Quality::Good, Prep::None, 50.0);
    assert_eq!(rows.len(), 1);
    assert_eq!((rows[0].a, rows[0].b), (0, 1));
    assert!(rows[0].score > 0.5 && rows[0].fixed.is_some_and(|n| n > 0), "{rows:?}");
    assert_eq!(super::rows(0x1280_0003, Quality::Good, Prep::None, 20.0)[0].fixed, None);
    assert!(super::rows(0x1280_0003, Quality::Best, Prep::None, 50.0).is_empty());
}

/// [`identity`] (what Flow Retime's frame keys hold) moves with every setting
/// the records and Auto Rigidity's field depend on besides the field and the strength: before the
/// review the frame keys held only the detector's and Auto Rigidity's, so a change of the cels'
/// or the matching's settings kept serving Motion Weighted frames made on the old field.
#[test]
fn the_identity_moves_with_every_setting() {
    let _turn = crate::flow_lib::tests::turn(); // fix-flaky 18 — the flow library's tiers and counters are shared
    use effectcraft_flow::StructureOpts;
    let (w, c, m, r, so) = (WarpOpts::default(), CelOpts::default(), MatchOpts::on(), RigidOpts::default(), StructureOpts::default());
    let base = identity_with(&w, &c, &m, &r, &so);
    assert_eq!(identity(), base);
    assert_eq!(identity_with(&w, &c, &m, &RigidOpts::with_strength(80.0), &so), base, "the strength is the effect's own param");
    let moved = [
        ("warp", identity_with(&WarpOpts { full: 0.3, ..w }, &c, &m, &r, &so)),
        ("cel", identity_with(&w, &CelOpts { min_area: 17, ..CelOpts::default() }, &m, &r, &so)),
        ("matching", identity_with(&w, &c, &MatchOpts { gate: m.gate + 0.5, ..MatchOpts::on() }, &r, &so)),
        ("rigid", identity_with(&w, &c, &m, &RigidOpts { feather: 4.0, ..r }, &so)),
        ("structure", identity_with(&w, &c, &m, &r, &StructureOpts { gradient: so.gradient + 0.5, ..StructureOpts::default() })),
    ];
    for (what, v) in moved {
        assert_ne!(v, base, "{what}");
    }
}
