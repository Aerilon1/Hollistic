//! The pins' tests.

use super::*;

fn len(v: [f32; 2]) -> f64 {
    f64::from(v[0]).hypot(f64::from(v[1]))
}

/// One pin moves the flow at its point exactly to `b − a` (whatever the flow was) and its
/// correction falls under 5 % at the radius (120 px for a lone pin), to nothing far out.
#[test]
fn one_pin_moves_its_point_exactly_and_decays_by_the_radius() {
    let (w, h) = (320usize, 300usize);
    let base = [3.0f32, 1.0];
    let mut v = vec![base; w * h];
    let pin = PinPx { a: [100.5, 150.5], b: [110.5, 145.5] };
    let wts = local_field(&mut v, w, h, &[pin]);
    let at = |x: usize, y: usize| v[y * w + x];
    let p = at(100, 150);
    assert!((p[0] - 10.0).abs() < 1e-3 && (p[1] + 5.0).abs() < 1e-3, "{p:?}");
    assert!((wts[150 * w + 100] - 1.0).abs() < 1e-6);
    let correction = |x: usize, y: usize| len([at(x, y)[0] - base[0], at(x, y)[1] - base[1]]);
    let full = correction(100, 150);
    assert!((full - 7.0f64.hypot(6.0)).abs() < 1e-3, "the correction at the pin: {full}");
    let r = radius(&[pin], 0);
    assert_eq!(r, RADIUS_MAX);
    assert!(correction(220, 150) < 0.05 * full, "120 px right: {}", correction(220, 150));
    assert!(correction(100, 270) < 0.05 * full, "120 px down");
    assert!(correction(60, 150) > 0.5 * full, "40 px left still pulled: {}", correction(60, 150));
    assert_eq!(at(310, 10), base, "far away: untouched");
    assert_eq!(wts[10 * w + 310], 0.0);
}

/// Several pins: each lands exactly; a pin's radius is three times the distance to its nearest
/// neighbour, capped.
#[test]
fn pins_land_exactly_and_reach_by_their_neighbours() {
    let (w, h) = (200usize, 200usize);
    let mut v = vec![[0.0f32; 2]; w * h];
    let pins = [
        PinPx { a: [50.5, 50.5], b: [55.5, 50.5] },
        PinPx { a: [70.5, 50.5], b: [70.5, 58.5] },
        PinPx { a: [60.5, 90.5], b: [57.5, 87.5] },
        PinPx { a: [150.5, 150.5], b: [150.5, 150.5] },
    ];
    assert_eq!(radius(&pins, 0), 60.0);
    assert!((radius(&pins, 3) - RADIUS_MAX).abs() < 1e-9);
    local_field(&mut v, w, h, &pins);
    for p in &pins {
        let q = v[p.a[1] as usize * w + p.a[0] as usize];
        assert!((f64::from(q[0]) - (p.b[0] - p.a[0])).abs() < 1e-3 && (f64::from(q[1]) - (p.b[1] - p.a[1])).abs() < 1e-3, "{p:?}: {q:?}");
    }
    assert!(local_field(&mut v, w, h, &[]).iter().all(|x| *x == 0.0), "no pins: nothing");
}

/// Two pins on a region fit a rigid motion exactly (the ground truth's rotation), whatever its own
/// motion was; one pin moves its own motion most of the way.
#[test]
fn two_pins_rotate_a_rigid_region_as_the_ground_truth() {
    let (c, ang) = ([100.0f64, 80.0], 12f64.to_radians());
    let gt = |p: [f64; 2]| {
        let d = [p[0] - c[0], p[1] - c[1]];
        [c[0] + 4.0 + d[0] * ang.cos() - d[1] * ang.sin(), c[1] - 3.0 + d[0] * ang.sin() + d[1] * ang.cos()]
    };
    let samples: Vec<[f64; 2]> = (0..100).map(|k| [70.0 + (k % 10) as f64 * 6.0, 50.0 + (k / 10) as f64 * 6.0]).collect();
    let pins = [PinPx { a: [70.0, 60.0], b: gt([70.0, 60.0]) }, PinPx { a: [130.0, 100.0], b: gt([130.0, 100.0]) }];
    let Some(m) = pinned(Model::Similarity, Some(Homography::IDENTITY), &samples, &pins) else { panic!("a fit") };
    for p in &samples {
        let (q, g) = (m.apply(*p), gt(*p));
        assert!((q[0] - g[0]).hypot(q[1] - g[1]) < 1e-6, "{p:?}: {q:?} vs {g:?}");
    }
    // One pin with the region's own motion (identity): most of the way to the pin there.
    let one = pinned(Model::Similarity, Some(Homography::IDENTITY), &samples, &pins[..1]);
    let Some(one) = one else { panic!("a fit") };
    let q = one.apply(pins[0].a);
    let (want, from) = (pins[0].b, pins[0].a);
    let miss = (q[0] - want[0]).hypot(q[1] - want[1]) / (from[0] - want[0]).hypot(from[1] - want[1]);
    assert!(miss < 0.15, "{miss}");
    assert_eq!(pinned(Model::Affine, Some(Homography::IDENTITY), &samples, &[]), Some(Homography::IDENTITY), "no pins: its own");
    // With no motion of its own: the pins' mean shift.
    let t = pinned(Model::Affine, None, &[], &pins[..1]);
    assert!(t.is_some_and(|t| {
        let q = t.apply(pins[0].a);
        (q[0] - pins[0].b[0]).abs() < 1e-9 && (q[1] - pins[0].b[1]).abs() < 1e-9
    }));
}

/// Weighted pins weigh ten times the correspondences given.
#[test]
fn weighted_pins_weigh_ten_times_the_rest() {
    let src = vec![[0.0, 0.0]; 40];
    let pins = [PinPx { a: [1.0, 1.0], b: [2.0, 2.0] }, PinPx { a: [3.0, 3.0], b: [4.0, 4.0] }];
    let (s, d) = weighted(&src, &src, &pins);
    assert_eq!((s.len(), d.len()), (440, 440));
    assert_eq!(s.iter().filter(|p| **p == [1.0, 1.0]).count(), 200);
}

/// A dark T on a light, textured ground (a structure image of one channel): a bar along y = `cy`
/// and a stem down from `(cx, cy)`, 3 px wide.
fn tee(w: usize, h: usize, cx: f64, cy: f64) -> Plane {
    crate::tests_support::luma_plane(w, h, |x, y| {
        let bar = (y - cy).abs() <= 1.5 && (x - cx).abs() <= 40.0;
        let stem = (x - cx).abs() <= 1.5 && y >= cy && y - cy <= 40.0;
        if bar || stem { 0.05 } else { 0.6 + 0.3 * crate::tests_support::texture(x, y) }
    })
}

/// On a junction moved by (37, −12) the first suggestion is within 1 px of where it went, the rest
/// elsewhere.
#[test]
fn the_first_suggestion_finds_a_moved_junction() {
    let (w, h) = (240usize, 200usize);
    let (pa, pb) = (tee(w, h, 80.0, 90.0), tee(w, h, 117.0, 78.0));
    let a = [80.0f32, 90.0];
    let s = suggest(&pa, &pb, a, a, SEARCH_PX);
    assert_eq!(s.len(), SUGGESTIONS, "{s:?}");
    let first = s[0].pos;
    assert!((first[0] - 117.0).abs() <= 1.0 && (first[1] - 78.0).abs() <= 1.0, "{s:?}");
    assert!(s[0].score > s[1].score && s[1].score >= s[2].score);
    assert!(suggest(&pa, &pb, [2.0, 2.0], [2.0, 2.0], SEARCH_PX).is_empty(), "at the edge: none");
}

/// A line map of a T (3 px strokes): its junction and the three stroke ends are the features, and
/// a click on the stroke beside the junction snaps to the junction.
#[test]
fn snapping_picks_the_junction_not_the_stroke_beside_it() {
    let (w, h) = (160usize, 120usize);
    let (cx, cy) = (80usize, 40usize);
    let mut binary = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let bar = y.abs_diff(cy) <= 1 && x.abs_diff(cx) <= 50;
            let stem = x.abs_diff(cx) <= 1 && y >= cy && y - cy <= 50;
            binary[y * w + x] = bar || stem;
        }
    }
    let lines = LineMap { w, h, soft: binary.iter().map(|b| f32::from(u8::from(*b))).collect(), binary };
    let feats = features(&lines);
    let junctions: Vec<&Feature> = feats.iter().filter(|f| f.kind == FeatureKind::Junction).collect();
    assert_eq!(junctions.len(), 1, "{feats:?}");
    let j = junctions[0].pos;
    assert!((j[0] - 80.5).abs() <= 2.0 && (j[1] - 40.5).abs() <= 2.0, "{j:?}");
    assert!(feats.iter().filter(|f| f.kind == FeatureKind::Corner).count() >= 3, "the stroke ends: {feats:?}");
    assert!(
        feats.iter().all(|f| (f.pos[0] - 80.5).abs() > 20.0 || (f.pos[1] - 40.5).abs() > 20.0 || f.kind == FeatureKind::Junction),
        "no feature along the strokes near the junction: {feats:?}"
    );
    // A click on the bar 6 px right of the junction.
    let s = snap(&feats, [86.5, 40.5], SNAP_PX);
    assert_eq!(s.map(|f| f.kind), Some(FeatureKind::Junction), "{s:?}");
    assert_eq!(snap(&feats, [110.5, 40.5], SNAP_PX), None, "mid-stroke, far from any feature");
}

/// A drag in the in-between at `t` makes a pin whose linear in-between lands on the drop point, its
/// `a` the point of A that was under the press; nearer A than 5 % it edits B's side.
#[test]
fn a_drag_lands_the_in_between_on_the_drop_point() {
    let (w, h) = (200usize, 160usize);
    // A swirl: the flow varies over the frame.
    let fw: Vec<[f32; 2]> = (0..w * h).map(|i| [8.0 + 0.05 * (i / w) as f32, -3.0 + 0.04 * (i % w) as f32]).collect();
    let bw: Vec<[f32; 2]> = fw.iter().map(|v| [-v[0], -v[1]]).collect();
    let (p, q) = ([90.0, 70.0], [96.0, 64.0]);
    for t in [0.25f32, 0.5, 0.8] {
        let Some(pin) = drag(&fw, &bw, w, h, p, q, t) else { panic!("a pin at {t}") };
        let td = f64::from(t);
        let land = [pin.a[0] + td * (pin.b[0] - pin.a[0]), pin.a[1] + td * (pin.b[1] - pin.a[1])];
        assert!((land[0] - q[0]).hypot(land[1] - q[1]) < 1.0, "t {t}: {land:?}");
        let f = sample(&fw, w, h, pin.a).unwrap_or([0.0; 2]);
        let under = [pin.a[0] + td * f[0], pin.a[1] + td * f[1]];
        assert!((under[0] - p[0]).hypot(under[1] - p[1]) < 0.05, "a lands on the press at {t}: {under:?}");
    }
    let Some(near_a) = drag(&fw, &bw, w, h, p, q, 0.02) else { panic!("a pin") };
    let land = [near_a.a[0] + 0.02 * (near_a.b[0] - near_a.a[0]), near_a.a[1] + 0.02 * (near_a.b[1] - near_a.a[1])];
    assert!((land[0] - q[0]).hypot(land[1] - q[1]) < 1.0, "B's side: {land:?}");
    assert!(drag(&fw, &bw, w, h, p, q, 1.5).is_none());
}
