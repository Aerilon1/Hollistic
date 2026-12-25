//! Flow Retime's classic flow for live action: Quality ▸ Draft's coarse DIS
//! (`FlowOpts::draft`, what the GPU runs; `effectcraft-gpu`'s tests hold the device to it),
//! Motion Sensitivity (`Prep::with_sensitivity`, `FlowOpts::sensitive`) and Tracking Prep ▸
//! Contrast (`StructureOpts::contrast`).

use effectcraft_flow::{FlowOpts, Prep, PrepKind, StructureOpts, estimate, structure};
use effectcraft_raster::Image;

fn hash(i: i64, j: i64, o: u64) -> f64 {
    let mut v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ o.wrapping_mul(0x1656_67B1_9E37_79F9);
    v ^= v >> 29;
    v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v ^= v >> 32;
    (v % 10_000) as f64 / 10_000.0
}

fn value_noise(x: f64, y: f64, period: f64, o: u64) -> f64 {
    let (fx, fy) = (x / period, y / period);
    let (i, j) = (fx.floor(), fy.floor());
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (s(fx - i), s(fy - j));
    let (i, j) = (i as i64, j as i64);
    let a = hash(i, j, o) + (hash(i + 1, j, o) - hash(i, j, o)) * sx;
    let b = hash(i, j + 1, o) + (hash(i + 1, j + 1, o) - hash(i, j + 1, o)) * sx;
    a + (b - a) * sy
}

/// Smooth texture in 0.1..0.9 with features from 8 to 256 px (the flow crate's test texture).
pub fn texture(x: f64, y: f64) -> f32 {
    let (mut v, mut amp, mut norm) = (0.0, 0.5, 0.0);
    for (k, period) in [256.0, 128.0, 64.0, 32.0, 16.0, 8.0].into_iter().enumerate() {
        v += amp * value_noise(x, y, period, k as u64);
        norm += amp;
        amp *= 0.7;
    }
    (0.1 + 0.8 * v / norm) as f32
}

pub fn grey(w: u32, h: u32, f: impl Fn(f64, f64) -> f32) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = f(x as f64 + 0.5, y as f64 + 0.5);
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    img
}

/// Mean end-point error of `v` against the constant `d`, `border` px in from the edges.
pub fn epe_const(v: &[[f32; 2]], w: usize, h: usize, d: [f32; 2], border: usize) -> f64 {
    let (mut s, mut n) = (0.0f64, 0usize);
    for y in border..h.saturating_sub(border) {
        for x in border..w.saturating_sub(border) {
            let e = v[y * w + x];
            s += f64::from(e[0] - d[0]).hypot(f64::from(e[1] - d[1]));
            n += 1;
        }
    }
    s / n.max(1) as f64
}

/// Item 2: Draft's coarse DIS (patches every 6 px, half resolution, a short refinement) finds a
/// translating texture's motion within half a pixel, both ways, and is keyed apart from Good.
#[test]
fn the_draft_dis_recovers_a_translation() {
    let a = grey(320, 192, texture);
    let b = grey(320, 192, |x, y| texture(x - 4.5, y + 2.0));
    let o = FlowOpts::draft(Prep::None);
    let f = estimate(&a, &b, &o).unwrap();
    let (fw, bw) = (epe_const(&f.fw, f.w, f.h, [4.5, -2.0], 16), epe_const(&f.bw, f.w, f.h, [-4.5, 2.0], 16));
    assert!(fw < 0.5 && bw < 0.5, "Draft EPE fw {fw:.3}, bw {bw:.3}");
    assert_ne!(o.hash(), FlowOpts::good().hash());
    assert_eq!((o.dis.finest, o.dis.stride, o.global_seed), (1, 6, false));
    assert!(effectcraft_flow::seed(&a, &b, &o).motion.is_none(), "Draft skips the global motion");
    let good_seed = effectcraft_flow::seed(&a, &b, &FlowOpts::good());
    assert!(good_seed.motion.is_some() && !good_seed.fits((320, 192), &o), "a Good seed never serves Draft");
    // Segment Anchors are a Good / Best cost: Draft drops them, keeps the structure and sensitivity.
    assert_eq!(FlowOpts::draft(Prep::LinesAnchored), FlowOpts::draft(Prep::Lines));
    assert!(!FlowOpts::draft(Prep::NoneAnchored).matching.enabled);
    assert_eq!(FlowOpts::draft(Prep::Contrast).structure, StructureOpts::prepped(Prep::Contrast));
    assert_ne!(FlowOpts::draft(Prep::None.with_sensitivity(20)).hash(), o.hash());
}

/// Item 3: Motion Sensitivity at its default changes nothing (the options, their key and so every
/// cached field are the flow in earlier versions); off it, the smoothness and the background lead move
/// the right way and the key moves.
#[test]
fn motion_sensitivity_default_is_the_flow_before() {
    for kind in [PrepKind::None, PrepKind::Edge, PrepKind::Lines, PrepKind::NoneAnchored, PrepKind::LinesAnchored] {
        let p = Prep::of(kind);
        assert_eq!(p.with_sensitivity(0), p);
        assert_eq!(FlowOpts::prepped(p.with_sensitivity(0)), FlowOpts::prepped(p));
        assert_eq!(format!("{:?}", p), format!("{kind:?}"), "a plain kind prints as before");
        // The kind's helpers keep the sensitivity apart.
        let s = p.with_sensitivity(20);
        assert_eq!((s.base(), s.anchored(), s.with_anchors(true).sensitivity()), (p.base(), p.anchored(), 20));
        assert_ne!(FlowOpts::prepped(s).hash(), FlowOpts::prepped(p).hash());
    }
    // The pinned Good key (estimate.rs `hash_is_pinned`) through the sensitivity path.
    assert_eq!(FlowOpts::good().sensitive(0), FlowOpts::good());
    assert_eq!(FlowOpts::prepped(Prep::None).hash(), 13_759_611_555_732_900_774);
    let (up, down) = (FlowOpts::good().sensitive(50), FlowOpts::good().sensitive(-50));
    assert!(up.refine.alpha < FlowOpts::good().refine.alpha && down.refine.alpha > FlowOpts::good().refine.alpha);
    assert!(up.dis.lead() > 0.925 && down.dis.lead() < 0.925, "{} {}", up.dis.lead(), down.dis.lead());
    assert_eq!(FlowOpts::good().dis.lead(), 0.925);
    assert_eq!(Prep::None.with_sensitivity(120).sensitivity(), 50, "clamped");
    // The field itself is bit-identical at the default.
    let a = grey(128, 96, texture);
    let b = grey(128, 96, |x, y| texture(x - 2.25, y + 1.5));
    let (f0, f1) = (estimate(&a, &b, &FlowOpts::good()).unwrap(), estimate(&a, &b, &FlowOpts::prepped(Prep::None.with_sensitivity(0))).unwrap());
    assert!(f0 == f1);
    // serde carries the kind's name only (`Tuning`'s form).
    assert_eq!(serde_json::to_string(&Prep::Lines.with_sensitivity(10)).unwrap(), "\"Lines\"");
    assert_eq!(serde_json::from_str::<Prep>("\"Contrast\"").unwrap(), Prep::Contrast);
}

/// A dim, low-contrast region (a wall in shadow: the texture at 8 % of its range on dark grey)
/// beside a bright high-contrast one, both panning by `d`; in B the light changes (live
/// action's exposure drift and flicker: a gain rising across the frame and a lift), which plain
/// luma reads as motion in the dim half.
fn dim_and_bright(w: u32, h: u32, d: [f64; 2]) -> (Image, Image) {
    let f = |dx: f64, dy: f64, light: bool| {
        move |x: f64, y: f64| {
            let t = texture(x - dx, y - dy);
            let v = if x < f64::from(w) / 2.0 { 0.12 + 0.08 * t } else { t };
            if light { v * (1.0 + 0.3 * (x / f64::from(w))) as f32 + 0.04 } else { v }
        }
    };
    (grey(w, h, f(0.0, 0.0, false)), grey(w, h, f(d[0], d[1], true)))
}

/// Item 4: Tracking Prep ▸ Contrast: channel 0 is the luma's local contrast normalisation (in the
/// key only when on); on a panning frame whose left half is dim and low-contrast and whose light
/// changes, None's field misses the dim half's motion where Contrast recovers it.
#[test]
fn contrast_prep_recovers_a_low_contrast_pan() {
    let so = StructureOpts::prepped(Prep::Contrast);
    assert!(so.contrast > 0.0 && so.channels() == 1);
    assert_eq!(StructureOpts::prepped(Prep::ContrastAnchored), so);
    assert_ne!(FlowOpts::prepped(Prep::Contrast).hash(), FlowOpts::good().hash());
    assert_eq!(StructureOpts::plain().fields().len(), 2, "plain off: not in the key");
    let (w, h) = (320u32, 192u32);
    let d = [3.5f32, -1.5];
    let (a, b) = dim_and_bright(w, h, [f64::from(d[0]), f64::from(d[1])]);
    // The normalised channel spreads the dim half's texture over a wider range than plain luma's.
    let spread = |s: &effectcraft_track::Plane| {
        let v: Vec<f32> = (16..h as usize - 16).flat_map(|y| (16..140).map(move |x| (x, y))).map(|(x, y)| s.data[y * w as usize + x]).collect();
        let m = v.iter().sum::<f32>() / v.len() as f32;
        (v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / v.len() as f32).sqrt()
    };
    let (luma, normed) = (spread(&structure(&a, &StructureOpts::plain())), spread(&structure(&a, &so)));
    eprintln!("dim half's spread: luma {luma:.4}, contrast {normed:.4}");
    assert!(normed > 3.0 * luma, "dim half's spread: luma {luma}, contrast {normed}");
    let left = |f: &effectcraft_flow::FlowField| {
        let (mut s, mut n) = (0.0f64, 0usize);
        for y in 24..h as usize - 24 {
            for x in 24..(w as usize / 2 - 24) {
                let e = f.fw[y * w as usize + x];
                s += f64::from(e[0] - d[0]).hypot(f64::from(e[1] - d[1]));
                n += 1;
            }
        }
        s / n as f64
    };
    let plain_opts = FlowOpts { structure: StructureOpts::plain(), ..FlowOpts::good() };
    let plain = left(&estimate(&a, &b, &plain_opts).unwrap());
    let default_none = left(&estimate(&a, &b, &FlowOpts::prepped(Prep::None)).unwrap());
    let contrast = left(&estimate(&a, &b, &FlowOpts::prepped(Prep::Contrast)).unwrap());
    eprintln!("dim half EPE: plain {plain:.3} px, None {default_none:.3} px, Contrast {contrast:.3} px");
    assert!(default_none < 1.0 && default_none < 0.5 * plain, "default None {default_none} vs plain {plain}");
    assert!(contrast < 0.5 && contrast < default_none, "Contrast {contrast} vs default None {default_none}");
    assert!(plain > 2.0 * contrast && plain > 0.5, "plain {plain} vs Contrast {contrast}");
}

/// Item 5: a textured square crossing a textured background (24 px between the frames, the
/// background still): Motion Weighted at the Live Action look's Hold Below Confidence 0 takes the
/// uncovered background from the frame that sees it (the confidence of each side's sample) and
/// leaves no ghost of the square there; the fail-safe's 0.35 holds whole tiles instead.
#[test]
fn motion_weighted_leaves_no_ghost_on_uncovered_background() {
    use effectcraft_flow::{SynthOpts, motion_weighted};
    let (w, h) = (320u32, 240u32);
    let scene = |sx: f64| {
        move |x: f64, y: f64| {
            if (sx..sx + 48.0).contains(&x) && (96.0..144.0).contains(&y) { texture(x * 1.7 - sx + 500.0, y * 1.3 + 300.0) } else { texture(x, y) }
        }
    };
    let (a, b, truth) = (grey(w, h, scene(100.0)), grey(w, h, scene(124.0)), grey(w, h, scene(112.0)));
    let f = estimate(&a, &b, &FlowOpts::good()).unwrap();
    // Background the square covers in A or B but not halfway: x 100..112 and 160..172, its rows.
    let uncovered = |x: u32, y: u32| (96..144).contains(&y) && ((100..112).contains(&x) || (160..172).contains(&x));
    let ghost = |out: &effectcraft_raster::Image| {
        let (mut bad, mut n) = (0usize, 0usize);
        for y in 0..h {
            for x in 0..w {
                if uncovered(x, y) {
                    let (p, q) = (out.get(i64::from(x), i64::from(y)), truth.get(i64::from(x), i64::from(y)));
                    n += 1;
                    bad += usize::from((p[0] - q[0]).abs() > 0.08);
                }
            }
        }
        bad as f64 / n as f64
    };
    let live = ghost(&motion_weighted(&a, &b, &f, 0.5, &SynthOpts::scaled(0.0, 1.0)));
    let cel = ghost(&motion_weighted(&a, &b, &f, 0.5, &SynthOpts::scaled(0.35, 1.0)));
    eprintln!("ghost share on the uncovered background: hold 0 {live:.3}, hold 0.35 {cel:.3}");
    assert!(live < 0.1, "hold 0: {live}");
    assert!(cel > 2.0 * live, "the cel-tuned hold freezes tiles there: {cel} vs {live}");
}
