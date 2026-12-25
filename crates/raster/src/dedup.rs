//! Duplicate (held) frame detection for Interpret Footage ▸ Remove Duplicate Frames.
//!
//! Animation is drawn "on twos" or "on threes" (each drawing held for several video frames);
//! interpolating such footage needs the distinct drawings only. Each frame is reduced to a
//! 224 × 224 luma [`Thumb`] (box-filtered, a 224 sample size) and compared
//! with the last frame kept: a frame too similar to it is a duplicate. Sensitivity (0–100)
//! maps like the frame engine's dedup sensitivity: SSIM threshold `1 − s/1000`, MSE threshold `s`
//! on the 0–255 scale. Higher sensitivity removes more.
//!
//! Two more methods: **VMAF-lite** ([`crate::vmaf_lite`], weight-free; a duplicate
//! scores at least `100 − s/10`) and **FlowNetS** (optical flow from the ML worker: a duplicate's
//! mean absolute flow is below `s/100` (FlowNetS's units, pixels ÷ 20); decided by the caller, which has the worker, see
//! [`Method::needs_model`] and [`flownets_threshold`]).

use rayon::prelude::*;

use crate::Image;

/// Side of the comparison thumbnail.
pub const SIDE: usize = 224;

/// How two frames are compared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Method {
    /// Structural similarity (robust to grain and compression noise).
    #[default]
    Ssim,
    /// Mean squared error (exact holds only).
    Mse,
    /// VMAF-VIF, detail loss and motion fused.
    Vmaf,
    /// FlowNetS optical flow (the ML worker): little motion = a duplicate.
    FlowNetS,
}

impl Method {
    pub fn parse(s: &str) -> Option<Method> {
        match s.to_ascii_lowercase().as_str() {
            "ssim" => Some(Method::Ssim),
            "mse" => Some(Method::Mse),
            "vmaf" | "vmaf-lite" | "vmaflite" => Some(Method::Vmaf),
            "flownets" => Some(Method::FlowNetS),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Method::Ssim => "ssim",
            Method::Mse => "mse",
            Method::Vmaf => "vmaf",
            Method::FlowNetS => "flownets",
        }
    }

    /// The method runs a model (the ML worker), so [`is_duplicate`] can't decide.
    pub fn needs_model(self) -> bool {
        self == Method::FlowNetS
    }

    /// The sensitivity a new run starts at: 20 for FlowNetS, whose 35 dropped
    /// real drawings (a twos test at 480p–1080p keeps all 60 drawings and drops all 60 repeats at
    /// 20; 35 kept 13–53). and 1 / 2 / 2 for SSIM / MSE / VMAF-at the frame
    /// engine's 35, SSIM and MSE reduced talking, waving and grainy cel clips to one frame (a held
    /// drawing differs from the last kept one by less than 1 − 35/1000 of structure, so slow
    /// small motion never exceeds it). Measured on seven synthetic clips.
    /// Saved maps keep their own.
    pub fn default_sensitivity(self) -> f32 {
        match self {
            Method::FlowNetS => 20.0,
            Method::Ssim => 1.0,
            Method::Mse | Method::Vmaf => 2.0,
        }
    }
}

/// The method a new run uses when none is given: VMAF-lite, the one that kept every
/// drawing of the talking, waving and pan clips at a sensitivity that still drops clean repeats.
/// (`Method::default()` stays SSIM: it is what a map saved without a method means.)
pub const NEW_RUN_METHOD: &str = "vmaf";

/// FlowNetS: the mean absolute flow (FlowNetS's units: pixels ÷ 20, at the frame's resolution) below which
/// a frame is a duplicate (the frame engine's mapping `s/100`).
pub fn flownets_threshold(sensitivity: f32) -> f32 {
    sensitivity.clamp(0.0, 100.0) / 100.0
}

/// VMAF-lite of `b` against `a` (0…100, [`crate::vmaf_lite`]).
pub fn vmaf(a: &Thumb, b: &Thumb) -> f32 {
    crate::vmaf_lite::score(&a.luma, &b.luma, SIDE, SIDE).map_or(0.0, |s| s.score)
}

/// A frame reduced for comparison: [`SIDE`]² luma values (0…1).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Thumb {
    pub luma: Vec<f32>,
}

/// Box-filter `img` (premultiplied, composited over black) down to a [`Thumb`].
pub fn thumb(img: &Image) -> Thumb {
    if img.is_empty() {
        return Thumb { luma: vec![0.0; SIDE * SIDE] };
    }
    let (w, h) = (img.width as usize, img.height as usize);
    let luma: Vec<f32> = (0..SIDE * SIDE)
        .into_par_iter()
        .map(|k| {
            let (tx, ty) = (k % SIDE, k / SIDE);
            let (x0, x1) = (tx * w / SIDE, ((tx + 1) * w / SIDE).max(tx * w / SIDE + 1).min(w));
            let (y0, y1) = (ty * h / SIDE, ((ty + 1) * h / SIDE).max(ty * h / SIDE + 1).min(h));
            let mut s = 0.0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = img.data.get(y * w + x).copied().unwrap_or_default();
                    s += 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                }
            }
            s / ((x1 - x0) * (y1 - y0)).max(1) as f32
        })
        .collect();
    Thumb { luma }
}

/// A [`Thumb`] in 8 bits ([`SIDE`]² luma values 0…255): a quarter of the memory,
/// what Flow Retime's drawings analysis caches (`render::flow_drawings`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ThumbU8 {
    pub luma: Vec<u8>,
}

impl ThumbU8 {
    /// The 8-bit thumb of an f32 one (rounded, clamped to 0…1).
    pub fn from_thumb(t: &Thumb) -> ThumbU8 {
        ThumbU8 { luma: t.luma.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect() }
    }
}

/// [`thumb`] in 8 bits.
pub fn thumb_u8(img: &Image) -> ThumbU8 {
    ThumbU8::from_thumb(&thumb(img))
}

/// The mean absolute luma difference (0–255) of two 8-bit thumbs inside `rect`
/// (`[x0, y0, x1, y1]` in thumb pixels, end exclusive, clamped to the thumb; `None`: the whole
/// thumb). Thumbs of other sizes, or an empty rectangle, differ by 255.
pub fn diff_u8(a: &ThumbU8, b: &ThumbU8, rect: Option<[usize; 4]>) -> f32 {
    if a.luma.len() != SIDE * SIDE || b.luma.len() != SIDE * SIDE {
        return 255.0;
    }
    let [x0, y0, x1, y1] = rect.unwrap_or([0, 0, SIDE, SIDE]);
    let (x1, y1) = (x1.min(SIDE), y1.min(SIDE));
    if x0 >= x1 || y0 >= y1 {
        return 255.0;
    }
    let mut sum = 0u64;
    for y in y0..y1 {
        let (Some(ra), Some(rb)) = (a.luma.get(y * SIDE + x0..y * SIDE + x1), b.luma.get(y * SIDE + x0..y * SIDE + x1)) else { return 255.0 };
        sum += ra.iter().zip(rb).map(|(p, q)| u64::from(p.abs_diff(*q))).sum::<u64>();
    }
    sum as f32 / ((x1 - x0) * (y1 - y0)) as f32
}

/// [`diff_u8`] weighted by a matte: each pixel counts as much as the larger of the
/// two mattes' values there (`ma` for `a`, `mb` for `b`: 8-bit alpha thumbs), so a subject that
/// moves counts where it was and where it is. `None`: nothing is matted (all weights 0), or the
/// thumbs have other sizes: the caller measures the whole frame instead.
pub fn diff_u8_weighted(a: &ThumbU8, b: &ThumbU8, ma: &ThumbU8, mb: &ThumbU8) -> Option<f32> {
    let n = SIDE * SIDE;
    if [a, b, ma, mb].iter().any(|t| t.luma.len() != n) {
        return None;
    }
    let (mut sum, mut weight) = (0u64, 0u64);
    for (((p, q), wa), wb) in a.luma.iter().zip(&b.luma).zip(&ma.luma).zip(&mb.luma) {
        let w = u64::from(*wa.max(wb));
        sum += u64::from(p.abs_diff(*q)) * w;
        weight += w;
    }
    (weight > 0).then(|| sum as f32 / weight as f32)
}

/// Mean SSIM of two thumbnails over 8 × 8 windows (stride 4), data range 1.
pub fn ssim(a: &Thumb, b: &Thumb) -> f32 {
    const WIN: usize = 8;
    const STEP: usize = 4;
    let (c1, c2) = (0.01f32 * 0.01, 0.03f32 * 0.03);
    if a.luma.len() != SIDE * SIDE || b.luma.len() != SIDE * SIDE {
        return 0.0;
    }
    let starts: Vec<(usize, usize)> = (0..=(SIDE - WIN) / STEP).flat_map(|j| (0..=(SIDE - WIN) / STEP).map(move |i| (i * STEP, j * STEP))).collect();
    let sum: f32 = starts
        .par_iter()
        .map(|&(x0, y0)| {
            let n = (WIN * WIN) as f32;
            let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for y in y0..y0 + WIN {
                for x in x0..x0 + WIN {
                    let (p, q) = (a.luma[y * SIDE + x], b.luma[y * SIDE + x]);
                    sa += p;
                    sb += q;
                    saa += p * p;
                    sbb += q * q;
                    sab += p * q;
                }
            }
            let (ma, mb) = (sa / n, sb / n);
            let (va, vb, cov) = ((saa / n - ma * ma).max(0.0), (sbb / n - mb * mb).max(0.0), sab / n - ma * mb);
            ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
        })
        .sum();
    sum / starts.len().max(1) as f32
}

/// Mean squared error on the 0–255 scale.
pub fn mse(a: &Thumb, b: &Thumb) -> f32 {
    if a.luma.len() != b.luma.len() || a.luma.is_empty() {
        return f32::MAX;
    }
    a.luma.iter().zip(&b.luma).map(|(p, q)| ((p - q) * 255.0).powi(2)).sum::<f32>() / a.luma.len() as f32
}

/// Is `next` a duplicate of `kept` (the last frame kept)?
pub fn is_duplicate(kept: &Thumb, next: &Thumb, method: Method, sensitivity: f32) -> bool {
    let s = sensitivity.clamp(0.0, 100.0);
    match method {
        Method::Ssim => ssim(kept, next) >= 1.0 - s / 1000.0,
        Method::Mse => mse(kept, next) < s,
        Method::Vmaf => vmaf(kept, next) >= 100.0 - s / 10.0,
        // Decided by the caller with the ML worker's flow; never a duplicate here.
        Method::FlowNetS => false,
    }
}

/// Indices of the frames to keep (the first frame always), comparing each frame with the last
/// one kept.
pub fn kept(thumbs: &[Thumb], method: Method, sensitivity: f32) -> Vec<u32> {
    let mut out = vec![];
    let mut last: Option<&Thumb> = None;
    for (i, t) in thumbs.iter().enumerate() {
        if last.is_some_and(|k| is_duplicate(k, t, method, sensitivity)) {
            continue;
        }
        out.push(i as u32);
        last = Some(t);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A drawing: a textured disc at `x`, plus deterministic per-frame grain.
    fn drawing(x: f32, grain_seed: u32) -> Image {
        let (w, h) = (960, 540);
        let mut img = Image::new(w, h);
        for y in 0..h {
            for xx in 0..w {
                let (dx, dy) = (xx as f32 - x, y as f32 - 270.0);
                let inside = dx * dx + dy * dy < 120.0 * 120.0;
                let base = if inside { 0.8 + 0.1 * (dx * 0.3).sin() } else { 0.2 + 0.05 * (y as f32 * 0.1).cos() };
                let n = (crate::hash_noise(xx, y, grain_seed) - 0.5) * 0.01;
                img.data[(y * w + xx) as usize] = [base + n, base + n, base + n, 1.0];
            }
        }
        img
    }

    #[test]
    fn frames_on_twos_and_threes_keep_one_per_drawing() {
        // Drawings at x = 180, 270, 360, 450 held for 2, 3, 2, 1 frames, each with fresh grain.
        let holds = [(180.0, 2), (270.0, 3), (360.0, 2), (450.0, 1)];
        let mut frames = vec![];
        let mut seed = 1;
        for (x, n) in holds {
            for _ in 0..n {
                frames.push(drawing(x, seed));
                seed += 1;
            }
        }
        let thumbs: Vec<Thumb> = frames.iter().map(thumb).collect();
        assert_eq!(kept(&thumbs, Method::Ssim, 35.0), vec![0, 2, 5, 7]);
        // Sensitivity 0 keeps everything that isn't bit-identical.
        assert_eq!(kept(&thumbs, Method::Ssim, 0.0).len(), frames.len());
        // MSE at the default threshold catches the holds too.
        assert_eq!(kept(&thumbs, Method::Mse, 35.0), vec![0, 2, 5, 7]);
    }

    #[test]
    fn slow_drift_is_measured_against_the_last_kept_frame() {
        // A 1 px per frame drift: each step is tiny but they add up, so frames are kept
        // periodically rather than never.
        let frames: Vec<Thumb> = (0..12).map(|i| thumb(&drawing(180.0 + i as f32, 0))).collect();
        let k = kept(&frames, Method::Ssim, 35.0);
        assert!(k.len() > 1 && k.len() < 12, "{k:?}");
    }

    #[test]
    fn identical_frames_score_one() {
        let t = thumb(&drawing(80.0, 3));
        assert!((ssim(&t, &t) - 1.0).abs() < 1e-5);
        assert!(mse(&t, &t) < 1e-6);
        assert_eq!(Method::parse("SSIM"), Some(Method::Ssim));
    }

    #[test]
    fn vmaf_lite_ranks_a_duplicate_above_a_changed_frame_and_finds_the_holds() {
        let (a, dup, moved) = (thumb(&drawing(270.0, 1)), thumb(&drawing(270.0, 2)), thumb(&drawing(360.0, 3)));
        let (d, m) = (vmaf(&a, &dup), vmaf(&a, &moved));
        assert!(d > m, "duplicate {d} vs changed {m}");
        assert!(d >= 96.5 && m < 96.5, "duplicate {d} vs changed {m}");
        assert!(is_duplicate(&a, &dup, Method::Vmaf, 35.0) && !is_duplicate(&a, &moved, Method::Vmaf, 35.0));
        let holds = [(180.0, 2), (270.0, 3), (360.0, 2), (450.0, 1)];
        let mut thumbs = vec![];
        let mut seed = 1;
        for (x, n) in holds {
            for _ in 0..n {
                thumbs.push(thumb(&drawing(x, seed)));
                seed += 1;
            }
        }
        assert_eq!(kept(&thumbs, Method::Vmaf, 35.0), vec![0, 2, 5, 7]);
    }

    /// A new run starts at VMAF-lite with a sensitivity that keeps slow small motion
    /// (a mouth flapping on twos): SSIM at the frame engine's 35 reduced such a clip to one frame.
    #[test]
    fn new_runs_start_at_a_sensitivity_that_keeps_small_motion() {
        assert_eq!(Method::parse(NEW_RUN_METHOD), Some(Method::Vmaf));
        assert_eq!([Method::Ssim, Method::Mse, Method::Vmaf, Method::FlowNetS].map(Method::default_sensitivity), [1.0, 2.0, 2.0, 20.0]);
        // A face with a small mouth that moves a little each frame: drawings 0, 1, 2 …
        let frame = |h: u32| {
            let mut img = Image::filled(320, 180, [0.7, 0.6, 0.5, 1.0]);
            for y in 0..180u32 {
                for x in 0..320u32 {
                    let v = 0.5 + 0.2 * (((x / 8) + (y / 8)) % 2) as f32;
                    img.data[(y * 320 + x) as usize] = [v, v * 0.9, v * 0.8, 1.0];
                }
            }
            for y in 120..120 + h {
                for x in 150..170u32 {
                    img.data[(y * 320 + x) as usize] = [0.1, 0.0, 0.0, 1.0];
                }
            }
            thumb(&img)
        };
        let drawings: Vec<Thumb> = [3u32, 7, 11, 5, 3, 7].iter().flat_map(|h| [frame(*h), frame(*h)]).collect();
        assert!(kept(&drawings, Method::Ssim, 35.0).len() < 6, "SSIM at 35 loses drawings");
        let m = Method::parse(NEW_RUN_METHOD).unwrap_or_default();
        assert_eq!(kept(&drawings, m, m.default_sensitivity()), vec![0, 2, 4, 6, 8, 10]);
    }

    #[test]
    fn saved_method_names_parse_back_and_flownets_is_left_to_the_worker() {
        for m in [Method::Ssim, Method::Mse, Method::Vmaf, Method::FlowNetS] {
            assert_eq!(Method::parse(m.name()), Some(m));
        }
        // Projects of earlier versions store "ssim" / "mse": unchanged.
        assert_eq!(Method::parse("ssim"), Some(Method::Ssim));
        assert_eq!(Method::parse("mse"), Some(Method::Mse));
        assert!(Method::FlowNetS.needs_model() && !Method::Ssim.needs_model());
        let t = thumb(&drawing(80.0, 3));
        assert!(!is_duplicate(&t, &t, Method::FlowNetS, 100.0));
        assert!((flownets_threshold(35.0) - 0.35).abs() < 1e-6);
    }

    /// The 8-bit thumbs' difference equals the f32 thumbs' (`ai_retime`'s
    /// `thumb_diff`, the mean absolute difference × 255) within one level, and a rectangle
    /// measures only inside it.
    #[test]
    fn diff_u8_matches_the_f32_difference() {
        let (a, b) = (thumb(&drawing(80.0, 3)), thumb(&drawing(140.0, 9)));
        let f32_diff = a.luma.iter().zip(&b.luma).map(|(p, q)| (p - q).abs()).sum::<f32>() * 255.0 / a.luma.len() as f32;
        let (ua, ub) = (ThumbU8::from_thumb(&a), ThumbU8::from_thumb(&b));
        assert!((diff_u8(&ua, &ub, None) - f32_diff).abs() <= 1.0, "{} vs {f32_diff}", diff_u8(&ua, &ub, None));
        assert_eq!(diff_u8(&ua, &ua, None), 0.0);
        // Only the left half changes: the right half reads 0, the left half twice the whole.
        let mut c = ua.clone();
        for y in 0..SIDE {
            for x in 0..SIDE / 2 {
                c.luma[y * SIDE + x] = c.luma[y * SIDE + x].wrapping_add(40) / 2;
            }
        }
        let whole = diff_u8(&ua, &c, None);
        assert_eq!(diff_u8(&ua, &c, Some([SIDE / 2, 0, SIDE, SIDE])), 0.0);
        assert!((diff_u8(&ua, &c, Some([0, 0, SIDE / 2, SIDE])) - 2.0 * whole).abs() < 1e-3);
        assert_eq!(diff_u8(&ua, &c, Some([10, 10, 10, 20])), 255.0, "an empty rectangle");
        assert_eq!(diff_u8(&ua, &ThumbU8::default(), None), 255.0, "another size");
    }

    /// The weighted difference counts only where the matte is: a change under a
    /// zero matte is ignored, under a full matte it equals the whole-thumb difference, the union
    /// of two mattes counts both, and a matte of nothing says so.
    #[test]
    fn diff_u8_weighted_follows_the_matte() {
        let a = ThumbU8 { luma: vec![100; SIDE * SIDE] };
        let mut b = a.clone();
        let mut left = ThumbU8 { luma: vec![0; SIDE * SIDE] };
        let mut right = left.clone();
        for y in 0..SIDE {
            for x in 0..SIDE / 2 {
                left.luma[y * SIDE + x] = 255;
            }
            for x in SIDE / 2..SIDE {
                right.luma[y * SIDE + x] = 255;
                b.luma[y * SIDE + x] = 160;
            }
        }
        let full = ThumbU8 { luma: vec![255; SIDE * SIDE] };
        let none = ThumbU8 { luma: vec![0; SIDE * SIDE] };
        let whole = diff_u8(&a, &b, None);
        assert!((diff_u8_weighted(&a, &b, &full, &full).unwrap_or(-1.0) - whole).abs() < 1e-3);
        assert_eq!(diff_u8_weighted(&a, &b, &left, &left), Some(0.0), "the change is outside the matte");
        assert_eq!(diff_u8_weighted(&a, &b, &right, &right), Some(60.0), "inside it only");
        assert!((diff_u8_weighted(&a, &b, &left, &right).unwrap_or(-1.0) - whole).abs() < 1e-3, "the union of both mattes");
        assert_eq!(diff_u8_weighted(&a, &b, &none, &none), None, "nothing matted");
        assert_eq!(diff_u8_weighted(&a, &b, &ThumbU8::default(), &full), None, "another size");
    }
}
