//! The pure parts of Layer ▸ Auto Reframe (moved out of `effectcraft-engine`'s
//! `commands/reframe.rs`, which keeps the specs, the parsers, the background job and the
//! `Session` code and re-exports what callers name): the analysis key, the analysed times, the
//! analysis itself (faces, motion and shot cuts of a layer's frames), which layers the command
//! skips and the bake's keyframes.

use std::sync::Arc;

use effectcraft_effects::autoreframe as fx;
use effectcraft_keyframe::{Keyframe, Value as KV};
use effectcraft_project::{Comp, ItemId, ItemKind, Layer, LayerSource, Project};
use effectcraft_raster::Image;
use effectcraft_raster::cuts::{self as rcuts, CutOpts};
use effectcraft_segment::face::FaceModel;
use effectcraft_time::Tick;
use effectcraft_track::reframe::{self, Analysis, Det, Obs, Path};

/// Analysis frames are this wide at most (faces are found in squares of their height).
pub const ANALYSIS_W: u32 = 640;
/// Motion is measured in thumbnails this wide.
pub const MOTION_W: u32 = 96;
/// Analysed beyond In and Out (seconds), so trims stay covered.
pub const HANDLE: f64 = 2.0;
/// Analysis rate (frames a second, at most).
pub const RATE: f64 = 15.0;

/// The progress callback said stop ([`analyse`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

/// What an analysis depends on: the source and its interpretation, stretch, Time Remap and the
/// comp rate. Not In/Out or the start time (it is stored in layer time): trims, splits and
/// moves keep it. the footage by its file name, not its path (as
/// `effectcraft_engine::warp::frames_signature`): `file.open` resolving a relative path, a move or a
/// relink keep it.
pub fn key(p: &Project, cid: ItemId, l: &Layer) -> String {
    // And its length: another file of the same name (another card's
    // `C0001.MP4`, Replace Footage from another folder) is other frames.
    key_with(p, cid, l, |f| format!("{}|{:?}", f.path.rsplit(['/', '\\']).next().unwrap_or_default().to_lowercase(), f.duration))
}

/// On opening a project: an Auto Reframe analysis key or an AI Object Detection
/// key of the older form ([`old_key`]) that holds for the project as read (`read`, before
/// its footage paths were resolved) or as it is now is rewritten to [`key`]. Returns how many.
pub fn migrate_keys(read: &Project, p: &mut Project) -> usize {
    use crate::detect::{is_detect, is_reframe, set_str, str_of};
    let mut fixes = vec![];
    for (cid, it) in &p.items {
        let ItemKind::Comp(c) = &it.kind else { continue };
        for l in &c.layers {
            let Some(fx) = l.effects() else { continue };
            let member = |g: &effectcraft_project::PropGroup| {
                if is_reframe(g) {
                    Some(fx::ANALYSIS_KEY)
                } else if is_detect(g) {
                    Some(effectcraft_effects::ai_detect::DETECT_KEY)
                } else {
                    None
                }
            };
            if !fx.groups().any(|g| member(g).is_some()) {
                continue;
            }
            let new = key(p, *cid, l);
            let mut olds = vec![old_key(p, *cid, l)];
            if let Some(rl) = read.comp(*cid).and_then(|rc| rc.layer(l.id)) {
                olds.push(old_key(read, *cid, rl));
            }
            for g in fx.groups() {
                let Some(m) = member(g) else { continue };
                let k = str_of(g, m);
                if !k.is_empty() && k != new && olds.contains(&k) {
                    fixes.push((*cid, l.id, g.uid, m, new.clone()));
                }
            }
        }
    }
    let n = fixes.len();
    for (cid, lid, uid, m, k) in fixes {
        if let Some(g) = p.comp_mut(cid).and_then(|c| c.layer_mut(lid)).and_then(|l| l.props.find_group_mut(uid)) {
            set_str(g, m, k);
        }
    }
    n
}

/// The key in earlier versions, which named the footage by its path (`file.open` resolving
/// a relative one made the analysis read stale); [`migrate_keys`] rewrites it.
pub fn old_key(p: &Project, cid: ItemId, l: &Layer) -> String {
    key_with(p, cid, l, |f| f.path.clone())
}

/// [`key`] with the footage named by `file`.
fn key_with(p: &Project, cid: ItemId, l: &Layer, file: impl Fn(&effectcraft_project::Footage) -> String) -> String {
    let src = match &l.source {
        LayerSource::Footage { item } | LayerSource::Comp { item } => match p.item(*item).map(|i| &i.kind) {
            Some(ItemKind::Footage(f)) => format!("{}|{}x{}|{:?}", file(f), f.width, f.height, f.frame_rate),
            Some(ItemKind::Comp(c)) => format!("{}x{}@{:?}", c.width, c.height, c.frame_rate),
            _ => String::new(),
        },
        _ => String::new(),
    };
    let remap = l.props.prop("timeRemap").map(|p| format!("{:?}{:?}", p.value, p.keys)).unwrap_or_default();
    let rate = p.comp(cid).map(|c| format!("{:?}", c.frame_rate)).unwrap_or_default();
    let s = format!("{src}|{}|{remap}|{rate}", l.stretch);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    format!("{h:016x}")
}

/// Comp times to analyse: about `RATE` a second over In − handle … Out + handle (inside the comp).
pub fn times(comp: &Comp, l: &Layer) -> Vec<Tick> {
    let fd = comp.frame_duration();
    let fps = comp.frame_rate.as_f64().max(1.0);
    let step = Tick(fd.0 * ((fps / RATE).round().max(1.0) as i64));
    let h = Tick::from_seconds_f64(HANDLE);
    let lo = comp.frame_rate.snap_nearest((l.in_point - h).max(Tick::ZERO));
    let hi = (l.out_point + h).min(comp.duration);
    let mut v = vec![];
    let mut t = lo;
    while t < hi && step > Tick::ZERO {
        v.push(t);
        t += step;
    }
    v
}

fn luma_thumb(img: &Image) -> (Vec<f32>, usize, usize) {
    let w = MOTION_W.min(img.width.max(1));
    let h = ((img.height as f64 * w as f64 / img.width.max(1) as f64).round() as u32).max(1);
    let t = effectcraft_raster::resample(img, w, h);
    (t.data.iter().map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).collect(), w as usize, h as usize)
}

/// A frame getter: comp time → (layer source pixels, offset in layer space).
pub type FrameGetter<'a> = &'a (dyn Fn(Tick) -> Option<(Arc<Image>, [f64; 2])> + Sync);

/// Analyse `layer`'s frames `times` (comp time) through `get`: faces, motion and cuts, in layer
/// time and normalised to the layer's size. `progress(done, total)` returns false to cancel.
pub fn analyse(
    get: FrameGetter<'_>,
    layer: &Layer,
    size: [f64; 2],
    times: &[Tick],
    face: Option<Arc<dyn FaceModel>>,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<Analysis, Cancelled> {
    use rayon::prelude::*;
    struct One {
        faces: Vec<Det>,
        thumb: (Vec<f32>, usize, usize),
        sig: rcuts::Signature,
    }
    let mut ones: Vec<Option<One>> = Vec::with_capacity(times.len());
    for (k, chunk) in times.chunks(8).enumerate() {
        let batch: Vec<Option<One>> = chunk
            .par_iter()
            .map(|t| {
                let (img, off) = get(*t)?;
                let w = ANALYSIS_W.min(img.width.max(1));
                let h = ((img.height as f64 * w as f64 / img.width.max(1) as f64).round() as u32).max(1);
                let small = effectcraft_raster::resample(&img, w, h);
                let k = img.width as f64 / w as f64;
                let faces = face
                    .as_ref()
                    .and_then(|m| m.detect_all(&effectcraft_track::roto::rgb_of(&small), w as usize, h as usize).ok())
                    .unwrap_or_default()
                    .into_iter()
                    .map(|(b, s)| {
                        let nx = |x: f32| ((off[0] + x as f64 * k) / size[0].max(1.0)) as f32;
                        let ny = |y: f32| ((off[1] + y as f64 * k) / size[1].max(1.0)) as f32;
                        Det { b: [nx(b[0]), ny(b[1]), nx(b[2]), ny(b[3])], s }
                    })
                    .filter(|d| d.s.is_finite() && d.b.iter().all(|v| v.is_finite()))
                    .collect();
                Some(One { faces, thumb: luma_thumb(&small), sig: rcuts::signature(&small) })
            })
            .collect();
        ones.extend(batch);
        if !progress(((k + 1) * 8).min(times.len()) as u64, times.len() as u64) {
            return Err(Cancelled);
        }
    }
    let mut frames = vec![];
    let mut sigs = vec![];
    let mut prev: Option<&(Vec<f32>, usize, usize)> = None;
    for (t, o) in times.iter().zip(&ones) {
        let Some(o) = o else { continue };
        let motion = prev
            .filter(|p| p.1 == o.thumb.1 && p.2 == o.thumb.2)
            .and_then(|p| reframe::motion_centroid(&p.0, &o.thumb.0, o.thumb.1, o.thumb.2))
            .filter(|m| m.iter().all(|v| v.is_finite()));
        frames.push(Obs { t: layer.layer_time(*t).seconds(), faces: o.faces.clone(), motion, ..Obs::default() });
        sigs.push(o.sig.clone());
        prev = Some(&o.thumb);
    }
    let mut scores = vec![0.0f32];
    for i in 1..sigs.len() {
        scores.push(rcuts::dissimilarity(&sigs[i - 1], &sigs[i]));
    }
    let cut_times: Vec<f64> = rcuts::detect(&scores, &CutOpts::default()).into_iter().filter_map(|i| frames.get(i).map(|f| f.t)).collect();
    Ok(Analysis { w: size[0].round() as u32, h: size[1].round() as u32, frames, cuts: cut_times, faces: face.is_some() })
}

/// The background job's name (`reframe.info` finds a layer's own job by it).
pub fn job_label(l: &Layer) -> String {
    format!("Auto Reframe: {}", l.name)
}

/// Why `layer.autoReframe` leaves a layer of source `size` alone (`aspect`: an index of
/// [`fx::ASPECTS`]), or `None` when it reframes it.
pub fn skip_reason(l: &Layer, size: [f64; 2], aspect: u32) -> Option<&'static str> {
    if !l.has_video() || l.source.item().is_none() {
        Some("not footage or a precomp")
    } else if l.stretch < 0.0 {
        Some("it plays in reverse (Time-Reverse it back first)")
    } else if l.props.prop("transform/scale").is_some_and(|p| !p.keys.is_empty()) {
        Some("its Scale has keyframes")
    } else if ((size[0] / size[1].max(1.0)) / fx::aspect_ratio(aspect)).ln().abs() < 0.03 {
        Some("it already has the target aspect")
    } else if l.effects().is_some_and(|f| f.groups().any(crate::detect::is_reframe)) {
        Some("it already has Auto Reframe (Analyze it again from Effect Controls)")
    } else {
        None
    }
}

/// The Scale (percent) that fills a `cw` × `ch` comp with a layer of `size` framed at `aspect`:
/// the full height of a wider source, else the full width.
pub fn fill_scale(size: [f64; 2], aspect: u32, cw: f64, ch: f64) -> f64 {
    let target = fx::aspect_ratio(aspect);
    let k = if size[0] / size[1].max(1.0) > target { ch / size[1].max(1.0) } else { cw / size[0].max(1.0) };
    k * 100.0
}

/// Ramer–Douglas–Peucker over (time, x, y): the samples to keep so linear keys stay within
/// `tol` pixels of the path.
pub fn simplify(pts: &[(f64, [f64; 2])], tol: f64) -> Vec<usize> {
    fn rec(pts: &[(f64, [f64; 2])], a: usize, b: usize, tol: f64, out: &mut Vec<usize>) {
        if b <= a + 1 {
            return;
        }
        let (ta, pa) = pts[a];
        let (tb, pb) = pts[b];
        let mut worst = (0.0, a);
        for (i, &(t, p)) in pts.iter().enumerate().take(b).skip(a + 1) {
            let f = if tb > ta { (t - ta) / (tb - ta) } else { 0.0 };
            let q = [pa[0] + (pb[0] - pa[0]) * f, pa[1] + (pb[1] - pa[1]) * f];
            let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
            if d > worst.0 {
                worst = (d, i);
            }
        }
        if worst.0 > tol {
            rec(pts, a, worst.1, tol, out);
            out.push(worst.1);
            rec(pts, worst.1, b, tol, out);
        }
    }
    if pts.is_empty() {
        return vec![];
    }
    let mut out = vec![0];
    rec(pts, 0, pts.len() - 1, tol, &mut out);
    if pts.len() > 1 {
        out.push(pts.len() - 1);
    }
    out
}

/// The solved `path` as Anchor Point positions (layer time, pixels), one per comp frame from
/// In to Out. Moving the image by d is moving the anchor by −d.
pub fn bake_points(comp: &Comp, l: &Layer, path: &Path, anchor: [f64; 3], size: [f64; 2]) -> Vec<(f64, [f64; 2])> {
    let fd = comp.frame_duration();
    let mut pts: Vec<(f64, [f64; 2])> = vec![];
    let mut t = comp.frame_rate.snap_nearest(l.in_point.max(Tick::ZERO));
    while t < l.out_point.min(comp.duration) {
        let lt = l.layer_time(t).seconds();
        if let Some(c) = path.at(lt) {
            pts.push((lt, [anchor[0] - (0.5 - c[0]) * size[0], anchor[1] - (0.5 - c[1]) * size[1]]));
        }
        t += fd;
    }
    pts
}

/// The keys of a bake: [`simplify`] to half a pixel, straight lines between them (the
/// simplification assumes them); `z` is the anchor's depth.
pub fn bake_keys(pts: &[(f64, [f64; 2])], z: f64) -> Vec<Keyframe> {
    simplify(pts, 0.5)
        .iter()
        .filter_map(|&i| pts.get(i))
        .map(|(lt, a)| {
            let mut k = Keyframe::new(Tick::from_seconds_f64(*lt), KV::Vec3([a[0], a[1], z]));
            k.spatial_auto = false;
            k
        })
        .collect()
}
