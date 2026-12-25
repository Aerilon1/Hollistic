//! MediaPipe Face Landmarker (Google LLC, Apache-2.0) in plain Rust: the official
//! `face_landmarker.task` bundle's BlazeFace short-range detector and Face Mesh V2 (478 points)
//! run on the [`tflite`](crate::tflite) interpreter.
//!
//! The pipeline follows MediaPipe's published face landmarker graph (Apache-2.0): the detector
//! sees a 128×128 crop scaled to −1…1 and decodes 896 SSD anchors (strides 8, 16, 16, 16; two
//! anchors per cell per layer) with weighted non-maximum suppression; the mesh sees a 256×256
//! crop (0…1) of a square 1.5× the face, rotated so the eyes are level (detector keypoints 0 → 1,
//! then mesh points 33 → 263), and reports a presence score. The landmark indices in
//! [`TOPOLOGY`] are points of MediaPipe's canonical face mesh.

use crate::face::{Border, Face, FaceModel, Roi, Topology, crop, sigmoid};
use crate::tflite::Model;
use crate::{FACE_LANDMARKER, ModelInfo, Result};

pub const DETECTOR: &str = "face_detector.tflite";
pub const MESH: &str = "face_landmarks_detector.tflite";

const DET_SIZE: usize = 128;
const MESH_SIZE: usize = 256;
const MESH_POINTS: usize = 478;
/// Detection and presence thresholds (MediaPipe's defaults).
const MIN_SCORE: f32 = 0.5;
const NMS_IOU: f32 = 0.3;
/// Crops are this much larger than the face.
const ROI_SCALE: f32 = 1.5;
/// Mesh points whose direction levels the crop: the outer eye corners.
const EYE_LINE: [usize; 2] = [33, 263];

/// MediaPipe's face mesh: the face oval (`FACEMESH_FACE_OVAL`, in order) and the points the
/// tracker's landmarks are (inner lips for the mouth, iris centres for the pupils).
pub const TOPOLOGY: Topology = Topology {
    outline: &[
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162,
        21, 54, 103, 67, 109,
    ],
    landmarks: &[
        ("leftEyebrowInner", 107),
        ("leftEyebrowMiddle", 105),
        ("leftEyebrowOuter", 70),
        ("rightEyebrowInner", 336),
        ("rightEyebrowMiddle", 334),
        ("rightEyebrowOuter", 300),
        ("leftEyeInner", 133),
        ("leftEyeOuter", 33),
        ("leftEyeTop", 159),
        ("leftEyeBottom", 145),
        ("leftPupil", 468),
        ("rightEyeInner", 362),
        ("rightEyeOuter", 263),
        ("rightEyeTop", 386),
        ("rightEyeBottom", 374),
        ("rightPupil", 473),
        ("noseTip", 1),
        ("leftNostril", 79),
        ("rightNostril", 309),
        ("mouthLeft", 61),
        ("mouthRight", 291),
        ("mouthTop", 13),
        ("mouthBottom", 14),
    ],
};

/// A detected face: box `[x0, y0, x1, y1]`, six keypoints (eyes, nose tip, mouth, ears; image
/// left first) and score, in frame pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    pub bbox: [f32; 4],
    pub keypoints: [[f32; 2]; 6],
    pub score: f32,
}

pub struct FaceLandmarker {
    detector: Model,
    mesh: Model,
    /// Anchor centres (normalised).
    anchors: Vec<[f32; 2]>,
    /// YuNet, when installed beside the bundle: the faces of [`FaceModel::detect_all`] and
    /// [`FaceModel::detect_near`] (Blur Faces, Auto Reframe). BlazeFace keeps finding the face
    /// a mesh is fitted to (face tracking).
    yunet: Option<crate::yunet::YuNet>,
}

/// The score a YuNet face needs (OpenCV's demo keeps 0.9; measured on 60 sampled frames
/// of two long clips, 0.6 found 97 % of the visible faces, 0.7 94 %, 0.8 78 % on the crowded
/// one; a single weak sighting is still dropped when the faces are linked into tracks).
pub const YUNET_SCORE: f32 = 0.6;

/// SSD anchor centres: per stride group, `fm×fm` cells with two anchors per layer each.
fn anchors() -> Vec<[f32; 2]> {
    let mut out = vec![];
    for (stride, layers) in [(8usize, 1usize), (16, 3)] {
        let fm = DET_SIZE.div_ceil(stride);
        for y in 0..fm {
            for x in 0..fm {
                for _ in 0..2 * layers {
                    out.push([(x as f32 + 0.5) / fm as f32, (y as f32 + 0.5) / fm as f32]);
                }
            }
        }
    }
    out
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// Weighted non-maximum suppression: each cluster of overlapping detections becomes their
/// score-weighted average, with the best score.
fn weighted_nms(mut dets: Vec<Detection>) -> Vec<Detection> {
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut out = vec![];
    while let Some(top) = dets.first().copied() {
        // `top` always joins its own cluster: its overlap with itself is 0 for a degenerate box
        // (NaN or zero area), so partitioning it with the rest would never shrink `dets`.
        let (mut cluster, rest): (Vec<Detection>, Vec<Detection>) = dets.into_iter().skip(1).partition(|d| iou(&d.bbox, &top.bbox) > NMS_IOU);
        dets = rest;
        cluster.insert(0, top);
        let total: f32 = cluster.iter().map(|d| d.score).sum();
        if total <= 0.0 {
            out.push(top);
            continue;
        }
        let mut avg = Detection { bbox: [0.0; 4], keypoints: [[0.0; 2]; 6], score: top.score };
        for d in &cluster {
            let k = d.score / total;
            for i in 0..4 {
                avg.bbox[i] += d.bbox[i] * k;
            }
            for (a, p) in avg.keypoints.iter_mut().zip(&d.keypoints) {
                a[0] += p[0] * k;
                a[1] += p[1] * k;
            }
        }
        out.push(avg);
    }
    out
}

/// The crop a face's mesh is computed in: `bbox` grown to a square 1.5× its long side, turned so
/// `from → to` is level.
fn roi_of(bbox: [f32; 4], from: [f32; 2], to: [f32; 2]) -> Roi {
    Roi {
        center: [(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0],
        size: (bbox[2] - bbox[0]).max(bbox[3] - bbox[1]) * ROI_SCALE,
        angle: (to[1] - from[1]).atan2(to[0] - from[0]),
    }
}

fn bounds(points: &[[f32; 2]]) -> [f32; 4] {
    points
        .iter()
        .fold([f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])])
}

impl FaceLandmarker {
    /// From the official `face_landmarker.task` bundle (a zip archive of `.tflite` models).
    pub fn from_task(bytes: &[u8]) -> Result<FaceLandmarker> {
        let detector = Model::read(&crate::pt::zip_file(bytes, DETECTOR)?)?;
        let mesh = Model::read(&crate::pt::zip_file(bytes, MESH)?)?;
        let anchors = anchors();
        if detector.input_shape(0) != Some(&[1, DET_SIZE, DET_SIZE, 3]) || detector.output(0).map(|o| o.0) != Some(&[1, anchors.len(), 16]) {
            return Err("unexpected face detector".into());
        }
        if mesh.input_shape(0) != Some(&[1, MESH_SIZE, MESH_SIZE, 3]) || mesh.output(0).map(|o| o.0.iter().product::<usize>()) != Some(MESH_POINTS * 3) {
            return Err("unexpected face mesh".into());
        }
        Ok(FaceLandmarker { detector, mesh, anchors, yunet: None })
    }

    /// With YuNet ([`crate::yunet::FILE`], checked against its SHA-256) finding the faces
    /// of [`FaceModel::detect_all`] / [`FaceModel::detect_near`].
    pub fn with_yunet(mut self, bytes: &[u8]) -> Result<FaceLandmarker> {
        self.yunet = Some(crate::yunet::YuNet::from_onnx(bytes)?);
        Ok(self)
    }

    /// Whether YuNet finds the faces.
    pub fn has_yunet(&self) -> bool {
        self.yunet.is_some()
    }

    /// Faces in the square `roi` of a frame (frame pixels), best first.
    pub fn detect(&self, rgb: &[[f32; 3]], w: usize, h: usize, roi: &Roi) -> Result<Vec<Detection>> {
        self.detect_scored(rgb, w, h, roi, MIN_SCORE)
    }

    /// [`Self::detect`] with its own score threshold.
    fn detect_scored(&self, rgb: &[[f32; 3]], w: usize, h: usize, roi: &Roi, min_score: f32) -> Result<Vec<Detection>> {
        let x = crop(rgb, w, h, roi, DET_SIZE, [-1.0, 1.0], Border::Zero);
        let out = self.detector.run(&[&x])?;
        let (Some(reg), Some(cls)) = (out.first(), out.get(1)) else { return Err("face detector: missing outputs".into()) };
        let s = DET_SIZE as f32;
        let mut dets = vec![];
        for (i, a) in self.anchors.iter().enumerate() {
            let (Some(r), Some(&c)) = (reg.get(i * 16..i * 16 + 16), cls.get(i)) else { break };
            let score = sigmoid(c.clamp(-100.0, 100.0));
            if score < min_score {
                continue;
            }
            let (cx, cy, bw, bh) = (r[0] / s + a[0], r[1] / s + a[1], r[2] / s, r[3] / s);
            let to = |u: f32, v: f32| roi.to_frame(u, v);
            let corners =
                [to(cx - bw / 2.0, cy - bh / 2.0), to(cx + bw / 2.0, cy - bh / 2.0), to(cx - bw / 2.0, cy + bh / 2.0), to(cx + bw / 2.0, cy + bh / 2.0)];
            let mut keypoints = [[0.0f32; 2]; 6];
            for (k, p) in keypoints.iter_mut().enumerate() {
                *p = to(r[4 + 2 * k] / s + a[0], r[5 + 2 * k] / s + a[1]);
            }
            dets.push(Detection { bbox: bounds(&corners), keypoints, score });
        }
        Ok(weighted_nms(dets))
    }

    /// The face mesh in `roi`: 478 points (frame pixels) and the presence score.
    pub fn mesh(&self, rgb: &[[f32; 3]], w: usize, h: usize, roi: &Roi) -> Result<Face> {
        let x = crop(rgb, w, h, roi, MESH_SIZE, [0.0, 1.0], Border::Replicate);
        let out = self.mesh.run(&[&x])?;
        let (Some(pts), Some(flag)) = (out.first(), out.get(1).and_then(|f| f.first())) else { return Err("face mesh: missing outputs".into()) };
        let s = MESH_SIZE as f32;
        let points = pts.as_chunks::<3>().0.iter().take(MESH_POINTS).map(|p| roi.to_frame(p[0] / s, p[1] / s)).collect();
        Ok(Face { points, score: sigmoid(*flag) })
    }

    /// The crop that frames a face found earlier.
    fn roi_of_face(face: &Face) -> Option<Roi> {
        let (a, b) = (face.points.get(EYE_LINE[0])?, face.points.get(EYE_LINE[1])?);
        Some(roi_of(bounds(&face.points), *a, *b))
    }

    /// The mesh from `roi`, refined once from its own points (a detector box is coarse).
    fn mesh_refined(&self, rgb: &[[f32; 3]], w: usize, h: usize, roi: &Roi) -> Result<Option<Face>> {
        let first = self.mesh(rgb, w, h, roi)?;
        if first.score < MIN_SCORE {
            return Ok(None);
        }
        let Some(r) = Self::roi_of_face(&first) else { return Ok(None) };
        let refined = self.mesh(rgb, w, h, &r)?;
        Ok(Some(if refined.score >= MIN_SCORE { refined } else { first }))
    }
}

impl FaceModel for FaceLandmarker {
    fn info(&self) -> &'static ModelInfo {
        &FACE_LANDMARKER
    }

    fn topology(&self) -> &'static Topology {
        &TOPOLOGY
    }

    fn find(&self, rgb: &[[f32; 3]], w: usize, h: usize, region: [f32; 4]) -> Result<Option<Face>> {
        let inside = |d: &Detection| {
            let c = [(d.bbox[0] + d.bbox[2]) / 2.0, (d.bbox[1] + d.bbox[3]) / 2.0];
            c[0] >= region[0] && c[0] <= region[2] && c[1] >= region[1] && c[1] <= region[3]
        };
        // Around the region first (a face filling the mask), then the whole frame (a small face).
        let side = (region[2] - region[0]).max(region[3] - region[1]);
        let around = Roi { center: [(region[0] + region[2]) / 2.0, (region[1] + region[3]) / 2.0], size: side * ROI_SCALE, angle: 0.0 };
        let whole = Roi { center: [w as f32 / 2.0, h as f32 / 2.0], size: w.max(h) as f32, angle: 0.0 };
        for roi in [around, whole] {
            if !roi.size.is_finite() || roi.size <= 4.0 {
                continue;
            }
            if let Some(d) = self.detect(rgb, w, h, &roi)?.into_iter().find(inside) {
                return self.mesh_refined(rgb, w, h, &roi_of(d.bbox, d.keypoints[0], d.keypoints[1]));
            }
        }
        Ok(None)
    }

    /// The whole frame plus overlapping squares the frame's short side tall (a face that
    /// is small in a wide frame is found in its square), merged. and smaller squares down to
    /// [`MIN_TILE`] ([`tiles`]): the detector is the short-range one (faces filling an eighth of
    /// its 128 px input or more), so a face in a medium or wide shot was too small in every square
    /// it saw and was never found. The smaller squares take a higher score ([`SMALL_SCORE`]): a
    /// patch of wall blown up to the detector's input looks like a face more often.
    fn detect_all(&self, rgb: &[[f32; 3]], w: usize, h: usize) -> Result<Vec<([f32; 4], f32)>> {
        // YuNet sees the whole frame at once, faces from about 10 px (it was made for it).
        if let Some(y) = &self.yunet {
            return y.detect(rgb, w, h, YUNET_SCORE);
        }
        let rois: Vec<(Roi, f32)> = tiles(w as f32, h as f32, MIN_TILE).into_iter().map(|r| (r, score_for(&r, w, h))).collect();
        self.detect_tiles(rgb, w, h, &rois)
    }

    /// The quick search between two full ones: the frame and its short-side squares, and a
    /// square [`NEAR_SCALE`] times each box in `near` (faces found on a frame close in time), where
    /// such a face fills a quarter of the detector's input.
    fn detect_near(&self, rgb: &[[f32; 3]], w: usize, h: usize, near: &[[f32; 4]]) -> Result<Vec<([f32; 4], f32)>> {
        // With YuNet a whole-frame search is as quick as this one.
        if self.yunet.is_some() {
            return self.detect_all(rgb, w, h);
        }
        let (wf, hf) = (w as f32, h as f32);
        let mut rois: Vec<(Roi, f32)> = tiles(wf, hf, wf.min(hf)).into_iter().map(|r| (r, MIN_SCORE)).collect();
        rois.extend(near.iter().filter(|b| b.iter().all(|v| v.is_finite())).take(MAX_TILES).map(|b| {
            let side = ((b[2] - b[0]).max(b[3] - b[1]) * NEAR_SCALE).max(MIN_TILE.min(wf.min(hf)));
            (Roi { center: [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0], size: side, angle: 0.0 }, NEAR_SCORE)
        }));
        self.detect_tiles(rgb, w, h, &rois)
    }

    fn follow(&self, rgb: &[[f32; 3]], w: usize, h: usize, prev: &Face) -> Result<Option<Face>> {
        let Some(roi) = Self::roi_of_face(prev) else { return Ok(None) };
        let face = self.mesh(rgb, w, h, &roi)?;
        if face.score >= MIN_SCORE {
            return Ok(Some(face));
        }
        // Lost by the mesh (a fast move): look for it again near where it was.
        let b = bounds(&prev.points);
        let (gw, gh) = ((b[2] - b[0]) * 0.5, (b[3] - b[1]) * 0.5);
        self.find(rgb, w, h, [b[0] - gw, b[1] - gh, b[2] + gw, b[3] + gh])
    }
}

/// The smallest square (analysis pixels) faces are looked for in: faces from about 19 px
/// (about 57 px in a 1080p frame analysed at 640 px).
pub const MIN_TILE: f32 = 150.0;
/// The most squares one frame is searched in.
pub const MAX_TILES: usize = 96;
/// The score a face found in a square smaller than the frame's short side needs (measured
/// on sampled frames of two long clips: real small faces scored 0.8-0.96, blown-up patches of
/// wall and clothes mostly 0.4-0.65).
pub const SMALL_SCORE: f32 = 0.7;
/// The score a face near one found a moment ago needs (it is where a face was).
pub const NEAR_SCORE: f32 = 0.55;
/// A square around a known face is this many times its size.
const NEAR_SCALE: f32 = 4.0;
/// Each smaller level of squares is this much smaller than the one before.
const LEVEL: f32 = 1.5;
/// Neighbouring squares of a level overlap by this share of their side.
const OVERLAP: f32 = 0.4;

/// The squares a `w` × `h` frame is searched in: the whole frame, squares the short side
/// tall, then levels each [`LEVEL`] times smaller down to `min` pixels, the squares of a level
/// overlapping by [`OVERLAP`] (a face up to that share of a square is wholly inside one of them).
/// At most [`MAX_TILES`].
pub fn tiles(w: f32, h: f32, min: f32) -> Vec<Roi> {
    if !(w.is_finite() && h.is_finite()) || w < 1.0 || h < 1.0 {
        return vec![];
    }
    let mut rois = vec![Roi { center: [w / 2.0, h / 2.0], size: w.max(h), angle: 0.0 }];
    let mut side = w.min(h);
    let min = if min.is_finite() { min.max(16.0) } else { 16.0 };
    while side >= min {
        let step = side * (1.0 - OVERLAP);
        let count = |len: f32| ((len - side).max(0.0) / step).ceil() as usize + 1;
        let (nx, ny) = (count(w), count(h));
        if rois.len() + nx * ny > MAX_TILES {
            break;
        }
        let at = |k: usize, n: usize, len: f32| if n <= 1 { len / 2.0 } else { side / 2.0 + (len - side) * k as f32 / (n - 1) as f32 };
        for j in 0..ny {
            for i in 0..nx {
                rois.push(Roi { center: [at(i, nx, w), at(j, ny, h)], size: side, angle: 0.0 });
            }
        }
        side /= LEVEL;
    }
    rois
}

/// The score a face found in `roi` of a `w` × `h` frame needs: MediaPipe's in the frame and
/// its short-side squares, [`SMALL_SCORE`] in smaller ones.
pub fn score_for(roi: &Roi, w: usize, h: usize) -> f32 {
    if roi.size + 0.5 >= w.min(h) as f32 { MIN_SCORE } else { SMALL_SCORE }
}

impl FaceLandmarker {
    /// The faces of every square in `rois` above its score, merged where they overlap.
    fn detect_tiles(&self, rgb: &[[f32; 3]], w: usize, h: usize, rois: &[(Roi, f32)]) -> Result<Vec<([f32; 4], f32)>> {
        let mut all = vec![];
        for (roi, min_score) in rois {
            all.extend(self.detect_scored(rgb, w, h, roi, *min_score)?);
        }
        Ok(weighted_nms(all).into_iter().map(|d| (d.bbox, d.score)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_match_the_detector_layout() {
        let a = anchors();
        assert_eq!(a.len(), 896);
        // Stride 8: 16×16 cells, two anchors each; then stride 16: 8×8 cells, six each.
        assert_eq!(a[0], [0.5 / 16.0, 0.5 / 16.0]);
        assert_eq!(a[1], a[0]);
        assert_eq!(a[2], [1.5 / 16.0, 0.5 / 16.0]);
        assert_eq!(a[512], [0.5 / 8.0, 0.5 / 8.0]);
        assert_eq!(a[517], a[512]);
        assert_eq!(a[518], [1.5 / 8.0, 0.5 / 8.0]);
    }

    #[test]
    fn nms_averages_overlapping_detections() {
        let d = |x: f32, s: f32| Detection { bbox: [x, 0.0, x + 10.0, 10.0], keypoints: [[x, 0.0]; 6], score: s };
        let out = weighted_nms(vec![d(0.0, 0.9), d(1.0, 0.9), d(50.0, 0.6)]);
        assert_eq!(out.len(), 2);
        assert!((out[0].bbox[0] - 0.5).abs() < 1e-5 && out[0].score == 0.9);
        assert_eq!(out[1].bbox[0], 50.0);
    }

    /// A degenerate box (NaN or zero area) overlaps nothing, not even itself: each still becomes
    /// its own output instead of looping forever.
    #[test]
    fn nms_terminates_on_degenerate_boxes() {
        let d = Detection { bbox: [f32::NAN; 4], keypoints: [[f32::NAN; 2]; 6], score: 0.7 };
        assert_eq!(weighted_nms(vec![d, d, d]).len(), 3);
        let z = Detection { bbox: [0.0; 4], keypoints: [[0.0; 2]; 6], score: 0.0 };
        assert_eq!(weighted_nms(vec![z, z]).len(), 2);
        let n = Detection { bbox: [0.0; 4], keypoints: [[0.0; 2]; 6], score: f32::NAN };
        assert_eq!(weighted_nms(vec![n, z, d]).len(), 3);
    }

    /// The official bundle (`EFFECTCRAFT_FACE_LANDMARKER` = path to `face_landmarker.task`) on a
    /// fixed input matches TensorFlow Lite's own interpreter (`ai-edge-litert` 2.2.0, run once
    /// to record these sums).
    #[test]
    fn matches_tensorflow_lite_on_the_official_weights() {
        let Some(path) = std::env::var_os("EFFECTCRAFT_FACE_LANDMARKER") else { return };
        let bytes = std::fs::read(path).unwrap();
        let m = FaceLandmarker::from_task(&bytes).unwrap();
        let input = |n: usize| -> Vec<f32> { (0..n).map(|i| ((i as f32) * 0.013).sin() * 0.5).collect() };
        let close = |got: &[f32], want: f64| {
            let s: f64 = got.iter().map(|v| *v as f64).sum();
            assert!((s - want).abs() <= 1e-5 * want.abs().max(1.0), "{s} vs {want}");
        };
        let d = m.detector.run(&[&input(DET_SIZE * DET_SIZE * 3)]).unwrap();
        close(&d[0], 54_202.040_273);
        close(&d[1], -3_061.866_384);
        let y = m.mesh.run(&[&input(MESH_SIZE * MESH_SIZE * 3)]).unwrap();
        close(&y[0], 119_864.749_257);
        close(&y[1], -19.777_233);
    }

    /// A face from 20 px up anywhere in a 640 × 360 analysis frame lies wholly inside a
    /// square it fills at least an eighth of (what the short-range detector needs); before, the
    /// smallest square was the frame's short side (a face under 45 px was too small in all of
    /// them). The count stays bounded.
    #[test]
    fn every_face_size_has_a_square_it_fills() {
        let (w, h) = (640.0f32, 360.0f32);
        let rois = tiles(w, h, MIN_TILE);
        assert!(rois.len() <= 40 && rois.len() > 10, "{}", rois.len());
        let mut k = 0u32;
        for size in [20.0f32, 25.0, 40.0, 70.0, 120.0, 200.0, 330.0] {
            for _ in 0..40 {
                k = k.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let x = (k >> 8) as f32 / (1u32 << 24) as f32 * (w - size);
                k = k.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let y = (k >> 8) as f32 / (1u32 << 24) as f32 * (h - size);
                let fits = rois.iter().any(|r| {
                    let half = r.size / 2.0;
                    let inside = x >= r.center[0] - half - 0.5
                        && x + size <= r.center[0] + half + 0.5
                        && y >= r.center[1] - half - 0.5
                        && y + size <= r.center[1] + half + 0.5;
                    inside && size / r.size >= 0.125
                });
                assert!(fits, "a {size} px face at {x},{y}");
            }
        }
        // The old search (the frame and its short-side squares) had nothing for a small face.
        let old = tiles(w, h, h);
        assert!(old.iter().all(|r| 25.0 / r.size < 0.125));
        assert!(tiles(f32::NAN, 10.0, MIN_TILE).is_empty() && tiles(0.0, 0.0, MIN_TILE).is_empty());
        assert!(tiles(100_000.0, 100_000.0, 1.0).len() <= MAX_TILES);
    }

    /// One face seen by several overlapping squares (offset a little, or cut by a square's
    /// edge) is one face after merging; two faces side by side stay two; each square's own score
    /// applies (a small square's weak find is dropped, the frame's is kept).
    #[test]
    fn faces_from_overlapping_squares_merge() {
        let d = |x: f32, w: f32, s: f32| Detection { bbox: [x, 100.0, x + w, 140.0], keypoints: [[x, 100.0]; 6], score: s };
        let merged = weighted_nms(vec![d(200.0, 40.0, 0.92), d(202.0, 40.0, 0.85), d(200.0, 26.0, 0.75), d(300.0, 40.0, 0.9)]);
        assert_eq!(merged.len(), 2, "{merged:?}");
        assert!(merged.iter().any(|m| (m.bbox[0] - 200.0).abs() < 2.0 && m.score == 0.92));
        let frame = Roi { center: [320.0, 180.0], size: 640.0, angle: 0.0 };
        let small = Roi { center: [100.0, 100.0], size: 160.0, angle: 0.0 };
        assert_eq!((score_for(&frame, 640, 360), score_for(&small, 640, 360)), (MIN_SCORE, SMALL_SCORE));
        let short = Roi { center: [180.0, 180.0], size: 360.0, angle: 0.0 };
        assert_eq!(score_for(&short, 640, 360), MIN_SCORE);
    }

    /// The real model on frames given as raw RGB (`EFFECTCRAFT_FACE_LANDMARKER`, a folder
    /// `EFFECTCRAFT_FACE_FRAMES` of `*.rgb` at `EFFECTCRAFT_FACE_FRAME_SIZE` = `640x360`): faces
    /// per frame the old search and the new one find, and the time each takes. Skipped otherwise.
    #[test]
    fn faces_found_on_real_frames() {
        let (Some(task), Some(dir)) = (std::env::var_os("EFFECTCRAFT_FACE_LANDMARKER"), std::env::var_os("EFFECTCRAFT_FACE_FRAMES")) else { return };
        let size = std::env::var("EFFECTCRAFT_FACE_FRAME_SIZE").unwrap_or_else(|_| "640x360".into());
        let (w, h): (usize, usize) = size.split_once('x').map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap())).unwrap();
        let m = FaceLandmarker::from_task(&std::fs::read(task).unwrap()).unwrap();
        let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "rgb")).collect();
        files.sort();
        let (mut old_n, mut new_n, mut t_old, mut t_new) = (0, 0, 0.0, 0.0);
        for f in &files {
            let b = std::fs::read(f).unwrap();
            let rgb: Vec<[f32; 3]> = b.as_chunks::<3>().0.iter().map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]).collect();
            let t0 = std::time::Instant::now();
            let coarse: Vec<(Roi, f32)> = tiles(w as f32, h as f32, w.min(h) as f32).into_iter().map(|r| (r, MIN_SCORE)).collect();
            let old = m.detect_tiles(&rgb, w, h, &coarse).unwrap();
            let t1 = std::time::Instant::now();
            let new = m.detect_all(&rgb, w, h).unwrap();
            let t2 = std::time::Instant::now();
            t_old += (t1 - t0).as_secs_f64();
            t_new += (t2 - t1).as_secs_f64();
            old_n += old.len();
            new_n += new.len();
            let fmt =
                |v: &[([f32; 4], f32)]| v.iter().map(|(b, s)| format!("[{:.0},{:.0} {:.0}px {:.2}]", b[0], b[1], b[3] - b[1], s)).collect::<Vec<_>>().join(" ");
            eprintln!("{}: old {} {} | new {} {}", f.file_name().unwrap().to_string_lossy(), old.len(), fmt(&old), new.len(), fmt(&new));
        }
        eprintln!(
            "frames {} faces old {old_n} new {new_n}; seconds a frame old {:.3} new {:.3}",
            files.len(),
            t_old / files.len() as f64,
            t_new / files.len() as f64
        );
    }

    /// The squares search (BlazeFace) and YuNet on real frames (as
    /// [`faces_found_on_real_frames`], plus `EFFECTCRAFT_YUNET` = path to the export): per frame,
    /// the faces each finds (YuNet at three scores), and the time a frame each takes.
    #[test]
    fn detectors_compared_on_real_frames() {
        let (Some(task), Some(yn), Some(dir)) =
            (std::env::var_os("EFFECTCRAFT_FACE_LANDMARKER"), std::env::var_os("EFFECTCRAFT_YUNET"), std::env::var_os("EFFECTCRAFT_FACE_FRAMES"))
        else {
            return;
        };
        let size = std::env::var("EFFECTCRAFT_FACE_FRAME_SIZE").unwrap_or_else(|_| "640x360".into());
        let (w, h): (usize, usize) = size.split_once('x').map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap())).unwrap();
        let squares = FaceLandmarker::from_task(&std::fs::read(&task).unwrap()).unwrap();
        let yunet = FaceLandmarker::from_task(&std::fs::read(&task).unwrap()).unwrap().with_yunet(&std::fs::read(yn).unwrap()).unwrap();
        let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "rgb")).collect();
        files.sort();
        let fmt = |v: &[&([f32; 4], f32)]| v.iter().map(|(b, s)| format!("{:.0},{:.0},{:.0}:{:.2}", b[0], b[1], b[3] - b[1], s)).collect::<Vec<_>>().join(" ");
        let (mut t_sq, mut t_yn) = (0.0, 0.0);
        for f in &files {
            let b = std::fs::read(f).unwrap();
            let rgb: Vec<[f32; 3]> = b.as_chunks::<3>().0.iter().map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]).collect();
            let t0 = std::time::Instant::now();
            let sq = squares.detect_all(&rgb, w, h).unwrap();
            let t1 = std::time::Instant::now();
            let all = yunet.yunet.as_ref().unwrap().detect(&rgb, w, h, 0.5).unwrap();
            t_sq += (t1 - t0).as_secs_f64();
            t_yn += t1.elapsed().as_secs_f64();
            let mut line = format!("{}: current {} [{}]", f.file_name().unwrap().to_string_lossy(), sq.len(), fmt(&sq.iter().collect::<Vec<_>>()));
            for s in [8u32, 7, 6] {
                let d: Vec<_> = all.iter().filter(|x| x.1 >= s as f32 / 10.0).collect();
                line += &format!(" | full:yunet{s} {} [{}]", d.len(), fmt(&d));
            }
            eprintln!("{line}");
        }
        let n = files.len().max(1) as f64;
        eprintln!("TOTAL seconds a frame: squares {:.3}, yunet {:.3}", t_sq / n, t_yn / n);
    }

    #[test]
    fn topology_indices_are_mesh_points() {
        assert!(TOPOLOGY.outline.iter().chain(TOPOLOGY.landmarks.iter().map(|l| &l.1)).all(|&i| i < MESH_POINTS));
        assert_eq!(TOPOLOGY.outline.len(), 36);
    }
}
