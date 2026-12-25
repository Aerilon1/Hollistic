//! OpenCV Zoo's YuNet face detector (`face_detection_yunet_2023mar.onnx`, MIT) on real
//! frames, for choosing Blur Faces' detector: per frame, the faces it finds at several scores, in
//! the same log lines as `effectcraft-segment`'s `detectors_compared_on_real_frames`.

use std::path::PathBuf;

use super::onnx;

/// YuNet's strides (its 2023mar export's `cls_8 … kps_32` outputs).
const STRIDES: [usize; 3] = [8, 16, 32];

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih;
    if u > 0.0 { iw * ih / u } else { 0.0 }
}

/// Boxes `[x0, y0, x1, y1]` and scores decoded as OpenCV's `FaceDetectorYN` does: score
/// `√(cls·obj)`, centre `(cell + offset)·stride`, size `exp(·)·stride`; plain NMS at 0.3.
fn decode(outs: &[(String, Vec<usize>, Vec<f32>)], pw: usize, ph: usize, min: f32) -> Vec<([f32; 4], f32)> {
    let get = |name: &str| outs.iter().find(|o| o.0 == name).map(|o| o.2.as_slice());
    let mut dets = vec![];
    for s in STRIDES {
        let (Some(cls), Some(obj), Some(bbox)) = (get(&format!("cls_{s}")), get(&format!("obj_{s}")), get(&format!("bbox_{s}"))) else { continue };
        let cols = pw / s;
        for (i, (c, o)) in cls.iter().zip(obj).enumerate() {
            let score = (c.clamp(0.0, 1.0) * o.clamp(0.0, 1.0)).sqrt();
            if score < min {
                continue;
            }
            let Some(b) = bbox.get(i * 4..i * 4 + 4) else { break };
            let (r, col) = ((i / cols) as f32, (i % cols) as f32);
            let (cx, cy) = ((col + b[0]) * s as f32, (r + b[1]) * s as f32);
            let (w, h) = (b[2].exp() * s as f32, b[3].exp() * s as f32);
            dets.push(([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], score));
        }
    }
    let _ = ph;
    dets.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut keep: Vec<([f32; 4], f32)> = vec![];
    for d in dets {
        if keep.iter().all(|k| iou(&k.0, &d.0) <= 0.3) {
            keep.push(d);
        }
    }
    keep
}

/// `EFFECTCRAFT_YUNET` = the export, `EFFECTCRAFT_FACE_FRAMES` = a folder of raw RGB `*.rgb` at
/// `EFFECTCRAFT_FACE_FRAME_SIZE` (`640x360`), ONNX Runtime as for the other live tests
/// (`EFFECTCRAFT_ORT_DIR`); `EFFECTCRAFT_YUNET_CPU=1` runs it on the processor.
#[test]
#[ignore = "needs the YuNet export, frames and ONNX Runtime"]
fn live_yunet_on_frames() {
    let (Some(path), Some(dir)) = (std::env::var_os("EFFECTCRAFT_YUNET"), std::env::var_os("EFFECTCRAFT_FACE_FRAMES")) else { return };
    let Some(e) = super::tests::ort_engine() else { return };
    let size = std::env::var("EFFECTCRAFT_FACE_FRAME_SIZE").unwrap_or_else(|_| "640x360".into());
    let (w, h): (usize, usize) = size.split_once('x').map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap())).unwrap();
    let cuda = e.device.vram().is_some() && std::env::var_os("EFFECTCRAFT_YUNET_CPU").is_none();
    let m = onnx::open("yunet", &PathBuf::from(path), cuda).unwrap();
    let dims = m.inputs.first().map(|i| i.dims.clone()).unwrap_or_default();
    eprintln!("YuNet on {} inputs {:?} outputs {:?}", m.provider, dims, m.outputs);
    // A fixed input size is the export's; else the frame padded to multiples of 32.
    let fixed = |k: usize, v: usize| dims.get(k).copied().filter(|d| *d > 0).map_or(v.div_ceil(32) * 32, |d| d as usize);
    let (pw, ph) = (fixed(3, w), fixed(2, h));
    let scores = [0.9f32, 0.8, 0.7, 0.6, 0.5];
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "rgb")).collect();
    files.sort();
    let (mut totals, mut secs) = (vec![0usize; scores.len()], 0.0f64);
    for f in &files {
        let b = std::fs::read(f).unwrap();
        // BGR, 0-255, NCHW, the frame at the top left of the padded input (scaled down to fit a smaller fixed input).
        let k = (pw as f32 / w as f32).min(ph as f32 / h as f32).min(1.0);
        let mut x = vec![0.0f32; 3 * pw * ph];
        for y in 0..ph {
            for xx in 0..pw {
                let (sx, sy) = ((xx as f32 / k) as usize, (y as f32 / k) as usize);
                if sx >= w || sy >= h {
                    continue;
                }
                let p = (sy * w + sx) * 3;
                for (c, src) in [2usize, 1, 0].iter().enumerate() {
                    x[c * pw * ph + y * pw + xx] = f32::from(b[p + src]);
                }
            }
        }
        let t = std::time::Instant::now();
        let outs = m.run_outputs(&[("input", &x, vec![1, 3, ph, pw])], &[]).unwrap();
        secs += t.elapsed().as_secs_f64();
        let mut line = format!("{}: current 0", f.file_name().unwrap().to_string_lossy());
        for (i, s) in scores.iter().enumerate() {
            let d = decode(&outs, pw, ph, *s);
            totals[i] += d.len();
            let boxes: Vec<String> = d.iter().map(|(b, sc)| format!("{:.0},{:.0},{:.0}:{:.2}", b[0] / k, b[1] / k, (b[3] - b[1]) / k, sc)).collect();
            line += &format!(" | full:yunet{} {} [{}]", (s * 10.0).round() as u32, d.len(), boxes.join(" "));
        }
        eprintln!("{line}");
    }
    let n = files.len().max(1) as f64;
    for (i, s) in scores.iter().enumerate() {
        eprintln!("TOTAL yunet score {s}: {} faces, {:.4}s a frame ({})", totals[i], secs / n, m.provider);
    }
}
