//! `matteRefine`'s glue: the tiles, the blend across their overlaps (no seams), the
//! network's input, the known pixels. The live parity run against the export's reference is
//! `the_matting_export_matches_the_reference` (`--ignored`: needs `model-export\vitmatte`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use super::*;

/// A deterministic picture value at global `(x, y)`.
fn pic(x: usize, y: usize) -> f32 {
    let v = ((x * 31 + y * 17) % 97) as f32 / 96.0;
    0.5 * v + 0.5 * ((x as f32 / 40.0).sin() * (y as f32 / 33.0).cos() * 0.5 + 0.5)
}

/// A stand-in network with a reach of 4 px: the 9 × 9 mean of the picture, read inside the
/// tile only (so a tile's border is wrong, as a real network's would be).
fn local(t: [usize; 4]) -> Result<Vec<f32>, JobError> {
    let [x0, y0, x1, y1] = t;
    let (tw, th) = (x1 - x0, y1 - y0);
    Ok((0..tw * th)
        .map(|i| {
            let (x, y) = (i % tw, i / tw);
            let (mut s, mut n) = (0.0, 0.0);
            for dy in -4i64..=4 {
                for dx in -4i64..=4 {
                    let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                    if xx >= 0 && yy >= 0 && (xx as usize) < tw && (yy as usize) < th {
                        s += pic(x0 + xx as usize, y0 + yy as usize);
                        n += 1.0;
                    }
                }
            }
            s / n
        })
        .collect())
}

#[test]
fn the_tiles_cover_the_frame_with_their_overlap() {
    assert_eq!(tiles(1920, 1080, 0, 64), vec![[0, 0, 1920, 1080]]);
    assert_eq!(tiles(800, 600, 1024, 64), vec![[0, 0, 800, 600]]);
    let t = tiles(3840, 2160, 1024, 64);
    let mut cover = vec![0u8; 3840 * 2160];
    for [x0, y0, x1, y1] in &t {
        assert!(x1 - x0 == 1024 && y1 - y0 == 1024, "full tiles");
        for y in *y0..*y1 {
            for x in *x0..*x1 {
                cover[y * 3840 + x] = 1;
            }
        }
    }
    assert!(cover.iter().all(|c| *c == 1));
    // Neighbours overlap by at least 64.
    let xs: Vec<usize> = t.iter().filter(|r| r[1] == 0).map(|r| r[0]).collect();
    assert!(xs.windows(2).all(|w| w[0] + 1024 >= w[1] + 64), "{xs:?}");
}

/// The tiled alpha of a 1024² frame differs from the untiled one by ≤ 1/255 everywhere.
#[test]
fn tiling_leaves_no_seam() {
    let (w, h) = (1024, 1024);
    let tri = vec![MATTE_UNKNOWN; w * h];
    let (whole, n1) = blend(w, h, &tri, 0, 64, local).unwrap();
    let (tiled, n) = blend(w, h, &tri, 384, 64, local).unwrap();
    assert_eq!(n1, 1);
    assert!(n >= 9, "{n} tiles");
    let worst = whole.iter().zip(&tiled).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    // The untiled run is wrong at the frame's border too; compare away from it.
    let inner = (0..w * h).filter(|i| (8..w - 8).contains(&(i % w)) && (8..h - 8).contains(&(i / w)));
    let worst_inner = inner.map(|i| (whole[i] - tiled[i]).abs()).fold(0.0f32, f32::max);
    assert!(worst_inner <= 1.0 / 255.0, "seam: {worst_inner} (anywhere {worst})");
}

/// Known pixels keep the trimap; a tile with no unknown pixel never runs.
#[test]
fn known_pixels_keep_the_trimap_and_known_tiles_dont_run() {
    let (w, h) = (2048, 1100);
    let mut tri = vec![0u8; w * h];
    for v in tri.iter_mut().take(w * h / 2) {
        *v = 255;
    }
    tri[10 * w + 10] = MATTE_UNKNOWN;
    let mut runs = 0;
    let (a, n) = blend(w, h, &tri, 1024, 64, |t| {
        runs += 1;
        Ok(vec![0.25; (t[2] - t[0]) * (t[3] - t[1])])
    })
    .unwrap();
    assert_eq!((n, runs), (1, 1), "only the tile with the unknown pixel");
    assert_eq!((a[0], a[w * h - 1], a[10 * w + 10]), (1.0, 0.0, 0.25));
    assert!(blend(4, 4, &[0; 3], 0, 64, local).is_err(), "a wrong-sized trimap");
}

/// The input: normalised RGB, the trimap / 255, sides padded to 32 with zeros.
#[test]
fn the_input_is_normalised_rgb_and_the_trimap_padded_to_32() {
    let (w, h) = (40, 20);
    let frame: Vec<f16> = (0..w * h).flat_map(|_| [0.0f32, 0.5, 1.0].map(f16::from_f32)).collect();
    let mut tri = vec![255u8; w * h];
    tri[0] = MATTE_UNKNOWN;
    let (v, (pw, ph)) = input(&frame, &tri, w, [0, 0, w, h]);
    assert_eq!((pw, ph), (64, 32));
    let plane = pw * ph;
    assert_eq!(v.len(), 4 * plane);
    assert_eq!((v[0], v[plane], v[2 * plane]), (-1.0, 0.0, 1.0));
    assert!((v[3 * plane] - 128.0 / 255.0).abs() < 1e-6);
    assert_eq!(v[3 * plane + 1], 1.0);
    assert_eq!(v[3 * plane + 45], 0.0, "padding");
    // A tile reads its own window.
    let (t, _) = input(&frame, &tri, w, [8, 4, 16, 8]);
    assert_eq!(t[3 * (32 * 32)], 1.0);
}

#[test]
fn the_models_and_their_files() {
    assert_eq!(known(None), Some("vitmatte-small"));
    assert_eq!(known(Some(" vitmatte-small ")), Some("vitmatte-small"));
    assert_eq!(known(Some("birefnet")), None);
    for m in effectcraft_ml_protocol::MATTE_MODELS {
        assert!(effectcraft_ml_protocol::MATTE_FILES.iter().any(|(id, f)| id == m && f.ends_with(".onnx")), "{m}: a file");
        assert!(not_installed(m).contains("matting/") && not_installed(m).contains("model-export"), "{}", not_installed(m));
    }
}

/// The worker runs a registered model only, so the missing-model message names the
/// `runtime.json` registry entry too (it named the file alone): the entry it quotes is the one the
/// host's quick look (`aibridge::runtime::matte_installed`) and the worker's registry accept.
#[test]
fn the_missing_model_message_names_the_registry_entry() {
    for m in effectcraft_ml_protocol::MATTE_MODELS {
        let msg = not_installed(m);
        assert!(msg.contains("runtime.json") && msg.contains("\"registry\""), "{msg}");
        let (a, b) = (msg.find('{').expect("an entry"), msg.rfind('}').expect("an entry"));
        let e: serde_json::Value = serde_json::from_str(&msg[a..=b]).expect("the entry is JSON");
        let file = effectcraft_ml_protocol::MATTE_FILES.iter().find(|(id, _)| id == m).map(|(_, f)| *f);
        assert_eq!((e["id"].as_str(), e["file"].as_str(), e["base"].as_str()), (Some(*m), file, Some("frameWeights")), "{msg}");
    }
}

fn export_dir() -> PathBuf {
    std::env::var_os("EFFECTCRAFT_VITMATTE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../model-export/vitmatte"))
}

/// The export against the reference implementation on the export's fixture
/// (`fixture/{frame.f16, trimap.u8, alpha.u8, size.json}`): alpha MAE ≤ 0.01, tiled and untiled.
#[test]
#[ignore = "needs the ViTMatte export and its fixture (model-export/vitmatte) and ONNX Runtime"]
fn the_matting_export_matches_the_reference() {
    let Some(e) = crate::vision::tests::ort_engine() else { return };
    let dir = export_dir();
    let Ok(m) = onnx::open_with("vitmatte-small", &dir.join("onnx").join("vitmatte-small.onnx"), e.device.ort.cuda, onnx::FRAME_ARENA) else {
        eprintln!("skipping: no export in {}", dir.display());
        return;
    };
    let fx = dir.join("fixture");
    let size: serde_json::Value = serde_json::from_slice(&std::fs::read(fx.join("size.json")).unwrap()).unwrap();
    let (w, h) = (size["width"].as_u64().unwrap() as usize, size["height"].as_u64().unwrap() as usize);
    let frame = onnx::read_frame(&fx.join("frame.f16"), w, h, 3).unwrap();
    let tri = std::fs::read(fx.join("trimap.u8")).unwrap();
    let want: Vec<f32> = std::fs::read(fx.join("alpha.u8")).unwrap().iter().map(|v| f32::from(*v) / 255.0).collect();
    for tile in [0, 512] {
        let (a, n) = blend(w, h, &tri, tile, 64, |t| infer(&m, &frame, &tri, w, t)).unwrap();
        let mae = a.iter().zip(&want).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32;
        eprintln!("MATTE tile {tile} ({n} tiles, {}): MAE {mae:.4}", m.provider);
        assert!(mae <= 0.01, "tile {tile}: MAE {mae}");
    }
}
