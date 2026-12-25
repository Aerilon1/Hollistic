//! The Object Matte baseline for the SAM 2.1 go / no-go decision: upstream's Object Matte, with MobileSAM and Track Object on, on the SAM 2.1
//! spike's four fixtures from the same first-frame click, through `objectMatte.apply` /
//! `objectMatte.propagate {wait: true}`. Prints, per fixture, the per-frame IoU against SAM 2.1
//! Base+'s PyTorch reference masks (`ref_base_plus`, the masks the parity was measured
//! against) and the seconds per frame. A measurement, not a check: `--ignored`, and it only
//! fails when its inputs are missing.
//!
//! ```text
//! cargo test -p effectcraft-engine --profile gate --test it tests_object_matte_baseline:: -- --ignored --nocapture
//! ```
//!
//! - Fixtures: `EFFECTCRAFT_SAM2_FIXTURES`, else `model-export\sam2\fixtures` next to the
//!   worktree (outside git: `src\NNNNN.png` frames, `fixture.json` with the click,
//!   `ref_base_plus\logits.npy` and `NNNNN.png`).
//! - MobileSAM: the app's models folder (`<settings>\models\mobile_sam.pt`, the settings folder
//!   being `EFFECTCRAFT_CONFIG_DIR` or `%APPDATA%\Hollistic`, as `effectcraft_host::config_dir`
//!   resolves it), loaded through `roto.model.select {wait: true}` as Settings ▸ Roto Brush does;
//!   nothing is saved (the session has no settings folder).
//! - `EFFECTCRAFT_OM_MODELS`: the Roto Brush models to measure, comma-separated (default
//!   `mobilesam`; `classical` is the graph cut).
//! - `EFFECTCRAFT_OM_BASELINE_OUT`: where the overlays of frames 0, 10, 20 and 29 go (default
//!   `%TEMP%\effectcraft-om-baseline`): red = Object Matte only, green = reference only,
//!   yellow = both.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use effectcraft_color::Label;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerSource, build};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

const FPS: i64 = 30;
const LOW: usize = 256;

/// A fixture's frames, read from its PNGs as the footage's frames.
struct Frames {
    dir: PathBuf,
    n: i64,
    cache: Mutex<HashMap<i64, Arc<Image>>>,
}

impl FootageSource for Frames {
    fn frame(&self, _: ItemId, ft: &Footage, t: Tick) -> Option<Arc<Image>> {
        let f = ft.frame_rate.frame_at(t).clamp(0, self.n - 1);
        let mut c = self.cache.lock().ok()?;
        if let Some(img) = c.get(&f) {
            return Some(img.clone());
        }
        let rgba = image::open(self.dir.join(format!("{f:05}.png"))).ok()?.to_rgba8();
        let img = Arc::new(Image::from_rgba8(rgba.width(), rgba.height(), rgba.as_raw()));
        c.insert(f, img.clone());
        Some(img)
    }
}

fn fixtures_dir() -> PathBuf {
    std::env::var_os("EFFECTCRAFT_SAM2_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../model-export/sam2/fixtures"))
}

fn models_dir() -> Option<PathBuf> {
    let settings =
        std::env::var_os("EFFECTCRAFT_CONFIG_DIR").map(PathBuf::from).or_else(|| std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Hollistic")))?;
    Some(settings.join("models"))
}

/// SAM 2's reference logits (`logits.npy`, float32 `[frames, 256, 256]`).
fn read_logits(path: &Path) -> Vec<Vec<f32>> {
    let b = std::fs::read(path).unwrap();
    assert_eq!(&b[..6], b"\x93NUMPY", "{}", path.display());
    let (len, start) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let header = std::str::from_utf8(&b[start..start + len]).unwrap();
    assert!(header.contains("'<f4'") && header.contains("False"), "{header}");
    let data: Vec<f32> = b[start + len..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    data.as_chunks::<{ LOW * LOW }>().0.iter().map(|c| c.to_vec()).collect()
}

/// The reference mask at video resolution: the 256² logits upsampled bilinearly
/// (`align_corners=False`, as SAM 2's `_get_orig_video_res_output`), > 0.
fn upsample(logits: &[f32], w: usize, h: usize) -> Vec<bool> {
    let src = |o: usize, n: usize| {
        let x = ((o as f64 + 0.5) * LOW as f64 / n as f64 - 0.5).max(0.0);
        let i = (x.floor() as usize).min(LOW - 1);
        (i, (i + 1).min(LOW - 1), (x - i as f64) as f32)
    };
    let xs: Vec<_> = (0..w).map(|x| src(x, w)).collect();
    let mut out = vec![false; w * h];
    for y in 0..h {
        let (y0, y1, fy) = src(y, h);
        for (x, &(x0, x1, fx)) in xs.iter().enumerate() {
            let l = |yy: usize, xx: usize| logits[yy * LOW + xx];
            let top = l(y0, x0) * (1.0 - fx) + l(y0, x1) * fx;
            let bot = l(y1, x0) * (1.0 - fx) + l(y1, x1) * fx;
            out[y * w + x] = top * (1.0 - fy) + bot * fy > 0.0;
        }
    }
    out
}

/// The matte on the reference's 256² grid: a cell is in when at least half its pixels are.
fn downsample(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; LOW * LOW];
    for cy in 0..LOW {
        let (y0, y1) = (cy * h / LOW, ((cy + 1) * h / LOW).max(cy * h / LOW + 1));
        for cx in 0..LOW {
            let (x0, x1) = (cx * w / LOW, ((cx + 1) * w / LOW).max(cx * w / LOW + 1));
            let mut on = 0;
            for y in y0..y1 {
                on += m[y * w + x0..y * w + x1].iter().filter(|v| **v).count();
            }
            out[cy * LOW + cx] = 2 * on >= (y1 - y0) * (x1 - x0);
        }
    }
    out
}

fn iou(a: &[bool], b: &[bool]) -> f64 {
    let (mut i, mut u) = (0usize, 0usize);
    for (x, y) in a.iter().zip(b) {
        i += usize::from(*x && *y);
        u += usize::from(*x || *y);
    }
    if u == 0 { 1.0 } else { i as f64 / u as f64 }
}

/// Frame + red (Object Matte only) / green (reference only) / yellow (both), half size.
fn overlay(frame: &Image, om: &[bool], rf: &[bool], w: usize, h: usize, path: &Path) {
    let (ow, oh) = (w / 2, h / 2);
    let mut out = image::RgbImage::new(ow as u32, oh as u32);
    for y in 0..oh {
        for x in 0..ow {
            let i = (y * 2) * w + x * 2;
            let p = frame.data[i];
            let g = (p[0] * 0.3 + p[1] * 0.59 + p[2] * 0.11) * 0.6;
            let tint = match (om[i], rf[i]) {
                (true, true) => [1.0, 1.0, 0.0],
                (true, false) => [1.0, 0.0, 0.0],
                (false, true) => [0.0, 1.0, 0.0],
                (false, false) => [g, g, g],
            };
            let px = if om[i] || rf[i] { [0.45 * g + 0.55 * tint[0], 0.45 * g + 0.55 * tint[1], 0.45 * g + 0.55 * tint[2]] } else { tint };
            out.put_pixel(x as u32, y as u32, image::Rgb(px.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8)));
        }
    }
    out.save(path).unwrap();
}

fn measure(fixture: &Path, model: &str, models: &Path, out_dir: &Path) {
    let name = fixture.file_name().unwrap().to_string_lossy().into_owned();
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(fixture.join("fixture.json")).unwrap()).unwrap();
    let (w, h) = (meta["width"].as_u64().unwrap() as usize, meta["height"].as_u64().unwrap() as usize);
    let click = [meta["click"][0].as_f64().unwrap(), meta["click"][1].as_f64().unwrap()];
    let logits = read_logits(&fixture.join("ref_base_plus").join("logits.npy"));
    let n = logits.len() as i64;

    let mut s = Session::default();
    assert!(s.config.is_none(), "the session saves no settings");
    s.models_dir = Some(models.to_path_buf());
    // The model slot is process-wide and a new session's "classical" leaves it as it was.
    effectcraft_effects::roto::set_model(None);
    let r = s.execute("roto.model.select", json!({"id": model, "wait": true})).unwrap();
    let active = r["active"].as_str().map(str::to_string);
    assert_eq!(active.as_deref(), (model != "classical").then_some(model), "{r}");
    let secs = n as f64 / FPS as f64;
    s.execute("comp.new", json!({"name": name, "width": w, "height": h, "frameRate": FPS, "duration": secs})).unwrap();
    let cid = s.active_comp_id().unwrap();
    // Each run its own source path: the segmentations are keyed by what the frames are.
    let path = format!("om-baseline-{name}-{model}-{}.png", std::process::id());
    let lid = s
        .edit("clip", None, |p, _| {
            let footage = Footage {
                path: path.clone(),
                kind: FootageKind::Video,
                width: w as u32,
                height: h as u32,
                frame_rate: FrameRate::new(FPS, 1),
                duration: Tick::from_seconds_f64(secs),
                has_video: true,
                codec: "PNG".into(),
                ..Default::default()
            };
            let item = p.add_item(&name, Label::Aqua, None, ItemKind::Footage(footage));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "Clip", LayerSource::Footage { item }, (w as u32, h as u32), None);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    let frames = Arc::new(Frames { dir: fixture.join("src"), n, cache: Mutex::new(HashMap::new()) });
    // Decode every frame first, so the timing is the matte's alone.
    for f in 0..n {
        let ft = Footage { width: w as u32, height: h as u32, frame_rate: FrameRate::new(FPS, 1), ..Default::default() };
        assert!(frames.frame(ItemId(0), &ft, Tick::from_seconds_f64(f as f64 / FPS as f64 + 1e-4)).is_some(), "{name} frame {f}");
    }
    s.footage = frames.clone();
    s.execute("time.set", json!({"time": 0})).unwrap();

    let r = s.execute_checked("objectMatte.apply", json!({"layer": lid.0, "point": click, "frame": 0, "before": 0, "after": n - 1})).unwrap();
    assert_eq!(r["track"], true, "{r}");
    let uid = r["effect"].as_u64().unwrap();
    let t0 = Instant::now();
    let r = s.execute_checked("objectMatte.propagate", json!({"layer": lid.0, "effect": uid, "wait": true})).unwrap();
    let took = t0.elapsed().as_secs_f64();
    let computed = r["status"]["computed"].as_array().map_or(0, Vec::len);
    assert_eq!(computed as i64, n, "{r}");

    let keys: HashMap<i64, u64> = s.roto_keys(cid, lid, uid).unwrap().into_iter().collect();
    let (mut full, mut low) = (Vec::new(), Vec::new());
    for f in 0..n {
        let seg = effectcraft_effects::roto::cached(keys[&f], 1.0).unwrap_or_else(|| panic!("{name} frame {f}: no matte"));
        assert_eq!((seg.w, seg.h), (w, h), "{name} frame {f}");
        let om: Vec<bool> = seg.matte.iter().map(|v| *v != 0).collect();
        let rf = upsample(&logits[f as usize], w, h);
        let rf_low: Vec<bool> = logits[f as usize].iter().map(|v| *v > 0.0).collect();
        full.push(iou(&om, &rf));
        low.push(iou(&downsample(&om, w, h), &rf_low));
        if [0, 10, 20, n - 1].contains(&f) {
            let ft = Footage { width: w as u32, height: h as u32, frame_rate: FrameRate::new(FPS, 1), ..Default::default() };
            let img = frames.frame(ItemId(0), &ft, Tick::from_seconds_f64(f as f64 / FPS as f64 + 1e-4)).unwrap();
            overlay(&img, &om, &rf, w, h, &out_dir.join(format!("{name}-{model}-{f:02}.png")));
        }
    }
    let row = |v: &[f64]| {
        let mean = v[1..].iter().sum::<f64>() / (v.len() - 1) as f64;
        let (mi, mv) = v[1..].iter().enumerate().fold((0, f64::MAX), |a, (i, x)| if *x < a.1 { (i + 1, *x) } else { a });
        format!("click {:.4}, tracked mean {mean:.4}, min {mv:.4} (frame {mi})", v[0])
    };
    println!("OMBASE {model} {name}: {:.2} s/frame ({n} frames, {took:.1} s) | 256²: {} | full res: {}", took / n as f64, row(&low), row(&full));
    println!("OMBASE-FRAMES {model} {name} 256²: {}", low.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(" "));
    println!("OMBASE-FRAMES {model} {name} full: {}", full.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(" "));
    effectcraft_effects::roto::forget(keys.values().copied());
    effectcraft_effects::roto::set_model(None);
}

/// Object Matte (Track Object on) on the SAM 2.1 spike fixtures: per-frame IoU against SAM 2.1
/// Base+'s reference masks and seconds per frame (see the module docs).
#[test]
#[ignore = "measurement: needs the SAM 2.1 spike fixtures and MobileSAM in the app's models folder"]
fn object_matte_baseline_on_the_sam2_fixtures() {
    effectcraft_engine::test_support::hold_roto_cache_test_lock();
    let dir = fixtures_dir();
    let models = models_dir().expect("no settings folder (APPDATA)");
    assert!(models.join("mobile_sam.pt").is_file(), "MobileSAM is not in {}", models.display());
    let out_dir = std::env::var_os("EFFECTCRAFT_OM_BASELINE_OUT").map(PathBuf::from).unwrap_or_else(|| std::env::temp_dir().join("effectcraft-om-baseline"));
    std::fs::create_dir_all(&out_dir).unwrap();
    let mut fixtures: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("no fixtures in {}: {e}", dir.display()))
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.join("fixture.json").is_file() && p.join("ref_base_plus").join("logits.npy").is_file())
        .collect();
    fixtures.sort();
    assert_eq!(fixtures.len(), 4, "{fixtures:?}");
    let only = std::env::var("EFFECTCRAFT_OM_FIXTURE").ok();
    let list = std::env::var("EFFECTCRAFT_OM_MODELS").unwrap_or_else(|_| "mobilesam".into());
    for model in list.split(',').map(str::trim).filter(|m| !m.is_empty()) {
        for f in fixtures.iter().filter(|f| only.as_deref().is_none_or(|o| f.ends_with(o))) {
            measure(f, model, &models, &out_dir);
        }
    }
    println!("OMBASE overlays: {}", out_dir.display());
}
