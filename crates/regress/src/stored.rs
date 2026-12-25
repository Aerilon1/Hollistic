//! The GPU tier's stored frames and the comparison of two
//! stored checkpoint folders (a run with its references, or the dx12 run with the Vulkan one).
//!
//! A GPU frame larger than 960×540 is stored as a 960×540 downscale (`f0012.png`) plus four
//! 512×512 crops at full resolution (`f0012-barcode.png`, `-lineart`, `-flat`, `-edge`, placed by
//! [`crate::media::animation_regions`]): about 2-3 MB per 4K frame instead of 15. Smaller frames
//! stay whole. Signatures are of every whole frame, as in the CPU tier.
//!
//! The GPU tier compares in the parent process, from files: the child renders and writes its
//! outputs, the parent reads both folders ([`compare_dirs`]).

use std::path::{Path, PathBuf};

use image::RgbaImage;
use serde_json::Value;

use crate::compare::{self, FrameMetrics, Thresholds};
use crate::workflow::{self, Check, Checkpoint, CheckpointResult, Format, Outcome};

/// The largest frame stored whole.
pub const WHOLE_MAX: (u32, u32) = (960, 540);

/// A frame too large to store whole in the GPU tier.
pub fn is_large(img: &RgbaImage) -> bool {
    img.width() > WHOLE_MAX.0 || img.height() > WHOLE_MAX.1
}

/// `img` box-filtered down to fit [`WHOLE_MAX`] (its aspect kept). A whole-number factor
/// (3840×2160 → 960×540 is 4) averages exact blocks, so one changed pixel moves one downscaled
/// pixel by a sixteenth of its change.
pub fn downscale(img: &RgbaImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    let scale = (f64::from(WHOLE_MAX.0) / f64::from(w.max(1))).min(f64::from(WHOLE_MAX.1) / f64::from(h.max(1))).min(1.0);
    let (tw, th) = (((f64::from(w) * scale).round() as u32).max(1), ((f64::from(h) * scale).round() as u32).max(1));
    let k = w / tw;
    if k >= 1 && w == tw * k && h == th * k {
        let n = f64::from(k * k);
        return RgbaImage::from_fn(tw, th, |x, y| {
            let mut sum = [0f64; 4];
            for dy in 0..k {
                for dx in 0..k {
                    let p = img.get_pixel(x * k + dx, y * k + dy);
                    for c in 0..4 {
                        sum[c] += f64::from(p[c]);
                    }
                }
            }
            image::Rgba(sum.map(|v| (v / n).round() as u8))
        });
    }
    image::imageops::resize(img, tw, th, image::imageops::FilterType::Triangle)
}

/// The images a frame is stored as: `("", img)` for a frame that fits, else `("", downscale)` and
/// `("-<region>", crop)` for each region.
pub fn frame_parts(img: &RgbaImage) -> Vec<(String, RgbaImage)> {
    if !is_large(img) {
        return vec![(String::new(), img.clone())];
    }
    let mut out = vec![(String::new(), downscale(img))];
    for r in crate::media::animation_regions(img.width(), img.height()) {
        let (x, y, w, h) = r.crop;
        out.push((format!("-{}", r.name), image::imageops::crop_imm(img, x, y, w, h).to_image()));
    }
    out
}

/// Save `img` as `<dir>\<stem><part>.png` for each of [`frame_parts`]; how many files.
pub fn save_parts(dir: &Path, stem: &str, img: &RgbaImage) -> Result<usize, String> {
    let parts = frame_parts(img);
    for (suffix, part) in &parts {
        let p = dir.join(format!("{stem}{suffix}.png"));
        part.save_with_format(&p, image::ImageFormat::Png).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(parts.len())
}

/// Where the full-size copies of a checkpoint's split frames go: `<run>\work\full\<checkpoint>`.
/// Hooks of later checkpoints compare against an earlier checkpoint's frames at full size; the
/// stored downscale would not match, and bless copies only the checkpoint folder itself.
pub fn full_dir(checkpoint_dir: &Path) -> Option<PathBuf> {
    Some(checkpoint_dir.parent()?.join("work").join("full").join(checkpoint_dir.file_name()?))
}

/// Sampled frame `f` of the checkpoint stored in `dir`, at the size it was rendered: its
/// full-size copy when the frame was stored split ([`full_dir`]), else the stored frame.
pub fn read_full(dir: &Path, f: i64) -> Result<RgbaImage, String> {
    let name = format!("f{f:04}.png");
    let p = full_dir(dir).map(|d| d.join(&name)).filter(|p| p.is_file()).unwrap_or_else(|| dir.join(&name));
    image::open(&p).map(|i| i.to_rgba8()).map_err(|e| format!("{}: {e}", p.display()))
}

/// The parts of frame `stem` stored in `dir` (`""` for the frame or its downscale, then
/// `-<region>` for each crop there).
pub fn stored_parts(dir: &Path, stem: &str) -> Vec<String> {
    let mut out = vec![];
    if dir.join(format!("{stem}.png")).is_file() {
        out.push(String::new());
    }
    for name in crate::media::REGIONS {
        let suffix = format!("-{name}");
        if dir.join(format!("{stem}{suffix}.png")).is_file() {
            out.push(suffix);
        }
    }
    out
}

/// How two stored checkpoint folders compare.
#[derive(Clone, Debug, Default)]
pub struct Compared {
    pub checks: Vec<Check>,
    pub exact: bool,
    /// The lowest PSNR of a part that differed, and where.
    pub worst: Option<(f64, String)>,
}

fn metrics(format: Format, reference: &Path, new: &Path) -> Result<FrameMetrics, String> {
    let open = |p: &Path| image::open(p).map_err(|e| format!("{}: {e}", p.display()));
    match format {
        Format::Png16 => compare::frame_metrics16(&open(reference)?.to_rgba16(), &open(new)?.to_rgba16()),
        Format::Png8 | Format::F32 => compare::frame_metrics(&open(reference)?.to_rgba8(), &open(new)?.to_rgba8()),
    }
}

fn read_f32(p: &Path) -> Option<Vec<f32>> {
    std::fs::read(p).ok().map(|b| b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

/// Compare checkpoint `cp`'s stored outputs in `new` with those in `reference` at `th`: every
/// stored part of every sampled frame, the signatures of every frame and the audio. A failing
/// part leaves `fail-<part>.png` (reference | new) in `fail_dir`.
pub fn compare_dirs(cp: &Checkpoint, reference: &Path, new: &Path, th: &Thresholds, fail_dir: &Path) -> Compared {
    let mut out = Compared { checks: vec![], exact: true, worst: None };
    for f in &cp.render.frames {
        let stem = workflow::frame_file(*f);
        let parts = stored_parts(new, &stem);
        if parts.is_empty() {
            out.exact = false;
            out.checks.push(Check::pixels(stem.clone(), false, "not rendered"));
            continue;
        }
        for suffix in parts {
            let name = format!("{stem}{suffix}");
            let (rp, np) = (reference.join(format!("{name}.png")), new.join(format!("{name}.png")));
            if !rp.is_file() {
                out.exact = false;
                out.checks.push(Check::pixels(name, false, "no reference frame"));
                continue;
            }
            let m = match metrics(cp.render.format, &rp, &np) {
                Ok(m) => m,
                Err(e) => {
                    out.exact = false;
                    out.checks.push(Check::pixels(name, false, e));
                    continue;
                }
            };
            out.exact &= m.exact;
            if !m.exact && out.worst.as_ref().is_none_or(|(p, _)| m.psnr < *p) {
                out.worst = Some((m.psnr, format!("{} {name} PSNR {:.1} (>= {})", cp.name, m.psnr, th.psnr)));
            }
            let mut misses = th.misses(&m);
            if cp.render.format == Format::F32 {
                let (a, b) = (read_f32(&reference.join(format!("{name}.f32"))), read_f32(&new.join(format!("{name}.f32"))));
                match (a, b) {
                    (Some(a), Some(b)) if a.len() == b.len() => {
                        let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                        if d > 1.0 / 255.0 {
                            misses.push(format!("f32 max diff {d:.5} (<= {:.5})", 1.0 / 255.0));
                        }
                    }
                    _ => misses.push("f32 data missing or of another size".to_string()),
                }
            }
            if misses.is_empty() {
                out.checks.push(Check::pixels(name, true, if m.exact { "exact".to_string() } else { format!("PSNR {:.1}, SSIM {:.4}", m.psnr, m.ssim) }));
            } else {
                let pair = fail_dir.join(format!("fail-{name}.png"));
                if let (Ok(a), Ok(b)) = (image::open(&rp), image::open(&np)) {
                    let _ = std::fs::create_dir_all(fail_dir);
                    let _ = crate::triptych::write(&pair, &a.to_rgba8(), &b.to_rgba8());
                }
                out.checks.push(Check::pixels(name, false, format!("{} (reference | new | heat map: {})", misses.join(", "), pair.display())));
            }
        }
    }
    let read = |dir: &Path, f: &str| workflow::read_json(&dir.join(f));
    match (read(reference, "signatures.json"), read(new, "signatures.json")) {
        (Some(r), Some(n)) => {
            let frames = |v: &Value| -> Vec<i64> { v.get("frames").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_i64).collect() };
            let sigs = |v: &Value| v.get("signatures").and_then(workflow::sig_from_json).unwrap_or_default();
            let (rs, ns) = (sigs(&r), sigs(&n));
            let rep = compare::compare_signatures(&rs, &ns, th.signature);
            let ok = rep.problem.is_none() && frames(&r) == frames(&n);
            let detail = rep.problem.unwrap_or_else(|| format!("{} frames, worst cell diff {:.2}", ns.len(), rep.worst.map_or(0.0, |w| w.1)));
            out.checks.push(Check::pixels("signatures", ok, detail));
        }
        (None, _) => out.checks.push(Check::pixels("signatures", false, "no reference signatures")),
        (_, None) => out.checks.push(Check::pixels("signatures", false, "no signatures rendered")),
    }
    if let Some(a) = read(new, "audio.json") {
        match read(reference, "audio.json") {
            Some(r) => {
                let nums = |v: &Value, k: &str| -> Vec<f64> { v.get(k).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect() };
                match compare::rms_mismatch(&nums(&r, "rmsDb"), &nums(&a, "rmsDb"), th.rms_db) {
                    None => out.checks.push(Check::pixels("audio rms", true, format!("{} windows within ±{} dB", nums(&r, "rmsDb").len(), th.rms_db))),
                    Some(m) => out.checks.push(Check::pixels("audio rms", false, m)),
                }
                let tones = |v: &Value| -> Vec<Option<u64>> { v.get("tones").and_then(Value::as_array).into_iter().flatten().map(Value::as_u64).collect() };
                if !nums(&a, "freqs").is_empty() {
                    let (rt, nt) = (tones(&r), tones(&a));
                    let bad = rt.iter().zip(&nt).position(|(x, y)| x != y);
                    let ok = bad.is_none() && rt.len() == nt.len();
                    out.checks.push(Check::pixels(
                        "audio tones",
                        ok,
                        bad.map_or_else(|| format!("{} windows", rt.len()), |i| format!("window {i} ({:.2} s) differs", i as f64 * 0.01)),
                    ));
                }
            }
            None => out.checks.push(Check::pixels("audio", false, "no reference audio")),
        }
    }
    out
}

/// The outcome of a checkpoint whose structure checks ran in the child, with the comparison
/// (`None`: no reference), as the CPU tier's runner decides it.
pub fn finish(c: &mut CheckpointResult, compared: Option<Compared>, stale: bool) {
    let unblessed = compared.is_none();
    if let Some(cmp) = compared {
        c.checks.extend(cmp.checks);
        c.exact = cmp.exact;
        c.worst = cmp.worst;
    }
    c.outcome = if !c.structure_ok() {
        Outcome::Fail
    } else if stale {
        Outcome::Stale
    } else if unblessed {
        Outcome::Unblessed
    } else if c.checks.iter().any(Check::fails) {
        Outcome::Fail
    } else {
        Outcome::Pass
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::{ANIMATION_FG_COLOURS, ANIMATION_PALETTE, AnimationTwos, animation_regions};

    fn animation(w: u32, h: u32, f: u32) -> RgbaImage {
        let pm = AnimationTwos { width: w, height: h, ..Default::default() }.draw(f).unwrap();
        RgbaImage::from_raw(w, h, pm.data().to_vec()).unwrap()
    }

    /// The share of `rect`'s pixels whose colour is one of `colours`.
    fn share(img: &RgbaImage, rect: (u32, u32, u32, u32), colours: &[[u8; 3]]) -> f64 {
        let (x0, y0, w, h) = rect;
        let mut n = 0usize;
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                let p = img.get_pixel(x, y);
                if colours.iter().any(|c| (0..3).all(|k| p[k] == c[k])) {
                    n += 1;
                }
            }
        }
        n as f64 / f64::from((w * h).max(1))
    }

    fn inside(inner: (u32, u32, u32, u32), outer: (u32, u32, u32, u32)) -> bool {
        inner.0 >= outer.0 && inner.1 >= outer.1 && inner.0 + inner.2 <= outer.0 + outer.2 && inner.1 + inner.3 <= outer.1 + outer.3
    }

    /// The four crops sit on their features at 960×540 and at 3840×2160 (two drawings of the
    /// first shot, the character at both ends of its walk).
    #[test]
    fn the_crop_rectangles_land_on_their_regions() {
        let fg: Vec<[u8; 3]> = ANIMATION_PALETTE[..ANIMATION_FG_COLOURS].to_vec();
        let bg: Vec<[u8; 3]> = ANIMATION_PALETTE[ANIMATION_FG_COLOURS..].to_vec();
        let (line, skin, ground) = (ANIMATION_PALETTE[0], [ANIMATION_PALETTE[1], ANIMATION_PALETTE[2]], ANIMATION_PALETTE[11]);
        for (w, h) in [(960, 540), (3840, 2160)] {
            let regions = animation_regions(w, h);
            assert_eq!(regions.iter().map(|r| r.name).collect::<Vec<_>>(), ["barcode", "lineart", "flat", "edge"]);
            for f in [0, 14] {
                let img = animation(w, h, f);
                for r in &regions {
                    let at = format!("{w}×{h} frame {f} {}", r.name);
                    assert_eq!((r.crop.2, r.crop.3), (512, 512), "{at}");
                    assert!(r.crop.0 + r.crop.2 <= w && r.crop.1 + r.crop.3 <= h, "{at}: {:?} leaves the frame", r.crop);
                    assert!(inside(r.core, r.crop), "{at}: core {:?} outside the crop {:?}", r.core, r.crop);
                    match r.name {
                        "barcode" => assert_eq!(share(&img, r.core, &[[0, 0, 0]]), 1.0, "{at}: the black guard cell"),
                        "lineart" => {
                            assert!(share(&img, r.core, &[line]) >= 0.02, "{at}: line art {}", share(&img, r.core, &[line]));
                            assert!(share(&img, r.core, &skin) >= 0.05, "{at}: the face {}", share(&img, r.core, &skin));
                        }
                        "flat" => assert_eq!(share(&img, r.core, &[ground]), 1.0, "{at}: the ground fill"),
                        "edge" => {
                            assert!(share(&img, r.core, &fg) >= 0.05, "{at}: foreground {}", share(&img, r.core, &fg));
                            assert!(share(&img, r.core, &bg) >= 0.2, "{at}: background {}", share(&img, r.core, &bg));
                        }
                        other => panic!("{other}"),
                    }
                }
            }
        }
    }

    fn scratch(name: &str) -> crate::refs::Scratch {
        crate::refs::Scratch::new(&format!("stored-{name}"))
    }

    fn checkpoint(frames: Vec<i64>) -> Checkpoint {
        let render = workflow::RenderSpec::parse(Some(&serde_json::json!({"frames": frames}))).unwrap();
        Checkpoint { name: "up".into(), render, thresholds: Thresholds::gpu(), checks: vec![] }
    }

    fn write_sigs(dir: &Path, img: &RgbaImage) {
        let sig = compare::signature(img);
        let v: Vec<f64> = sig.iter().flat_map(|c| c.iter().map(|x| f64::from(*x))).collect();
        workflow::write_json(&dir.join("signatures.json"), &serde_json::json!({"frames": [0], "signatures": [v]})).unwrap();
    }

    /// A 4K frame is stored as five PNGs (the downscale and four crops), a 960×540 one whole; a
    /// one-pixel change inside a crop fails `changed` for that crop only.
    #[test]
    fn a_4k_frame_stores_five_pngs_and_a_pixel_change_fails_one_crop() {
        let (rd, nd) = (scratch("ref"), scratch("new"));
        let img = animation(3840, 2160, 0);
        assert_eq!(save_parts(&rd, "f0000", &img).unwrap(), 5);
        let pngs = std::fs::read_dir(&rd).unwrap().filter(|e| e.as_ref().is_ok_and(|e| e.path().extension().is_some_and(|x| x == "png"))).count();
        assert_eq!(pngs, 5);
        assert_eq!(stored_parts(&rd, "f0000"), ["", "-barcode", "-lineart", "-flat", "-edge"]);
        let small = scratch("small");
        assert_eq!(save_parts(&small, "f0000", &animation(960, 540, 0)).unwrap(), 1);
        // One pixel in the middle of the line-art crop, 100 levels brighter: 100 / 16 < 8 levels
        // in the 4× downscale, so only the crop sees a changed pixel.
        let lineart = animation_regions(3840, 2160)[1];
        let (x, y) = (lineart.crop.0 + 256, lineart.crop.1 + 256);
        let mut changed = img.clone();
        let p = changed.get_pixel_mut(x, y);
        for c in 0..3 {
            p[c] = if p[c] < 128 { p[c] + 100 } else { p[c] - 100 };
        }
        save_parts(&nd, "f0000", &changed).unwrap();
        write_sigs(&rd, &img);
        write_sigs(&nd, &changed);
        // Only `changed` counts: no pixel may move more than 8/255.
        let strict = Thresholds { psnr: 0.0, ssim: 0.0, changed: 0.0, quarter: f64::INFINITY, ..Thresholds::gpu() };
        let cp = checkpoint(vec![0]);
        let c = compare_dirs(&cp, &rd, &nd, &strict, &nd);
        let failed: Vec<&str> = c.checks.iter().filter(|k| !k.pass).map(|k| k.name.as_str()).collect();
        assert_eq!(failed, ["f0000-lineart"], "{:?}", c.checks);
        let detail = &c.checks.iter().find(|k| k.name == "f0000-lineart").unwrap().detail;
        assert!(detail.starts_with("changed "), "{detail}");
        assert!(c.checks.iter().any(|k| k.name == "f0000" && k.pass), "the downscale passes");
        // The same folders compare exact.
        let same = compare_dirs(&cp, &rd, &rd, &strict, &rd);
        assert!(same.exact && same.checks.iter().all(|k| k.pass), "{:?}", same.checks);
        for d in [rd, nd, small] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    /// A split GPU frame is also kept whole in `work\full\<checkpoint>` (not in the
    /// checkpoint folder bless copies), and a later checkpoint's hook reads it at full size; a
    /// frame that fits is read from the checkpoint folder. The animation-pipeline GPU hooks compared a
    /// 1920×1080 frame with the stored 960×540 downscale of the checkpoint before.
    #[test]
    fn a_split_frame_reads_back_whole_for_later_hooks() {
        let run = scratch("full-run");
        let (big, small) = (animation(1920, 1080, 0), animation(960, 540, 1));
        let r = |img: &RgbaImage| workflow::RenderOut {
            frames: vec![0],
            signatures: vec![compare::signature(img)],
            barcodes: vec![None],
            sampled: [(0, img.clone())].into_iter().collect(),
            hdr: Default::default(),
            size: img.dimensions(),
            audio: None,
            time: Default::default(),
        };
        let cp = checkpoint(vec![0]);
        let (up, fit) = (run.join("up"), run.join("fit"));
        workflow::write_outputs(&up, &cp, "", &r(&big), &[], true).unwrap();
        workflow::write_outputs(&fit, &cp, "", &r(&small), &[], true).unwrap();
        assert_eq!(stored_parts(&up, "f0000").len(), 5, "the checkpoint keeps the downscale and crops");
        assert!(!up.join("f0000-full.png").exists() && run.join("work").join("full").join("up").join("f0000.png").is_file());
        let back = read_full(&up, 0).unwrap();
        assert_eq!(back.dimensions(), (1920, 1080));
        assert_eq!(back.as_raw(), big.as_raw(), "lossless");
        assert_eq!(read_full(&fit, 0).unwrap().as_raw(), small.as_raw());
        assert!(read_full(&up, 7).is_err());
        let _ = std::fs::remove_dir_all(run);
    }

    #[test]
    fn a_whole_number_downscale_averages_blocks() {
        let mut img = RgbaImage::from_pixel(3840, 2160, image::Rgba([10, 20, 30, 255]));
        img.put_pixel(5, 6, image::Rgba([170, 20, 30, 255]));
        let d = downscale(&img);
        assert_eq!(d.dimensions(), (960, 540));
        assert_eq!(d.get_pixel(1, 1)[0], 20, "(10 × 15 + 170) / 16");
        assert_eq!(d.get_pixel(0, 0)[0], 10);
        assert_eq!(downscale(&RgbaImage::new(1920, 1080)).dimensions(), (960, 540));
    }
}
