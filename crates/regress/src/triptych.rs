//! A failing frame as one image, reference | new | heat map.
//!
//! The heat map is the absolute difference of the two frames (the largest channel difference,
//! alpha included) times 8, in false colour: black where they are equal, then dark blue, blue,
//! cyan, green, yellow and red for the biggest differences. Where one image has pixels and the
//! other doesn't (different sizes) the heat map is at its maximum. The three panels are separated
//! by 4-pixel magenta bars, as the side-by-side pair is.
//!
//! `effectcraft-regress diff <run-id|last> [WORKFLOW]` rebuilds the triptychs of a past run that
//! `regression\out\` still holds, from the run's frames and the references as they are now.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use image::{Rgba, RgbaImage};

use crate::refs::Store;
use crate::workflow::{self, Workflow};

pub const DIFF_USAGE: &str = "usage: effectcraft-regress diff <run-id|last> [WORKFLOW]";
/// Width of the bar between two panels.
pub const SEPARATOR: u32 = 4;
/// The difference is multiplied by this before it is coloured.
pub const GAIN: u32 = 8;
const BAR: Rgba<u8> = Rgba([255, 0, 255, 255]);

/// The false colour of a (gained) difference: 0 is black, anything else is not.
pub fn false_colour(v: u8) -> Rgba<u8> {
    let v = u32::from(v);
    let [r, g, b] = match v {
        0 => [0, 0, 0],
        1..=63 => [0, 0, v * 4],
        64..=127 => {
            let t = (v - 64) * 4;
            [0, t, 255 - t]
        }
        128..=191 => [(v - 128) * 4, 255, 0],
        _ => [255, 255 - ((v - 192) * 4).min(255), 0],
    };
    Rgba([r.min(255) as u8, g.min(255) as u8, b.min(255) as u8, 255])
}

/// The heat map of two frames: as large as the larger of the two in each direction.
pub fn heat_map(reference: &RgbaImage, new: &RgbaImage) -> RgbaImage {
    let (w, h) = (reference.width().max(new.width()), reference.height().max(new.height()));
    RgbaImage::from_fn(w, h, |x, y| {
        let d = match (reference.get_pixel_checked(x, y), new.get_pixel_checked(x, y)) {
            (Some(a), Some(b)) => (0..4).map(|c| u32::from(a[c].abs_diff(b[c]))).max().unwrap_or(0),
            _ => 255,
        };
        false_colour((d * GAIN).min(255) as u8)
    })
}

/// reference | new | heat map, top-aligned on magenta.
pub fn triptych(reference: &RgbaImage, new: &RgbaImage) -> RgbaImage {
    let heat = heat_map(reference, new);
    let panels = [reference, new, &heat];
    let w = panels.iter().map(|p| p.width()).sum::<u32>() + 2 * SEPARATOR;
    let h = panels.iter().map(|p| p.height()).max().unwrap_or(0);
    let mut out = RgbaImage::from_pixel(w, h, BAR);
    let mut x = 0i64;
    for p in panels {
        image::imageops::replace(&mut out, p, x, 0);
        x += i64::from(p.width()) + i64::from(SEPARATOR);
    }
    out
}

/// Save the triptych of `reference` and `new` as a PNG at `path`.
pub fn write(path: &Path, reference: &RgbaImage, new: &RgbaImage) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    triptych(reference, new).save_with_format(path, image::ImageFormat::Png).map_err(|e| format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------- diff

/// The run folder `which` names in `out`: `last` is the newest run that holds workflow outputs
/// (a gate's summary-only folder doesn't), else a run id or the start of one.
pub fn find_run(out: &Path, which: &str) -> Result<PathBuf, String> {
    let rd = std::fs::read_dir(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut runs: Vec<PathBuf> =
        rd.flatten().filter(|e| e.path().is_dir() && e.file_name().to_string_lossy().chars().take(8).all(|c| c.is_ascii_digit())).map(|e| e.path()).collect();
    runs.sort();
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if which == "last" {
        return runs.into_iter().rev().find(|r| workflow_dirs(r).next().is_some()).ok_or_else(|| format!("no run with outputs in {}", out.display()));
    }
    if let Some(exact) = runs.iter().find(|r| name(r) == which) {
        return Ok(exact.clone());
    }
    let mut starts = runs.iter().filter(|r| name(r).starts_with(which));
    match (starts.next(), starts.next()) {
        (Some(only), None) => Ok(only.clone()),
        (Some(_), Some(_)) => Err(format!("`{which}` starts several runs in {}", out.display())),
        _ => Err(format!("no run `{which}` in {} (out\\ keeps the last {})", out.display(), crate::report::KEEP_RUNS)),
    }
}

/// The workflow folders of a run (everything but the GPU tier's scratch config).
fn workflow_dirs(run: &Path) -> impl Iterator<Item = PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(run)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.file_name().is_some_and(|n| n != "scratch"))
        .collect();
    v.sort();
    v.into_iter()
}

/// Rebuild the triptych of every failing frame (`fail-<frame>.png`) in the checkpoint folders
/// `new_root\<checkpoint>\`, against the frames in `ref_root\<checkpoint>\`. Returns the files
/// written.
fn rebuild_in(new_root: &Path, ref_root: &Path) -> Vec<PathBuf> {
    let mut written = vec![];
    let Ok(rd) = std::fs::read_dir(new_root) else { return written };
    let mut cps: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    cps.sort();
    for cp in cps {
        let Some(cp_name) = cp.file_name() else { continue };
        let Ok(files) = std::fs::read_dir(&cp) else { continue };
        let mut fails: Vec<String> =
            files.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.starts_with("fail-") && n.ends_with(".png")).collect();
        fails.sort();
        for fail in fails {
            let frame = fail.trim_start_matches("fail-").to_string();
            let (reference, new) = (ref_root.join(cp_name).join(&frame), cp.join(&frame));
            let (Ok(a), Ok(b)) = (image::open(&reference), image::open(&new)) else { continue };
            let to = cp.join(&fail);
            if write(&to, &a.to_rgba8(), &b.to_rgba8()).is_ok() {
                written.push(to);
            }
        }
    }
    written
}

/// Rebuild the triptychs of the run folder `run` (all its workflows, or just `only`) against the
/// references in `refs_root` (`regression\refs`). A CPU run's frames are compared with
/// `refs\cpu`; a GPU run's with its own reference set ([`crate::gpu::reference_set`]), and its
/// dx12 frames with the same run's Vulkan frames. Returns the files written.
pub fn rebuild(run: &Path, refs_root: &Path, workflows: &[Workflow], only: Option<&str>) -> Result<Vec<PathBuf>, String> {
    let dirs: Vec<PathBuf> = workflow_dirs(run).filter(|d| only.is_none_or(|o| d.file_name().is_some_and(|n| n == o))).collect();
    if dirs.is_empty() {
        return Err(match only {
            Some(o) => format!("no workflow `{o}` in {}", run.display()),
            None => format!("no workflow outputs in {}", run.display()),
        });
    }
    let mut written = vec![];
    for d in dirs {
        let name = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let (gpu, dx12) = (d.join("gpu"), d.join("dx12"));
        if gpu.is_dir() || dx12.is_dir() {
            let reference = match workflows.iter().find(|w| w.name == name) {
                Some(wf) => crate::gpu::reference_set(wf, refs_root).1,
                None => refs_root.join("gpu").join(&name),
            };
            written.extend(rebuild_in(&gpu, &reference));
            written.extend(rebuild_in(&dx12, &gpu));
        } else {
            written.extend(rebuild_in(&d, &refs_root.join("cpu").join(&name)));
        }
    }
    Ok(written)
}

/// `effectcraft-regress diff <run-id|last> [WORKFLOW]`.
pub fn diff_cmd(args: &[String]) -> ExitCode {
    match diff_run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("diff: {e}");
            ExitCode::FAILURE
        }
    }
}

fn diff_run(args: &[String]) -> Result<(), String> {
    if let Some(bad) = args.iter().find(|a| a.starts_with("--")) {
        return Err(format!("unknown option {bad}\n{DIFF_USAGE}"));
    }
    let (which, only) = match args {
        [w] => (w.as_str(), None),
        [w, o] => (w.as_str(), Some(o.as_str())),
        _ => return Err(DIFF_USAGE.to_string()),
    };
    let store = Store::locate()?;
    let run = find_run(&store.out(), which)?;
    let workflows = workflow::load_dir(&workflow::workflows_dir())?;
    let written = rebuild(&run, &store.root.join("refs"), &workflows, only)?;
    if written.is_empty() {
        println!("{}: no failing frames", run.display());
    }
    for p in &written {
        println!("{}", p.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, v: u8) -> RgbaImage {
        RgbaImage::from_pixel(w, h, Rgba([v, v, v, 255]))
    }

    fn scratch(name: &str) -> crate::refs::Scratch {
        crate::refs::Scratch::new(&format!("triptych-{name}"))
    }

    /// Item 2: a triptych of two known images has the expected size, the three panels in order
    /// with magenta bars between them, and a heat map that is black except where they differ.
    #[test]
    fn a_triptych_is_three_panels_and_the_heat_map_lights_only_what_differs() {
        let a = solid(16, 8, 100);
        let mut b = a.clone();
        // A 3×2 patch one level darker, and one pixel 40 levels brighter.
        for y in 2..4 {
            for x in 5..8 {
                b.put_pixel(x, y, Rgba([99, 100, 100, 255]));
            }
        }
        b.put_pixel(12, 6, Rgba([140, 100, 100, 255]));
        let t = triptych(&a, &b);
        assert_eq!(t.dimensions(), (3 * 16 + 2 * SEPARATOR, 8));
        assert_eq!(*t.get_pixel(0, 0), *a.get_pixel(0, 0));
        assert_eq!(*t.get_pixel(16, 0), BAR);
        assert_eq!(*t.get_pixel(16 + SEPARATOR + 5, 2), Rgba([99, 100, 100, 255]), "the new panel");
        let heat_x = 2 * (16 + SEPARATOR);
        let heat = heat_map(&a, &b);
        assert_eq!(heat.dimensions(), (16, 8));
        for y in 0..8 {
            for x in 0..16 {
                let changed = ((5..8).contains(&x) && (2..4).contains(&y)) || (x, y) == (12, 6);
                let p = *heat.get_pixel(x, y);
                assert_eq!(p != Rgba([0, 0, 0, 255]), changed, "heat map at ({x}, {y}) = {p:?}");
                assert_eq!(*t.get_pixel(heat_x + x, y), p, "the third panel is the heat map");
            }
        }
        // A bigger difference is a hotter colour than a small one.
        assert_ne!(heat.get_pixel(12, 6), heat.get_pixel(5, 2));
        // Identical images: a black heat map.
        assert!(heat_map(&a, &a).pixels().all(|p| *p == Rgba([0, 0, 0, 255])));
    }

    /// Images of different sizes: the canvas fits the larger, the heat map is hot where only one
    /// of them has pixels.
    #[test]
    fn a_size_mismatch_is_hot_outside_the_smaller_image() {
        let (a, b) = (solid(4, 4, 10), solid(6, 3, 10));
        let heat = heat_map(&a, &b);
        assert_eq!(heat.dimensions(), (6, 4));
        assert_eq!(*heat.get_pixel(0, 0), Rgba([0, 0, 0, 255]), "both have this pixel and it is equal");
        assert_ne!(*heat.get_pixel(5, 0), Rgba([0, 0, 0, 255]));
        assert_ne!(*heat.get_pixel(0, 3), Rgba([0, 0, 0, 255]));
        assert_eq!(triptych(&a, &b).dimensions(), (4 + 6 + 6 + 2 * SEPARATOR, 4));
    }

    #[test]
    fn the_false_colour_is_black_only_for_zero_and_never_transparent() {
        assert_eq!(false_colour(0), Rgba([0, 0, 0, 255]));
        for v in 1..=255u8 {
            let p = false_colour(v);
            assert_ne!([p[0], p[1], p[2]], [0, 0, 0], "value {v}");
            assert_eq!(p[3], 255);
        }
        assert_eq!(false_colour(255)[0], 255, "the biggest differences are red");
    }

    /// `diff` rebuilds a past CPU run's triptychs from its frames and the references, and a GPU
    /// run's dx12 frames from the same run's Vulkan frames; `last` skips a summary-only folder.
    #[test]
    fn diff_rebuilds_the_failing_frames_of_a_past_run() {
        let base = scratch("diff");
        let (out, refs) = (base.join("out"), base.join("refs"));
        let save = |p: PathBuf, img: &RgbaImage| {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            img.save_with_format(&p, image::ImageFormat::Png).unwrap();
        };
        // A CPU run: workflow `w`, checkpoint `a`, frame f0001 failing (an old side-by-side pair).
        let cpu = out.join("20261014-100000-1");
        save(refs.join("cpu").join("w").join("a").join("f0001.png"), &solid(8, 4, 10));
        save(cpu.join("w").join("a").join("f0001.png"), &solid(8, 4, 60));
        save(cpu.join("w").join("a").join("fail-f0001.png"), &solid(20, 4, 0));
        // f0002 passed: no fail file, so no triptych.
        save(cpu.join("w").join("a").join("f0002.png"), &solid(8, 4, 10));
        // A GPU run whose workflow compares with the CPU set: gpu and dx12 frames.
        let gpu = out.join("20261015-100000-2");
        save(refs.join("cpu").join("g").join("up").join("f0000.png"), &solid(8, 4, 10));
        save(gpu.join("g").join("gpu").join("up").join("f0000.png"), &solid(8, 4, 30));
        save(gpu.join("g").join("gpu").join("up").join("fail-f0000.png"), &solid(1, 1, 0));
        save(gpu.join("g").join("dx12").join("up").join("f0000.png"), &solid(8, 4, 90));
        save(gpu.join("g").join("dx12").join("up").join("fail-f0000.png"), &solid(1, 1, 0));
        std::fs::create_dir_all(out.join("20261016-100000-3-gate")).unwrap();
        std::fs::write(out.join("20261016-100000-3-gate").join("summary.md"), "x").unwrap();
        std::fs::create_dir_all(gpu.join("scratch").join("config")).unwrap();
        let wfs = vec![
            Workflow::parse("g", r##"{"tiers": ["cpu", "gpu"], "gpu": {"references": "cpu"}, "dx12": true, "steps": [{"cmd": "comp.new", "params": {"name": "C", "width": 8, "height": 4, "duration": 0.1}}, {"checkpoint": "up", "render": {"frames": [0]}}]}"##).unwrap(),
        ];

        assert_eq!(find_run(&out, "last").unwrap(), gpu, "the gate folder holds no outputs");
        assert_eq!(find_run(&out, "20261014").unwrap(), cpu, "a unique prefix");
        assert!(find_run(&out, "2026").unwrap_err().contains("starts several"));
        assert!(find_run(&out, "1999").unwrap_err().contains("no run"));

        let w = rebuild(&cpu, &refs, &wfs, None).unwrap();
        assert_eq!(w, [cpu.join("w").join("a").join("fail-f0001.png")]);
        let t = image::open(&w[0]).unwrap().to_rgba8();
        assert_eq!(t.dimensions(), (3 * 8 + 2 * SEPARATOR, 4));
        assert_ne!(*t.get_pixel(2 * (8 + SEPARATOR), 0), Rgba([0, 0, 0, 255]), "the heat map shows the change");

        let w = rebuild(&gpu, &refs, &wfs, Some("g")).unwrap();
        assert_eq!(w.len(), 2, "{w:?}");
        for p in &w {
            assert_eq!(image::open(p).unwrap().to_rgba8().dimensions(), (3 * 8 + 2 * SEPARATOR, 4), "{}", p.display());
        }
        // dx12 (90) against the Vulkan frame (30) is a bigger difference than Vulkan against the
        // CPU reference (10 → 30).
        let heat = |p: &PathBuf| image::open(p).unwrap().to_rgba8().get_pixel(2 * (8 + SEPARATOR), 0).0;
        let dx = w.iter().find(|p| p.to_string_lossy().contains("dx12")).unwrap();
        let vk = w.iter().find(|p| !p.to_string_lossy().contains("dx12")).unwrap();
        assert_ne!(heat(dx), heat(vk));

        assert!(rebuild(&gpu, &refs, &wfs, Some("nope")).unwrap_err().contains("no workflow `nope`"));
        let _ = std::fs::remove_dir_all(&base);
    }
}
