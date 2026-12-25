//! LUT / OCIO files edited after they were read load again
//! (`effectcraft_effects::file_stamp`).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use effectcraft_effects::file_stamp::{FILE_PARAMS, FRESH, is_inline_lut, stamp, stat_count};
use effectcraft_effects::mocha_shape::load as load_shapes;

use effectcraft_effects::{load_lut, registry};
use effectcraft_project::ParamUi;

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ec-3344-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// A 2³ `.cube` mapping every colour to `rgb`.
fn constant_cube(rgb: [f32; 3]) -> String {
    let row = format!("{} {} {}\n", rgb[0], rgb[1], rgb[2]);
    format!("LUT_3D_SIZE 2\n{}", row.repeat(8))
}

/// Rewrite `path` with `text` and move its modified time `secs` ahead (a file system with a coarse
/// clock could otherwise keep the time of the first write), then wait out the stamp window.
fn rewrite(path: &std::path::Path, text: &str, secs: u64) {
    std::fs::write(path, text).expect("rewrite");
    let f = std::fs::OpenOptions::new().write(true).open(path).expect("open");
    f.set_modified(SystemTime::now() + Duration::from_secs(secs)).expect("set mtime");
    drop(f);
    std::thread::sleep(FRESH + Duration::from_millis(100));
}

/// Without the fix `load_lut` kept the first file's table until the app restarted.
#[test]
fn an_edited_cube_file_loads_again() {
    let d = dir("cube");
    let path = d.join("look.cube");
    std::fs::write(&path, constant_cube([1.0, 0.0, 0.0])).expect("write");
    let src = path.to_string_lossy().into_owned();
    let first = load_lut(&src).expect("the first table");
    assert_eq!(first.apply([0.5, 0.5, 0.5]), [1.0, 0.0, 0.0]);
    // Unchanged: the kept parse.
    std::thread::sleep(FRESH + Duration::from_millis(50));
    assert!(Arc::ptr_eq(&first, &load_lut(&src).expect("kept")), "an unchanged file was parsed again");
    rewrite(&path, &constant_cube([0.0, 0.0, 1.0]), 10);
    let second = load_lut(&src).expect("the second table");
    assert_eq!(second.apply([0.5, 0.5, 0.5]), [0.0, 0.0, 1.0], "the edited .cube was not read again");
    // A file removed: no LUT (the pixels pass through), as for a path that never existed.
    std::fs::remove_file(&path).expect("remove");
    std::thread::sleep(FRESH + Duration::from_millis(100));
    assert!(load_lut(&src).is_none());
}

/// A stamp is stat'ed once per window however often it is asked for (the keys ask several
/// times a frame per layer); prints the measured costs.
#[test]
fn a_stamp_is_stat_once_per_window() {
    let d = dir("stat");
    let path = d.join("a.cube");
    std::fs::write(&path, constant_cube([0.5, 0.5, 0.5])).expect("write");
    let p = path.to_string_lossy().into_owned();
    // The cost of a stat, for the write-up.
    let n = 200;
    let t = Instant::now();
    for _ in 0..n {
        std::hint::black_box(std::fs::metadata(&p).ok());
    }
    let stat_us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
    let _ = stamp(&p);
    let before = stat_count();
    let t = Instant::now();
    let asks = 10_000;
    for _ in 0..asks {
        std::hint::black_box(stamp(&p));
    }
    let cached_us = t.elapsed().as_secs_f64() * 1e6 / asks as f64;
    let stats = stat_count() - before;
    eprintln!("file_stamp: a stat {stat_us:.2} us, a kept stamp {cached_us:.3} us, {stats} stats for {asks} asks");
    // One per window elapsed (the loop takes a few ms; other tests stat their own files).
    assert!(stats < 50, "{stats} stats for {asks} asks");
}

/// Every parameter that names a file (`ParamUi::File`) is in `FILE_PARAMS` (the keys fold only
/// those), and every row names a real parameter.
#[test]
fn every_file_parameter_is_listed() {
    for s in registry() {
        for p in &s.params {
            if matches!(p.ui, ParamUi::File { .. }) {
                assert!(FILE_PARAMS.contains(&(s.id, p.id)), "{} / {} reads a file but is not in FILE_PARAMS", s.id, p.id);
            }
        }
    }
    for (fx, param) in FILE_PARAMS {
        let s = registry().iter().find(|s| s.id == *fx).unwrap_or_else(|| panic!("no effect {fx}"));
        assert!(s.params.iter().any(|p| p.id == *param), "{fx} has no parameter {param}");
    }
}

/// A shapes file for Mocha Shape with one square at `x`.
fn shapes_json(x: f64) -> String {
    format!(r#"{{"shapes":[{{"name":"S{x}","closed":true,"points":[[{x},2],[{},2],[{},10],[{x},10]]}}]}}"#, x + 8.0, x + 8.0)
}

/// Without the fix `mocha_shape::load` kept the first file's shapes until restart.
#[test]
fn an_edited_mocha_shapes_file_loads_again() {
    let d = dir("mocha");
    let path = d.join("shapes.json");
    std::fs::write(&path, shapes_json(2.0)).expect("write");
    let src = path.to_string_lossy().into_owned();
    let first = load_shapes(&src).expect("the first shapes");
    assert_eq!(first[0].points[0], [2.0, 2.0]);
    // Unchanged: the kept parse.
    std::thread::sleep(FRESH + Duration::from_millis(50));
    assert!(Arc::ptr_eq(&first, &load_shapes(&src).expect("kept")), "an unchanged file was parsed twice");
    rewrite(&path, &shapes_json(12.0), 10);
    let second = load_shapes(&src).expect("the second shapes");
    assert_eq!(second[0].points[0], [12.0, 2.0], "the edited shapes file was not read again");
    // Inline JSON (also with leading blanks) is kept without stamps.
    let inline = shapes_json(5.0);
    let a = load_shapes(&inline).expect("inline");
    assert!(Arc::ptr_eq(&a, &load_shapes(&inline).expect("kept inline")));
    assert!(load_shapes(&format!("  {inline}")).is_some());
    // A removed file: no shapes (the effect passes through).
    std::fs::remove_file(&path).expect("remove");
    std::thread::sleep(FRESH + Duration::from_millis(100));
    assert!(load_shapes(&src).is_none());
}

/// A path that merely contains `LUT_` is a path: it loads, and is read again after
/// an edit. Without the fix `load_lut` parsed the path itself as `.cube` text and returned `None`.
#[test]
fn a_cube_at_a_path_containing_lut_underscore_loads() {
    let d = dir("lutpath");
    let path = d.join("Film_LUT_v2.cube");
    std::fs::write(&path, constant_cube([1.0, 0.0, 0.0])).expect("write");
    let src = path.to_string_lossy().into_owned();
    let first = load_lut(&src).expect("a .cube whose path contains LUT_");
    assert_eq!(first.apply([0.5, 0.5, 0.5]), [1.0, 0.0, 0.0]);
    rewrite(&path, &constant_cube([0.0, 0.0, 1.0]), 10);
    assert_eq!(load_lut(&src).expect("again").apply([0.5, 0.5, 0.5]), [0.0, 0.0, 1.0], "the edited .cube was not read again");
}

/// Which texts are inline `.cube` rather than a path.
#[test]
fn inline_cube_text_is_told_from_a_path() {
    for inline in ["LUT_3D_SIZE 2", "  LUT_1D_SIZE 4", "TITLE \"x\"", "DOMAIN_MIN 0 0 0", "# comment", "a\nb", "LUT_3D_SIZE 2\n0 0 0\n"] {
        assert!(is_inline_lut(inline), "{inline:?} is inline text");
    }
    for path in [r"C:\Grades\Film_LUT_v2.cube", "LUT_3D_SIZE.cube", "/luts/LUT_3D_SIZE_33.cube", "TITLE.cube", "rel/DOMAIN_x.cube", "look.cube"] {
        assert!(!is_inline_lut(path), "{path:?} is a path");
    }
}
