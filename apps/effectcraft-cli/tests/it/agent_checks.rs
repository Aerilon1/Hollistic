//! The agent checking commands: `script --strict`, `render-frames`, `inspect-layout` and
//! `validate`.

use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;

fn bin() -> Command {
    Command::new(crate::binary())
}

/// A folder of this test's own under the system temp folder, empty.
fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ec-agent-checks-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Build a project by running `js` against an empty one and saving it as `dir/p.ecproj`.
fn project(dir: &std::path::Path, js: &str) -> String {
    let p = dir.join("p.ecproj").to_string_lossy().into_owned();
    let out = bin().args(["script", "--eval", js, "--save-as", &p]).output().unwrap();
    assert!(out.status.success(), "building the project: {}", String::from_utf8_lossy(&out.stderr));
    p
}

fn run(args: &[&str]) -> (Option<i32>, String, String) {
    let out = bin().args(args).output().unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

fn png_size(path: &std::path::Path) -> (u32, u32) {
    image::image_dimensions(path).unwrap()
}

const SMALL: &str = "var c = app.project.items.addComp('Small', 160, 90, 1, 10, 24); c.layers.addSolid([0.2, 0.4, 0.8], 'Blue', 160, 90, 1);";

#[test]
fn strict_scripts_that_report_errors_exit_4_and_save_nothing() {
    let d = dir("strict");
    let p = project(&d, SMALL);
    let before = std::fs::read(&p).unwrap();
    // A line starting with ERR fails the run under --strict and nothing is saved.
    let edit = "app.project.item(1).layers.addSolid([1, 0, 0], 'Added', 160, 90, 1); writeLn('ERR layer x is wrong');";
    let (code, _, err) = run(&["script", "--eval", edit, "--project", &p, "--save", "--strict"]);
    assert_eq!(code, Some(4), "{err}");
    assert!(err.contains("ERR layer x is wrong"), "{err}");
    assert_eq!(std::fs::read(&p).unwrap(), before, "the project was written");
    // `$.error` writes such a line.
    let (code, out, _) = run(&["script", "--eval", "$.error('bad ', 7);", "--project", &p, "--save", "--strict"]);
    assert_eq!(code, Some(4));
    assert!(out.contains("ERROR: bad 7"), "{out}");
    // A script that throws fails too.
    let (code, _, _) = run(&["script", "--eval", "nope();", "--project", &p, "--save", "--strict"]);
    assert_eq!(code, Some(4));
    assert_eq!(std::fs::read(&p).unwrap(), before);
    // Without --strict the same script exits 0 and saves.
    let (code, _, err) = run(&["script", "--eval", edit, "--project", &p, "--save"]);
    assert_eq!(code, Some(0), "{err}");
    assert_ne!(std::fs::read(&p).unwrap(), before, "the project was not saved");
    // A clean script under --strict is saved.
    let (code, _, err) = run(&["script", "--eval", "writeLn('all good');", "--project", &p, "--save", "--strict"]);
    assert_eq!(code, Some(0), "{err}");
}

#[test]
fn render_frames_writes_one_file_per_time_from_one_load() {
    let d = dir("frames-dir");
    let p = project(&d, SMALL);
    let out_dir = d.join("out");
    let (code, out, err) = run(&["render-frames", "--project", &p, "--times", "0,1.5,9", "--out-dir", out_dir.to_str().unwrap(), "--json"]);
    assert_eq!(code, Some(0), "{err}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    let frames = v["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 3, "{v}");
    for f in frames {
        let path = PathBuf::from(f["file"].as_str().unwrap());
        assert!(path.is_file(), "{path:?}");
        assert_eq!(png_size(&path), (160, 90));
    }
    assert!(frames[0]["file"].as_str().unwrap().ends_with("Small_00000.000.png"), "{v}");
    // --frames and --every pick the same kind of times.
    let (code, out, err) = run(&["render-frames", "--project", &p, "--frames", "0,24", "--out-dir", out_dir.to_str().unwrap(), "--json"]);
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(serde_json::from_str::<Value>(out.trim()).unwrap()["frames"][1]["time"], serde_json::json!(1.0));
    let (code, out, _) = run(&["render-frames", "--project", &p, "--every", "4", "--out-dir", out_dir.to_str().unwrap(), "--json"]);
    assert_eq!(code, Some(0));
    assert_eq!(serde_json::from_str::<Value>(out.trim()).unwrap()["frames"].as_array().unwrap().len(), 3, "0, 4 and 8 s of a 10 s comp");
}

#[test]
fn render_frames_contact_sheet_has_the_size_of_its_grid() {
    let d = dir("frames-sheet");
    let p = project(&d, SMALL);
    let sheet = d.join("sheet.png");
    let s = sheet.to_str().unwrap();
    // Three tiles in two columns: 2 x 160 wide, 2 rows of 90.
    let (code, out, err) = run(&["render-frames", "--project", &p, "--times", "1,2,3", "--grid", "2", "--out", s, "--json"]);
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(png_size(&sheet), (320, 180));
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!((v["width"].as_u64(), v["height"].as_u64()), (Some(320), Some(180)), "{v}");
    assert_eq!(v["tiles"].as_array().unwrap().len(), 3);
    assert_eq!((v["tiles"][2]["x"].as_u64(), v["tiles"][2]["y"].as_u64()), (Some(0), Some(90)));
    // With labels each row grows by the strip under the tiles.
    let (code, out, err) = run(&["render-frames", "--project", &p, "--times", "1,2,3", "--grid", "2", "--out", s, "--label", "--json"]);
    assert_eq!(code, Some(0), "{err}");
    let (w, h) = png_size(&sheet);
    assert_eq!(w, 320);
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    let tile_h = v["tiles"][0]["height"].as_u64().unwrap() as u32;
    assert_eq!(tile_h, 90);
    assert!(h > 180 && (h - 180) % 2 == 0, "two rows with a strip each: {h}");
    assert_eq!(v["tiles"][2]["y"].as_u64(), Some(u64::from(90 + (h - 180) / 2)));
}

#[test]
fn render_frames_refuses_a_time_past_the_end() {
    let d = dir("frames-late");
    let p = project(&d, SMALL);
    let out_dir = d.join("out");
    let (code, _, err) = run(&["render-frames", "--project", &p, "--times", "1,99", "--out-dir", out_dir.to_str().unwrap()]);
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains("99") && err.contains("outside comp \"Small\""), "{err}");
    assert!(!out_dir.exists() || std::fs::read_dir(&out_dir).unwrap().next().is_none(), "nothing is rendered before the times are checked");
}

/// A 1920x1080 comp with point text at `x`, and one more layer made by `more`.
fn text_project(d: &std::path::Path, text: &str, x: u32, more: &str) -> String {
    let js = format!(
        "var c = app.project.items.addComp('Cour', 1920, 1080, 1, 5, 24);
         var t = c.layers.addText({text:?}); t.name = 'Title';
         var td = t.property('Source Text').value; td.fontSize = 60; t.property('Source Text').setValue(td);
         t.property('Position').setValue([{x}, 300]);
         {more}"
    );
    project(d, &js)
}

#[test]
fn inspect_layout_reports_text_running_off_the_right_edge() {
    let d = dir("layout-edge");
    let p = text_project(&d, &"WIDE ".repeat(30), 1700, "");
    let (code, out, err) = run(&["inspect-layout", "--project", &p, "--time", "1", "--json"]);
    assert_eq!(code, Some(3), "{out}\n{err}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    let w = v["warnings"].as_array().unwrap();
    assert!(w.iter().any(|w| w["kind"] == "off-canvas" && w["edge"] == "right" && w["layer"]["name"] == "Title"), "{v}");
    let (code, out, _) = run(&["inspect-layout", "--project", &p, "--time", "1"]);
    assert_eq!(code, Some(3));
    assert!(out.contains("off-canvas right") && out.contains("Title"), "{out}");
}

#[test]
fn inspect_layout_reports_overlapping_text() {
    let d = dir("layout-overlap");
    let more = "var u = c.layers.addText('SECOND LABEL'); u.name = 'Second'; u.property('Position').setValue([720, 310]);";
    let p = text_project(&d, "FIRST LABEL", 700, more);
    let (code, out, err) = run(&["inspect-layout", "--project", &p, "--time", "1", "--json"]);
    assert_eq!(code, Some(3), "{out}\n{err}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert!(v["warnings"].as_array().unwrap().iter().any(|w| w["kind"] == "overlap"), "{v}");
    assert!(v["warnings"].as_array().unwrap().iter().all(|w| w["kind"] != "off-canvas"), "{v}");
    // Not asked for: no warning, exit 0.
    let (code, _, err) = run(&["inspect-layout", "--project", &p, "--time", "1", "--overlap", "none"]);
    assert_eq!(code, Some(0), "{err}");
}

#[test]
fn inspect_layout_of_a_clean_comp_exits_0() {
    let d = dir("layout-clean");
    let p = text_project(&d, "Short title", 960, "");
    let (code, out, err) = run(&["inspect-layout", "--project", &p, "--times", "0,2", "--margin", "10"]);
    assert_eq!(code, Some(0), "{out}\n{err}");
    assert!(out.contains("0 warnings") && out.contains("Title"), "{out}");
    // The same comp read for every comp of the project.
    let (code, _, err) = run(&["inspect-layout", "--project", &p, "--all-comps", "--every", "2"]);
    assert_eq!(code, Some(0), "{err}");
}

#[test]
fn validate_names_missing_footage_and_exits_4() {
    let d = dir("validate-missing");
    let media = d.join("clip.png");
    image::RgbaImage::from_pixel(8, 8, image::Rgba([255, 0, 0, 255])).save(&media).unwrap();
    let js = format!(
        "var f = app.project.importFile(new ImportOptions(File({:?}))); var c = app.project.items.addComp('V', 160, 90, 1, 2, 24); c.layers.add(f);",
        media.to_str().unwrap()
    );
    let p = project(&d, &js);
    let (code, out, err) = run(&["validate", "--project", &p]);
    assert_eq!(code, Some(0), "a project whose media is there is clean: {out}\n{err}");
    std::fs::remove_file(&media).unwrap();
    let (code, out, err) = run(&["validate", "--project", &p]);
    assert_eq!(code, Some(4), "{out}\n{err}");
    assert!(out.contains("missing footage") && out.contains("clip.png"), "{out}");
    let (code, out, _) = run(&["validate", "--project", &p, "--json"]);
    assert_eq!(code, Some(4));
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["errors"][0]["kind"], "missing-footage", "{v}");
}

#[test]
fn validate_finds_a_failing_expression_and_bounds_warnings() {
    let d = dir("validate-expr");
    let js = "var c = app.project.items.addComp('E', 160, 90, 1, 2, 24);
              var s = c.layers.addSolid([1, 0, 0], 'Red', 160, 90, 1);
              s.property('Opacity').expression = 'thisLayer.noSuchThing.value';
              var t = c.layers.addSolid([0, 1, 0], 'Wide', 400, 20, 1); t.property('Position').setValue([80, 45]);";
    let p = project(&d, js);
    let (code, out, _) = run(&["validate", "--project", &p]);
    assert_eq!(code, Some(4), "{out}");
    assert!(out.contains("expression") && out.contains("Red"), "{out}");
    // Without the broken expression only the bounds check has anything to say.
    let js2 = "var c = app.project.items.addComp('E', 160, 90, 1, 2, 24); var t = c.layers.addSolid([0, 1, 0], 'Wide', 400, 20, 1); t.property('Position').setValue([80, 45]);";
    let p2 = d.join("q.ecproj").to_string_lossy().into_owned();
    assert!(bin().args(["script", "--eval", js2, "--save-as", &p2]).output().unwrap().status.success());
    let (code, out, _) = run(&["validate", "--project", &p2]);
    assert_eq!(code, Some(0), "{out}");
    // A solid (an image-like layer) that bleeds off the edge is left alone unless asked for.
    let (code, out, _) = run(&["validate", "--project", &p2, "--bounds"]);
    assert_eq!(code, Some(0), "{out}");
    let (code, out, _) = run(&["validate", "--project", &p2, "--bounds", "--off-canvas", "all"]);
    assert_eq!(code, Some(3), "{out}");
    assert!(out.contains("off-canvas") && out.contains("Wide"), "{out}");
}

#[test]
fn inspect_layout_off_canvas_covers_text_by_default_and_shapes_on_request() {
    let d = dir("layout-scope");
    let shape = "var sh = c.layers.addShape(); sh.name = 'Glow';
        var grp = sh.property('ADBE Root Vectors Group').addProperty('ADBE Vector Group');
        var rect = grp.property('ADBE Vectors Group').addProperty('ADBE Vector Shape - Rect');
        rect.property('ADBE Vector Rect Size').setValue([400, 200]);
        var fill = grp.property('Contents').addProperty('ADBE Vector Graphic - Fill'); fill.property('ADBE Vector Fill Color').setValue([1, 0, 0]);
        sh.property('Position').setValue([1900, 300]);";
    let p = text_project(&d, "Short title", 960, shape);
    let (code, out, err) = run(&["inspect-layout", "--project", &p, "--time", "1"]);
    assert_eq!(code, Some(0), "a shape bleeding off the edge is not a warning by default: {out}\n{err}");
    let (code, out, _) = run(&["inspect-layout", "--project", &p, "--time", "1", "--off-canvas", "all"]);
    assert_eq!(code, Some(3), "{out}");
    assert!(out.contains("off-canvas right") && out.contains("Glow"), "{out}");
    let (code, _, _) = run(&["inspect-layout", "--project", &p, "--time", "1", "--off-canvas", "none"]);
    assert_eq!(code, Some(0));
    let (code, _, err) = run(&["inspect-layout", "--project", &p, "--time", "1", "--off-canvas", "bogus"]);
    assert_eq!(code, Some(2), "{err}");
}

#[test]
fn inspect_layout_reports_a_warning_over_consecutive_times_once() {
    let d = dir("layout-group");
    let p = text_project(&d, &"WIDE ".repeat(30), 1700, "");
    let (code, out, err) = run(&["inspect-layout", "--project", &p, "--every", "1"]);
    assert_eq!(code, Some(3), "{out}\n{err}");
    let warns: Vec<&str> = out.lines().filter(|l| l.starts_with("WARN") && l.contains("right")).collect();
    assert_eq!(warns.len(), 1, "{out}");
    assert!(warns[0].contains("@ 0.000-4.000s"), "{}", warns[0]);
    let (_, out, _) = run(&["inspect-layout", "--project", &p, "--every", "1", "--json"]);
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    let g = v["grouped"].as_array().unwrap().iter().find(|g| g["edge"] == "right").unwrap().clone();
    assert_eq!((g["firstTime"].as_f64(), g["lastTime"].as_f64(), g["count"].as_u64()), (Some(0.0), Some(4.0), Some(5)), "{v}");
    assert_eq!(v["warnings"].as_array().unwrap().iter().filter(|w| w["edge"] == "right").count(), 5, "per-time entries stay");
}
