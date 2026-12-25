//! An Output Module's Crop and locked-aspect Resize write the size the queue row
//! shows (`output_size`), the cropped picture's aspect and no empty band, on a single export and on
//! a shared render's module. `fit` pads or cuts a frame of another size to `output_size`, so the
//! file's size alone can't tell: these look at the picture.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use effectcraft_color::Label;
use effectcraft_export::render_queue::{Crop, OutputFormat, OutputModule, OutputUpscale, RenderSettings, Resize, ResizeQuality, TimeSpan};
use effectcraft_export::{Job, Sink, can_share, export, export_many};
use effectcraft_keyframe::Value;
use effectcraft_media::MediaPool;
use effectcraft_project::{Comp, ItemId, ItemKind, LayerSource, Project, Solid, build};
use effectcraft_raster::Image;
use effectcraft_render::NoFootage;
use effectcraft_time::{FrameRate, Tick};
use image::RgbaImage;

const W: u32 = 160;
const H: u32 = 96;
/// The comp's row where the red band ends and the green one starts.
const SPLIT: f64 = 48.0;

fn band(p: &mut Project, comp: &mut Comp, name: &str, color: [f32; 3], y: f64) {
    let id = p.add_item(name, Label::Red, None, ItemKind::Solid(Solid { color, width: W, height: H / 2, pixel_aspect: 1.0 }));
    let mut l = build::layer(p, comp, name, LayerSource::Solid { item: id }, (W, H / 2), None);
    l.props.prop_mut("transform/position").unwrap().value = Value::Vec3([f64::from(W) / 2.0, y, 0.0]);
    comp.layers.push(l);
}

/// Red above row [`SPLIT`], green below it, two frames.
fn project() -> (Project, ItemId) {
    let mut p = Project::default();
    let mut comp = Comp::new(W, H, FrameRate::new(10, 1), Tick::from_seconds_f64(0.2));
    band(&mut p, &mut comp, "Red", [1.0, 0.0, 0.0], 24.0);
    band(&mut p, &mut comp, "Green", [0.0, 1.0, 0.0], 72.0);
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

type Files = Arc<Mutex<BTreeMap<String, Vec<u8>>>>;

fn sink(files: &Files) -> Box<Sink> {
    let files = files.clone();
    Box::new(move |path: &str, data: Vec<u8>| {
        files.lock().unwrap_or_else(|e| e.into_inner()).insert(path.replace('\\', "/"), data);
    })
}

fn first_frame(files: &Files, prefix: &str) -> RgbaImage {
    let f = files.lock().unwrap_or_else(|e| e.into_inner());
    let (_, bytes) = f.iter().find(|(k, _)| k.starts_with(prefix)).expect("a written frame");
    image::load_from_memory(bytes).expect("png").to_rgba8()
}

fn job<'a>(p: &'a Project, comp: ItemId, settings: &'a RenderSettings, output: &'a OutputModule, path: &'a str, sink: Option<&'a Sink>) -> Job<'a> {
    Job { project: p, footage: &NoFootage, expr: None, accel: None, comp, settings, output, path, sink, options: Default::default(), nested_switches: true }
}

/// `om`'s first frame through `export` and through `export_many` beside a plain module.
fn written(s: &RenderSettings, om: &OutputModule) -> [RgbaImage; 2] {
    let (p, cid) = project();
    let plain = OutputModule::for_format(OutputFormat::PngSequence);
    let files: Files = Arc::default();
    let out = sink(&files);
    export(&job(&p, cid, s, om, "/one/m_[#####].png", Some(&*out)), &mut |_| true).expect("export");
    let jobs = [job(&p, cid, s, om, "/many/m_[#####].png", Some(&*out)), job(&p, cid, s, &plain, "/many/z_[#####].png", Some(&*out))];
    assert!(can_share(&jobs));
    for r in export_many(&jobs, &mut |_| true) {
        r.expect("shared export");
    }
    [first_frame(&files, "/one/m_"), first_frame(&files, "/many/m_")]
}

/// The written frame `(w, h)`, the first row of the green band in it (`split`, ±1 for the filter),
/// its last row holding the picture (a frame smaller than `output_size` is padded with nothing).
fn check(what: &str, resolution: f64, om: &OutputModule, want: (u32, u32), split: f64) {
    check_in(what, &settings(resolution), om, want, split);
}

fn settings(resolution: f64) -> RenderSettings {
    RenderSettings { time_span: TimeSpan::LengthOfComp, resolution, ..Default::default() }
}

fn check_in(what: &str, s: &RenderSettings, om: &OutputModule, want: (u32, u32), split: f64) {
    let (p, cid) = project();
    let comp = p.comp(cid).unwrap();
    assert_eq!(om.output_size(comp, s), want, "{what}: the queue row's size");
    for (path, img) in ["export", "export_many"].into_iter().zip(written(s, om)) {
        assert_eq!(img.dimensions(), want, "{what}, {path}: the file's size");
        let x = want.0 / 2;
        let green = (0..want.1).find(|&y| img.get_pixel(x, y).0[1] > 127).unwrap_or(want.1);
        assert!((f64::from(green) - split).abs() <= 1.0, "{what}, {path}: the green band starts at row {green}, not {split}: the wrong aspect");
        for x in [0, x, want.0 - 1] {
            let px = img.get_pixel(x, want.1 - 1).0;
            assert!(px[3] == 255 && px[1] > 127, "{what}, {path}: an empty band at the bottom ({x}: {px:?})");
        }
    }
}

fn module(crop: Crop, width: u32, height: u32, lock_aspect: bool) -> OutputModule {
    OutputModule {
        crop,
        resize: Resize { enabled: true, width, height, lock_aspect, ..Default::default() },
        ..OutputModule::for_format(OutputFormat::PngSequence)
    }
}

fn edges(top: i32, left: i32, bottom: i32, right: i32) -> Crop {
    Crop { enabled: true, top, left, bottom, right, ..Default::default() }
}

fn roi(quad: [f64; 4]) -> Crop {
    Crop { enabled: true, use_roi: true, roi: Some(quad), ..Default::default() }
}

#[test]
fn a_locked_resize_of_pixel_edges_writes_the_cropped_aspect() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    // 160x80 cropped, 80 wide: 40 rows, the split 32 rows into the 80.
    check("top", 1.0, &module(edges(16, 0, 0, 0), 80, 0, true), (80, 40), 16.0);
    // 120x80: the sides count too.
    check("three sides", 1.0, &module(edges(0, 20, 16, 20), 60, 0, true), (60, 40), 24.0);
    // A Crop that pads: 160x112, the split 16 rows lower, the module's height not cut.
    check("padding", 1.0, &module(edges(-16, 0, 0, 0), 80, 0, true), (80, 56), 32.0);
    // Edges are output pixels: 320x176 at render scale 2.
    check("render scale 2", 2.0, &module(edges(16, 0, 0, 0), 80, 0, true), (80, 44), 20.0);
    // Resize Quality Low takes the other resampler, to the same size.
    let mut low = module(edges(16, 0, 0, 0), 80, 0, true);
    low.resize.quality = ResizeQuality::Low;
    check("low quality", 1.0, &low, (80, 40), 16.0);
}

#[test]
fn a_locked_resize_of_a_region_of_interest_writes_the_regions_aspect() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    // Rows 16..76 and 120 wide: 40 rows, the split 32 of the 60 rows down.
    check("scale 1", 1.0, &module(roi([20.0, 16.0, 120.0, 60.0]), 80, 0, true), (80, 40), 32.0 / 60.0 * 40.0);
    check("scale 2", 2.0, &module(roi([20.0, 16.0, 120.0, 60.0]), 80, 0, true), (80, 40), 32.0 / 60.0 * 40.0);
    // A quad that rounds differently at the render scale: 201x51 output pixels (not the 101x25 it
    // is at scale 1), rows 80..131 of the 192.
    check("scale 2, fractional", 2.0, &module(roi([10.25, 40.0, 100.5, 25.25]), 400, 0, true), (400, 101), 16.0 / 51.0 * 101.0);
    // 16x10 at half resolution, not 33x20: rows 20..30 of the 48, the split 4 rows down.
    check("scale 0.5", 0.5, &module(roi([5.0, 40.0, 33.0, 20.0]), 80, 0, true), (80, 50), 20.0);
    // The AI upscale output's factor is render scale too (no processor in
    // this binary: the bicubic fallback, the output's size all the same).
    let upscaled = RenderSettings { ai_upscale: Some(OutputUpscale { model: "compact".into(), factor: 2 }), ..settings(1.0) };
    check_in("AI upscale 2x, fractional", &upscaled, &module(roi([10.25, 40.0, 100.5, 25.25]), 400, 0, true), (400, 101), 16.0 / 51.0 * 101.0);
}

#[test]
fn an_unlocked_or_an_uncropped_resize_is_unchanged() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let split = (SPLIT - 16.0) / 80.0;
    check("unlocked", 1.0, &module(edges(16, 0, 0, 0), 80, 50, false), (80, 50), split * 50.0);
    check("unlocked, scale 2", 2.0, &module(roi([0.0, 16.0, 160.0, 80.0]), 80, 50, false), (80, 50), split * 50.0);
    check("no Crop", 1.0, &module(Crop::default(), 80, 0, true), (80, 48), 24.0);
    check("no Crop, scale 2", 2.0, &module(Crop::default(), 80, 0, true), (80, 48), 24.0);
    // The Crop alone: no Resize.
    let cropped = OutputModule { crop: edges(16, 0, 0, 0), ..OutputModule::for_format(OutputFormat::PngSequence) };
    check("no Resize", 1.0, &cropped, (160, 80), 32.0);
}

/// The Resize that lands on the cropped size is no Resize: the very pixels of
/// the Crop alone, not a resampled copy.
#[test]
fn a_locked_resize_to_the_cropped_width_is_the_cropped_frame() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    for (what, resolution, crop, width) in [("edges", 1.0, edges(16, 0, 0, 0), 160), ("region, scale 2", 2.0, roi([20.0, 16.0, 120.0, 60.0]), 240)] {
        let alone = OutputModule { crop, ..OutputModule::for_format(OutputFormat::PngSequence) };
        let s = settings(resolution);
        let [a, b] = written(&s, &alone);
        let [c, d] = written(&s, &module(crop, width, 0, true));
        assert!(a == c && b == d, "{what}: the Resize changed the Crop's pixels");
    }
}

/// A Crop past the frame leaves the one row or column `frame_size` and `crop`
/// both clamp to; the queue row, the frame and the file stay one size.
#[test]
fn a_crop_past_the_frame_writes_the_queue_rows_size() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let (p, cid) = project();
    let comp = p.comp(cid).unwrap();
    let s = settings(1.0);
    let cases = [
        ("rows, locked", module(edges(200, 0, 0, 0), 80, 0, true), (80, 1)),
        ("columns, locked", module(edges(0, 200, 0, 0), 8, 0, true), (8, 768)),
        ("both, locked", module(edges(60, 100, 60, 100), 80, 0, true), (80, 80)),
        ("rows, unlocked", module(edges(200, 0, 0, 0), 80, 50, false), (80, 50)),
        ("rows, no Resize", OutputModule { crop: edges(200, 0, 0, 0), ..OutputModule::for_format(OutputFormat::PngSequence) }, (160, 1)),
    ];
    for (what, om, want) in &cases {
        assert_eq!(om.output_size(comp, &s), *want, "{what}: the queue row's size");
        for img in written(&s, om) {
            assert_eq!(img.dimensions(), *want, "{what}: the file's size");
        }
    }
    // The column that is left still holds the comp's picture, stretched by the locked aspect.
    check("the last column", 1.0, &module(edges(0, 159, 0, 0), 8, 0, true), (8, 768), 384.0);
}

/// `om`'s second frame as a real movie, through the footage path.
fn movie(name: &str, om: &OutputModule) -> Arc<Image> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/crop_resize");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join(name);
    let path = path.to_string_lossy();
    let (p, cid) = project();
    let s = settings(1.0);
    export(&job(&p, cid, &s, om, &path, None), &mut |_| true).expect("export");
    let f = effectcraft_media::probe(Path::new(&*path)).expect("probe our output");
    MediaPool::new().frame_at(&f, f.frame_rate.tick_of(1)).expect("decode")
}

/// Odd sizes: H.264 and HEVC write the queue row's even size by taking the
/// last row and column off `frame_size`'s frame (`coded_size` + `fit`), never by padding one; the
/// other codecs keep them. The picture still fills the frame, with the cropped aspect.
#[test]
fn a_codecs_rounding_takes_a_row_off_the_picture_and_adds_no_band() {
    let _one = crate::overlap::PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let (p, cid) = project();
    let comp = p.comp(cid).unwrap();
    let s = settings(1.0);
    let cases = [
        ("h264.mp4", OutputFormat::H264, (80, 40)),
        ("hevc.mp4", OutputFormat::Hevc, (80, 40)),
        ("av1.mp4", OutputFormat::Av1, (81, 41)),
        ("prores.mov", OutputFormat::ProRes, (81, 41)),
    ];
    for (name, format, want) in cases {
        // 160x80 cropped, 81 wide: 41 rows (40.5 rounded), the split 32 of the 80 rows down.
        let om = OutputModule { format, ..module(edges(16, 0, 0, 0), 81, 0, true) };
        assert_eq!(om.output_size(comp, &s), want, "{name}: the queue row's size");
        let img = movie(name, &om);
        assert_eq!((img.width, img.height), want, "{name}: the file's size");
        let x = want.0 / 2;
        let green = (0..want.1).find(|&y| img.data[img.idx(x, y)][1] > 0.4).unwrap_or(want.1);
        assert!(green.abs_diff(16) <= 2, "{name}: the green band starts at row {green}: the wrong aspect");
        let px = img.data[img.idx(x, want.1 - 1)];
        assert!(px[1] > 0.4, "{name}: an empty band at the bottom ({px:?})");
    }
}
