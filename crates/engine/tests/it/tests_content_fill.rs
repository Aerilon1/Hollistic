//! Content-Aware Fill keeps the working-space colours. The fill frames are written
//! as 16-bit PNG and imported with Preserve RGB, so the fill layer shows the pixels it replaces
//! in a linear or colour-managed project (before, they were converted from sRGB a second time).

use std::sync::Arc;

use effectcraft_color::{ColorSpace, Label};
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, build};
use effectcraft_raster::Image;
use effectcraft_render::{FootageSource, RenderOpts};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

const FPS: u32 = 25;
const SIZE: (u32, u32) = (48, 32);
/// Dark, where 8-bit linear values would band.
const COLOUR: [f32; 3] = [0.03, 0.05, 0.07];

/// A flat colour for the source clip; image-sequence footage is read from its PNG files as the
/// media layer reads them (16-bit PNGs keep their 16 bits; values stay as stored).
struct Source;

impl FootageSource for Source {
    fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
        if f.kind == FootageKind::Sequence {
            let png = image::open(f.sequence.first()?).ok()?;
            let (w, h) = (png.width(), png.height());
            let raw = png.to_rgba16();
            let mut img = Image::new(w, h);
            for (k, p) in img.data.iter_mut().enumerate() {
                let v = |c: usize| raw.as_raw().get(k * 4 + c).map_or(0.0, |&x| f32::from(x) / 65535.0);
                *p = [v(0), v(1), v(2), v(3)];
            }
            return Some(Arc::new(img));
        }
        Some(Arc::new(Image::filled(f.width, f.height, [COLOUR[0], COLOUR[1], COLOUR[2], 1.0])))
    }
}

fn tmp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ec-fillcolour-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let _ = std::fs::create_dir_all(&d);
    d
}

/// A one-frame comp with a flat-colour clip, a project colour setup, and a Subtract mask.
fn project(space: Option<ColorSpace>, linearize: bool) -> (Session, ItemId, LayerId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Fill", "width": SIZE.0, "height": SIZE.1, "frameRate": FPS, "duration": 1.0 / f64::from(FPS)})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let lid = s
        .edit("clip", None, |p, _| {
            p.settings.bit_depth = effectcraft_project::BitDepth::Bpc32;
            p.settings.working_space = space;
            p.settings.linearize = linearize;
            let footage = Footage {
                path: "synthetic.mov".into(),
                kind: FootageKind::Video,
                width: SIZE.0,
                height: SIZE.1,
                frame_rate: FrameRate::new(FPS as i64, 1),
                duration: Tick::from_seconds_f64(1.0),
                has_video: true,
                codec: "SYN".into(),
                ..Default::default()
            };
            let item = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(footage));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "Clip", LayerSource::Footage { item }, SIZE, None);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.footage = Arc::new(Source);
    s.execute("layer.select", json!({"layers": [lid.0]})).unwrap();
    s.execute("layer.addMask", json!({"rect": [16.0, 8.0, 16.0, 16.0], "mode": "subtract"})).unwrap();
    (s, cid, lid)
}

fn show(s: &mut Session, cid: ItemId, only: LayerId) {
    s.edit("show", None, |p, _| {
        for l in &mut p.comp_mut(cid).unwrap().layers {
            l.switches.video = l.id == only;
        }
        Ok(())
    })
    .unwrap();
}

fn px(s: &Session, cid: ItemId, x: i64, y: i64) -> [f32; 3] {
    let p = s.render(cid, Tick::ZERO, RenderOpts::default()).get(x, y);
    [p[0], p[1], p[2]]
}

/// Fill the hole with `method`, and compare the fill layer's rendered pixels, inside the hole
/// and outside it, with the source's own (flat) pixels: within `tol`.
fn assert_fill_matches_source(s: &mut Session, cid: ItemId, clip: LayerId, method: &str, tol: f32, tag: &str) -> (LayerId, Vec<String>) {
    let out = tmp(&format!("{tag}-{method}"));
    let r = s.execute("contentFill.generate", json!({"method": method, "range": "workArea", "outputDir": out.to_string_lossy(), "wait": true})).unwrap();
    let fill = LayerId(r["layer"].as_u64().unwrap());
    let files: Vec<String> = r["files"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    show(s, cid, clip);
    let want = px(s, cid, 4, 4);
    show(s, cid, fill);
    for (x, y) in [(4, 4), (24, 16), (20, 12)] {
        let got = px(s, cid, x, y);
        for c in 0..3 {
            assert!((got[c] - want[c]).abs() <= tol, "{method} at ({x},{y}) channel {c}: fill {} vs source {}", got[c], want[c]);
        }
    }
    (fill, files)
}

fn preserve_rgb(s: &Session, fill: LayerId, cid: ItemId) -> bool {
    let Some(LayerSource::Footage { item }) = s.project.comp(cid).and_then(|c| c.layer(fill)).map(|l| l.source.clone()) else { panic!("footage layer") };
    let Some(ItemKind::Footage(f)) = s.project.item(item).map(|i| &i.kind) else { panic!("footage item") };
    f.preserve_rgb
}

#[test]
fn a_fill_in_a_linear_rec2020_project_matches_the_source() {
    for method in ["object", "surface", "edgeBlend"] {
        let (mut s, cid, clip) = project(Some(ColorSpace::Rec2020), true);
        let (fill, files) = assert_fill_matches_source(&mut s, cid, clip, method, 1.0 / 4096.0, "linear");
        assert!(preserve_rgb(&s, fill, cid));
        // 16-bit files named as before.
        assert!(files[0].ends_with("fill_00000.png"));
        assert!(matches!(image::open(&files[0]).unwrap(), image::DynamicImage::ImageRgba16(_)));
        let _ = std::fs::remove_dir_all(std::path::Path::new(&files[0]).parent().unwrap());
    }
}

#[test]
fn a_fill_in_a_managed_non_linear_project_matches_the_source() {
    let (mut s, cid, clip) = project(Some(ColorSpace::DisplayP3), false);
    let (_, files) = assert_fill_matches_source(&mut s, cid, clip, "object", 1.0 / 4096.0, "managed");
    let _ = std::fs::remove_dir_all(std::path::Path::new(&files[0]).parent().unwrap());
}

#[test]
fn an_unmanaged_fill_is_unchanged() {
    let (mut s, cid, clip) = project(None, false);
    let (fill, files) = assert_fill_matches_source(&mut s, cid, clip, "object", 2.0 / 65535.0, "unmanaged");
    // The pixels in the file are the source's, to the 16-bit step.
    let raw = image::open(&files[0]).unwrap().to_rgba16();
    for (c, &v) in COLOUR.iter().enumerate() {
        let got = f32::from(raw.get_pixel(24, 16).0[c]) / 65535.0;
        assert!((got - v).abs() <= 1.0 / 65535.0, "channel {c}: {got} vs {v}");
    }
    assert!(preserve_rgb(&s, fill, cid), "set for every project, which converts nothing unmanaged");
    let _ = std::fs::remove_dir_all(std::path::Path::new(&files[0]).parent().unwrap());
}

/// A project saved before the change: its fill footage is 8-bit PNGs without Preserve RGB, and
/// they keep converting like any other file (nothing migrates).
#[test]
fn an_old_8_bit_fill_layer_renders_as_before() {
    let old = Footage { kind: FootageKind::Sequence, width: SIZE.0, height: SIZE.1, has_video: true, codec: "PNG".into(), ..Default::default() };
    let saved = serde_json::to_value(&old).unwrap();
    assert!(saved.get("preserveRgb").is_none(), "a footage without Preserve RGB saves without the field");
    let back: Footage = serde_json::from_value(saved).unwrap();
    assert!(!old.preserve_rgb && !back.preserve_rgb, "a saved footage without the field reads as false");
    for (space, linear) in [(Some(ColorSpace::Rec2020), true), (Some(ColorSpace::DisplayP3), false), (None, false)] {
        let (mut s, cid, _) = project(space, linear);
        // The old 8-bit file, and the same 8-bit values served as plain footage.
        let dir = tmp("old");
        let q = COLOUR.map(|v| (v * 255.0).round() as u8);
        let rgba: Vec<u8> = (0..SIZE.0 * SIZE.1).flat_map(|_| [q[0], q[1], q[2], 255]).collect();
        let path = dir.join("fill_00000.png");
        std::fs::write(&path, effectcraft_engine::test_support::encode_png(&rgba, SIZE.0, SIZE.1).unwrap()).unwrap();
        let legacy = s
            .edit("legacy", None, |p, _| {
                let comp = p.comp(cid).unwrap().clone();
                let f = Footage {
                    path: path.to_string_lossy().into(),
                    sequence: vec![path.to_string_lossy().into()],
                    frame_rate: FrameRate::new(FPS as i64, 1),
                    duration: Tick::from_seconds_f64(1.0),
                    ..old.clone()
                };
                let item = p.add_item("old fill", Label::Lavender, None, ItemKind::Footage(f));
                let l = build::layer(p, &comp, "Old fill", LayerSource::Footage { item }, SIZE, None);
                let lid = l.id;
                p.comp_mut(cid).unwrap().layers.insert(0, l);
                Ok(lid)
            })
            .unwrap();
        // What the old fill footage renders: converted from sRGB to the working space.
        show(&mut s, cid, legacy);
        let got = px(&s, cid, 4, 4);
        // The reference: the same 8-bit values as one flat clip through the normal import path.
        let (mut r, rcid, rclip) = project(space, linear);
        r.footage = Arc::new(Flat(q.map(|v| f32::from(v) / 255.0)));
        show(&mut r, rcid, rclip);
        let want = px(&r, rcid, 4, 4);
        for c in 0..3 {
            assert!((got[c] - want[c]).abs() < 1e-6, "{space:?}: channel {c}: {} vs {}", got[c], want[c]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A flat colour for every clip.
struct Flat([f32; 3]);

impl FootageSource for Flat {
    fn frame(&self, _: ItemId, f: &Footage, _: Tick) -> Option<Arc<Image>> {
        Some(Arc::new(Image::filled(f.width, f.height, [self.0[0], self.0[1], self.0[2], 1.0])))
    }
}
