//! An export never reads a layer entry made with an older version of a LUT the
//! user has since edited: the layer key (also the
//! disk tier's) folds the size and time of the files its effects read
//! (`effectcraft_effects::file_stamp::layer_files_key`).
//!
//! The comp: 64×48 @ 10 fps, 1 s; a grey solid with an animated Gaussian Blur (every frame its own
//! layer entry) and an Apply Color LUT reading a `.cube` file.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use effectcraft_color::Label;
use effectcraft_effects::file_stamp::{FRESH, layer_files_key};
use effectcraft_export::render_queue::{OutputFormat, OutputModule, RenderSettings, TimeSpan};
use effectcraft_export::{Job, JobOptions, export};
use effectcraft_project::{Comp, ItemId, ItemKind, Keyframe, Layer, LayerSource, Project, Solid, Value, build};
use effectcraft_render::NoFootage;
use effectcraft_render::disk_cache::{DiskCache, comp_content_key};
use effectcraft_time::{FrameRate, Tick};

const W: u32 = 64;
const H: u32 = 48;
const FRAMES: i64 = 10;

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out/export/stale_files").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

/// A 2³ `.cube` mapping every colour to `rgb`.
fn cube(rgb: [f32; 3]) -> String {
    format!("LUT_3D_SIZE 2\n{}", format!("{} {} {}\n", rgb[0], rgb[1], rgb[2]).repeat(8))
}

/// Rewrite `path`, move its modified time ahead and wait out the stamp window.
fn rewrite(path: &Path, text: &str) {
    std::fs::write(path, text).expect("rewrite");
    let f = std::fs::OpenOptions::new().write(true).open(path).expect("open");
    f.set_modified(SystemTime::now() + Duration::from_secs(10)).expect("set mtime");
    drop(f);
    std::thread::sleep(FRESH + Duration::from_millis(100));
}

fn add_effect(p: &mut Project, l: &mut Layer, id: &str, set: impl FnOnce(&mut effectcraft_project::PropGroup)) {
    let spec = effectcraft_effects::find(id).expect("effect");
    let mut next = p.next_id;
    let mut fx = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [W as f64, H as f64]);
    p.next_id = next;
    set(&mut fx);
    l.props.sub_mut("effects").expect("effects").children.push(fx.into());
}

/// The comp; `lut`: the Apply Color LUT's file (`None`: no LUT effect).
fn project(lut: Option<&str>) -> (Project, ItemId) {
    let mut p = Project::default();
    let rate = FrameRate::new(10, 1);
    let mut comp = Comp::new(W, H, rate, rate.tick_of(FRAMES));
    let sid = p.add_item("Grey", Label::Red, None, ItemKind::Solid(Solid { color: [0.5, 0.5, 0.5], width: 40, height: 30, pixel_aspect: 1.0 }));
    let mut l = build::layer(&mut p, &comp, "Grey", LayerSource::Solid { item: sid }, (40, 30), None);
    add_effect(&mut p, &mut l, "ec.blur.gaussian", |fx| {
        let b = fx.prop_mut("blurriness").expect("blurriness");
        b.keys = vec![Keyframe::new(Tick::ZERO, Value::Scalar(0.0)), Keyframe::new(rate.tick_of(FRAMES), Value::Scalar(8.0))];
    });
    if let Some(path) = lut {
        add_effect(&mut p, &mut l, "ec.utility.applylut", |fx| fx.prop_mut("lut").expect("lut").value = Value::Str(path.into()));
    }
    comp.layers.push(l);
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    (p, cid)
}

fn layer(p: &Project, cid: ItemId) -> &Layer {
    match &p.item(cid).expect("comp").kind {
        ItemKind::Comp(c) => &c.layers[0],
        _ => panic!("not a comp"),
    }
}

/// Export to `out`; the movie's bytes.
fn run(p: &Project, cid: ItemId, out: &Path, disk: Option<Arc<DiskCache>>) -> Vec<u8> {
    let s = RenderSettings { time_span: TimeSpan::LengthOfComp, ..Default::default() };
    let om = OutputModule::for_format(OutputFormat::H264);
    let path = out.to_string_lossy().into_owned();
    let job = Job {
        project: p,
        footage: &NoFootage,
        expr: None,
        accel: None,
        comp: cid,
        settings: &s,
        output: &om,
        path: &path,
        sink: None,
        options: JobOptions { disk: disk.clone(), ..Default::default() },
        nested_switches: true,
    };
    let r = export(&job, &mut |_| true).expect("export");
    assert_eq!(r.frames, FRAMES as u64);
    if let Some(dc) = &disk {
        dc.flush();
    }
    std::fs::read(&r.path).expect("read the movie")
}

/// Without the fix the export after the edit read the old LUT's layers from the disk cache (and
/// the process kept the old table, so even a cold export showed it).
#[test]
fn an_export_after_the_lut_file_changed_equals_a_cold_one() {
    let d = dir("export");
    let lut = d.join("look.cube");
    std::fs::write(&lut, cube([1.0, 0.2, 0.1])).expect("write");
    let (p, cid) = project(Some(&lut.to_string_lossy()));
    let cold_a = run(&p, cid, &d.join("cold-a.mp4"), None);
    let dc = DiskCache::open(d.join("Disk Cache"), 1 << 30).expect("disk cache");
    dc.set_min_layer_ms(0); // every layer is written
    let first = run(&p, cid, &d.join("first.mp4"), Some(dc.clone()));
    assert!(first == cold_a, "an export writing the disk cache changed the movie");
    assert!(dc.stats().writes >= FRAMES as u64, "the first export wrote its layers: {:?}", dc.stats());
    rewrite(&lut, &cube([0.1, 0.3, 1.0]));
    let cold_b = run(&p, cid, &d.join("cold-b.mp4"), None);
    assert!(cold_b != cold_a, "the edited LUT changed nothing in a cold export");
    let warm = run(&p, cid, &d.join("warm.mp4"), Some(dc.clone()));
    assert!(warm == cold_b, "the export after the edit read the old LUT's layers from the disk cache");
    // Unchanged again: the entries made with the new file serve the next export.
    let hits = dc.stats().hits;
    let again = run(&p, cid, &d.join("again.mp4"), Some(dc.clone()));
    assert!(again == cold_b);
    assert!(dc.stats().hits - hits >= FRAMES as u64, "the unchanged file's entries were not read: {:?}", dc.stats());
}

/// The keys of layers that read no file are as before (`layer_files_key` is `None` and folds
/// nothing); a LUT file's key follows the file, and the comp's content key with it.
#[test]
fn only_layers_reading_a_file_get_a_files_key() {
    let d = dir("keys");
    let (p, cid) = project(None);
    assert_eq!(layer_files_key(layer(&p, cid), None), None, "a layer without file parameters");
    // Inline `.cube` text is in the parameter value (the key hashes it already).
    let (p, cid) = project(Some(&cube([0.5, 0.5, 0.5])));
    assert_eq!(layer_files_key(layer(&p, cid), None), None, "inline LUT text");
    let lut = d.join("k.cube");
    std::fs::write(&lut, cube([1.0, 0.0, 0.0])).expect("write");
    let (mut p, cid) = project(Some(&lut.to_string_lossy()));
    let k1 = layer_files_key(layer(&p, cid), None).expect("a LUT file counts");
    // Only the effects the key covers count: the blur (the first) reads no file.
    assert_eq!(layer_files_key(layer(&p, cid), Some(1)), None);
    let c1 = comp_content_key(&p, cid);
    assert_eq!(layer_files_key(layer(&p, cid), None), Some(k1), "stable while the file is unchanged");
    rewrite(&lut, &cube([0.0, 1.0, 0.0]));
    let k2 = layer_files_key(layer(&p, cid), None).expect("still a file");
    assert_ne!(k1, k2, "the edited file's key");
    assert_ne!(c1, comp_content_key(&p, cid), "the comp's content key follows the file");
    // A disabled LUT effect reads nothing.
    if let ItemKind::Comp(c) = &mut p.items.get_mut(&cid).expect("comp").kind
        && let Some(fx) = Arc::make_mut(c).layers[0].props.sub_mut("effects")
        && let Some(effectcraft_project::Node::Group(g)) = fx.children.iter_mut().filter(|n| matches!(n, effectcraft_project::Node::Group(_))).nth(1)
    {
        g.enabled = false;
    }
    assert_eq!(layer_files_key(layer(&p, cid), None), None, "a disabled LUT effect");
}

/// A LUT whose path contains `LUT_` and a Mocha Shape's shapes file are files the
/// key follows (inline text and inline JSON are not).
#[test]
fn a_lut_path_with_lut_underscore_and_a_shapes_file_get_files_keys() {
    let d = dir("keys3358");
    let lut = d.join("Film_LUT_v2.cube");
    std::fs::write(&lut, cube([1.0, 0.0, 0.0])).expect("write");
    let (p, cid) = project(Some(&lut.to_string_lossy()));
    let k1 = layer_files_key(layer(&p, cid), None).expect("a LUT path containing LUT_ counts");
    rewrite(&lut, &cube([0.0, 1.0, 0.0]));
    assert_ne!(Some(k1), layer_files_key(layer(&p, cid), None), "the edited file's key");

    let shapes = d.join("shapes.json");
    let json = |x: f64| format!(r#"{{"shapes":[{{"points":[[{x},2],[{},2],[{},10]]}}]}}"#, x + 8.0, x + 8.0);
    std::fs::write(&shapes, json(2.0)).expect("write shapes");
    let mocha = |data: &str| {
        let (mut p, cid) = project(None);
        if let ItemKind::Comp(c) = &mut p.items.get_mut(&cid).expect("comp").kind {
            let mut next = p.next_id;
            let spec = effectcraft_effects::find("ec.obsolete.mochashape").expect("effect");
            let mut fx = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [W as f64, H as f64]);
            fx.prop_mut("shapeData").expect("shapeData").value = Value::Str(data.into());
            Arc::make_mut(c).layers[0].props.sub_mut("effects").expect("effects").children.push(fx.into());
            p.next_id = next;
        }
        (p, cid)
    };
    let (p, cid) = mocha(&json(2.0));
    assert_eq!(layer_files_key(layer(&p, cid), None), None, "inline JSON");
    let (p, cid) = mocha(&shapes.to_string_lossy());
    let a = layer_files_key(layer(&p, cid), None).expect("a shapes file counts");
    rewrite(&shapes, &json(12.0));
    assert_ne!(Some(a), layer_files_key(layer(&p, cid), None), "the edited shapes file's key");
}

/// A layer whose effect reads another layer (Channel Blend's Blend With
/// Layer) caches pixels made with that layer's LUT: its key follows the file too. Without the fix
/// the owner's key (and its memory and disk entries) kept the old LUT's blend.
#[test]
fn a_layer_reading_a_lut_layer_is_rekeyed_when_the_file_changes() {
    let d = dir("dependency");
    let lut = d.join("dep.cube");
    std::fs::write(&lut, cube([1.0, 0.0, 0.0])).expect("write");
    let (mut p, cid) = project(Some(&lut.to_string_lossy()));
    let rate = FrameRate::new(10, 1);
    let shell = Comp::new(W, H, rate, rate.tick_of(FRAMES));
    let sid = p.add_item("Owner", Label::Red, None, ItemKind::Solid(Solid { color: [0.2, 0.2, 0.2], width: 40, height: 30, pixel_aspect: 1.0 }));
    let mut owner = build::layer(&mut p, &shell, "Owner", LayerSource::Solid { item: sid }, (40, 30), None);
    let source = layer(&p, cid).id.0;
    add_effect(&mut p, &mut owner, "ec.channel.blend", |fx| {
        fx.prop_mut("blendWithLayer").expect("blendWithLayer").value = Value::Layer(Some(source));
        fx.prop_mut("blendWithOriginal").expect("blendWithOriginal").value = Value::Scalar(0.0);
    });
    assert_eq!(layer_files_key(&owner, None), None, "the owner reads no file itself");
    if let ItemKind::Comp(c) = &mut p.items.get_mut(&cid).expect("comp").kind {
        Arc::make_mut(c).layers.insert(0, owner);
    }
    let key = |p: &Project| {
        let comp = p.comp(cid).expect("comp");
        let ctx = effectcraft_render::EvalCtx::new(p, cid, comp, Tick::ZERO);
        effectcraft_render::cache::layer_key(&ctx, &comp.layers[0], 1.0, false, false).expect("the owner is cached")
    };
    let k1 = key(&p);
    assert_eq!(k1, key(&p), "stable while the file is unchanged");
    rewrite(&lut, &cube([0.0, 0.0, 1.0]));
    assert_ne!(k1, key(&p), "the owner's key kept the old LUT of the layer it blends");
}

/// With an expression in a comp (which can sample another comp's layers) its
/// content key counts the files of the comps it names, not only those of the comps it nests. Without the fix
/// an edited LUT in an unnested comp kept the comp's key (and its disk frames).
#[test]
fn a_comp_with_expressions_follows_the_files_of_unnested_comps() {
    let d = dir("unnested");
    let lut = d.join("other.cube");
    std::fs::write(&lut, cube([1.0, 0.0, 0.0])).expect("write");
    let (mut p, _other) = project(Some(&lut.to_string_lossy()));
    let rate = FrameRate::new(10, 1);
    let mut comp = Comp::new(W, H, rate, rate.tick_of(FRAMES));
    let sid = p.add_item("Reader", Label::Red, None, ItemKind::Solid(Solid { color: [0.2, 0.2, 0.2], width: 40, height: 30, pixel_aspect: 1.0 }));
    let mut l = build::layer(&mut p, &comp, "Reader", LayerSource::Solid { item: sid }, (40, 30), None);
    // Naming the comp: upstream's `pixel_reach` follows the comps an
    // expression names (every comp only when it computes a name), not every comp as an earlier version did.
    let text = "comp(\"Comp\").layer(1).transform.opacity".to_string();
    l.props.prop_mut("transform/opacity").expect("opacity").expr = Some(effectcraft_project::Expression { text, enabled: true });
    comp.layers.push(l);
    let cid = p.add_item("Reader comp", Label::Sandstone, None, ItemKind::Comp(comp.into()));
    let k1 = comp_content_key(&p, cid);
    rewrite(&lut, &cube([0.0, 0.0, 1.0]));
    assert_ne!(k1, comp_content_key(&p, cid), "the comp's key missed an edited LUT its expressions can sample");
}
