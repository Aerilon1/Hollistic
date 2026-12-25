//! Multi-layer OpenEXR footage in a full session: a file whose colour is only in named
//! layers (as Blender and Nuke write them) imports and shows its colour layer.

use effectcraft_engine::Session;
use effectcraft_engine::time::Tick;
use serde_json::json;

/// An 8×4 EXR with layers `diffuse` (orange), `spec` (blue) and `depth` (Z = 0.25), and no
/// unnamed RGB layer.
fn layered_exr() -> String {
    use exr::prelude::*;
    let (w, h) = (8usize, 4usize);
    let ch = |n: &str, v: f32| AnyChannel::new(n, FlatSamples::F32(vec![v; w * h]));
    let channels = AnyChannels::sort(
        vec![ch("diffuse.R", 1.0), ch("diffuse.G", 0.5), ch("diffuse.B", 0.0), ch("spec.R", 0.0), ch("spec.G", 0.0), ch("spec.B", 1.0), ch("depth.Z", 0.25)]
            .into(),
    );
    let image = Image::from_layer(Layer::new((w, h), LayerAttributes::default(), Encoding::FAST_LOSSLESS, channels));
    let path = std::env::temp_dir().join(format!("ec-exr-layers-{}.exr", std::process::id()));
    image.write().to_file(&path).unwrap();
    path.to_string_lossy().to_string()
}

fn px(s: &Session) -> [f32; 4] {
    let cid = s.active_comp_id().unwrap();
    s.render(cid, Tick::ZERO, Default::default()).get(4, 2)
}

fn near(a: [f32; 4], b: [f32; 3]) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() < 0.02)
}

/// EXtractoR and `layer.channels` (its channel list), which this test also drove,
/// are out of the build.
#[test]
fn a_layered_exr_imports_and_shows_its_colour_layer() {
    let path = layered_exr();
    let mut s = effectcraft_host::session();
    let r = s.execute("file.import", json!({"paths": [path]})).unwrap();
    assert_eq!(r["errors"], json!([]), "the file imports: {r}");
    s.execute("comp.new", json!({"name": "EXR", "width": 8, "height": 4, "frameRate": 24, "duration": 1})).unwrap();
    s.execute("layer.addItem", json!({"item": r["items"][0]})).unwrap();
    // The picture is the colour layer (diffuse: orange).
    assert!(near(px(&s), [1.0, 0.735, 0.0]), "{:?}", px(&s));
    assert!(s.execute("layer.channels", json!({})).is_err(), "the channel list is out of the build");
    let _ = std::fs::remove_file(path);
}
