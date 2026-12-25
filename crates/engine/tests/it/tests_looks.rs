//! The looks library (`looks.rs`) and its commands (`commands/looks.rs`). Every
//! test uses an in-memory settings store and its own temp folder for preset files, never the
//! user's settings or presets folder.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use effectcraft_keyframe::{Keyframe, Value as KV};
use effectcraft_project::{ItemId, LayerId, PropGroup, Uid};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use effectcraft_engine::Session;
use effectcraft_engine::config::{ConfigStore, MemoryConfig};
use effectcraft_engine::looks::*;

/// Radio Waves: points, a layer parameter (with its hidden source choice), a mask parameter,
/// popups and grouped (`group/param`) ids.
const RW: &str = "ec.generate.radiowaves";
const BLUR: &str = "ec.blur.gaussian";
const EQ: &str = "ec.audio.eq";

/// A temp folder of its own, removed when dropped.
struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let d = std::env::temp_dir().join(format!("ec-looks-{}-{tag}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        TempDir(d)
    }
    fn dir(&self) -> String {
        self.0.to_string_lossy().to_string()
    }
    fn file(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().to_string()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn session(store: &Arc<MemoryConfig>) -> Session {
    let cfg: Arc<dyn ConfigStore> = store.clone();
    Session { config: Some(cfg), ..Default::default() }
}

/// A new comp of `w` × `h` with a solid (selected): (comp, layer).
fn comp(s: &mut Session, w: u32, h: u32) -> (u64, u64) {
    let cid = s.execute("comp.new", json!({"name": "C", "width": w, "height": h, "frameRate": 25, "duration": 4})).unwrap()["comp"].as_u64().unwrap();
    let lid = solid(s, cid, "S");
    s.state.selected_layers = vec![LayerId(lid)];
    (cid, lid)
}

fn solid(s: &mut Session, cid: u64, name: &str) -> u64 {
    s.execute("layer.newSolid", json!({"comp": cid, "name": name, "color": "#808080"})).unwrap()["layer"].as_u64().unwrap()
}

fn add(s: &mut Session, cid: u64, lid: u64, effect: &str) -> Uid {
    s.execute("effect.apply", json!({"comp": cid, "layers": [lid], "effect": effect})).unwrap()["effects"][0].as_u64().unwrap()
}

fn group(s: &Session, cid: u64, lid: u64, uid: Uid) -> PropGroup {
    s.project.comp(ItemId(cid)).unwrap().layer(LayerId(lid)).unwrap().props.find_group(uid).unwrap().clone()
}

fn instances(s: &Session, cid: u64, lid: u64, effect: &str) -> usize {
    let l = s.project.comp(ItemId(cid)).unwrap().layer(LayerId(lid)).unwrap();
    l.effects().map(|fx| fx.groups().filter(|g| g.match_id == effect).count()).unwrap_or(0)
}

fn val(g: &PropGroup, id: &str) -> KV {
    g.prop(id).unwrap().value.clone()
}

fn size(s: &Session, cid: u64, lid: u64) -> [f64; 2] {
    let c = s.project.comp(ItemId(cid)).unwrap();
    effectcraft_render::effect_bounds(&s.project, c, c.layer(LayerId(lid)).unwrap()).0
}

/// Set param `id` of an instance directly (a test edit).
fn set(s: &mut Session, cid: u64, lid: u64, uid: Uid, id: &str, v: KV) {
    s.edit("test", None, |proj, _| {
        let g = effectcraft_engine::test_support::layer_mut(proj, ItemId(cid), LayerId(lid))?.props.find_group_mut(uid).unwrap();
        g.prop_mut(id).unwrap().value = v;
        Ok(())
    })
    .unwrap();
}

/// An inline look of `effect` setting `params`.
fn look(effect: &str, params: Vec<LookParam>) -> Value {
    let l = Look {
        id: "test/look".into(),
        kind: LookKind::EffectLook,
        name: "Test".into(),
        tags: vec![],
        effect: Some(effect.into()),
        version: 1,
        payload: json!({"params": params}),
        source: Source::User,
    };
    l.to_json()
}

fn lp(path: &str, value: KV) -> LookParam {
    LookParam { path: path.into(), value, keys: vec![], expression: None, unit: None }
}

/// Every spec param's (value, keys, expression) of an instance.
fn state(g: &PropGroup, effect: &str) -> Vec<(String, Value)> {
    let spec = effectcraft_effects::find(effect).unwrap();
    spec.params.iter().filter_map(|ps| g.prop(ps.id).map(|pr| (ps.id.to_string(), json!([pr.value, pr.keys, pr.expr])))).collect()
}

// ---------------------------------------------------------------- store

#[test]
fn bad_looks_json_is_never_overwritten() {
    let store = Arc::new(MemoryConfig::default());
    store.write(LOOKS_FILE, "{ \"looks\": [ cut short").unwrap();
    let mut s = session(&store);
    let (cid, lid) = comp(&mut s, 160, 90);
    let uid = add(&mut s, cid, lid, EQ);
    let e = s.execute("effect.saveLook", json!({"layer": lid, "effect": uid, "name": "Mine"})).unwrap_err().to_string();
    assert!(e.contains("not valid JSON"), "{e}");
    assert!(s.execute("looks.favourite", json!({"id": "ec.audio.eq/bass-boost", "on": true})).is_err());
    assert!(s.execute("looks.delete", json!({"id": "user/1"})).is_err());
    // Applying a look still works (the recent list just isn't recorded).
    s.execute("effect.applyLook", json!({"layer": lid, "effect": uid, "look": "ec.audio.eq/bass-boost"})).unwrap();
    assert_eq!(store.read(LOOKS_FILE).unwrap(), "{ \"looks\": [ cut short", "the file is left as it is");
    let list = s.execute("looks.list", json!({"presetsDir": TempDir::new("bad").dir()})).unwrap();
    assert!(list["storeError"].as_str().unwrap().contains(LOOKS_FILE), "{list}");
    assert!(!list["looks"].as_array().unwrap().is_empty(), "built-ins are still listed");
}

#[test]
fn builtin_ids_are_unique_and_stable() {
    // These ids are stored in users' favourites and recent lists: never change one.
    let expected = [
        "ec.audio.eq/voice-low-rolloff",
        "ec.audio.eq/voice-presence",
        "ec.audio.eq/voice-de-mud",
        "ec.audio.eq/voice-telephone",
        "ec.audio.eq/hum-notch50",
        "ec.audio.eq/hum-notch60",
        "ec.audio.eq/bass-boost",
        "ec.audio.eq/treble-boost",
        "ec.audio.eq/rumble-cut",
    ];
    let ids: Vec<&str> = builtin_looks().iter().map(|l| l.id.as_str()).collect();
    for id in expected {
        assert!(ids.contains(&id), "{id} is missing from {ids:?}");
    }
    let unique: BTreeSet<&str> = ids.iter().copied().collect();
    assert_eq!(unique.len(), ids.len(), "duplicate built-in ids: {ids:?}");
    // Every built-in file parses completely.
    for (file, text) in BUILTIN_FILES {
        let raw = serde_json::from_str::<Value>(text).unwrap()["looks"].as_array().map(Vec::len).unwrap_or(0);
        assert_eq!(parse_builtin_file(file, text).len(), raw, "{file}");
    }
    // Every built-in effect look applies completely to a fresh instance.
    for l in builtin_looks().iter().filter(|l| l.kind == LookKind::EffectLook) {
        let spec = effectcraft_effects::find(l.effect.as_deref().unwrap()).unwrap();
        let mut next = 1;
        let mut g = effectcraft_effects::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, [640.0, 360.0]);
        let r = apply_to_group(&mut g, spec, l, [640.0, 360.0], Tick::ZERO);
        assert!(r.skipped.is_empty(), "{}: {:?}", l.id, r.skipped);
        assert_eq!(r.set, l.params().len(), "{}", l.id);
    }
    assert_eq!(slug("voiceLowRolloff"), "voice-low-rolloff");
}

// ---------------------------------------------------------------- apply

#[test]
fn apply_look_sets_the_existing_instance() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let (cid, lid) = comp(&mut s, 320, 180);
    let uid = add(&mut s, cid, lid, BLUR);
    let undo = s.history.undo.len();
    let r = s.execute("effect.applyLook", json!({"layer": lid, "effect": uid, "look": look(BLUR, vec![lp("blurriness", KV::Scalar(12.0))])})).unwrap();
    assert_eq!(r["set"], json!(1), "{r}");
    assert_eq!(instances(&s, cid, lid, BLUR), 1, "no second effect");
    assert_eq!(val(&group(&s, cid, lid, uid), "blurriness"), KV::Scalar(12.0));
    assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    assert_eq!(s.history.undo.last().map(|(label, _)| label.as_str()), Some("Apply Look Test"));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(val(&group(&s, cid, lid, uid), "blurriness"), KV::Scalar(0.0));
    // Without `effect`, the layer's first instance of the look's effect.
    s.state.selected_props.clear();
    s.execute("effect.applyLook", json!({"layer": lid, "look": look(BLUR, vec![lp("blurriness", KV::Scalar(5.0))])})).unwrap();
    assert_eq!(val(&group(&s, cid, lid, uid), "blurriness"), KV::Scalar(5.0));
    // A look of another effect is refused.
    assert!(s.execute("effect.applyLook", json!({"layer": lid, "effect": uid, "look": "ec.audio.eq/bass-boost"})).is_err());
}

#[test]
fn a_then_b_equals_b() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let (cid, lid) = comp(&mut s, 320, 180);
    let one = add(&mut s, cid, lid, RW);
    let two = add(&mut s, cid, lid, RW);
    let mut thickness = lp("waveStroke/startWidth", KV::Scalar(9.0));
    thickness.keys = vec![Keyframe::new(Tick::ZERO, KV::Scalar(2.0)), Keyframe::new(Tick::from_seconds_f64(1.0), KV::Scalar(9.0))];
    let a = look(
        RW,
        vec![
            lp("producerPoint", KV::Vec2([0.2, 0.3])),
            thickness,
            lp("waveType", KV::Enum(1)),
            lp("polygon/sides", KV::Scalar(6.0)),
            lp("waveStroke/color", KV::Color([1.0, 0.0, 0.0, 1.0])),
        ],
    );
    let b = look(RW, vec![lp("waveMotion/frequency", KV::Scalar(3.0))]);
    s.execute("effect.applyLook", json!({"layer": lid, "effect": one, "look": a})).unwrap();
    assert_eq!(group(&s, cid, lid, one).prop("waveStroke/startWidth").unwrap().keys.len(), 2);
    s.execute("effect.applyLook", json!({"layer": lid, "effect": one, "look": b})).unwrap();
    s.execute("effect.applyLook", json!({"layer": lid, "effect": two, "look": b})).unwrap();
    assert_eq!(state(&group(&s, cid, lid, one), RW), state(&group(&s, cid, lid, two), RW));
    assert_eq!(val(&group(&s, cid, lid, one), "waveMotion/frequency"), KV::Scalar(3.0));
}

#[test]
fn cross_project_apply_keeps_layer_refs_and_relative_points() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    // Saved on a 1920 × 1080 layer.
    let (ca, la) = comp(&mut s, 1920, 1080);
    let ua = add(&mut s, ca, la, RW);
    let sa = size(&s, ca, la);
    set(&mut s, ca, la, ua, "producerPoint", KV::Vec2([sa[0] * 0.25, sa[1] * 0.75]));
    let saved = s.execute("effect.saveLook", json!({"comp": ca, "layer": la, "effect": ua, "name": "Corner"})).unwrap();
    let id = saved["id"].as_str().unwrap().to_string();
    // Applied on a 1280 × 720 layer whose Source Layer is Q.
    let (cb, lb) = comp(&mut s, 1280, 720);
    let q = solid(&mut s, cb, "Q");
    let ub = add(&mut s, cb, lb, RW);
    set(&mut s, cb, lb, ub, "imageContour/sourceLayer", KV::Layer(Some(q)));
    set(&mut s, cb, lb, ub, "imageContour/sourceLayerSource", KV::Enum(1));
    set(&mut s, cb, lb, ub, "waveMask/mask", KV::Scalar(1.0));
    s.execute("effect.applyLook", json!({"comp": cb, "layer": lb, "effect": ub, "look": id})).unwrap();
    let g = group(&s, cb, lb, ub);
    let sb = size(&s, cb, lb);
    assert_eq!(val(&g, "producerPoint"), KV::Vec2([sb[0] * 0.25, sb[1] * 0.75]), "the same relative spot");
    assert_eq!(val(&g, "imageContour/sourceLayer"), KV::Layer(Some(q)), "Q stays");
    assert_eq!(val(&g, "imageContour/sourceLayerSource"), KV::Enum(1));
    assert_eq!(val(&g, "waveMask/mask"), KV::Scalar(1.0));
    // Applying records the recent look.
    let list = s.execute("looks.list", json!({"presetsDir": TempDir::new("cross").dir()})).unwrap();
    assert_eq!(list["recent"], json!([id]));
}

#[test]
fn out_of_range_popup_is_skipped() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let (cid, lid) = comp(&mut s, 320, 180);
    let uid = add(&mut s, cid, lid, RW);
    let l = look(
        RW,
        vec![
            lp("waveType", KV::Enum(99)),
            lp("waveStroke/startWidth", KV::Bool(true)),
            lp("polygon/sides", KV::Scalar(7.0)),
            lp("noSuchParam", KV::Scalar(1.0)),
            lp("imageContour/sourceLayer", KV::Layer(Some(1))),
        ],
    );
    let r = s.execute("effect.applyLook", json!({"layer": lid, "effect": uid, "look": l})).unwrap();
    let skipped: BTreeSet<String> = r["skipped"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    let want: BTreeSet<String> = ["waveType", "waveStroke/startWidth", "noSuchParam", "imageContour/sourceLayer"].iter().map(|s| s.to_string()).collect();
    assert_eq!(skipped, want);
    let g = group(&s, cid, lid, uid);
    assert_eq!(val(&g, "waveType"), KV::Enum(0), "the default");
    assert_eq!(val(&g, "polygon/sides"), KV::Scalar(7.0));
    assert_eq!(val(&g, "imageContour/sourceLayer"), KV::Layer(None), "context params are never set");
}

// ---------------------------------------------------------------- save

#[test]
fn save_then_apply_on_a_reset_instance_reproduces_the_values() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let (cid, lid) = comp(&mut s, 320, 180);
    let uid = add(&mut s, cid, lid, RW);
    set(&mut s, cid, lid, uid, "polygon/sides", KV::Scalar(5.0));
    set(&mut s, cid, lid, uid, "waveType", KV::Enum(2));
    set(&mut s, cid, lid, uid, "producerPoint", KV::Vec2([40.0, 45.0]));
    set(&mut s, cid, lid, uid, "waveStroke/color", KV::Color([0.0, 1.0, 0.5, 1.0]));
    let before = state(&group(&s, cid, lid, uid), RW);
    let undo = s.history.undo.len();
    let r = s.execute("effect.saveLook", json!({"layer": lid, "effect": uid, "name": "Mine", "tags": ["test"]})).unwrap();
    assert_eq!(s.history.undo.len(), undo, "saving a look is not an edit");
    let id = r["id"].as_str().unwrap().to_string();
    let saved = read_store(Some(store.as_ref() as &dyn ConfigStore)).looks.into_iter().find(|l| l.id == id).unwrap();
    assert_eq!(saved.tags, ["test"]);
    let paths: Vec<String> = saved.params().into_iter().map(|p| p.path).collect();
    for context in ["imageContour/sourceLayer", "imageContour/sourceLayerSource", "waveMask/mask"] {
        assert!(!paths.iter().any(|p| p == context), "{context} is a context param: {paths:?}");
    }
    assert!(paths.iter().any(|p| p == "polygon/sides"));
    s.execute("effect.reset", json!({"layer": lid, "effect": uid})).unwrap();
    assert_eq!(val(&group(&s, cid, lid, uid), "polygon/sides"), KV::Scalar(64.0));
    s.execute("effect.applyLook", json!({"layer": lid, "effect": uid, "look": id})).unwrap();
    assert_eq!(state(&group(&s, cid, lid, uid), RW), before);
    // A second look of the same name gets a number.
    let again = s.execute("effect.saveLook", json!({"layer": lid, "effect": uid, "name": "Mine"})).unwrap();
    assert_eq!(again["name"], json!("Mine 2"));
}

#[test]
fn apply_with_look_is_one_undo_step() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let (cid, lid) = comp(&mut s, 160, 90);
    let undo = s.history.undo.len();
    let r = s.execute("effect.applyWithLook", json!({"layers": [lid], "look": "ec.audio.eq/bass-boost"})).unwrap();
    assert_eq!(r["applied"].as_array().unwrap().len(), 1, "{r}");
    assert_eq!(instances(&s, cid, lid, EQ), 1);
    assert_eq!(s.history.undo.len(), undo + 1);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(instances(&s, cid, lid, EQ), 0, "one undo removes the effect");
}

// ---------------------------------------------------------------- preset files, import, export

#[test]
fn single_effect_preset_files_are_listed_as_looks() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let dir = TempDir::new("files");
    let (cid, lid) = comp(&mut s, 320, 180);
    let one = add(&mut s, cid, lid, BLUR);
    set(&mut s, cid, lid, one, "blurriness", KV::Scalar(20.0));
    let two = add(&mut s, cid, lid, BLUR);
    s.state.selected_props = vec![(LayerId(lid), one)];
    s.execute("anim.savePreset", json!({"path": dir.file("One.ecpreset")})).unwrap();
    s.state.selected_props = vec![(LayerId(lid), one), (LayerId(lid), two)];
    s.execute("anim.savePreset", json!({"path": dir.file("Two.ecpreset")})).unwrap();
    let props_only = json!({PRESET_TAG: 1, "name": "Fade", "properties": [{"path": "transform/opacity", "value": {"t": "Scalar", "v": 50.0}}], "effects": []});
    std::fs::write(dir.file("Fade.ecpreset"), props_only.to_string()).unwrap();
    std::fs::write(dir.file("Broken.ecpreset"), "{ nope").unwrap();
    std::fs::write(dir.file("notes.txt"), "not a preset").unwrap();
    let list = s.execute("looks.list", json!({"presetsDir": dir.dir()})).unwrap();
    let files: Vec<&Value> = list["looks"].as_array().unwrap().iter().filter(|r| r["source"] == "presetFile").collect();
    assert_eq!(files.len(), 1, "{list}");
    assert_eq!((files[0]["id"].clone(), files[0]["effect"].clone(), files[0]["readOnly"].clone()), (json!("file/One"), json!(BLUR), json!(true)));
    // It applies like any look, and it is read-only.
    let fresh = add(&mut s, cid, lid, BLUR);
    s.execute("effect.applyLook", json!({"layer": lid, "effect": fresh, "look": "file/One", "presetsDir": dir.dir()})).unwrap();
    assert_eq!(val(&group(&s, cid, lid, fresh), "blurriness"), KV::Scalar(20.0));
    let e = s.execute("looks.delete", json!({"id": "file/One", "presetsDir": dir.dir()})).unwrap_err().to_string();
    assert!(e.contains("preset file"), "{e}");
}

#[test]
fn ecpreset_round_trip() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let dir = TempDir::new("trip");
    let (cid, lid) = comp(&mut s, 640, 360);
    let uid = add(&mut s, cid, lid, RW);
    let sz = size(&s, cid, lid);
    set(&mut s, cid, lid, uid, "producerPoint", KV::Vec2([sz[0] * 0.1, sz[1] * 0.2]));
    set(&mut s, cid, lid, uid, "polygon/sides", KV::Scalar(9.0));
    let id = s.execute("effect.saveLook", json!({"layer": lid, "effect": uid, "name": "Trip"})).unwrap()["id"].as_str().unwrap().to_string();
    let path = dir.file("Trip.ecpreset");
    s.execute("looks.export", json!({"id": id, "path": path, "presetsDir": dir.dir()})).unwrap();
    let back = s.execute("looks.import", json!({"path": path})).unwrap();
    let st = read_store(Some(store.as_ref() as &dyn ConfigStore));
    let orig = st.looks.iter().find(|l| l.id == id).unwrap();
    let new = st.looks.iter().find(|l| l.id == back["id"].as_str().unwrap()).unwrap();
    assert_ne!(orig.id, new.id);
    assert_eq!((&new.payload, &new.effect), (&orig.payload, &orig.effect), "export → import gives the same payload");
    assert_eq!(new.name, "Trip 2");
    // The file is an ordinary animation preset: anim.applyPreset adds the effect.
    let target = solid(&mut s, cid, "T");
    s.execute("anim.applyPreset", json!({"path": path, "layers": [target]})).unwrap();
    assert_eq!(instances(&s, cid, target, RW), 1);
    // A built-in exports and imports too.
    let eq_path = dir.file("Eq.ecpreset");
    s.execute("looks.export", json!({"id": "ec.audio.eq/voice-presence", "path": eq_path})).unwrap();
    let eq = s.execute("looks.import", json!({"path": eq_path})).unwrap();
    let st = read_store(Some(store.as_ref() as &dyn ConfigStore));
    let imported = st.looks.iter().find(|l| l.id == eq["id"].as_str().unwrap()).unwrap();
    assert_eq!(imported.payload, find_builtin("ec.audio.eq/voice-presence").unwrap().payload);
    // A two-effect preset is not a look.
    let blur = add(&mut s, cid, lid, BLUR);
    s.state.selected_props = vec![(LayerId(lid), uid), (LayerId(lid), blur)];
    let two = dir.file("Two.ecpreset");
    s.execute("anim.savePreset", json!({"path": two})).unwrap();
    assert!(s.execute("looks.import", json!({"path": two})).is_err());
}

#[test]
fn builtins_are_read_only_and_favourites_survive_a_reload() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let (cid, lid) = comp(&mut s, 160, 90);
    let e = s.execute("looks.delete", json!({"id": "ec.audio.eq/bass-boost"})).unwrap_err().to_string();
    assert!(e.contains("built-in"), "{e}");
    assert!(s.execute("looks.rename", json!({"id": "ec.audio.eq/bass-boost", "name": "X"})).is_err());
    let undo = s.history.undo.len();
    s.execute("looks.favourite", json!({"id": "ec.audio.eq/bass-boost", "on": true})).unwrap();
    assert!(s.execute("looks.favourite", json!({"id": "ec.audio.eq/nope", "on": true})).is_err());
    let uid = add(&mut s, cid, lid, EQ);
    let mine = s.execute("effect.saveLook", json!({"layer": lid, "effect": uid, "name": "Mine"})).unwrap()["id"].as_str().unwrap().to_string();
    s.execute("looks.favourite", json!({"id": mine, "on": true})).unwrap();
    s.execute("looks.rename", json!({"id": mine, "name": "Renamed"})).unwrap();
    assert_eq!(s.history.undo.len(), undo + 1, "only effect.apply made an undo step");
    // A new session on the same settings store (a restart).
    let mut again = session(&store);
    let dir = TempDir::new("reload");
    let list = again.execute("looks.list", json!({"effect": EQ, "presetsDir": dir.dir()})).unwrap();
    let fav = |id: &str| list["looks"].as_array().unwrap().iter().find(|r| r["id"] == id).map(|r| r["favourite"].clone());
    assert_eq!(fav("ec.audio.eq/bass-boost"), Some(json!(true)));
    assert_eq!(fav(&mine), Some(json!(true)));
    assert_eq!(fav("ec.audio.eq/voice-presence"), Some(json!(false)));
    assert!(list["looks"].as_array().unwrap().iter().any(|r| r["id"] == mine.as_str() && r["name"] == "Renamed"));
    // Deleting a user look forgets it in the favourites.
    again.execute("looks.delete", json!({"id": mine})).unwrap();
    let st = read_store(Some(store.as_ref() as &dyn ConfigStore));
    assert!(!st.favourites.contains(&mine) && !st.looks.iter().any(|l| l.id == mine));
}

// ---------------------------------------------------------------- EQ presets

#[test]
fn eq_look_equals_eq_preset() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let (cid, a) = comp(&mut s, 160, 90);
    let b = solid(&mut s, cid, "B");
    let ua = add(&mut s, cid, a, EQ);
    s.execute("effect.applyLook", json!({"layer": a, "effect": ua, "look": "ec.audio.eq/voice-low-rolloff"})).unwrap();
    let ub = s.execute("audio.eqPreset", json!({"layers": [b], "preset": "voiceLowRolloff"})).unwrap()["effects"][0].as_u64().unwrap();
    assert_eq!(state(&group(&s, cid, a, ua), EQ), state(&group(&s, cid, b, ub), EQ));
    let list = s.execute("looks.list", json!({"effect": EQ, "presetsDir": TempDir::new("eq").dir()})).unwrap();
    assert_eq!(list["looks"].as_array().unwrap().len(), effectcraft_effects::audio_eq::PRESETS.len(), "{list}");
}

// ---------------------------------------------------------------- one pure apply

/// `effect.applyLook` and `looks::apply_look` on a clone leave the layer as the
/// same JSON (the look's keys placed from the layer time at the playhead), and the clone leaves
/// the session's project alone.
#[test]
fn the_command_and_apply_look_on_a_clone_give_identical_layer_json() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let (cid, lid) = comp(&mut s, 320, 180);
    let uid = add(&mut s, cid, lid, BLUR);
    s.set_time(Tick::from_seconds_f64(1.0));
    let mut key = Keyframe::new(Tick::from_seconds_f64(0.5), KV::Scalar(9.0));
    key.spatial_in = [0.0; 3];
    let l = Look {
        id: "test/keyed".into(),
        kind: LookKind::EffectLook,
        name: "Keyed".into(),
        tags: vec![],
        effect: Some(BLUR.into()),
        version: 1,
        payload: json!({"params": [LookParam { path: "blurriness".into(), value: KV::Scalar(4.0), keys: vec![key], expression: None, unit: None }]}),
        source: Source::User,
    };
    let layer_json = |p: &effectcraft_project::Project| serde_json::to_value(p.comp(ItemId(cid)).unwrap().layer(LayerId(lid)).unwrap()).unwrap();
    let before = s.project.clone();
    let json0 = layer_json(&before);
    let mut clone = (*before).clone();
    let applied = apply_look(&mut clone, ItemId(cid), LayerId(lid), uid, &l, s.time_of(ItemId(cid))).unwrap();
    assert_eq!(applied.set, 1);
    assert_eq!(layer_json(&before), json0, "the original is untouched");
    assert_ne!(layer_json(&clone), json0, "the clone took the look");
    let r = s.execute("effect.applyLook", json!({"layer": lid, "effect": uid, "look": l.to_json()})).unwrap();
    assert_eq!(r["set"], json!(applied.set));
    assert_eq!(layer_json(&clone), layer_json(&s.project), "the same layer JSON");
    // The same refusals: another effect's look, a gone instance, a caption theme.
    let eq = find_builtin("ec.audio.eq/bass-boost").unwrap();
    let mut other = (*s.project).clone();
    assert!(apply_look(&mut other, ItemId(cid), LayerId(lid), uid, eq, Tick::ZERO).is_err());
    assert!(apply_look(&mut other, ItemId(cid), LayerId(lid), uid + 999, &l, Tick::ZERO).is_err());
    let theme = find_caption_theme(None, "neon").unwrap();
    assert!(apply_look(&mut other, ItemId(cid), LayerId(lid), uid, &theme, Tick::ZERO).is_err());
    assert_eq!(layer_json(&other), layer_json(&s.project), "a refused apply changes nothing");
}

/// Nothing in the library needs playback today (the rule itself is
/// tested in `effectcraft-looks`).
#[test]
fn every_built_in_look_previews_live() {
    assert!(builtin_looks().iter().all(|l| !needs_playback(l)), "every built-in look previews live");
}

/// `looks.setOption {hoverPreview}`: on by default, kept in `looks.json` and
/// listed by `looks.list`; a bad value changes nothing.
#[test]
fn hover_preview_is_a_stored_option_on_by_default() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let dir = TempDir::new("opt");
    assert_eq!(s.execute("looks.list", json!({"presetsDir": dir.dir()})).unwrap()["hoverPreview"], json!(true));
    assert_eq!(s.execute("looks.setOption", json!({"hoverPreview": false})).unwrap()["hoverPreview"], json!(false));
    assert!(s.execute("looks.setOption", json!({"hoverPreview": "no"})).is_err());
    assert_eq!(s.execute("looks.list", json!({"presetsDir": dir.dir()})).unwrap()["hoverPreview"], json!(false));
    // A restart reads it back, and other store commands keep it.
    let mut again = session(&store);
    again.execute("looks.favourite", json!({"id": "ec.audio.eq/bass-boost", "on": true})).unwrap();
    assert_eq!(again.execute("looks.list", json!({"presetsDir": dir.dir()})).unwrap()["hoverPreview"], json!(false));
    again.execute("looks.setOption", json!({"hoverPreview": true})).unwrap();
    assert!(read_store(Some(store.as_ref() as &dyn ConfigStore)).hover_preview);
    // A looks.json that isn't JSON is never rewritten.
    let bad = Arc::new(MemoryConfig::default());
    bad.write(LOOKS_FILE, "{ not json").unwrap();
    let mut s = session(&bad);
    assert!(s.execute("looks.setOption", json!({"hoverPreview": false})).is_err());
    assert_eq!(bad.read(LOOKS_FILE).as_deref(), Some("{ not json"));
}

// ---------------------------------------------------------------- pixel-sized params

const GLOW: &str = "ec.stylize.radiantglow";

/// A radiant-glow look with Radius 120 as a pixel value (`px`), optionally written for a
/// `reference` height, plus an Amount that isn't a size.
fn glow_look(reference: Option<f64>) -> Value {
    let radius = LookParam { unit: Some("px".into()), ..lp("radius", KV::Scalar(120.0)) };
    let mut payload = json!({"params": [radius, lp("amount", KV::Scalar(60.0))]});
    if let Some(h) = reference {
        payload["referenceHeight"] = json!(h);
    }
    Look {
        id: "test/glow".into(),
        kind: LookKind::EffectLook,
        name: "Glow".into(),
        tags: vec![],
        effect: Some(GLOW.into()),
        version: 1,
        payload,
        source: Source::User,
    }
    .to_json()
}

/// The glow's (Radius, Amount) after applying `look` to a fresh instance on a `w` × `h` layer.
fn glow_after(look: Value, w: u32, h: u32) -> (KV, KV) {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let (cid, lid) = comp(&mut s, w, h);
    let uid = add(&mut s, cid, lid, GLOW);
    s.execute("effect.applyLook", json!({"layer": lid, "effect": uid, "look": look})).unwrap();
    let g = group(&s, cid, lid, uid);
    (val(&g, "radius"), val(&g, "amount"))
}

#[test]
fn a_pixel_param_scales_with_the_layer_height() {
    let (r, a) = glow_after(glow_look(Some(1080.0)), 3840, 2160);
    assert_eq!(r, KV::Scalar(240.0), "Radius 120 at 1080 is 240 on a 2160-high layer");
    assert_eq!(a, KV::Scalar(60.0), "a param that isn't a size is as written");
    assert_eq!(glow_after(glow_look(Some(1080.0)), 1920, 1080).0, KV::Scalar(120.0), "the reference height itself: as written");
    assert_eq!(glow_after(glow_look(Some(1080.0)), 320, 180).0, KV::Scalar(20.0), "a 320 x 180 plate gets a sixth");
}

#[test]
fn a_look_without_a_reference_height_applies_as_written() {
    // A user look from earlier versions (no `referenceHeight`, no `unit`) and a `px` look without a height.
    assert_eq!(glow_after(glow_look(None), 3840, 2160).0, KV::Scalar(120.0));
    let old = look(GLOW, vec![lp("radius", KV::Scalar(120.0))]);
    assert_eq!(glow_after(old, 3840, 2160).0, KV::Scalar(120.0));
    // A height but no unit: nothing is a pixel value, so nothing scales.
    let mut l = look(GLOW, vec![lp("radius", KV::Scalar(120.0))]);
    l["referenceHeight"] = json!(1080.0);
    assert_eq!(glow_after(l, 3840, 2160).0, KV::Scalar(120.0));
}

#[test]
fn a_saved_look_records_its_layer_height_and_marks_pixel_params() {
    let store = Arc::new(MemoryConfig::default());
    let mut s = session(&store);
    let (cid, lid) = comp(&mut s, 1920, 1080);
    let uid = add(&mut s, cid, lid, GLOW);
    set(&mut s, cid, lid, uid, "radius", KV::Scalar(90.0));
    set(&mut s, cid, lid, uid, "amount", KV::Scalar(70.0));
    let id = s.execute("effect.saveLook", json!({"layer": lid, "effect": uid, "name": "Mine"})).unwrap()["id"].as_str().unwrap().to_string();
    let saved = read_store(Some(store.as_ref() as &dyn ConfigStore)).looks.into_iter().find(|l| l.id == id).unwrap();
    assert_eq!(saved.reference_height(), Some(1080.0));
    let units: Vec<(String, bool)> = saved.params().into_iter().map(|p| (p.path.clone(), p.is_px())).collect();
    assert!(units.contains(&("radius".into(), true)), "{units:?}");
    assert!(units.contains(&("amount".into(), false)), "{units:?}");
    assert_eq!(units.iter().filter(|(_, px)| *px).count(), 1, "only Radius is a size: {units:?}");
    // The same layer: as made. A 4K layer: twice the radius, the same Amount.
    s.execute("effect.reset", json!({"layer": lid, "effect": uid})).unwrap();
    s.execute("effect.applyLook", json!({"layer": lid, "effect": uid, "look": id})).unwrap();
    assert_eq!(val(&group(&s, cid, lid, uid), "radius"), KV::Scalar(90.0));
    let (c4, l4) = comp(&mut s, 3840, 2160);
    let u4 = add(&mut s, c4, l4, GLOW);
    s.execute("effect.applyLook", json!({"comp": c4, "layer": l4, "effect": u4, "look": id})).unwrap();
    let g = group(&s, c4, l4, u4);
    assert_eq!((val(&g, "radius"), val(&g, "amount")), (KV::Scalar(180.0), KV::Scalar(70.0)));
    // A look of an effect with no pixel-sized param records no height.
    let ub = add(&mut s, cid, lid, BLUR);
    let bid = s.execute("effect.saveLook", json!({"comp": cid, "layer": lid, "effect": ub, "name": "Plain"})).unwrap()["id"].as_str().unwrap().to_string();
    let plain = read_store(Some(store.as_ref() as &dyn ConfigStore)).looks.into_iter().find(|l| l.id == bid).unwrap();
    assert_eq!(plain.reference_height(), None);
}

#[test]
fn every_built_in_pixel_param_is_marked_and_scales() {
    for l in builtin_looks().iter().filter(|l| l.kind == LookKind::EffectLook) {
        let effect = l.effect.as_deref().unwrap();
        let spec = effectcraft_effects::find(effect).unwrap();
        let sized: Vec<LookParam> = l.params().into_iter().filter(|p| spec.params.iter().any(|ps| ps.id == p.path && is_pixel_param(spec, ps))).collect();
        // And the other way round: a param a built-in marks `px` is a pixel
        // param, so a look saved from that effect (`effect.saveLook`) scales the same way.
        for p in l.params().into_iter().filter(LookParam::is_px) {
            assert!(sized.iter().any(|q| q.path == p.path), "{}: {} is marked px but isn't in looks::PIXEL_PARAMS", l.id, p.path);
        }
        if sized.is_empty() {
            continue;
        }
        assert_eq!(l.reference_height(), Some(1080.0), "{} sets pixel params without a reference height", l.id);
        for p in &sized {
            assert!(p.is_px(), "{}: {} is a size and must be marked unit px", l.id, p.path);
        }
        // Applied to a 2160-high layer the sizes double (keys too).
        let mut next = 1;
        let mut g = effectcraft_effects::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, [3840.0, 2160.0]);
        apply_to_group(&mut g, spec, l, [3840.0, 2160.0], Tick::ZERO);
        for p in &sized {
            let (KV::Scalar(set), KV::Scalar(want)) = (g.prop(&p.path).unwrap().value.clone(), p.value.clone()) else {
                panic!("{}: {} is not a scalar", l.id, p.path)
            };
            assert!((set - 2.0 * want).abs() < 1e-9, "{}: {} {want} -> {set}", l.id, p.path);
        }
    }
}
