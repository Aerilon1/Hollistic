//! File ▸ Import ▸ Hollistic Project: another project merges into the open one with fresh ids,
//! its references intact, in one undo step.

use std::collections::HashSet;

use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerSource, Project};
use serde_json::json;

use crate::Session;

fn out_dir(name: &str) -> std::path::PathBuf {
    let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-out").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Every item, layer and property uid of `p` (they share one counter).
fn all_ids(p: &Project) -> Vec<u64> {
    let mut v = vec![];
    for (id, it) in &p.items {
        v.push(id.0);
        if let ItemKind::Comp(c) = &it.kind {
            for l in &c.layers {
                v.push(l.id.0);
                fn uids(g: &effectcraft_project::PropGroup, v: &mut Vec<u64>) {
                    v.push(g.uid);
                    for c in &g.children {
                        match c {
                            effectcraft_project::Node::Prop(p) => v.push(p.uid),
                            effectcraft_project::Node::Group(g) => uids(g, v),
                        }
                    }
                }
                uids(&l.props, &mut v);
            }
        }
    }
    v
}

/// A project with "Main" nesting "Inner" under a parented null, a data file next to it by a
/// relative path and a footage file that's gone. Saved as `<dir>/Library Card.ecproj`.
fn source_project(dir: &std::path::Path) -> String {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Inner", "width": 64, "height": 64, "frameRate": 30, "duration": 2})).unwrap();
    let inner = s.active_comp_id().unwrap();
    s.execute("layer.newSolid", json!({"name": "Fill", "color": "#ff0000"})).unwrap();
    s.execute("comp.new", json!({"name": "Main", "width": 64, "height": 64, "frameRate": 30, "duration": 2})).unwrap();
    let main = s.active_comp_id().unwrap();
    let nest = s.execute("layer.addItem", json!({"comp": main.0, "item": inner.0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    let rig = s.execute("layer.newNull", json!({"name": "Rig"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.setParent", json!({"layers": [nest], "parent": rig})).unwrap();
    std::fs::write(dir.join("data.json"), b"{\"v\": 1}").unwrap();
    let p = std::sync::Arc::make_mut(&mut s.project);
    p.add_item("data.json", Default::default(), None, ItemKind::Footage(Footage { path: "data.json".into(), kind: FootageKind::Data, ..Default::default() }));
    p.add_item(
        "gone.mov",
        Default::default(),
        None,
        ItemKind::Footage(Footage { path: "/offline/gone.mov".into(), kind: FootageKind::Video, ..Default::default() }),
    );
    let path = dir.join("Library Card.ecproj").to_string_lossy().to_string();
    s.execute("file.saveAs", json!({"path": path})).unwrap();
    path
}

#[test]
fn import_project_merges_with_fresh_ids_and_one_undo() {
    let dir = out_dir("import-project");
    let path = source_project(&dir);

    let mut t = Session::default();
    t.execute("comp.new", json!({"name": "Show", "width": 64, "height": 64, "frameRate": 30, "duration": 2})).unwrap();
    t.execute("layer.newSolid", json!({"name": "Back", "color": "#00ff00"})).unwrap();
    let before = t.project.items.len();
    let before_ids: HashSet<u64> = all_ids(&t.project).into_iter().collect();

    let r = t.execute("file.importProject", json!({"path": path})).unwrap();
    let folder = ItemId(r["folder"].as_u64().unwrap());
    assert_eq!(t.project.item(folder).unwrap().name, "Library Card.ecproj");
    // Inner, Main, the Solids folder and its solid, two footage items, and the new folder.
    assert_eq!(t.project.items.len(), before + 7);
    let imported: Vec<ItemId> = r["items"].as_array().unwrap().iter().map(|v| ItemId(v.as_u64().unwrap())).collect();
    // Everything lands in the folder (the Solids folder keeps its solid).
    let top = |mut id: ItemId| {
        while let Some(up) = t.project.item(id).and_then(|i| i.parent).filter(|p| *p != folder) {
            id = up;
        }
        t.project.item(id).and_then(|i| i.parent)
    };
    assert!(imported.iter().all(|id| top(*id) == Some(folder)), "everything lands in the folder");

    // No id is taken twice, and none of the open project's ids moved.
    let ids = all_ids(&t.project);
    let unique: HashSet<u64> = ids.iter().copied().collect();
    assert_eq!(ids.len(), unique.len(), "ids collide");
    assert!(before_ids.is_subset(&unique));
    assert!(t.project.next_id > *ids.iter().max().unwrap());

    // References follow the new ids: Main nests the imported Inner, under the imported null.
    let main = ItemId(r["primaryComp"].as_u64().unwrap());
    assert_eq!(t.project.item(main).unwrap().name, "Main");
    assert_eq!(r["rootComps"], json!([main.0]));
    let comp = t.project.comp(main).unwrap();
    let nest = comp.layers.iter().find(|l| matches!(l.source, LayerSource::Comp { .. })).unwrap();
    let LayerSource::Comp { item } = nest.source else { panic!("a precomp layer") };
    assert_eq!(t.project.item(item).unwrap().name, "Inner");
    assert!(imported.contains(&item));
    let parent = nest.parent.unwrap();
    assert_eq!(comp.layer(parent).unwrap().name, "Rig");

    // A relative footage path resolves next to the imported project; a missing one is reported.
    let data = t.project.items.values().find(|i| i.name == "data.json").unwrap();
    let ItemKind::Footage(f) = &data.kind else { panic!("footage") };
    assert_eq!(std::fs::canonicalize(&f.path).unwrap(), std::fs::canonicalize(dir.join("data.json")).unwrap());
    assert_eq!(r["missingMedia"], json!(["/offline/gone.mov"]));

    // One undo step removes all of it; redo brings it back.
    t.execute("edit.undo", json!({})).unwrap();
    assert_eq!(t.project.items.len(), before);
    t.execute("edit.redo", json!({})).unwrap();
    assert_eq!(t.project.items.len(), before + 7);

    // Importing again keeps the copies apart, and File ▸ Import routes .ecproj here.
    let r2 = t.execute("file.import", json!({"paths": [path]})).unwrap();
    let again = &r2["projects"][0];
    assert_ne!(again["primaryComp"], r["primaryComp"]);
    assert!(r2["items"].as_array().unwrap().is_empty(), "a project is not footage");
    let ids = all_ids(&t.project);
    assert_eq!(ids.len(), ids.iter().copied().collect::<HashSet<_>>().len());
}

#[test]
fn import_project_rejects_bad_files_and_leaves_the_project() {
    let dir = out_dir("import-project-bad");
    let mut t = Session::default();
    t.execute("comp.new", json!({"name": "Show", "width": 64, "height": 64, "frameRate": 30, "duration": 2})).unwrap();
    let before = t.project.items.len();

    std::fs::write(dir.join("junk.ecproj"), b"not a project").unwrap();
    assert!(t.execute("file.importProject", json!({"path": dir.join("junk.ecproj").to_string_lossy()})).is_err());
    assert!(t.execute("file.importProject", json!({"path": dir.join("absent.ecproj").to_string_lossy()})).is_err());

    // Regression: an id at the top of the range saturated instead of overflowing (opening and
    // importing must not panic), and the import refuses it.
    let mut p = Project::default();
    let id = p.add_item("Huge", Default::default(), None, ItemKind::Folder);
    let mut it = p.items.remove(&id).unwrap();
    it.id = ItemId(u64::MAX);
    p.items.insert(it.id, it);
    let huge = dir.join("huge.ecproj");
    std::fs::write(&huge, p.to_json()).unwrap();
    // Opening refuses it too (the counter would wrap onto existing items).
    let e = Project::from_json(&p.to_json()).unwrap_err();
    assert!(e.to_string().contains("out of range"), "{e}");
    let e = t.execute("file.importProject", json!({"path": huge.to_string_lossy()})).unwrap_err();
    assert!(e.to_string().contains("out of range"), "{e}");
    assert_eq!(t.project.items.len(), before);
}

/// The fork's own ids follow an imported project: a caption track's transcripts,
/// left-out clips and hidden captions, a caption's words and a depth map bake's source layer name
/// the imported items and layers, not the open project's (which have the same ids).
#[test]
fn import_project_offsets_captions_and_depth_bakes() {
    use effectcraft_project::LayerId;
    use effectcraft_project::captions::{BlockKey, SourceKey};
    use effectcraft_time::Tick;

    struct Talk;
    impl crate::Importer for Talk {
        fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
            Ok(Footage {
                path: path.to_string(),
                kind: FootageKind::Video,
                width: 64,
                height: 36,
                frame_rate: effectcraft_time::FrameRate::FPS_30,
                duration: Tick::from_seconds_f64(4.0),
                has_video: true,
                has_audio: true,
                loop_count: 1,
                ..Default::default()
            })
        }
    }
    let dir = out_dir("import-project-fork-ids");
    let mut s = Session { importer: Some(std::sync::Arc::new(Talk)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Main", "width": 64, "height": 64, "frameRate": 30, "duration": 4})).unwrap();
    let main = s.active_comp_id().unwrap();
    let voice = ItemId(s.execute("file.import", json!({"paths": ["/offline/fork-ids-talk.mp4"]})).unwrap()["items"][0].as_u64().unwrap());
    // A transcript on the clip's footage gives the track its caption.
    let words = json!([{"text": "Hello", "start": 0.1, "end": 0.4}, {"text": "there.", "start": 0.5, "end": 0.9}]);
    s.execute("captions.setTranscript", json!({"item": voice.0, "words": words, "covered": [[0, 4]]})).unwrap();
    let clip = s.execute("clip.add", json!({"item": voice.0, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    let mouth = s.execute("layer.newSolid", json!({"name": "Mouth", "color": "#ff0000"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    let key = {
        let c = s.project.comp(main).unwrap();
        c.layers.iter().find_map(|l| l.caption.as_ref()).expect("a caption layer").key
    };
    assert_eq!(key.source, SourceKey::Footage { item: voice, track: 0 });
    // A caption hidden by hand (a later block) stays hidden.
    let gone = BlockKey { first: Tick::from_seconds_f64(1.5), ..key };
    {
        let p = std::sync::Arc::make_mut(&mut s.project);
        let c = p.comp_mut(main).unwrap();
        let track = &mut c.captions.as_mut().unwrap().tracks[0];
        track.sources = vec![key.source];
        track.exclude = vec![LayerId(mouth)];
        track.hidden.insert(gone);
        let bake = effectcraft_project::DepthBake {
            comp: main,
            layer: LayerId(mouth),
            model: "v3-mono-large".into(),
            normalise: "percentile".into(),
            bits: 16,
            range: "entire".into(),
            fingerprint: String::new(),
            steady: None,
            steady_strength: None,
            size: None,
        };
        let depth = Footage { path: "/offline/depth_0001.png".into(), kind: FootageKind::Still, depth_bake: Some(bake), ..Default::default() };
        p.add_item("depth", Default::default(), None, ItemKind::Footage(depth));
    }
    let path = dir.join("Fork Ids.ecproj").to_string_lossy().to_string();
    s.execute("file.saveAs", json!({"path": path})).unwrap();

    // The open project takes the same ids for other things.
    let mut t = Session::default();
    t.execute("comp.new", json!({"name": "Show", "width": 64, "height": 64, "frameRate": 30, "duration": 2})).unwrap();
    for n in 0..4 {
        t.execute("layer.newSolid", json!({"name": format!("S{n}"), "color": "#00ff00"})).unwrap();
    }
    assert!(t.project.next_id > voice.0.max(clip).max(mouth), "the ids collide");
    let r = t.execute("file.importProject", json!({"path": path})).unwrap();
    let imported: Vec<ItemId> = r["items"].as_array().unwrap().iter().map(|v| ItemId(v.as_u64().unwrap())).collect();
    let named = |name: &str| *imported.iter().find(|id| t.project.item(**id).is_some_and(|i| i.name == name)).unwrap();
    let (new_main, new_voice, new_depth) = (named("Main"), named("fork-ids-talk.mp4"), named("depth"));
    let comp = t.project.comp(new_main).unwrap();
    let layer = |name: &str| {
        comp.layers.iter().find(|l| l.name == name).unwrap_or_else(|| panic!("{name} not in {:?}", comp.layers.iter().map(|l| &l.name).collect::<Vec<_>>()))
    };
    let new_mouth = layer("Mouth").id;
    let new_key = BlockKey { source: SourceKey::Footage { item: new_voice, track: 0 }, ..key };

    // Captions sync to the imported footage; the track's lists name the imported items.
    let caption = comp.layers.iter().find_map(|l| l.caption.as_ref()).expect("the imported caption");
    assert_eq!(caption.key, new_key);
    let track = &comp.captions.as_ref().unwrap().tracks[0];
    assert_eq!(track.sources, vec![new_key.source]);
    assert_eq!(track.exclude, vec![new_mouth]);
    assert_eq!(track.hidden.iter().copied().collect::<Vec<_>>(), vec![BlockKey { source: new_key.source, ..gone }]);
    // The depth bake regenerates from the imported layer.
    let ItemKind::Footage(f) = &t.project.item(new_depth).unwrap().kind else { panic!("footage") };
    let bake = f.depth_bake.as_ref().unwrap();
    assert_eq!((bake.comp, bake.layer), (new_main, new_mouth));
    // A resync keeps the caption on the imported footage's words.
    let synced = t.execute("captions.resyncTiming", json!({"comp": new_main.0})).unwrap();
    assert!(t.project.comp(new_main).unwrap().layers.iter().any(|l| l.caption.as_ref().is_some_and(|m| m.key == new_key)), "{synced}");
}
