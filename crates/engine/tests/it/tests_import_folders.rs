//! Importing folders: one bin per folder, and its `.json` sidecars left out.

use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind, ItemKind};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

struct Sounds;
impl effectcraft_engine::Importer for Sounds {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Audio,
            frame_rate: FrameRate::new(30, 1),
            duration: Tick::from_seconds_f64(1.0),
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ec-import-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn each_imported_folder_gets_a_bin_and_sidecars_stay_out() {
    let root = scratch("folders");
    for dir in ["clip00", "clip01"] {
        std::fs::create_dir_all(root.join(dir)).unwrap();
        for f in ["a.wav", "b.wav", "media.json"] {
            // Valid JSON: a broken one would fail to import anyway and prove nothing.
            std::fs::write(root.join(dir).join(f), if f.ends_with(".json") { &b"{\"beats\": []}"[..] } else { b"x" }).unwrap();
        }
    }
    std::fs::write(root.join("loose.wav"), b"x").unwrap();
    let mut s = Session { importer: Some(Arc::new(Sounds)), ..Default::default() };
    let paths: [std::path::PathBuf; 3] = [root.join("clip00"), root.join("clip01"), root.join("loose.wav")];
    s.execute("file.import", json!({"paths": paths.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>()})).unwrap();
    let items: Vec<_> = s.project.items.values().collect();
    let name = |id| s.project.item(id).map(|i| i.name.clone()).unwrap_or_default();
    let bins: Vec<_> = items.iter().filter(|i| i.is_folder()).map(|i| i.name.clone()).collect();
    assert_eq!(bins, ["clip00", "clip01"], "one bin per folder, none for the loose file");
    for bin in items.iter().filter(|i| i.is_folder()) {
        let mut inside: Vec<String> = items.iter().filter(|i| i.parent == Some(bin.id)).map(|i| i.name.clone()).collect();
        inside.sort();
        assert_eq!(inside, ["a.wav", "b.wav"], "no sidecar from a folder import");
    }
    let loose = items.iter().find(|i| i.name == "loose.wav").unwrap();
    assert_eq!(loose.parent, None);
    assert!(matches!(s.project.item(loose.id).unwrap().kind, ItemKind::Footage(_)) && !name(loose.id).is_empty());
    // A `.json` picked on purpose (data for expressions) still imports.
    let picked = root.join("clip00").join("media.json");
    s.execute("file.import", json!({"paths": [picked.to_string_lossy()]})).unwrap();
    let data = s.project.items.values().find(|i| i.name == "media.json").expect("the picked JSON imports");
    assert!(matches!(&data.kind, ItemKind::Footage(f) if f.kind == FootageKind::Data) && data.parent.is_none(), "as data, outside any bin");
    let _ = std::fs::remove_dir_all(&root);
}

// A folder of clip folders: the subfolders are walked, an import that finds
// nothing says so, and an import lands in the selected Project folder.

/// Probes `.png` as a still and everything else as sound.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let still = path.ends_with(".png");
        Ok(Footage {
            path: path.to_string(),
            kind: if still { FootageKind::Still } else { FootageKind::Audio },
            frame_rate: FrameRate::new(30, 1),
            duration: Tick::from_seconds_f64(1.0),
            has_audio: !still,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn touch(root: &std::path::Path, files: &[&str]) {
    for f in files {
        let p = root.join(f);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"x").unwrap();
    }
}

fn session() -> Session {
    Session { importer: Some(Arc::new(Media)), ..Default::default() }
}

fn import(s: &mut Session, paths: &[std::path::PathBuf], extra: serde_json::Value) -> serde_json::Value {
    let mut p = json!({"paths": paths.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>()});
    if let (Some(p), Some(e)) = (p.as_object_mut(), extra.as_object()) {
        p.extend(e.clone());
    }
    s.execute("file.import", p).unwrap()
}

/// The names of the items under `parent`, sorted.
fn under(s: &Session, parent: Option<effectcraft_project::ItemId>) -> Vec<String> {
    let mut v: Vec<String> = s.project.items.values().filter(|i| i.parent == parent).map(|i| i.name.clone()).collect();
    v.sort();
    v
}

fn bin(s: &Session, name: &str) -> effectcraft_project::ItemId {
    s.project.items.values().find(|i| i.is_folder() && i.name == name).unwrap_or_else(|| panic!("no bin {name}")).id
}

#[test]
fn a_folder_of_clip_folders_imports_one_bin_per_clip_folder() {
    let root = scratch("nested");
    touch(&root, &["clips/a/f_0000.png", "clips/a/f_0001.png", "clips/a/f_0002.png", "clips/a/a.wav", "clips/a/media.json"]);
    touch(&root, &["clips/b/g_0000.png", "clips/b/g_0001.png", "clips/b/b.wav", "clips/.hidden/h.wav"]);
    let mut s = session();
    let r = import(&mut s, &[root.join("clips")], json!({}));
    assert_eq!(r["warnings"], json!([]), "{r}");
    let (a, b) = (bin(&s, "a"), bin(&s, "b"));
    assert!(s.project.items.values().all(|i| i.name != "clips" && i.name != ".hidden"), "only folders that hold footage get a bin; hidden folders are skipped");
    assert_eq!(under(&s, Some(a)).len(), 2, "a sequence and a sound: {:?}", under(&s, Some(a)));
    assert_eq!(under(&s, Some(b)).len(), 2);
    assert!(under(&s, Some(a)).contains(&"a.wav".to_string()));
    assert_eq!(s.project.items.values().filter(|i| i.is_folder()).count(), 2);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_folder_with_no_footage_says_so() {
    let root = scratch("empty");
    touch(&root, &["empty/notes.xyz", "empty/sub/readme.xyz", "empty/.hidden/h.wav"]);
    let mut s = session();
    let r = import(&mut s, &[root.join("empty")], json!({}));
    assert_eq!(r["items"], json!([]), "{r}");
    let warnings = r["warnings"].to_string();
    assert!(warnings.contains("No footage found in"), "{warnings}");
    assert!(warnings.contains("empty"), "{warnings}");
    // The files nothing could import are named.
    assert!(warnings.contains("notes.xyz") && warnings.contains("readme.xyz"), "{warnings}");
    assert!(s.project.items.values().all(|i| !i.is_folder()), "no empty bin");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn stills_next_to_a_numbered_subfolder_keep_both() {
    let root = scratch("stills");
    touch(&root, &["Speaker/a.png", "Speaker/b.png", "Speaker/mouth/m_0000.png", "Speaker/mouth/m_0001.png", "Speaker/mouth/m_0002.png"]);
    let mut s = session();
    let r = import(&mut s, &[root.join("Speaker")], json!({}));
    assert_eq!(r["warnings"], json!([]), "{r}");
    let speaker = bin(&s, "Speaker");
    let mouth = bin(&s, "mouth");
    assert_eq!(s.project.item(mouth).unwrap().parent, Some(speaker), "the sub-bin sits in its folder's bin");
    assert_eq!(under(&s, Some(speaker)), ["a.png", "b.png", "mouth"]);
    assert_eq!(under(&s, Some(mouth)).len(), 1, "one sequence");
    let seq = s.project.items.values().find(|i| i.parent == Some(mouth)).unwrap();
    assert!(matches!(&seq.kind, ItemKind::Footage(f) if f.kind == FootageKind::Sequence && f.sequence.len() == 3));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn two_folders_imported_together_get_two_bins() {
    let root = scratch("two");
    touch(&root, &["one/a.wav", "two/a.wav"]);
    let mut s = session();
    import(&mut s, &[root.join("one"), root.join("two")], json!({}));
    let (one, two) = (bin(&s, "one"), bin(&s, "two"));
    assert_eq!(under(&s, Some(one)), ["a.wav"]);
    assert_eq!(under(&s, Some(two)), ["a.wav"]);
    assert_eq!(under(&s, None), ["one", "two"]);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn an_import_goes_into_the_given_project_folder() {
    let root = scratch("target");
    touch(&root, &["loose.wav", "clipdir/c.wav"]);
    let mut s = session();
    let made = s.execute("project.newFolder", json!({"name": "Dest"})).unwrap()["item"].as_u64().unwrap();
    let dest = effectcraft_project::ItemId(made);
    import(&mut s, &[root.join("loose.wav"), root.join("clipdir")], json!({"folder": made}));
    assert_eq!(under(&s, Some(dest)), ["clipdir", "loose.wav"]);
    assert_eq!(s.project.item(bin(&s, "clipdir")).unwrap().parent, Some(dest));
    // Without `folder` the items go to the root, as before.
    import(&mut s, &[root.join("loose.wav")], json!({}));
    assert_eq!(under(&s, None), ["Dest", "loose.wav"]);
    // A `folder` that isn't a Project folder is refused.
    let wav = s.project.items.values().find(|i| i.name == "loose.wav" && i.parent.is_none()).unwrap().id;
    assert!(s.execute("file.import", json!({"paths": [root.join("loose.wav").to_string_lossy()], "folder": wav.0})).is_err());
    let _ = std::fs::remove_dir_all(&root);
}

/// One undo takes back a folder import whole: its bins and its footage.
#[test]
fn undo_of_a_folder_import_removes_its_bins_and_footage() {
    let root = scratch("undo");
    touch(&root, &["clips/a/f_0000.png", "clips/a/f_0001.png", "clips/b/b.wav", "clips/c.wav"]);
    let mut s = session();
    import(&mut s, &[root.join("clips")], json!({}));
    assert_eq!(s.project.items.values().filter(|i| i.is_folder()).count(), 3, "clips, a and b");
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.project.items.is_empty(), "{:?}", under(&s, None));
    let _ = std::fs::remove_dir_all(&root);
}

/// A background import whose Project folder was deleted while it probed lands at the root (an
/// item under a missing folder is never shown).
#[test]
fn a_background_import_whose_folder_went_lands_at_the_root() {
    let root = scratch("gone");
    touch(&root, &["loose.wav"]);
    let mut s = session();
    let made = s.execute("project.newFolder", json!({"name": "Dest"})).unwrap()["item"].as_u64().unwrap();
    import(&mut s, &[root.join("loose.wav")], json!({"folder": made, "background": true}));
    s.execute("project.delete", json!({"items": [made]})).unwrap();
    s.execute("jobs.wait", json!({})).unwrap();
    assert_eq!(under(&s, None), ["loose.wav"]);
    let _ = std::fs::remove_dir_all(&root);
}

/// Files Windows keeps in a folder on its own aren't named as skipped, and a folder with the
/// Hidden attribute isn't walked.
#[test]
fn windows_system_files_and_hidden_folders_stay_out() {
    let root = scratch("system");
    touch(&root, &["pics/a.png", "pics/Thumbs.db", "pics/desktop.ini", "pics/secret/s.png"]);
    let hidden = root.join("pics").join("secret");
    #[cfg(windows)]
    assert!(std::process::Command::new("attrib").arg("+h").arg(&hidden).status().unwrap().success());
    let mut s = session();
    let r = import(&mut s, &[root.join("pics")], json!({}));
    assert_eq!(r["warnings"], json!([]), "{r}");
    #[cfg(windows)]
    assert!(s.project.items.values().all(|i| i.name != "secret" && i.name != "s.png"), "{:?}", under(&s, None));
    let _ = std::process::Command::new("attrib").arg("-h").arg(&hidden).status();
    let _ = std::fs::remove_dir_all(&root);
}

/// A picked folder with more subfolders than the walk takes says so.
#[test]
fn a_folder_walk_stops_at_its_cap_and_says_so() {
    let root = scratch("cap");
    let big = root.join("big");
    for k in 0..effectcraft_engine::sequence::MAX_IMPORT_FOLDERS {
        std::fs::create_dir_all(big.join(format!("d{k:04}"))).unwrap();
    }
    // The root and d0000..d0998 are the first 1000 folders; d0999 is left out.
    touch(&root, &["big/a.wav", "big/d0998/y.wav", "big/d0999/z.wav"]);
    let mut s = session();
    let r = import(&mut s, std::slice::from_ref(&big), json!({}));
    assert!(r["warnings"].to_string().contains("more than 1000 folders"), "{}", r["warnings"]);
    assert_eq!(under(&s, None), ["big"]);
    assert!(s.project.items.values().any(|i| i.name == "y.wav"));
    assert!(s.project.items.values().all(|i| i.name != "z.wav" && i.name != "d0999"), "past the cap");
    // Exactly the cap: all of it, no warning.
    let _ = std::fs::remove_dir_all(big.join("d0999"));
    let mut s = session();
    let r = import(&mut s, std::slice::from_ref(&big), json!({}));
    assert_eq!(r["warnings"], json!([]), "{r}");
    let _ = std::fs::remove_dir_all(&root);
}
