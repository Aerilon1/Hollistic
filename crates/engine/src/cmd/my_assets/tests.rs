//! My Assets: starring copies (or links) a file, the index is read as hostile input, new projects
//! import the "Add to every new project" assets, and assets go on the timeline at the playhead.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use effectcraft_project::edit_sequence::{self, BarKind};
use effectcraft_project::{Footage, FootageKind, ItemKind};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use super::*;
use crate::config::DirConfig;

/// `*.wav`: 2 s of sound; `*.png`: a still; anything else: 4 s of picture and sound.
struct Media;
impl crate::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let kind = Kind::of_path(path);
        Ok(Footage {
            path: path.to_string(),
            kind: match kind {
                Some(Kind::Audio) => FootageKind::Audio,
                Some(Kind::Image) => FootageKind::Still,
                _ => FootageKind::Video,
            },
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(match kind {
                Some(Kind::Audio) => 2.0,
                Some(Kind::Image) => 0.0,
                _ => 4.0,
            }),
            has_video: kind != Some(Kind::Audio),
            has_audio: kind != Some(Kind::Image),
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A fresh scratch folder: `config/` is the settings folder, `media/` the user's files.
fn scratch(tag: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!("hollistic-my-assets-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("media")).unwrap();
    d
}

fn session(dir: &Path) -> Session {
    Session { config: Some(Arc::new(DirConfig::new(dir.join("config")))), importer: Some(Arc::new(Media)), ..Default::default() }
}

/// A small synthetic file in `media/`.
fn file(dir: &Path, name: &str, bytes: &[u8]) -> String {
    let p = dir.join("media").join(name);
    std::fs::write(&p, bytes).unwrap();
    p.to_string_lossy().into_owned()
}

fn assets(s: &mut Session) -> Vec<Value> {
    s.execute("myAssets.list", json!({})).unwrap()["assets"].as_array().unwrap().clone()
}

fn add(s: &mut Session, path: &str) -> Value {
    s.execute("myAssets.add", json!({"path": path})).unwrap()["asset"].clone()
}

fn root_of(dir: &Path) -> PathBuf {
    dir.join("config").join(DIR)
}

fn footage_count(s: &Session) -> usize {
    s.project.items.values().filter(|i| matches!(i.kind, ItemKind::Footage(_))).count()
}

#[test]
fn starring_copies_the_file_into_the_kind_folder_and_lists_it() {
    let dir = scratch("copy");
    let mut s = session(&dir);
    let logo = file(&dir, "logo.png", b"not really a png");
    let a = add(&mut s, &logo);
    assert_eq!((a["name"].as_str(), a["kind"].as_str(), a["linked"].as_bool()), (Some("logo"), Some("image"), Some(false)));
    let copy = PathBuf::from(a["path"].as_str().unwrap());
    assert_eq!(copy, root_of(&dir).join("image").join("logo.png"));
    assert_eq!(std::fs::read(&copy).unwrap(), b"not really a png");
    // The index is plain JSON beside the folders.
    let index: Value = serde_json::from_str(&std::fs::read_to_string(root_of(&dir).join(INDEX)).unwrap()).unwrap();
    assert_eq!(index["assets"][0]["file"], "logo.png");
    // Starring it again (or its copy) adds nothing; a second file of the same name gets its own copy.
    assert_eq!(s.execute("myAssets.add", json!({"path": logo})).unwrap()["already"], true);
    assert_eq!(s.execute("myAssets.add", json!({"path": copy.to_string_lossy()})).unwrap()["already"], true);
    std::fs::create_dir_all(dir.join("media/b")).unwrap();
    let other = dir.join("media/b/logo.png");
    std::fs::write(&other, b"another").unwrap();
    let b = add(&mut s, &other.to_string_lossy());
    assert!(b["path"].as_str().unwrap().ends_with("logo (2).png"), "{b}");
    assert_eq!(assets(&mut s).len(), 2);
    // Both files show the star; a file that isn't starred doesn't.
    let starred = starred_paths(&s);
    assert!(starred.contains(&logo) && starred.contains(copy.to_string_lossy().as_ref()));
    assert!(!starred.contains(&file(&dir, "other.wav", b"x")));
    // Only video, pictures and sound.
    assert!(s.execute("myAssets.add", json!({"path": file(&dir, "notes.txt", b"x")})).is_err());
    assert!(s.execute("myAssets.add", json!({"path": dir.join("media/none.png").to_string_lossy()})).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_project_item_can_be_starred() {
    let dir = scratch("item");
    let mut s = session(&dir);
    let wav = file(&dir, "bed.wav", b"RIFF");
    let item = s.execute("file.import", json!({"paths": [wav]})).unwrap()["items"][0].as_u64().unwrap();
    let a = s.execute("myAssets.add", json!({"item": item})).unwrap()["asset"].clone();
    assert_eq!(a["kind"], "audio");
    assert!(is_starred(&root_of(&dir), &load(&root_of(&dir)), &wav));
    let folder = s.execute("project.newFolder", json!({"name": "Bin"})).unwrap()["item"].as_u64().unwrap();
    assert!(s.execute("myAssets.add", json!({"item": folder})).is_err(), "folders can't be starred");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_hostile_index_is_read_without_leaving_the_folder() {
    let dir = scratch("hostile");
    let root = root_of(&dir);
    std::fs::create_dir_all(root.join("image")).unwrap();
    std::fs::write(root.join("image").join("good.png"), b"good").unwrap();
    // A file outside the folder that a bad entry would point at (and delete).
    let outside = file(&dir, "precious.png", b"keep me");
    let abs_rel = if cfg!(windows) { "relative\\x.png" } else { "relative/x.png" };
    let entry = |id: &str, kind: &str, file: &str| json!({"id": id, "name": id, "kind": kind, "file": file});
    let index = json!({"version": 1, "assets": [
        entry("dots", "image", "../../media/precious.png"),
        entry("back", "image", "..\\..\\media\\precious.png"),
        entry("abs", "image", &outside),
        entry("dev", "image", "CON.png"),
        entry("com", "image", "com1.png"),
        entry("hidden", "image", ".png"),
        entry("trailing", "image", "good.png."),
        entry("wrongkind", "audio", "good.png"),
        entry("strange", "font", "good.png"),
        entry("bad id!", "image", "good.png"),
        entry("../id", "image", "good.png"),
        {"id": "linkrel", "name": "x", "kind": "image", "linked": abs_rel},
        {"id": "linkunc", "name": "x", "kind": "image", "linked": "\\\\server\\share\\x.png"},
        {"id": "linkunc2", "name": "x", "kind": "image", "linked": "//server/share/x.png"},
        {"id": "nokind", "name": "x", "file": "good.png"},
        "just a string",
        42,
        null,
        entry("good", "image", "good.png"),
        entry("good", "image", "good.png"),
    ]});
    std::fs::write(root.join(INDEX), serde_json::to_string(&index).unwrap()).unwrap();
    let mut s = session(&dir);
    let rows = assets(&mut s);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["id"], "good");
    assert_eq!(rows[0]["missing"], false);
    // Removing (and deleting) what is listed never touches the file outside.
    assert!(s.execute("myAssets.remove", json!({"id": "dots", "deleteFile": true})).is_err());
    s.execute("myAssets.remove", json!({"id": "good", "deleteFile": true})).unwrap();
    assert!(!root.join("image").join("good.png").exists());
    assert_eq!(std::fs::read(&outside).unwrap(), b"keep me");
    // A name made of control characters, an absurd one, a non-JSON index, a wrong shape: no crash.
    for text in
        ["not json", "{\"assets\": \"x\"}", "[]", "{\"assets\": [{\"id\": \"n\", \"name\": \"\\u0007\\u0008\", \"kind\": \"image\", \"file\": \"good.png\"}]}"]
    {
        std::fs::write(root.join(INDEX), text).unwrap();
        let v = load(&root);
        assert!(v.len() <= 1);
        if let Some(a) = v.first() {
            assert_eq!(a.name, "good");
        }
    }
    // Starring still works after a damaged index.
    std::fs::write(root.join(INDEX), "{oops").unwrap();
    add(&mut s, &file(&dir, "after.png", b"x"));
    assert_eq!(assets(&mut s).len(), 1);
    // An index too big to be real is not read: only the copies on disk are listed.
    std::fs::write(root.join(INDEX), vec![b' '; (MAX_INDEX_BYTES + 1) as usize]).unwrap();
    let v = load(&root);
    assert_eq!(v.iter().map(|a| a.file.as_str()).collect::<Vec<_>>(), ["after.png"]);
    let _ = std::fs::remove_dir_all(&dir);
}

fn backups(root: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(root)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("index.json.bad-"))
        .collect();
    v.sort();
    v
}

#[test]
fn a_damaged_index_is_backed_up_before_it_is_replaced_and_the_files_on_disk_come_back() {
    let dir = scratch("damaged");
    let mut s = session(&dir);
    let root = root_of(&dir);
    let intro = add(&mut s, &file(&dir, "intro.mp4", b"intro"));
    let song = add(&mut s, &file(&dir, "song.wav", b"song"));
    s.execute("myAssets.setAuto", json!({"id": song["id"], "on": true})).unwrap();
    assert!(backups(&root).is_empty(), "a good index is never backed up");
    // The index gets cut short (a crash, a bad edit).
    let good = std::fs::read_to_string(root.join(INDEX)).unwrap();
    let broken = &good[..good.len() / 2];
    std::fs::write(root.join(INDEX), broken).unwrap();
    // The list still shows both copies (read from the folders), with stable ids.
    let rows = assets(&mut s);
    let mut names: Vec<&str> = rows.iter().map(|r| r["name"].as_str().unwrap()).collect();
    names.sort();
    assert_eq!(names, ["intro", "song"]);
    assert_eq!(assets(&mut s), rows, "the same ids on every read");
    assert!(backups(&root).is_empty(), "listing changes nothing");
    // Starring a new file keeps the damaged index and lists all three.
    add(&mut s, &file(&dir, "logo.png", b"logo"));
    let kept = backups(&root);
    assert_eq!(kept.len(), 1);
    assert_eq!(std::fs::read_to_string(&kept[0]).unwrap(), broken, "the damaged file is kept as it was");
    assert_eq!(assets(&mut s).len(), 3);
    assert!(std::path::Path::new(intro["path"].as_str().unwrap()).exists());
    // The new index is whole again: the next change makes no backup.
    s.execute("myAssets.setAuto", json!({"id": rows[0]["id"], "on": true})).unwrap();
    assert_eq!(backups(&root).len(), 1);
    // A partly invalid index (one good entry, one hostile) counts as damaged too.
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(root.join(INDEX)).unwrap()).unwrap();
    v["assets"].as_array_mut().unwrap().push(json!({"id": "x", "name": "x", "kind": "image", "file": "../../escape.png"}));
    std::fs::write(root.join(INDEX), v.to_string()).unwrap();
    s.execute("myAssets.setAuto", json!({"id": rows[0]["id"], "on": false})).unwrap();
    assert_eq!(backups(&root).len(), 2);
    assert_eq!(assets(&mut s).len(), 3, "nothing forgotten, the bad entry dropped");
    // At most a few backups are kept.
    for _ in 0..(KEEP_BACKUPS + 3) {
        std::fs::write(root.join(INDEX), "{oops").unwrap();
        s.execute("myAssets.setAuto", json!({"id": rows[0]["id"], "on": true})).unwrap();
    }
    assert_eq!(backups(&root).len(), KEEP_BACKUPS);
    assert_eq!(assets(&mut s).len(), 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn file_names_of_copies_are_always_safe() {
    let dir = scratch("names");
    for src in ["CON.png", "a:b.png", "....png", " .png", "x.png.", "x.", "name with spaces.png", "émoji 🎬.png", "com1.png", r"a/b\c.png"] {
        let n = copy_name(&dir, src);
        assert!(safe_file(&n), "{src} -> {n}");
        if src.ends_with(".png") {
            assert_eq!(Kind::of_path(&n), Some(Kind::Image), "{src} -> {n}");
        }
    }
    for bad in ["", ".", "..", "a/b.png", "a\\b.png", "nul", "NUL.txt", "LPT9.png", "x\0.png", "x.png ", "x."] {
        assert!(!safe_file(bad), "{bad:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_new_project_imports_the_auto_add_assets_into_a_my_assets_folder() {
    let dir = scratch("auto");
    let mut s = session(&dir);
    let intro = add(&mut s, &file(&dir, "intro.mp4", b"intro"));
    let logo = add(&mut s, &file(&dir, "logo.png", b"logo"));
    let _music = add(&mut s, &file(&dir, "music.wav", b"music"));
    for a in [&intro, &logo] {
        s.execute("myAssets.setAuto", json!({"id": a["id"], "on": true})).unwrap();
    }
    assert!(s.execute("myAssets.setAuto", json!({"id": "nope", "on": true})).is_err());
    let check = |s: &Session, what: &str| {
        let folder = s.project.items.values().find(|i| i.is_folder() && i.name == FOLDER).unwrap_or_else(|| panic!("{what}: no folder"));
        let inside: Vec<&str> = s.project.items.values().filter(|i| i.parent == Some(folder.id)).map(|i| i.name.as_str()).collect();
        assert_eq!(inside.len(), 2, "{what}: {inside:?}");
        assert!(s.history.undo.is_empty(), "{what}: a new project has nothing to undo");
        assert!(!s.is_dirty(), "{what}: nor anything to save");
        // Nothing is placed on a timeline.
        let mine: Vec<_> = s.project.items.values().filter(|i| i.parent == Some(folder.id)).map(|i| i.id).collect();
        assert!(s.project.comps().all(|(_, c)| c.layers.iter().all(|l| l.source.item().is_none_or(|i| !mine.contains(&i)))), "{what}");
    };
    s.execute("file.newProject", json!({})).unwrap();
    check(&s, "file.newProject");
    assert!(only_my_assets(&s.project), "Project Setup still offers itself over it");
    s.execute("project.setup", json!({"name": "Main", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
    check(&s, "project.setup");
    assert!(!only_my_assets(&s.project));
    s.execute("templates.create", json!({"id": "title-card"})).unwrap();
    check(&s, "templates.create");
    // Home's Start from footage: a new sequence, and the assets with it.
    s.execute("file.closeProject", json!({})).unwrap();
    let clip = file(&dir, "holiday.mp4", b"clip");
    s.execute("file.import", json!({"paths": [clip], "newSequence": true})).unwrap();
    assert_eq!(footage_count(&s), 3, "the clip and the two assets");
    // Turned off, and a missing asset: the project is still made, with a note.
    s.execute("myAssets.setAuto", json!({"id": logo["id"], "on": false})).unwrap();
    std::fs::remove_file(intro["path"].as_str().unwrap()).unwrap();
    s.drain_events();
    s.execute("file.newProject", json!({})).unwrap();
    assert_eq!(footage_count(&s), 0);
    assert!(s.drain_events().iter().any(|e| matches!(e, crate::Event::Toast { message, error: true } if message.contains("intro"))));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn assets_go_on_free_tracks_at_the_playhead_in_one_undo_step() {
    let dir = scratch("timeline");
    let mut s = session(&dir);
    let music = add(&mut s, &file(&dir, "music.wav", b"music"));
    let logo = add(&mut s, &file(&dir, "logo.png", b"logo"));
    let intro = add(&mut s, &file(&dir, "intro.mp4", b"intro"));
    s.execute("project.setup", json!({"name": "Main", "width": 64, "height": 36, "frameRate": 30, "duration": 30})).unwrap();
    s.execute("time.set", json!({"time": 2.0})).unwrap();
    let undo = s.history.undo.len();
    let r = s.execute("myAssets.addToTimeline", json!({"id": music["id"]})).unwrap();
    assert_eq!(s.history.undo.len(), undo + 1, "the import and the clip are one step");
    assert_eq!(r["lane"], 0);
    let comp = s.active_comp().unwrap();
    let l = comp.layer(effectcraft_project::LayerId(r["layer"].as_u64().unwrap())).unwrap();
    assert_eq!(l.in_point, Tick::from_seconds_f64(2.0));
    assert_eq!(edit_sequence::layout(&s.project, comp).bar(l.id, BarKind::Audio).map(|b| b.lane), Some(0));
    // The imported footage is in the My Assets folder.
    let item = r["item"].as_u64().unwrap();
    let folder = s.project.item(effectcraft_project::ItemId(item)).unwrap().parent.unwrap();
    assert_eq!(s.project.item(folder).unwrap().name, FOLDER);
    // Again: the same footage, the next free audio track.
    let r2 = s.execute("myAssets.addToTimeline", json!({"id": music["id"]})).unwrap();
    assert_eq!((r2["item"].as_u64(), r2["lane"].as_u64()), (Some(item), Some(1)));
    // A picture on a video track; a video with sound on V and A tracks, nothing overwritten.
    let p = s.execute("myAssets.addToTimeline", json!({"id": logo["id"], "time": 1.0})).unwrap();
    assert_eq!(p["lane"], 0);
    let v = s.execute("myAssets.addToTimeline", json!({"id": intro["id"], "time": 1.0})).unwrap();
    assert_eq!(v["lane"], 1, "above the picture there");
    let comp = s.active_comp().unwrap();
    assert_eq!(comp.layers.len(), 4);
    let video = effectcraft_project::LayerId(v["layer"].as_u64().unwrap());
    assert_eq!(edit_sequence::layout(&s.project, comp).bar(video, BarKind::Audio).map(|b| b.lane), Some(2), "its sound under the two sounds");
    assert_eq!(footage_count(&s), 3);
    // Undo takes back one asset at a time.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(footage_count(&s), 2);
    // `myAssets.import` brings it in without a clip.
    let i = s.execute("myAssets.import", json!({"id": intro["id"]})).unwrap();
    assert!(i["item"].as_u64().is_some());
    assert_eq!(footage_count(&s), 3);
    assert_eq!(s.execute("myAssets.import", json!({"id": intro["id"]})).unwrap()["item"], i["item"], "imported once");
    // A composition that isn't a sequence: refused.
    s.execute("comp.new", json!({"name": "Plain", "width": 64, "height": 36, "duration": 5})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    assert!(s.execute("myAssets.addToTimeline", json!({"id": music["id"]})).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_linked_asset_shows_missing_and_relinks() {
    let dir = scratch("link");
    let mut s = session(&dir);
    let big = file(&dir, "big.mp4", b"pretend this is large");
    let r = s.execute("myAssets.add", json!({"path": big, "link": true})).unwrap();
    assert_eq!(r["linked"], true);
    let id = r["asset"]["id"].clone();
    assert_eq!(r["asset"]["path"].as_str(), Some(big.as_str()), "nothing copied");
    assert!(!root_of(&dir).join("video").exists());
    std::fs::remove_file(&big).unwrap();
    assert_eq!(assets(&mut s)[0]["missing"], true);
    s.execute("project.setup", json!({"name": "Main", "width": 64, "height": 36, "frameRate": 30, "duration": 30})).unwrap();
    let e = s.execute("myAssets.addToTimeline", json!({"id": id})).unwrap_err().to_string();
    assert!(e.contains("can't be found"), "{e}");
    assert!(s.execute("myAssets.relink", json!({"id": id, "path": file(&dir, "song.wav", b"x")})).is_err(), "a sound for a video");
    let moved = file(&dir, "moved.mp4", b"here now");
    s.execute("myAssets.relink", json!({"id": id, "path": moved})).unwrap();
    let row = &assets(&mut s)[0];
    assert_eq!((row["missing"].as_bool(), row["linked"].as_bool(), row["path"].as_str()), (Some(false), Some(true), Some(moved.as_str())));
    s.execute("myAssets.addToTimeline", json!({"id": id})).unwrap();
    // Removing a linked asset never deletes its file; removing a copy keeps it unless asked.
    s.execute("myAssets.remove", json!({"id": id, "deleteFile": true})).unwrap();
    assert!(Path::new(&moved).exists());
    let c = add(&mut s, &file(&dir, "card.png", b"card"));
    s.execute("myAssets.remove", json!({"id": c["id"]})).unwrap();
    assert!(Path::new(c["path"].as_str().unwrap()).exists(), "projects that use the copy keep working");
    assert!(assets(&mut s).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reveal_opens_the_folder_and_a_session_without_settings_refuses_politely() {
    let dir = scratch("reveal");
    let mut s = session(&dir);
    s.drain_events();
    let r = s.execute("myAssets.revealFolder", json!({})).unwrap();
    assert!(root_of(&dir).is_dir());
    assert!(r["url"].as_str().unwrap().starts_with("file://"));
    assert!(s.drain_events().iter().any(|e| matches!(e, crate::Event::OpenUrl(_))));
    let mut bare = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    assert_eq!(bare.execute("myAssets.list", json!({})).unwrap()["assets"], json!([]));
    assert!(bare.execute("myAssets.add", json!({"path": file(&dir, "x.png", b"x")})).is_err());
    bare.execute("file.newProject", json!({})).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
