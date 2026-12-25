//! The optimised copies' folder, key, damage check and bound (no ONNX
//! Runtime needed).

use std::time::{Duration, SystemTime};

use super::*;
use crate::testutil::temp;

fn key(t: Tuning) -> Key<'static> {
    Key { sha256: "abc", ort: "1.28|build", device: "cuda:GPU", cuda: true, tuning: t }
}

fn file(path: &Path, len: usize, age_secs: u64) {
    std::fs::write(path, vec![0u8; len]).unwrap();
    let f = std::fs::File::options().write(true).open(path).unwrap();
    f.set_modified(SystemTime::now() - Duration::from_secs(age_secs)).unwrap();
}

/// The copy goes in the cache folder, never next to the export, and its name changes with
/// everything that makes a copy wrong.
#[test]
fn a_copy_lives_in_the_cache_folder_under_a_key_of_what_made_it() {
    let d = temp("ort-cache-key");
    let (models, cache) = (d.join("models"), d.join("cache"));
    std::fs::create_dir_all(&models).unwrap();
    let export = models.join("net.onnx");
    file(&export, 100, 60);
    let k = key(Tuning::default());
    let p = copy_path(&cache, &export, &k).unwrap();
    assert_eq!(p.parent(), Some(cache.as_path()), "{}", p.display());
    let name = p.file_name().unwrap().to_string_lossy().into_owned();
    assert!(name.starts_with("net-") && name.contains(".opt-") && name.ends_with(".ort"), "{name}");
    assert_eq!(copy_path(&cache, &export, &k), Some(p.clone()), "the same inputs name the same copy");
    let others = [
        Key { sha256: "abd", ..k },
        Key { ort: "1.29|build", ..k },
        Key { ort: "1.28|other build", ..k },
        Key { device: "cuda:Other", ..k },
        Key { cuda: false, ..k },
        Key { tuning: Tuning { prefer_nhwc: true, ..Tuning::default() }, ..k },
    ];
    for o in others {
        assert_ne!(copy_path(&cache, &export, &o).unwrap(), p, "{o:?}");
    }
    // A small card's run options (heuristic search, an arena limit) don't change the
    // optimised graph: the same copy.
    let small = Key { tuning: crate::vision::onnx::fail_fast(Tuning::default(), true, Some(4 << 30)), ..k };
    assert!(small.tuning.heuristic_search);
    assert_eq!(copy_path(&cache, &export, &small), Some(p.clone()));
    // The export replaced (another size, then another time).
    file(&export, 101, 60);
    let sized = copy_path(&cache, &export, &k).unwrap();
    assert_ne!(sized, p, "the export's size");
    file(&export, 101, 120);
    assert_ne!(copy_path(&cache, &export, &k).unwrap(), sized, "the export's time");
    // Another export with the same file name keeps its own copy.
    std::fs::create_dir_all(models.join("b")).unwrap();
    let twin = models.join("b").join("net.onnx");
    file(&twin, 101, 120);
    assert_ne!(copy_path(&cache, &twin, &k), copy_path(&cache, &export, &k));
    // No export, no copy.
    assert_eq!(copy_path(&cache, &models.join("gone.onnx"), &k), None);
    let _ = std::fs::remove_dir_all(&d);
}

/// An empty, cut-short or foreign file isn't taken for a copy (it is rebuilt, never opened).
#[test]
fn a_damaged_copy_is_not_taken_for_a_whole_one() {
    let d = temp("ort-cache-whole");
    let p = d.join("x.opt-1.ort");
    assert!(!looks_whole(&p), "missing");
    std::fs::write(&p, b"").unwrap();
    assert!(!looks_whole(&p), "empty");
    std::fs::write(&p, b"\x18\0\0\0OR").unwrap();
    assert!(!looks_whole(&p), "cut short");
    std::fs::write(&p, b"\x08\0\0\0onnx-protobuf").unwrap();
    assert!(!looks_whole(&p), "not ORT");
    std::fs::write(&p, b"\x18\0\0\0ORTM\0\0\0\0").unwrap();
    assert!(looks_whole(&p));
    let _ = std::fs::remove_dir_all(&d);
}

/// After a copy is written: the same export's other keys go, then the least recently used
/// copies until the folder is under the cap; nothing but copies is touched.
#[test]
fn the_cache_keeps_one_copy_per_export_and_stays_under_its_cap() {
    let d = temp("ort-cache-prune");
    let keep = d.join("se-11111111.opt-aaaaaaaaaaaa.ort");
    file(&keep, 400, 0);
    let stale_key = d.join("se-11111111.opt-bbbbbbbbbbbb.ort");
    let stale_part = d.join("se-11111111.opt-cccccccccccc.ort.part");
    let old = d.join("sr-22222222.opt-dddddddddddd.ort");
    let newer = d.join("fe-33333333.opt-eeeeeeeeeeee.ort");
    let other = d.join("notes.txt");
    let weights = d.join("se.onnx");
    file(&stale_key, 400, 10);
    file(&stale_part, 50, 10);
    file(&old, 300, 300);
    file(&newer, 300, 100);
    file(&other, 5000, 1000);
    file(&weights, 5000, 1000);
    prune(&d, &keep, 750);
    assert!(keep.is_file());
    assert!(!stale_key.exists() && !stale_part.exists(), "the export's other keys");
    assert!(!old.exists(), "the least recently used copy goes first");
    assert!(newer.is_file(), "400 + 300 bytes are under the cap");
    assert!(other.is_file() && weights.is_file(), "only copies are removed");
    // A copy that was used is kept over one that wasn't.
    file(&old, 300, 300);
    touch(&old);
    prune(&d, &keep, 750);
    assert!(old.is_file() && !newer.exists());
    let _ = std::fs::remove_dir_all(&d);
}

/// Two workers on two cards keep each their own copy of one export: writing one
/// card's copy removes only that card's other keys.
#[test]
fn two_devices_keep_their_own_copies() {
    let d = temp("ort-cache-devices");
    let (models, cache) = (d.join("models"), d.join("cache"));
    std::fs::create_dir_all(&models).unwrap();
    std::fs::create_dir_all(&cache).unwrap();
    let export = models.join("net.onnx");
    file(&export, 100, 60);
    let a = key(Tuning::default());
    let b = Key { device: "cuda:Other GPU", ..a };
    let (pa, pb) = (copy_path(&cache, &export, &a).unwrap(), copy_path(&cache, &export, &b).unwrap());
    file(&pa, 100, 10);
    prune(&cache, &pa, CAP);
    file(&pb, 100, 0);
    prune(&cache, &pb, CAP);
    assert!(pa.is_file() && pb.is_file(), "each card's copy stays");
    // The same card under another key (a newer ONNX Runtime) replaces its own copy only.
    let a2 = Key { ort: "1.29|build", ..a };
    let pa2 = copy_path(&cache, &export, &a2).unwrap();
    file(&pa2, 100, 0);
    prune(&cache, &pa2, CAP);
    assert!(!pa.exists() && pa2.is_file() && pb.is_file());
    let _ = std::fs::remove_dir_all(&d);
}

/// A copy under the name of earlier versions (no device part; its key already held the
/// device) is adopted by a rename, never optimised again; none there names the new copy.
#[test]
fn a_copy_of_before_is_adopted_by_rename() {
    let d = temp("ort-cache-adopt");
    let (models, cache) = (d.join("models"), d.join("cache"));
    std::fs::create_dir_all(&models).unwrap();
    std::fs::create_dir_all(&cache).unwrap();
    let export = models.join("net.onnx");
    file(&export, 100, 60);
    let k = key(Tuning::default());
    let new = copy_path(&cache, &export, &k).unwrap();
    assert_eq!(resolve(&cache, &export, &k), Some(new.clone()), "nothing there: the new name is built");
    let legacy = legacy_path(&cache, &export, &k).unwrap();
    assert_ne!(legacy, new);
    std::fs::write(&legacy, b"\x18\0\0\0ORTM\0\0\0\0legacy").unwrap();
    assert_eq!(resolve(&cache, &export, &k), Some(new.clone()));
    assert!(!legacy.exists() && std::fs::read(&new).unwrap().ends_with(b"legacy"), "renamed, not rebuilt");
    // Another legacy copy of the export (another key) isn't adopted, and a prune leaves it to the cap.
    let other = legacy_path(&cache, &export, &Key { ort: "1.27|old", ..k }).unwrap();
    file(&other, 10, 0);
    prune(&cache, &new, CAP);
    assert!(other.is_file());
    let _ = std::fs::remove_dir_all(&d);
}

/// A legacy copy another process holds open (the rename is refused) is used in
/// place, never optimised again.
#[cfg(windows)]
#[test]
fn a_held_copy_of_before_is_used_in_place() {
    use std::os::windows::fs::OpenOptionsExt;
    let d = temp("ort-cache-held");
    let (models, cache) = (d.join("models"), d.join("cache"));
    std::fs::create_dir_all(&models).unwrap();
    std::fs::create_dir_all(&cache).unwrap();
    let export = models.join("net.onnx");
    file(&export, 100, 60);
    let k = key(Tuning::default());
    let legacy = legacy_path(&cache, &export, &k).unwrap();
    std::fs::write(&legacy, b"\x18\0\0\0ORTM\0\0\0\0").unwrap();
    // FILE_SHARE_READ only: no rename while it is open.
    let held = std::fs::OpenOptions::new().read(true).share_mode(1).open(&legacy).unwrap();
    assert_eq!(resolve(&cache, &export, &k), Some(legacy.clone()));
    drop(held);
    assert!(legacy.is_file());
    let _ = std::fs::remove_dir_all(&d);
}
