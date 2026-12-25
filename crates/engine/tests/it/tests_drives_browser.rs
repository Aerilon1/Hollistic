//! The Media Browser's drives ("This PC"), hidden and system entries and the typed
//! path (`mediaBrowser.go`). Only temp folders are listed; the drives are looked at by root only.

use std::path::PathBuf;
use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::drives_browser::{DrivesBrowser, THIS_PC, attributes_hide, drive_roots_with, is_drive_root, list_visible};
use effectcraft_engine::media_browser::Browser;
use serde_json::json;

fn temp_dir(tag: &str) -> PathBuf {
    let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let d = std::env::temp_dir().join(format!("ec2568-{tag}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn session() -> Session {
    Session { browser: Some(Arc::new(DrivesBrowser::default())), ..Default::default() }
}

#[test]
fn drive_roots_are_the_letters_that_exist() {
    let roots = drive_roots_with(|r| matches!(r, "C:\\" | "E:\\" | "Z:\\"));
    if cfg!(windows) {
        assert_eq!(roots, ["C:\\", "E:\\", "Z:\\"]);
        // A: and B: are never probed.
        assert!(drive_roots_with(|_| true).iter().all(|r| !r.starts_with('A') && !r.starts_with('B')));
    } else {
        assert!(roots.is_empty());
    }
}

#[cfg(windows)]
#[test]
fn places_hold_home_this_pc_and_every_existing_drive() {
    let b = DrivesBrowser::default();
    let places = b.places();
    assert_eq!(places[0], ("Home".to_string(), b.home()));
    assert_eq!(places[1], (THIS_PC.to_string(), THIS_PC.to_string()));
    let drives: Vec<&str> = places[2..].iter().map(|(_, p)| p.as_str()).collect();
    let expect: Vec<String> = ('C'..='Z').map(|l| format!("{l}:\\")).filter(|r| std::path::Path::new(r).exists()).collect();
    assert!(drives.contains(&"C:\\"), "{drives:?}");
    assert_eq!(drives, expect.iter().map(String::as_str).collect::<Vec<_>>());
}

#[cfg(windows)]
#[test]
fn the_parent_of_a_drive_root_is_this_pc_and_this_pc_lists_the_drives() {
    let b = DrivesBrowser::default();
    assert_eq!(b.parent("C:\\").as_deref(), Some(THIS_PC));
    assert_eq!(b.parent("C:").as_deref(), Some(THIS_PC));
    assert_eq!(b.parent(THIS_PC), None);
    let bs = std::path::MAIN_SEPARATOR;
    assert_eq!(b.parent(&format!("C:{bs}Users")).as_deref(), Some(format!("C:{bs}").as_str()));
    let listed: Vec<String> = b.list(THIS_PC, false).unwrap().into_iter().map(|e| e.path).collect();
    assert!(listed.contains(&"C:\\".to_string()), "{listed:?}");
    assert!(b.list(THIS_PC, false).unwrap().iter().all(|e| e.is_dir));
    // `..` at a root goes to This PC, and the listing there validates (mediaBrowser.go).
    let mut s = session();
    let r = s.execute("mediaBrowser.go", json!({"path": "C:\\"})).unwrap();
    assert_eq!(r["parent"], json!(THIS_PC), "{r}");
    let r = s.execute("mediaBrowser.go", json!({"path": ".."})).unwrap();
    assert_eq!(r["path"], json!(THIS_PC), "{r}");
    assert!(r["entries"].as_array().unwrap().iter().any(|e| e["path"] == "C:\\"), "{r}");
    let r = s.execute("mediaBrowser.go", json!({"path": ".."})).unwrap();
    assert_eq!(r["path"], json!(THIS_PC), "This PC has no parent: it stays");
}

#[test]
fn drive_root_detection() {
    if cfg!(windows) {
        assert!(is_drive_root("C:\\") && is_drive_root("d:") && is_drive_root("C:/"));
        let bs = std::path::MAIN_SEPARATOR;
        assert!(!is_drive_root(&format!("C:{bs}Users")) && !is_drive_root(THIS_PC) && !is_drive_root(&format!("{bs}{bs}server{bs}share")));
    }
    assert!(!is_drive_root("") && !is_drive_root("folder"));
}

#[test]
fn the_hidden_and_system_attributes_hide_an_entry() {
    assert!(attributes_hide(0x2) && attributes_hide(0x4) && attributes_hide(0x6 | 0x20));
    assert!(!attributes_hide(0) && !attributes_hide(0x10 | 0x20));
}

#[cfg(windows)]
#[test]
fn hidden_and_system_entries_are_not_listed() {
    let d = temp_dir("hidden");
    std::fs::write(d.join("clip.mp4"), b"x").unwrap();
    std::fs::write(d.join("hidden.mp4"), b"x").unwrap();
    std::fs::write(d.join("system.mp4"), b"x").unwrap();
    std::fs::create_dir(d.join("Shown")).unwrap();
    std::fs::create_dir(d.join("$RECYCLE.BIN")).unwrap();
    std::fs::write(d.join(".dotfile.mp4"), b"x").unwrap();
    let attrib = |flags: &[&str], name: &str| {
        let st = std::process::Command::new("attrib").args(flags).arg(d.join(name)).status().unwrap();
        assert!(st.success(), "attrib {flags:?} {name}");
    };
    attrib(&["+h"], "hidden.mp4");
    attrib(&["+s", "+h"], "system.mp4");
    attrib(&["+s", "+h"], "$RECYCLE.BIN");
    let names = |only: bool| list_visible(d.to_str().unwrap(), only).unwrap().into_iter().map(|e| e.name).collect::<Vec<_>>();
    assert_eq!(names(false), ["Shown", "clip.mp4"]);
    assert_eq!(names(true), ["Shown", "clip.mp4"]);
    // The browser lists the same.
    let b = DrivesBrowser::default();
    let via: Vec<String> = b.list(d.to_str().unwrap(), false).unwrap().into_iter().map(|e| e.name).collect();
    assert_eq!(via, ["Shown", "clip.mp4"]);
    let _ = std::process::Command::new("attrib").args(["-s", "-h"]).arg(d.join("$RECYCLE.BIN")).status();
    let _ = std::process::Command::new("attrib").args(["-s", "-h"]).arg(d.join("system.mp4")).status();
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_typed_path_lists_that_folder_and_a_bad_one_is_refused() {
    let d = temp_dir("typed");
    std::fs::write(d.join("a.mp4"), b"x").unwrap();
    let mut s = session();
    let r = s.execute("mediaBrowser.go", json!({"path": d.to_str().unwrap()})).unwrap();
    assert_eq!(r["entries"].as_array().unwrap().len(), 1, "{r}");
    assert_eq!(s.state.media_browser.folder.as_deref(), d.to_str());
    assert!(s.execute("mediaBrowser.go", json!({"path": d.join("nope").to_str().unwrap()})).is_err());
    assert_eq!(s.state.media_browser.folder.as_deref(), d.to_str(), "a bad path leaves the folder");
    let _ = std::fs::remove_dir_all(&d);
}

/// A dead network drive can block its probe for tens of seconds. The first call
/// (the Media Browser's first frame) used to probe inline and froze the UI that long; now it
/// waits for the background probe at most a moment, once, and the drives show when it ends.
#[test]
fn a_slow_first_drive_probe_does_not_stall_the_caller() {
    fn slow() -> Vec<String> {
        std::thread::sleep(std::time::Duration::from_secs(3));
        vec!["Q:\\".into()]
    }
    let b = DrivesBrowser::with_probe(slow);
    let t = std::time::Instant::now();
    let first = b.list(THIS_PC, false).unwrap();
    assert!(t.elapsed() < std::time::Duration::from_millis(2000), "the first call waited {:?}", t.elapsed());
    assert!(first.is_empty(), "no drives before the probe ends: {first:?}");
    let t = std::time::Instant::now();
    if cfg!(windows) {
        assert_eq!(b.places().len(), 2, "Home and This PC only while probing");
    }
    assert!(b.list(THIS_PC, false).unwrap().is_empty());
    assert!(t.elapsed() < std::time::Duration::from_millis(1000), "later calls don't wait again: {:?}", t.elapsed());
    let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while b.list(THIS_PC, false).unwrap().is_empty() && std::time::Instant::now() < until {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert_eq!(b.list(THIS_PC, false).unwrap().into_iter().map(|e| e.path).collect::<Vec<_>>(), ["Q:\\"]);
}

#[test]
fn a_fast_first_probe_lists_the_drives_on_the_first_call() {
    fn fixed() -> Vec<String> {
        vec!["Q:\\".into(), "R:\\".into()]
    }
    let b = DrivesBrowser::with_probe(fixed);
    assert_eq!(b.list(THIS_PC, false).unwrap().len(), 2);
}
