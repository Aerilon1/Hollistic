//! The download manager against a local HTTP server (never the internet): a good download, a
//! checksum mismatch, a truncated transfer, a cancel, "not enough space", a tar.gz component,
//! a bundled copy, the queue's space sum, shared files on remove, and the real catalog's
//! consistency.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use effectcraft_components::catalog::{ArchiveFormat, ArchiveSpec, Base, Component, FileSpec, Item, Member, Registry, Source, Tier};
use effectcraft_components::space::{Space, SpaceFn};
use effectcraft_components::{CATALOG, Folders, Machine, Manager, State};
use sha2::{Digest, Sha256};

/// How a route answers.
#[derive(Clone)]
enum Serve {
    Bytes(Vec<u8>),
    /// Says the full length, sends the first n bytes, closes.
    Cut(Vec<u8>, usize),
    /// Sends slowly (for cancel).
    Slow(Vec<u8>),
}

struct Server {
    port: u16,
    routes: Arc<Mutex<HashMap<String, Serve>>>,
    hits: Arc<AtomicUsize>,
}

impl Server {
    fn start() -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let routes: Arc<Mutex<HashMap<String, Serve>>> = Arc::default();
        let hits = Arc::new(AtomicUsize::new(0));
        let (r, h) = (routes.clone(), hits.clone());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { continue };
                let (r, h) = (r.clone(), h.clone());
                std::thread::spawn(move || {
                    let mut buf = [0u8; 4096];
                    let n = s.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();
                    let path = req.split_whitespace().nth(1).unwrap_or("/").to_string();
                    h.fetch_add(1, Ordering::Relaxed);
                    let route = r.lock().unwrap().get(&path).cloned();
                    match route {
                        None => {
                            let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        }
                        Some(Serve::Bytes(b)) => {
                            let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", b.len()).as_bytes());
                            let _ = s.write_all(&b);
                        }
                        Some(Serve::Cut(b, n)) => {
                            let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", b.len()).as_bytes());
                            let _ = s.write_all(&b[..n]);
                        }
                        Some(Serve::Slow(b)) => {
                            let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", b.len()).as_bytes());
                            for c in b.chunks(1024) {
                                if s.write_all(c).is_err() {
                                    return;
                                }
                                std::thread::sleep(Duration::from_millis(50));
                            }
                        }
                    }
                });
            }
        });
        Server { port, routes, hits }
    }

    fn url(&self, path: &str) -> &'static str {
        Box::leak(format!("http://127.0.0.1:{}{path}", self.port).into_boxed_str())
    }

    fn put(&self, path: &str, s: Serve) {
        self.routes.lock().unwrap().insert(path.into(), s);
    }
}

fn temp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ec-components-it-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn sha(b: &[u8]) -> &'static str {
    Box::leak(Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect::<String>().into_boxed_str())
}

fn bytes(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
}

fn file(id: &'static str, path: &'static str, data: &[u8]) -> FileSpec {
    FileSpec { id, registry: Registry::Worker, path, base: Base::Models, size: data.len() as u64, sha256: Some(sha(data)) }
}

fn comp(id: &'static str, items: Vec<Item>) -> Component {
    Component {
        id,
        name: Box::leak(format!("Part {id}").into_boxed_str()),
        what_for: "Test.",
        features: &[],
        commands: &[],
        tier: Tier::Later,
        licence: None,
        needs: &[],
        needs_nvidia: false,
        items: Box::leak(items.into_boxed_slice()),
        small_card_items: None,
    }
}

/// Free space the test sets; total 100 GB (margin: 1 GB).
fn space(free: Arc<AtomicU64>) -> SpaceFn {
    Arc::new(move |_: &Path| Some(Space { free: free.load(Ordering::Relaxed), total: 100_000_000_000 }))
}

fn folders(root: &Path) -> Folders {
    Folders { models: Some(root.join("models")), downloads: Some(root.join("dl")), ..Folders::default() }
}

fn state(m: &Manager, id: &str) -> State {
    m.view(id).unwrap().state
}

#[test]
fn downloads_verify_fail_cleanly_cancel_and_check_space() {
    let srv = Server::start();
    let root = temp("main");
    let good = bytes(200_000, 1);
    let other = bytes(200_000, 2);
    let slow = bytes(400_000, 3);
    srv.put("/good", Serve::Bytes(good.clone()));
    srv.put("/mismatch", Serve::Bytes(other.clone())); // same size, other bytes
    srv.put("/cut", Serve::Cut(good.clone(), 50_000));
    srv.put("/slow", Serve::Slow(slow.clone()));
    let catalog: &'static [Component] = Box::leak(
        vec![
            comp("good", vec![Item::File { file: file("g", "a/good.bin", &good), source: Source::Url(srv.url("/good")) }]),
            comp("mismatch", vec![Item::File { file: file("m", "a/mismatch.bin", &good), source: Source::Url(srv.url("/mismatch")) }]),
            comp("cut", vec![Item::File { file: file("c", "a/cut.bin", &good), source: Source::Url(srv.url("/cut")) }]),
            comp("slow", vec![Item::File { file: file("s", "a/slow.bin", &slow), source: Source::Url(srv.url("/slow")) }]),
            comp("manual", vec![Item::File { file: file("x", "a/manual.bin", &good), source: Source::Manual }]),
            comp("mirror", vec![Item::File { file: file("y", "a/mirror.bin", &good), source: Source::Mirror("good") }]),
        ]
        .into_boxed_slice(),
    );
    let free = Arc::new(AtomicU64::new(50_000_000_000));
    let m = Manager::new(catalog, folders(&root), Machine::default(), space(free.clone()));
    let changes = Arc::new(Mutex::new(vec![]));
    let c2 = changes.clone();
    m.on_change(move |c| c2.lock().unwrap().push((c.id.clone(), c.installed)));

    // Good: installed, the generation moved, the hook ran.
    let g0 = m.generation();
    assert_eq!(state(&m, "good"), State::NotInstalled);
    assert_eq!(m.view("good").unwrap().remaining_bytes, 200_000);
    assert_eq!(m.download(&["good"], true).unwrap(), ["good"]);
    assert!(m.wait_idle(Duration::from_secs(30)));
    assert_eq!(state(&m, "good"), State::Installed);
    assert_eq!(std::fs::read(root.join("models/a/good.bin")).unwrap(), good);
    assert!(m.generation() > g0);
    assert_eq!(changes.lock().unwrap().as_slice(), [("good".to_string(), true)]);
    // Again: nothing to do.
    assert!(m.download(&["good"], true).unwrap().is_empty());

    // A checksum mismatch and a truncated transfer: Failed with a plain message, no files left.
    m.download(&["mismatch", "cut"], true).unwrap();
    assert!(m.wait_idle(Duration::from_secs(30)));
    match state(&m, "mismatch") {
        State::Failed { message } => assert!(message.contains("checksum"), "{message}"),
        s => panic!("{s:?}"),
    }
    match state(&m, "cut") {
        State::Failed { message } => assert!(message.contains("try again"), "{message}"),
        s => panic!("{s:?}"),
    }
    for f in ["mismatch.bin", "mismatch.bin.part", "cut.bin", "cut.bin.part"] {
        assert!(!root.join("models/a").join(f).exists(), "{f}");
    }
    // Retry is a download again: the failure clears once the server is right.
    srv.put("/mismatch", Serve::Bytes(good.clone()));
    m.download(&["mismatch"], true).unwrap();
    assert!(m.wait_idle(Duration::from_secs(30)));
    assert_eq!(state(&m, "mismatch"), State::Installed);

    // Cancel mid-transfer: back to Not installed, no part file.
    m.download(&["slow"], true).unwrap();
    let mut saw = false;
    for _ in 0..200 {
        if matches!(state(&m, "slow"), State::Downloading { .. }) {
            saw = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(saw, "it reports progress");
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(m.cancel(Some("slow")), ["slow"]);
    assert!(m.wait_idle(Duration::from_secs(30)));
    assert_eq!(state(&m, "slow"), State::NotInstalled);
    assert!(!root.join("models/a/slow.bin.part").exists() && !root.join("models/a/slow.bin").exists());

    // Not enough space: refused up front with the plain sentence; the view says so before.
    // The margin is 2 % of the 100 GB drive (2 GB).
    free.store(2_100_000_000, Ordering::Relaxed);
    assert!(m.view("slow").unwrap().fits);
    free.store(2_000_100_000, Ordering::Relaxed);
    let v = m.view("slow").unwrap();
    assert!(!v.fits && v.needed_bytes == 2_000_400_000 && v.free_bytes == Some(2_000_100_000), "{v:?}");
    let err = m.download(&["slow"], true).unwrap_err();
    assert!(
        err.starts_with("Part slow needs 400 KB, and 2.0 GB stays free so Windows keeps working, but ")
            && err.ends_with("Free up space or choose another folder in Preferences."),
        "{err}"
    );
    assert_eq!(state(&m, "slow"), State::NotInstalled);
    free.store(50_000_000_000, Ordering::Relaxed);

    // No source: Unavailable, and a download of it is refused. A mirror path needs a mirror.
    assert!(matches!(state(&m, "manual"), State::Unavailable { .. }));
    assert!(m.download(&["manual"], true).is_err());
    assert!(matches!(state(&m, "mirror"), State::Unavailable { .. }));
    let mut f = folders(&root);
    f.mirror = Some(srv.url("/").to_string());
    m.set_folders(f);
    assert_eq!(state(&m, "mirror"), State::NotInstalled);
    m.download(&["mirror"], true).unwrap();
    assert!(m.wait_idle(Duration::from_secs(30)));
    assert_eq!(state(&m, "mirror"), State::Installed);

    // Remove: the files go, the folder it made goes, the generation moves.
    let g1 = m.generation();
    let r = m.remove("good").unwrap();
    assert_eq!((r.files, r.freed_bytes), (1, 200_000));
    assert_eq!(state(&m, "good"), State::NotInstalled);
    assert!(m.generation() > g1);
    assert!(changes.lock().unwrap().contains(&("good".to_string(), false)));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn queued_downloads_count_together_against_the_free_space() {
    let srv = Server::start();
    let root = temp("sum");
    let a = bytes(400_000, 4);
    srv.put("/a", Serve::Slow(a.clone()));
    srv.put("/b", Serve::Bytes(a.clone()));
    let catalog: &'static [Component] = Box::leak(
        vec![
            comp("a", vec![Item::File { file: file("a", "a.bin", &a), source: Source::Url(srv.url("/a")) }]),
            comp("b", vec![Item::File { file: file("b", "b.bin", &a), source: Source::Url(srv.url("/b")) }]),
        ]
        .into_boxed_slice(),
    );
    // Room for one (0.4 MB + the 2 GB margin of a 100 GB drive), not two.
    let free = Arc::new(AtomicU64::new(2_000_600_000));
    let m = Manager::new(catalog, folders(&root), Machine::default(), space(free));
    assert!(m.view("a").unwrap().fits && m.view("b").unwrap().fits);
    assert!(m.download(&["a", "b"], true).unwrap_err().starts_with("These downloads need "));
    m.download(&["a"], true).unwrap();
    // With a queued, b no longer fits.
    assert!(!m.view("b").unwrap().fits);
    assert!(m.download(&["b"], true).is_err());
    m.cancel(None);
    assert!(m.wait_idle(Duration::from_secs(30)));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn archives_bundled_copies_needs_and_shared_files() {
    let srv = Server::start();
    let root = temp("archive");
    let enc = bytes(70_000, 5);
    let cfg = b"[df]\n".to_vec();
    let shared = bytes(1000, 6);
    let tgz = make_tar_gz(&[("tmp/export/enc.onnx", &enc), ("tmp/export/config.ini", &cfg)]);
    srv.put("/pack.tar.gz", Serve::Bytes(tgz.clone()));
    srv.put("/shared", Serve::Bytes(shared.clone()));
    let members: &'static [Member] = Box::leak(
        vec![
            Member { suffix: "enc.onnx", file: file("enc", "audio/x/enc.onnx", &enc) },
            Member { suffix: "config.ini", file: file("cfg", "audio/x/config.ini", &cfg) },
        ]
        .into_boxed_slice(),
    );
    let shared_item = Item::File { file: file("sh", "shared.bin", &shared), source: Source::Url(srv.url("/shared")) };
    let bundled_only = bytes(500, 7);
    let mut needy = comp("needy", vec![shared_item]);
    needy.needs = &["pack"];
    let catalog: &'static [Component] = Box::leak(
        vec![
            comp(
                "pack",
                vec![
                    Item::Archive(ArchiveSpec {
                        name: "pack.tar.gz",
                        url: srv.url("/pack.tar.gz"),
                        size: tgz.len() as u64,
                        sha256: sha(&tgz),
                        format: ArchiveFormat::TarGz,
                        members,
                    }),
                    shared_item,
                ],
            ),
            needy,
            comp("shipped", vec![Item::File { file: file("z", "z/shipped.bin", &bundled_only), source: Source::Manual }]),
            Component {
                needs_nvidia: true,
                ..comp("shipped-nvidia", vec![Item::File { file: file("n", "z/shipped-n.bin", &bundled_only), source: Source::Manual }])
            },
        ]
        .into_boxed_slice(),
    );
    // A read-only folder shipped with the app holds "shipped".
    std::fs::create_dir_all(root.join("exe/models/z")).unwrap();
    std::fs::write(root.join("exe/models/z/shipped.bin"), &bundled_only).unwrap();
    std::fs::write(root.join("exe/models/z/shipped-n.bin"), &bundled_only).unwrap();
    let mut f = folders(&root);
    f.bundled = Some(root.join("exe/models"));
    let m = Manager::new(catalog, f, Machine { nvidia: Some(false), vram: None }, space(Arc::new(AtomicU64::new(50_000_000_000))));
    let v = m.view("shipped").unwrap();
    assert!(v.from_bundle && v.remaining_bytes == 0 && v.state == State::NotInstalled, "{v:?}");
    // (One that needs an NVIDIA card this PC lacks doesn't stop the others.)
    assert_eq!(m.install_bundled(), ["shipped"]);
    assert!(m.wait_idle(Duration::from_secs(30)));
    assert_eq!(state(&m, "shipped"), State::Installed);
    assert_eq!(srv.hits.load(Ordering::Relaxed), 0, "a bundled copy uses no network");

    // Asking for "needy" queues what it needs first; the archive is unpacked and deleted.
    assert_eq!(m.download(&["needy"], true).unwrap(), ["pack", "needy"]);
    assert!(m.wait_idle(Duration::from_secs(30)));
    assert_eq!(state(&m, "pack"), State::Installed);
    assert_eq!(state(&m, "needy"), State::Installed);
    assert_eq!(std::fs::read(root.join("models/audio/x/enc.onnx")).unwrap(), enc);
    assert!(!root.join("dl/pack.tar.gz").exists() && !root.join("dl").exists(), "the archive is deleted");

    // Removing "needy" keeps the file "pack" also uses; removing "pack" then deletes it.
    let r = m.remove("needy").unwrap();
    assert_eq!(r.files, 0);
    assert_eq!(r.kept, ["pack: shared.bin"]);
    assert!(root.join("models/shared.bin").exists());
    // "needy" still counts as installed (its file is there): removing "pack" keeps that file.
    let r = m.remove("pack").unwrap();
    assert_eq!((r.files, r.kept.as_slice()), (2, ["needy: shared.bin".to_string()].as_slice()));
    assert!(root.join("models/shared.bin").exists() && !root.join("models/audio").exists());
    // Now nothing else installed uses it.
    assert_eq!(m.remove("needy").unwrap().files, 1);
    assert!(!root.join("models/shared.bin").exists());
    // The bundled folder is never touched.
    m.remove("shipped").unwrap();
    assert!(root.join("exe/models/z/shipped.bin").exists());
    assert!(!root.join("models/z").exists());
    // A copy missing one file (a dictionary someone left out) is incomplete, not installed.
    m.download(&["pack"], false).unwrap();
    assert!(m.wait_idle(Duration::from_secs(30)));
    std::fs::remove_file(root.join("models/audio/x/config.ini")).unwrap();
    let v = m.view("pack").unwrap();
    assert!(v.partial && v.state == State::NotInstalled, "{v:?}");
    let _ = std::fs::remove_dir_all(&root);
}

/// Packaging: a download cache is filled once, reused only after its size and SHA-256 are checked
/// again (a damaged entry is downloaded anew), and archives are cached too.
#[test]
fn a_download_cache_is_reused_only_when_it_checks_out() {
    let srv = Server::start();
    let root = temp("cache");
    let one = bytes(150_000, 8);
    let enc = bytes(30_000, 9);
    let tgz = make_tar_gz(&[("x/enc.onnx", &enc)]);
    srv.put("/one.bin", Serve::Bytes(one.clone()));
    srv.put("/pack.tar.gz", Serve::Bytes(tgz.clone()));
    let members: &'static [Member] = Box::leak(vec![Member { suffix: "enc.onnx", file: file("enc", "p/enc.onnx", &enc) }].into_boxed_slice());
    let catalog: &'static [Component] = Box::leak(
        vec![
            comp("one", vec![Item::File { file: file("o", "o/one.bin", &one), source: Source::Url(srv.url("/one.bin")) }]),
            comp(
                "pack",
                vec![Item::Archive(ArchiveSpec {
                    name: "pack.tar.gz",
                    url: srv.url("/pack.tar.gz"),
                    size: tgz.len() as u64,
                    sha256: sha(&tgz),
                    format: ArchiveFormat::TarGz,
                    members,
                })],
            ),
        ]
        .into_boxed_slice(),
    );
    let cache = root.join("cache");
    let run = |models: &str| {
        let m = Manager::new(
            catalog,
            Folders { models: Some(root.join(models)), downloads: Some(root.join("dl")), ..Folders::default() },
            Machine::default(),
            space(Arc::new(AtomicU64::new(50_000_000_000))),
        );
        m.set_cache(Some(cache.clone()));
        m.download(&["one", "pack"], false).unwrap();
        assert!(m.wait_idle(Duration::from_secs(30)));
        assert_eq!(state(&m, "one"), State::Installed);
        assert_eq!(state(&m, "pack"), State::Installed);
        assert_eq!(std::fs::read(root.join(models).join("p/enc.onnx")).unwrap(), enc);
    };
    run("first");
    assert_eq!(srv.hits.load(Ordering::Relaxed), 2);
    let cached_one = cache.join(effectcraft_components::manager::cache_name(sha(&one), "https://x/one.bin"));
    assert_eq!(std::fs::read(&cached_one).unwrap(), one);
    assert!(cache.join(effectcraft_components::manager::cache_name(sha(&tgz), "pack.tar.gz")).is_file(), "the archive is kept in the cache");
    // A second package: no network.
    run("second");
    assert_eq!(srv.hits.load(Ordering::Relaxed), 2, "the cache is used");
    // A damaged cache entry of the right size is not trusted: downloaded again and replaced.
    let mut bad = one.clone();
    bad[10] ^= 0xFF;
    std::fs::write(&cached_one, &bad).unwrap();
    run("third");
    assert_eq!(srv.hits.load(Ordering::Relaxed), 3);
    assert_eq!(std::fs::read(root.join("third/o/one.bin")).unwrap(), one);
    assert_eq!(std::fs::read(&cached_one).unwrap(), one);
    assert_eq!(effectcraft_components::manager::cache_name("ABCDEF0123456789ff", "https://h/a b/c%20d.whl?x=1"), "abcdef0123456789-c_20d.whl");
    let _ = std::fs::remove_dir_all(&root);
}

/// Packaging: a part with no public download is copied in from a local folder, checked against
/// its pins; a wrong or missing file is refused and names the part.
#[test]
fn import_copies_checked_files_from_a_local_folder() {
    let root = temp("import");
    let w = bytes(40_000, 10);
    let dll = bytes(5_000, 11);
    let catalog: &'static [Component] = Box::leak(
        vec![
            comp(
                "weights",
                vec![Item::File { file: FileSpec { base: Base::FrameWeights, ..file("w", "rife/w.onnx", &w) }, source: Source::Mirror("rife/w.onnx") }],
            ),
            comp(
                "libs",
                vec![Item::File {
                    file: FileSpec { id: "x.dll", registry: Registry::Runtime, path: "x.dll", base: Base::RuntimeCuda, size: dll.len() as u64, sha256: None },
                    source: Source::Manual,
                }],
            ),
        ]
        .into_boxed_slice(),
    );
    let mut f = folders(&root);
    f.cuda_bin = Some(root.join("rt/cuda/bin"));
    let m = Manager::new(catalog, f, Machine::default(), space(Arc::new(AtomicU64::new(50_000_000_000))));
    let src = root.join("src");
    std::fs::create_dir_all(src.join("rife")).unwrap();
    // Missing: refused, naming the part and the file.
    let err = m.import("weights", &src).unwrap_err();
    assert!(err.starts_with("Part weights: not found in ") && err.contains("rife/w.onnx"), "{err}");
    // Right size, wrong bytes: refused, nothing left behind.
    let mut bad = w.clone();
    bad[0] ^= 1;
    std::fs::write(src.join("rife/w.onnx"), &bad).unwrap();
    assert!(m.import("weights", &src).unwrap_err().contains("checksum"));
    assert!(!root.join("models/frame-weights/rife/w.onnx").exists());
    // The real file: installed.
    std::fs::write(src.join("rife/w.onnx"), &w).unwrap();
    let r = m.import("weights", &src).unwrap();
    assert_eq!((r.copied, r.bytes), (1, 40_000));
    assert_eq!(state(&m, "weights"), State::Installed);
    assert_eq!(std::fs::read(root.join("models/frame-weights/rife/w.onnx")).unwrap(), w);
    // An AI-libraries folder (`cuda\bin\x.dll`): unpinned DLLs are checked by size.
    std::fs::create_dir_all(src.join("cuda/bin")).unwrap();
    std::fs::write(src.join("cuda/bin/x.dll"), &dll[..100]).unwrap();
    assert!(m.import("libs", &src).is_err(), "a wrong size is refused");
    std::fs::write(src.join("cuda/bin/x.dll"), &dll).unwrap();
    assert_eq!(m.import("libs", &src).unwrap().copied, 1);
    assert_eq!(std::fs::read(root.join("rt/cuda/bin/x.dll")).unwrap(), dll);
    assert!(m.import("nope", &src).is_err());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_pc_without_nvidia_is_told_and_the_small_card_variant_is_picked() {
    let root = temp("nvidia");
    let m = Manager::new(CATALOG, folders(&root), Machine { nvidia: Some(false), vram: None }, space(Arc::new(AtomicU64::new(50_000_000_000))));
    match state(&m, "runtime") {
        State::Unavailable { reason } => assert!(reason.contains("NVIDIA"), "{reason}"),
        s => panic!("{s:?}"),
    }
    assert!(m.download(&["runtime"], true).unwrap_err().contains("NVIDIA"));
    // What runs without the AI libraries stays available.
    for id in ["faces", "roto"] {
        assert_eq!(state(&m, id), State::NotInstalled, "{id}");
    }
    m.set_machine(Machine { nvidia: Some(true), vram: Some(6 * 1024 * 1024 * 1024) });
    let v = m.view("translate").unwrap();
    assert_eq!(v.variant, Some("small card"));
    assert_eq!(v.download_bytes, 3_055_544_304 + 2_480_466);
    m.set_vram(Some(12 * 1024 * 1024 * 1024));
    assert_eq!(m.view("translate").unwrap().variant, None);
    let _ = std::fs::remove_dir_all(&root);
}

/// The real catalog: unique ids, every need exists, tiers sensible, no Unavailable-by-design
/// component is required, every file is pinned, sizes add up, archive members are named once.
#[test]
fn the_real_catalog_is_consistent() {
    let mut ids = vec![];
    for c in CATALOG {
        assert!(!ids.contains(&c.id), "{} twice", c.id);
        ids.push(c.id);
        assert!(!c.name.is_empty() && c.what_for.ends_with('.') && c.what_for.len() < 140, "{}", c.id);
        for n in c.needs {
            assert!(CATALOG.iter().any(|o| o.id == *n), "{}: needs unknown {n}", c.id);
        }
        for f in c.all_files() {
            assert!(f.size > 0, "{}: {}", c.id, f.id);
            assert!(effectcraft_components::folders::relative(f.path).is_some(), "{}", f.path);
            if let Some(s) = f.sha256 {
                assert!(s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()), "{}", f.id);
            } else {
                assert_eq!(f.registry, Registry::Runtime, "only runtime DLLs rely on the archive's checksum: {}", f.id);
            }
        }
        let manual = c.items.iter().any(|i| matches!(i, Item::File { source: Source::Manual, .. }));
        assert!(!(manual && c.tier != Tier::Later), "{}: a part that can't be downloaded can't be required or recommended", c.id);
        for i in c.items {
            if let Item::Archive(a) = i {
                assert!(a.sha256.len() == 64 && a.size > 0 && a.url.starts_with("https://"));
                if a.format == ArchiveFormat::TarGz {
                    assert!(a.members.iter().all(|m| m.file.sha256.is_some()), "tar members carry their own SHA-256");
                }
            }
        }
    }
    let rt = CATALOG.iter().find(|c| c.id == "runtime").unwrap();
    assert_eq!(rt.tier, Tier::RequiredForAi);
    let dlls: Vec<FileSpec> = rt.all_files();
    assert_eq!(dlls.len(), 23);
    assert_eq!(dlls.iter().map(|f| f.size).sum::<u64>(), 1_896_689_808);
    assert_eq!(rt.items.iter().map(Item::download_bytes).sum::<u64>(), 1_396_435_241);
    // The DLL entries' paths inside the pinned wheels (read from their zip directories,
    // 2026-11-13; a wrong suffix only showed after a real 389 MB download once): each runtime
    // member matches exactly one entry of its own wheel.
    const CU13: [&str; 10] = [
        "cublas64_13.dll",
        "cublasLt64_13.dll",
        "nvblas64_13.dll",
        "cudart64_13.dll",
        "cufft64_12.dll",
        "cufftw64_12.dll",
        "curand64_10.dll",
        "nvJitLink_130_0.dll",
        "nvrtc-builtins64_132.dll",
        "nvrtc64_130_0.dll",
    ];
    let mut entries: Vec<String> = CU13.iter().map(|d| format!("nvidia/cu13/bin/x86_64/{d}")).collect();
    for d in ["", "_adv", "_cnn", "_engines_precompiled", "_engines_runtime_compiled", "_engines_tensor_ir", "_ext", "_graph", "_heuristic", "_ops"] {
        entries.push(format!("nvidia/cudnn/bin/cudnn{d}64_9.dll"));
    }
    for d in ["onnxruntime.dll", "onnxruntime_providers_cuda.dll", "onnxruntime_providers_shared.dll", "onnxruntime_providers_tensorrt.dll"] {
        entries.push(format!("onnxruntime/capi/{d}"));
    }
    for i in rt.items {
        let Item::Archive(a) = i else { panic!("runtime items are wheels") };
        for m in a.members {
            let n = entries.iter().filter(|e| effectcraft_components::archive::member_matches(e, m.suffix)).count();
            assert_eq!(n, 1, "{}: {}", a.name, m.suffix);
        }
    }
    for need in ["onnxruntime.dll", "onnxruntime_providers_cuda.dll", "onnxruntime_providers_shared.dll"] {
        assert!(dlls.iter().any(|f| f.id == need && f.base == Base::RuntimeOrt), "{need}");
    }
    for need in ["cublas64_13.dll", "cublasLt64_13.dll", "curand64_10.dll", "cudart64_13.dll", "cudnn64_9.dll", "cufft64_12.dll"] {
        assert!(dlls.iter().any(|f| f.id == need && f.base == Base::RuntimeCuda), "{need}");
    }
    let cap = CATALOG.iter().find(|c| c.id == "captions").unwrap();
    assert_eq!(cap.items.iter().map(Item::download_bytes).sum::<u64>(), 1_617_824_864 + 2_710_337 + 2_327_524);
}

/// A tar.gz (ustar) of regular files.
fn make_tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut tar = Vec::new();
    for (name, data) in entries {
        let mut h = [0u8; 512];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h[100..107].copy_from_slice(b"0000644");
        h[124..135].copy_from_slice(format!("{:011o}", data.len()).as_bytes());
        h[156] = b'0';
        h[257..263].copy_from_slice(b"ustar\0");
        tar.extend_from_slice(&h);
        tar.extend_from_slice(data);
        tar.resize(tar.len().div_ceil(512) * 512, 0);
    }
    tar.extend_from_slice(&[0u8; 1024]);
    let mut gz = vec![0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 255];
    gz.extend_from_slice(&miniz_oxide::deflate::compress_to_vec(&tar, 6));
    gz.extend_from_slice(&effectcraft_components::archive::crc32(0, &tar).to_le_bytes());
    gz.extend_from_slice(&(tar.len() as u32).to_le_bytes());
    gz
}

/// In portable mode the package's own models folder is the models folder,
/// so what the package shipped and what was downloaded later sit side by side. The package's
/// `package-manifest.json` tells them apart: a component it shipped is "from the bundle" (AI
/// Add-ons shows Included, no Remove); one downloaded afterwards, or one whose file was replaced
/// by another size, is not. A manifest that doesn't read, or paths outside the package, count for
/// nothing.
#[test]
fn a_portable_package_tells_shipped_components_from_downloaded_ones() {
    let root = temp("shipped");
    let exe = root.join("Hollistic");
    let (a, b) = (bytes(300, 1), bytes(500, 2));
    let catalog: &'static [Component] = Box::leak(
        vec![
            comp("came", vec![Item::File { file: file("came-file", "came/c.bin", &a), source: Source::Manual }]),
            comp("got", vec![Item::File { file: file("got-file", "got/g.bin", &b), source: Source::Manual }]),
        ]
        .into_boxed_slice(),
    );
    for (rel, data) in [("models/came/c.bin", &a), ("models/got/g.bin", &b)] {
        let p = exe.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, data).unwrap();
    }
    // The package listed only "came" (and things outside its models and runtime folders).
    let manifest = serde_json::json!({"name": "Hollistic", "entries": [
        {"path": "models/came/c.bin", "size": a.len(), "sha256": "x"},
        {"path": "Hollistic.exe", "size": 10},
        {"path": "models/../../evil.bin", "size": 1},
        {"path": "runtime/ort/onnxruntime.dll", "size": 7},
    ]});
    std::fs::write(exe.join(effectcraft_components::folders::PACKAGE_MANIFEST), manifest.to_string()).unwrap();
    let shipped = effectcraft_components::folders::shipped_files(&exe);
    assert_eq!(shipped, [(exe.join("models").join("came").join("c.bin"), a.len() as u64), (exe.join("runtime").join("ort").join("onnxruntime.dll"), 7)]);
    let f = Folders { models: Some(exe.join("models")), downloads: Some(root.join("dl")), shipped, ..Folders::default() };
    let m = Manager::new(catalog, f.clone(), Machine::default(), space(Arc::new(AtomicU64::new(50_000_000_000))));
    let (came, got) = (m.view("came").unwrap(), m.view("got").unwrap());
    assert!(came.state == State::Installed && came.from_bundle, "{came:?}");
    assert!(got.state == State::Installed && !got.from_bundle, "downloaded: {got:?}");
    // A shipped file replaced by another size is no longer the package's.
    std::fs::write(exe.join("models/came/c.bin"), bytes(301, 1)).unwrap();
    assert!(!m.view("came").unwrap().from_bundle);
    // No manifest, or one that doesn't read: nothing is shipped.
    std::fs::write(exe.join(effectcraft_components::folders::PACKAGE_MANIFEST), b"{not json").unwrap();
    assert!(effectcraft_components::folders::shipped_files(&exe).is_empty());
    assert!(effectcraft_components::folders::shipped_files(&root.join("nowhere")).is_empty());
    let _ = std::fs::remove_dir_all(&root);
}
