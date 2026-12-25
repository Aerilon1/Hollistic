//! The flow library: keys, the two tiers, the packed round trip, one computation
//! per key, backends.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex, MutexGuard};

use effectcraft_cachestore::FileStore;

use super::*;
use crate::flow_retime::classic::pair_of;
use crate::source_frame::SourceFrame;

/// The flow library's tests (and the classic path's) share the process-wide tiers: one at a time.
pub(crate) fn turn() -> MutexGuard<'static, ()> {
    static T: Mutex<()> = Mutex::new(());
    let g = T.lock().unwrap_or_else(|p| p.into_inner());
    purge();
    *TEST_DISK.lock().unwrap() = None;
    g
}

fn req() -> FlowReq {
    FlowReq::new(Quality::Good, Some((1920, 1080)))
}

/// A field with varied vectors, confidences and occlusion.
fn field(w: usize, h: usize, seed: u32) -> FlowField {
    let mut f = FlowField::zero(w, h);
    for i in 0..w * h {
        let v = ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed.wrapping_mul(0x9E37_79B9)) >> 8) as f32 / 16_777_216.0;
        f.fw[i] = [v * 40.0 - 20.0, 3.3 - v * 7.1];
        f.bw[i] = [20.0 - v * 40.0, v * 7.1 - 3.3];
        f.conf[i] = v;
        f.conf_bw[i] = 1.0 - v;
        f.occ_fw[i] = v > 0.8;
        f.occ_bw[i] = v < 0.1;
    }
    f
}

#[test]
fn every_input_moves_the_key() {
    let base = pair_key(7, 10, 20, &req(), Backend::Gpu);
    let mut keys = vec![base];
    keys.push(pair_key(8, 10, 20, &req(), Backend::Gpu));
    keys.push(pair_key(7, 11, 20, &req(), Backend::Gpu));
    keys.push(pair_key(7, 10, 21, &req(), Backend::Gpu));
    keys.push(pair_key(7, 10, 20, &FlowReq { quality: Quality::Draft, ..req() }, Backend::Gpu));
    keys.push(pair_key(7, 10, 20, &FlowReq { opts_hash: 1, ..req() }, Backend::Gpu));
    keys.push(pair_key(7, 10, 20, &FlowReq { working: (1280, 720), ..req() }, Backend::Gpu));
    keys.push(pair_key(7, 10, 20, &FlowReq { working: (1920, 1088), ..req() }, Backend::Gpu));
    keys.push(pair_key(7, 10, 20, &req(), Backend::Cpu));
    let mut uniq = keys.clone();
    uniq.sort();
    uniq.dedup();
    assert_eq!(uniq.len(), keys.len(), "every field moves the key");
    // The working size comes from the source, never the buffer: Full and Half of a 4K source.
    assert_eq!(FlowReq::new(Quality::Good, Some((3840, 2160))).working, (1920, 1080));
    // The pair's identity comes from its source frames: two layers (or comps, or preview
    // scales: the renderer's `SourcePos::id` differs, the frames don't) share the pair.
    let sf = |frame: u64| SourceFrame { source: 99, index: frame as i64, frame, size: (1920, 1080), comp: false, frames: 100, linear: false, space: None };
    let (p1, s1) = pair_of(Some(sf(5)), Some(sf(6)), 0xaaaa, 5, 6);
    let (p2, s2) = pair_of(Some(sf(5)), Some(sf(6)), 0xbbbb, 5, 6);
    assert_eq!((p1, s1), (p2, s2));
    assert!(p1.disk);
    // Without file frames (a precomp): the layer's source identity, RAM only.
    let (p3, s3) = pair_of(None, None, 0xaaaa, 5, 6);
    assert_eq!((p3.source, p3.disk, s3), (0xaaaa, false, None));
}

#[test]
fn pair_order_is_canonical() {
    assert_eq!(pair_key(7, 10, 20, &req(), Backend::Cpu), pair_key(7, 20, 10, &req(), Backend::Cpu));
    let p = PairId { source: 1, a: 9, b: 4, disk: true };
    assert_eq!(p.ordered(), (4, 9, true));
    assert_eq!(PairId { a: 4, b: 9, ..p }.ordered(), (4, 9, false));
}

#[test]
fn a_disk_round_trip_is_the_packed_field() {
    let _t = turn();
    let dir = std::env::temp_dir().join(format!("ec-flow-lib-{}", std::process::id()));
    let store = Arc::new(FileStore::open(&dir, Kind::Flow).unwrap());
    *TEST_DISK.lock().unwrap() = Some(store.clone());
    let f = field(37, 23, 3);
    let key = pair_key(1, 2, 3, &req(), Backend::Cpu);
    let served = insert(key, PairFlow { field: f.clone(), dissimilarity: 0.25 }, true);
    let packed = f.pack().unpack();
    assert_eq!(served.field, packed, "this session serves the packed field too");
    assert!(store.contains(key));
    purge();
    let back = lookup(key, true).expect("read back from disk");
    assert_eq!(back.field, packed);
    assert_eq!(back.dissimilarity, 0.25);
    // A RAM-only pair never reaches the disk.
    let ram_key = pair_key(1, 4, 5, &req(), Backend::Cpu);
    insert(ram_key, PairFlow { field: f, dissimilarity: 0.0 }, false);
    assert!(!store.contains(ram_key));
    // A damaged entry is a miss, not a crash.
    assert!(decode(&[1, 0, 0, 0, 9, 9]).is_none());
    *TEST_DISK.lock().unwrap() = None;
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn headless_works_from_ram() {
    let _t = turn();
    let key = pair_key(3, 1, 2, &req(), Backend::Cpu);
    let pair = PairId { source: 3, a: 1, b: 2, disk: true };
    let got = get_or_compute(&pair, &req(), Backend::Cpu, || Some((PairFlow { field: field(8, 6, 1), dissimilarity: 0.0 }, Backend::Cpu))).unwrap();
    assert_eq!(lookup(key, true).unwrap().field, got.field);
    let again = get_or_compute(&pair, &req(), Backend::Cpu, || panic!("cached")).unwrap();
    assert!(Arc::ptr_eq(&got, &again));
}

#[test]
fn two_threads_compute_once() {
    let _t = turn();
    let calls = Arc::new(AtomicUsize::new(0));
    let pair = PairId { source: 4, a: 1, b: 2, disk: false };
    let run = |calls: Arc<AtomicUsize>| {
        std::thread::spawn(move || {
            get_or_compute(&pair, &req(), Backend::Cpu, || {
                calls.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(80));
                Some((PairFlow { field: field(16, 9, 2), dissimilarity: 0.0 }, Backend::Cpu))
            })
            .unwrap()
        })
    };
    let (a, b) = (run(calls.clone()), run(calls.clone()));
    let (a, b) = (a.join().unwrap(), b.join().unwrap());
    assert_eq!(calls.load(Ordering::SeqCst), 1, "one computation for two threads");
    assert!(Arc::ptr_eq(&a, &b));
}

/// A pair wanted from the GPU is stored under Gpu; once the GPU is unavailable (its estimator
/// says Cpu), the GPU entry isn't served: the pair is computed again and stored under Cpu.
#[test]
fn a_cpu_fallback_never_serves_a_gpu_entry() {
    let _t = turn();
    let pair = PairId { source: 5, a: 1, b: 2, disk: false };
    let r = req();
    let gpu = get_or_compute(&pair, &r, Backend::Gpu, || Some((PairFlow { field: field(8, 8, 1), dissimilarity: 0.1 }, Backend::Gpu))).unwrap();
    assert!(lookup(pair_key(5, 1, 2, &r, Backend::Gpu), false).is_some());
    assert!(lookup(pair_key(5, 1, 2, &r, Backend::Cpu), false).is_none());
    let cpu = get_or_compute(&pair, &r, Backend::Cpu, || Some((PairFlow { field: field(8, 8, 2), dissimilarity: 0.2 }, Backend::Cpu))).unwrap();
    assert_ne!(gpu.dissimilarity, cpu.dissimilarity, "the GPU entry wasn't served");
    assert!(Arc::ptr_eq(&lookup(pair_key(5, 1, 2, &r, Backend::Cpu), false).unwrap(), &cpu));
    // A GPU that fell back at run time: its result is stored under Cpu, and kept in RAM under
    // the wanted key so the session doesn't compute the pair again.
    let pair2 = PairId { source: 6, a: 1, b: 2, disk: false };
    let fell = get_or_compute(&pair2, &r, Backend::Gpu, || Some((PairFlow { field: field(8, 8, 3), dissimilarity: 0.0 }, Backend::Cpu))).unwrap();
    assert!(Arc::ptr_eq(&lookup(pair_key(6, 1, 2, &r, Backend::Cpu), false).unwrap(), &fell));
    assert!(get_or_compute(&pair2, &r, Backend::Gpu, || panic!("computed again")).is_some());
    // Draft is always the CPU's.
    assert_eq!(backend_for(&CpuEstimator, Quality::Draft), Backend::Cpu);
}

#[test]
fn the_ram_tier_evicts_the_oldest_pair() {
    let _t = turn();
    let mut lru = Lru { cap: 3 * (100 * 26 + 64) + 10, ..Lru::default() };
    let big = || Arc::new(PairFlow { field: FlowField::zero(100, 1), dissimilarity: 0.0 });
    let key = |a: u64| pair_key(77, a, a + 1, &req(), Backend::Cpu);
    lru.insert(key(0), big());
    lru.insert(key(1), big());
    assert!(lru.get(key(0)).is_some(), "touch 0: 1 is now the oldest");
    lru.insert(key(2), big());
    lru.insert(key(3), big());
    assert!(lru.bytes <= lru.cap);
    assert!(lru.get(key(1)).is_none() && lru.get(key(3)).is_some() && lru.get(key(0)).is_some());
    assert_eq!(Lru::default().cap, RAM_BYTES);
}

/// The stored size of a 1080p pair's flow (the disk entry after byte shuffle + LZ4) on a textured
/// pan and on flat cels with a moving shape (`--ignored`: two CPU estimates at 1080p, ≈ 4 s).
#[test]
#[ignore = "slow: two CPU flow estimates at 1080p"]
fn stored_size_of_a_1080p_pair() {
    let _t = turn();
    let dir = std::env::temp_dir().join(format!("ec-flow-size-{}", std::process::id()));
    let store = Arc::new(FileStore::open(&dir, Kind::Flow).unwrap());
    *TEST_DISK.lock().unwrap() = Some(store.clone());
    let (w, h) = (1920u32, 1080u32);
    let pan = |dx: f64| {
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let (u, v) = (x as f64 + 0.5 - dx, y as f64 + 0.5);
                let g = (0.5 + 0.2 * (u * 0.031 + v * 0.017).sin() + 0.15 * (u * 0.013 - v * 0.027).cos() + 0.1 * (u * 0.11).sin()) as f32;
                img.set(x, y, [g, g * 0.8, 1.0 - g, 1.0]);
            }
        }
        img
    };
    let cels = |cx: f64| {
        let mut img = Image::filled(w, h, [0.85, 0.8, 0.7, 1.0]);
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as f64 - cx, y as f64 - 540.0);
                let r = (dx * dx + dy * dy).sqrt();
                if r < 220.0 {
                    img.set(x, y, if r > 212.0 { [0.05, 0.05, 0.08, 1.0] } else { [0.9, 0.45, 0.35, 1.0] });
                }
            }
        }
        img
    };
    for (name, a, b) in [("textured pan", pan(0.0), pan(6.0)), ("flat cels", cels(800.0), cels(840.0))] {
        let field = effectcraft_flow::estimate(&a, &b, &FlowOpts::good()).unwrap();
        let key = pair_key(9, 1, 2, &req(), Backend::Cpu);
        insert(key, PairFlow { field, dissimilarity: 0.0 }, true);
        let bytes = std::fs::metadata(store.path(key)).unwrap().len();
        eprintln!("{name}: {:.2} MB stored (raw {:.1} MB)", bytes as f64 / 1e6, (16 + 11 * (w * h) as usize) as f64 / 1e6);
        store.remove(key);
    }
    *TEST_DISK.lock().unwrap() = None;
    let _ = std::fs::remove_dir_all(&dir);
}

/// Tracking Prep is part of a Good pair's key (None: the key it always had, so
/// existing cache entries stay valid); an estimator that only runs `FlowOpts::good()` (the GPU's
/// in earlier versions) computes a prepped field on the CPU and keys it so; Best's key moves with its
/// Good input's prep.
#[test]
fn tracking_prep_moves_the_key() {
    use effectcraft_flow::Prep;
    struct Gpu;
    impl Estimator for Gpu {
        fn backend(&self) -> Backend {
            Backend::Gpu
        }
        fn good(&self, _: &Image, _: &Image) -> Option<(FlowField, Backend)> {
            Some((FlowField::zero(4, 4), Backend::Gpu))
        }
    }
    let size = Some((1920, 1080));
    assert_eq!(FlowReq::prepped(Quality::Good, Prep::None, size), FlowReq::new(Quality::Good, size));
    let keys: Vec<Key> =
        [Prep::None, Prep::Edge, Prep::Lines].iter().map(|p| pair_key(7, 1, 2, &FlowReq::prepped(Quality::Good, *p, size), Backend::Cpu)).collect();
    assert!(keys[0] != keys[1] && keys[1] != keys[2] && keys[0] != keys[2], "each choice moves the key");
    assert_eq!(FlowReq::prepped(Quality::Draft, Prep::Lines, size), FlowReq::new(Quality::Draft, size), "Draft has no structure image");
    assert_eq!(backend_for_prep(&Gpu, Quality::Good, Prep::None), Backend::Gpu);
    assert_eq!(backend_for_prep(&Gpu, Quality::Good, Prep::Lines), Backend::Cpu);
    assert_eq!(backend_for_prep(&Gpu, Quality::Good, Prep::Edge), Backend::Cpu);
    assert_eq!(fused_req_prep(3, Backend::Gpu, Prep::None, size), fused_req(3, Backend::Gpu, size));
    assert_ne!(fused_req_prep(3, Backend::Cpu, Prep::Lines, size), fused_req(3, Backend::Cpu, size));
    // The default good_with: the estimator's own Good field for no prep, the CPU's otherwise.
    let a = Image::filled(16, 16, [0.5, 0.5, 0.5, 1.0]);
    assert_eq!(Gpu.good_with(&a, &a, &FlowOpts::good(), None).map(|f| f.1), Some(Backend::Gpu));
    assert_eq!(Gpu.good_with(&a, &a, &FlowOpts::prepped(Prep::Lines), None).map(|f| f.1), Some(Backend::Cpu));
    assert_eq!(Gpu.seed_with(&a, &a, &FlowOpts::prepped(Prep::Lines)).map(|s| s.structure), Some(effectcraft_flow::StructureOpts::prepped(Prep::Lines)));
}

#[test]
fn the_ram_tier_demotes_to_packed_and_unpacks_on_hit() {
    let _t = turn();
    let prev_cap = ram_bytes();
    // 1000-px field: ~26_064 B unpacked, ~11_064 B packed.
    // A 60_000 B total cap allows ~20_000 B hot (1 unpacked) + 3 packed (~33_192 B), totaling ~59 KB <= 60 KB,
    // which fits 4 pairs in RAM (1 hot + 3 packed) instead of only 2 unpacked!
    set_ram_bytes(60_000);
    let make_pair = |a: u64| PairId { source: 78, a, b: a + 1, disk: false };
    let r = req();
    let c0 = computed();
    for a in 0..4u64 {
        let p = make_pair(a);
        let got = get_or_compute(&p, &r, Backend::Cpu, || Some((PairFlow { field: field(50, 20, a as u32 + 1), dissimilarity: 0.25 }, Backend::Cpu)));
        assert!(got.is_some());
    }
    assert_eq!(computed() - c0, 4);
    // Re-fetching the oldest pair (which was demoted from hot into packed) must hit RAM and NOT recompute!
    for a in 0..4u64 {
        let p = make_pair(a);
        let hit = get_or_compute(&p, &r, Backend::Cpu, || panic!("pair {a} should still be warm in packed RAM tier"));
        assert!(hit.is_some());
    }
    assert_eq!(computed() - c0, 4);
    {
        let r_guard = ram().lock().unwrap_or_else(PoisonError::into_inner);
        assert!(r_guard.hot.bytes + r_guard.packed.bytes <= r_guard.cap);
    }
    set_ram_bytes(prev_cap);
    purge();
}
