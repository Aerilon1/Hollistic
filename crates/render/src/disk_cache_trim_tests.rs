//! The reserve cap, the water marks, the paced background trimmer, the ceiling
//! over the limit and the protected entries.

use super::*;

const GIB: u64 = 1 << 30;

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("effectcraft-disk-cache-2001-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// The reserve is 5 % of the disk, at least 2 GiB and at most 50 GiB: on a 1.86 TiB disk
/// with 93 GiB free an empty cache may hold 43 GiB (it was 0: the 5 % reserve was 93 GiB).
#[test]
fn reserve_is_capped_at_50_gib() {
    let big = 1905 * GIB; // 1.86 TiB
    assert_eq!(free_space_reserve(big), 50 * GIB);
    assert_eq!(free_space_reserve(100 * GIB), 5 * GIB);
    assert_eq!(free_space_reserve(20 * GIB), 2 * GIB);
    assert_eq!(free_space_reserve(u64::MAX), 50 * GIB);
    let dir = tmpdir("reserve");
    let dc = DiskCache::open(&dir, 100 * GIB).unwrap();
    dc.set_disk_space(Some((big, 93 * GIB)));
    assert_eq!(dc.limit_bytes(), 43 * GIB);
    dc.set_disk_space(Some((100 * GIB, 30 * GIB)));
    assert_eq!(dc.limit_bytes(), 25 * GIB, "a 100 GiB disk keeps 5 GiB");
    dc.set_disk_space(Some((20 * GIB, 10 * GIB)));
    assert_eq!(dc.limit_bytes(), 8 * GIB, "a 20 GiB disk keeps 2 GiB");
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The bytes of one test frame entry (every [`frame`] is the same size).
fn entry_bytes() -> u64 {
    seal_format(Kind::Frame, FORMAT_RGBA8_FILES, &with_files(&EntryFiles::default(), encode_frame(2, 2, &[7; 16]))).len() as u64
}

/// Write test frame `key` (synchronously).
fn frame(dc: &DiskCache, key: u128) {
    dc.put_frame_now(key, 2, 2, &[7; 16], &ReadFiles::default());
}

/// A cache of `n` test frames, keys `0..n` from least to most recently used, at `max` bytes.
fn filled(name: &str, n: u128, max: u64) -> (PathBuf, Arc<DiskCache>) {
    let dir = tmpdir(name);
    let dc = DiskCache::open(&dir, u64::MAX).unwrap();
    for k in 0..n {
        frame(&dc, k);
    }
    dc.set_max_bytes(max);
    (dir, dc)
}

fn done(dir: PathBuf, dc: Arc<DiskCache>) {
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Trimming starts above 95 % of the limit (upstream: above 100 %) and goes down to 90 %.
#[test]
fn trimming_starts_above_95_percent_and_stops_at_90() {
    assert_eq!((trim::high_mark(1000), trim::low_mark(1000)), (950, 900));
    let s = entry_bytes();
    // 94 %: nothing.
    let (dir, dc) = filled("marks-94", 94, 100 * s);
    dc.flush();
    let st = dc.stats();
    assert_eq!((st.entries, st.evictions), (94, 0), "{st:?}");
    assert!(!dc.trimming());
    done(dir, dc);
    // 96 %: down to 90 % at most.
    let (dir, dc) = filled("marks-96", 96, 100 * s);
    dc.flush();
    let st = dc.stats();
    assert!(st.bytes <= 90 * s && st.evictions > 0, "{st:?}");
    assert_eq!(st.entries, 90, "only down to the low mark: {st:?}");
    assert!(!dc.trimming());
    assert!((6..96).all(|k| dc.contains(Kind::Frame, k)) && !dc.contains(Kind::Frame, 5), "least recently used first");
    done(dir, dc);
}

/// One batch takes at most `BATCH_FILES` entries, or stops once it has `BATCH_BYTES`.
#[test]
fn trim_is_paced() {
    let mut ix = DiskIndex::default();
    for k in 0..1000u128 {
        ix.insert(Kind::Frame, k, 1 << 20);
    }
    let mut order = trim::Order::default();
    let none = HashSet::new();
    let (v, finished) = trim::pick(&mut ix, &mut order, 500 << 20, &none);
    assert_eq!((v.len(), finished), (trim::BATCH_FILES, false));
    assert_eq!(v.first(), Some(&(Kind::Frame, 0)), "least recently used first");
    assert_eq!(ix.total(), (1000 - trim::BATCH_FILES as u64) << 20);
    // Large entries: the batch stops at 512 MB.
    let mut ix = DiskIndex::default();
    for k in 0..10u128 {
        ix.insert(Kind::Layer, k, 300 << 20);
    }
    let (v, finished) = trim::pick(&mut ix, &mut trim::Order::default(), 1 << 30, &none);
    assert_eq!((v.len(), finished), (2, false));
    // In the cache: one tick deletes one batch, the writer the rest (paced).
    let (dir, dc) = filled("paced", 200, u64::MAX);
    dc.trim.paused.store(true, Ordering::Release);
    dc.set_max_bytes(1);
    assert!(dc.trimming());
    assert_eq!(dc.stats().evictions, 0, "set_max_bytes only wakes the trimmer");
    dc.trim_tick();
    let st = dc.stats();
    assert_eq!((st.evictions, st.entries), (trim::BATCH_FILES as u64, 200 - trim::BATCH_FILES), "{st:?}");
    dc.trim.paused.store(false, Ordering::Release);
    dc.flush();
    assert_eq!(dc.stats().entries, 0);
    assert!(!dc.trimming());
    done(dir, dc);
}

/// A write over the high mark (and over the limit) returns without deleting anything: the
/// trimmer does that, after it.
#[test]
fn writes_never_wait_for_a_trim() {
    let s = entry_bytes();
    let (dir, dc) = filled("no-wait", 0, 100 * s);
    dc.trim.paused.store(true, Ordering::Release);
    for k in 0..101 {
        frame(&dc, k);
    }
    let st = dc.stats();
    assert_eq!((st.entries, st.evictions), (101, 0), "{st:?}");
    assert!(dc.trimming(), "over the high mark: the trimmer was woken");
    dc.trim.paused.store(false, Ordering::Release);
    dc.flush();
    let st = dc.stats();
    assert!(st.bytes <= 90 * s && st.evictions == 11, "{st:?}");
    done(dir, dc);
}

/// While the trimmer catches up, writes over the limit are kept up to the limit plus one batch,
/// and never into the free-space reserve.
#[test]
fn over_limit_write_is_kept_until_the_ceiling() {
    let s = entry_bytes();
    let (dir, dc) = filled("ceiling", 0, 10 * s);
    dc.trim.paused.store(true, Ordering::Release);
    for k in 0..30 {
        frame(&dc, k);
    }
    let st = dc.stats();
    assert_eq!((st.entries, st.evictions, st.dropped), (30, 0, 0), "kept over the limit: {st:?}");
    // At the ceiling (an entry of one batch's size, recorded only): refused.
    dc.index.lock().unwrap().insert(Kind::Layer, 0xbad, trim::BATCH_BYTES);
    frame(&dc, 30);
    assert!(!dc.contains(Kind::Frame, 30), "past the limit plus one batch");
    assert_eq!(dc.stats().dropped, 1);
    dc.forget(Kind::Layer, 0xbad);
    frame(&dc, 30);
    assert!(dc.contains(Kind::Frame, 30), "under the ceiling again");
    // The disk at its reserve: nothing past it, though under the limit plus one batch.
    let used = dc.stats().bytes;
    dc.set_disk_space(Some((100 * GIB, 5 * GIB)));
    assert_eq!(dc.disk_cap.load(Ordering::Relaxed), used);
    frame(&dc, 31);
    assert!(!dc.contains(Kind::Frame, 31), "never into the free-space reserve");
    dc.trim.paused.store(false, Ordering::Release);
    dc.flush();
    let st = dc.stats();
    assert!(st.bytes <= 9 * s, "down to 90 % of the limit: {st:?}");
    done(dir, dc);
}

/// Protected frames survive an eviction pass while anything else can go; once nothing else is
/// left they go too (least recently used first): the limit wins.
#[test]
fn protected_entries_survive_an_eviction_pass() {
    let s = entry_bytes();
    let (dir, dc) = filled("protected", 100, u64::MAX);
    // The 10 oldest are the ones playback needs next.
    dc.set_protected(0..10);
    assert!(dc.is_protected(3) && !dc.is_protected(10));
    assert_eq!(dc.protected_len(), 10);
    dc.set_max_bytes(50 * s);
    dc.flush();
    assert!((0..10).all(|k| dc.contains(Kind::Frame, k)), "protected frames survive");
    assert!((10..55).all(|k| !dc.contains(Kind::Frame, k)), "the least recently used of the others went");
    assert_eq!(dc.stats().entries, 45);
    // Only protected frames over the limit: they go, least recently used first.
    dc.set_protected(0..100);
    dc.set_max_bytes(5 * s);
    dc.flush();
    let st = dc.stats();
    assert!(st.bytes <= 5 * s - 5 * s / 10, "{st:?}");
    assert!(dc.contains(Kind::Frame, 99) && !dc.contains(Kind::Frame, 0), "the most recent stay");
    // The set is bounded and replaced as a whole.
    dc.set_protected(0..(trim::MAX_PROTECTED as u128 + 10));
    assert_eq!(dc.protected_len(), trim::MAX_PROTECTED);
    dc.set_protected([]);
    assert_eq!(dc.protected_len(), 0);
    done(dir, dc);
    // In the index: a pass skips them, the next takes them only when nothing else is left.
    let mut ix = DiskIndex::default();
    for k in 0..4u128 {
        ix.insert(Kind::Frame, k, 100);
    }
    let p: HashSet<u128> = [0, 1].into_iter().collect();
    let (v, finished) = trim::pick(&mut ix, &mut trim::Order::default(), 150, &p);
    assert_eq!(v, vec![(Kind::Frame, 2), (Kind::Frame, 3), (Kind::Frame, 0)], "the others first, then the protected, oldest first");
    assert!(finished);
}

/// Purge ([`DiskCache::clear`], on the session's thread) waits for the
/// queued writes only, never for a trim: a write landing after it had stopped the trimmer woke it
/// again, and `clear` waited for that whole trim before deleting everything anyway.
#[test]
fn clear_never_waits_for_a_trim() {
    let s = entry_bytes();
    let (dir, dc) = filled("clear", 0, 10 * s);
    dc.trim.paused.store(true, Ordering::Release);
    for k in 0..30 {
        frame(&dc, k);
    }
    assert!(dc.trimming(), "over the high mark");
    // Writes queued behind the index lock land after `clear` has stopped the trimmer.
    let (tx, rx) = std::sync::mpsc::channel();
    {
        let _index = dc.index.lock().unwrap();
        for k in 100..104 {
            assert!(dc.enqueue(Kind::Frame, k, encode_frame(2, 2, &[7; 16])));
        }
        let c = dc.clone();
        std::thread::spawn(move || {
            c.clear();
            let _ = tx.send(());
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let waited = rx.recv_timeout(std::time::Duration::from_secs(5)).is_err();
    // (a `clear` held by the paused trim goes on now)
    dc.trim.paused.store(false, Ordering::Release);
    if waited {
        let _ = rx.recv_timeout(std::time::Duration::from_secs(30));
    }
    assert!(!waited, "clear waited for a trim");
    dc.flush();
    let st = dc.stats();
    assert_eq!(st.entries, 0, "{st:?}");
    assert!(!dc.trimming());
    done(dir, dc);
}
