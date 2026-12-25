//! The disk cache's opening scan runs on its writer thread (a full cache on a slow
//! disk no longer holds up the session's setup), and its frame write queue scales with RAM.

use super::*;
use std::sync::PoisonError;

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("effectcraft-disk-cache-3434-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// Empty entry files of `kind` (the scan reads only names and sizes).
fn fake_entries(dir: &Path, kind: Kind, n: u128) {
    for i in 0..n {
        let key = i.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835) | 1;
        let hex = format!("{key:032x}");
        let shard = dir.join(VERSION).join(kind.dir()).join(&hex[..2]);
        let _ = std::fs::create_dir_all(&shard);
        std::fs::write(shard.join(entry_name(key)), b"").unwrap();
    }
}

fn hold() -> std::sync::MutexGuard<'static, ()> {
    SCAN_HOLD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Wait until `dc`'s opening scan has listed its folder (it then waits on
/// the hold): changes made from here on race entries the scan has listed.
fn listed(dc: &DiskCache) {
    let t = std::time::Instant::now();
    while !dc.scan.lock().unwrap().as_ref().is_some_and(|s| s.listed) {
        assert!(t.elapsed() < std::time::Duration::from_secs(20), "the scan never listed the folder");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// `open` returns before the scan of 20 000 entries ends, and a frame written before is found
/// meanwhile (read from its file); once the scan ends every entry is indexed.
#[test]
fn open_returns_before_the_scan_ends_and_old_frames_are_found() {
    let dir = tmpdir("open");
    {
        let dc = DiskCache::open(&dir, u64::MAX).unwrap();
        dc.put_frame_now(7, 2, 2, &[9; 16], &ReadFiles::default());
    }
    fake_entries(&dir, Kind::Layer, 20_000);
    let held = hold();
    let dc = DiskCache::open(&dir, u64::MAX).unwrap();
    assert_eq!(dc.stats().entries, 0, "the scan waits on the writer thread");
    assert_eq!(dc.get_frame(7, None).map(|(f, _)| f.rgba), Some(vec![9; 16]), "an old frame is a hit during the scan");
    assert!(dc.get_frame(8, None).is_none(), "an absent one is a miss");
    drop(held);
    dc.flush();
    assert_eq!(dc.stats().entries, 20_001);
    assert!(dc.contains(Kind::Frame, 7));
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Entries written, removed or cleared while the scan runs come out right: a write stays the
/// most recent, a removed segmentation and a cleared cache don't come back from the scan's list.
#[test]
fn changes_during_the_scan_survive_it() {
    use effectcraft_effects::roto::FrameSeg;
    let dir = tmpdir("during");
    let seg = FrameSeg { w: 2, h: 1, matte: vec![1, 0], refine: vec![0; 2], ..Default::default() };
    {
        let dc = DiskCache::open(&dir, u64::MAX).unwrap();
        dc.put_seg(5, 1.0, &seg);
        dc.put_seg(6, 1.0, &seg);
        dc.flush();
    }
    let held = hold();
    let dc = DiskCache::open(&dir, u64::MAX).unwrap();
    listed(&dc); // (the scan has listed 5 and 6)
    dc.put_frame_now(1, 2, 2, &[3; 16], &ReadFiles::default());
    dc.remove_seg(5, 1.0);
    drop(held);
    dc.flush();
    assert!(dc.contains(Kind::Frame, 1), "written during the scan");
    assert!(!dc.contains(Kind::Matte, seg_key(5, 1.0)), "removed during the scan");
    assert_eq!(dc.get_seg(6, 1.0), Some(seg.clone()));
    assert_eq!(dc.stats().entries, 2);
    assert_eq!(dc.index.lock().unwrap().lru_order().last(), Some(&(Kind::Matte, seg_key(6, 1.0))), "the read is the most recent");
    drop(dc);
    let held = hold();
    let dc = DiskCache::open(&dir, u64::MAX).unwrap();
    listed(&dc);
    dc.clear();
    drop(held);
    dc.flush();
    assert_eq!(dc.stats().entries, 0, "a clear during the scan wins");
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A free-space reading taken during the scan applies once the cache's size is known: with the
/// disk exactly at its reserve the cache keeps what it has (it isn't emptied as if it were 0 bytes;
/// It trims to its low mark).
#[test]
fn a_free_space_reading_during_the_scan_keeps_the_cache() {
    let dir = tmpdir("space");
    {
        let dc = DiskCache::open(&dir, 1 << 30).unwrap();
        for k in 0..4u128 {
            dc.put_frame_now(k, 2, 2, &[k as u8; 16], &ReadFiles::default());
        }
    }
    let held = hold();
    let dc = DiskCache::open(&dir, 1 << 30).unwrap();
    // 100 GB disk, 5 GB reserved, exactly 5 GB free.
    dc.set_disk_space(Some((100 << 30, 5 << 30)));
    drop(held);
    dc.flush();
    let st = dc.stats();
    // At its limit (over the 95 % mark) the trimmer takes it to 90 %: one of four.
    assert_eq!((st.entries, st.evictions), (3, 1), "{st:?}");
    assert_eq!(st.limit_bytes, st.bytes / 3 * 4, "{st:?}");
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The frame queue holds at most min(1 GiB, RAM / 16): 16 GB and up keep 1 GiB, 8 GB gets 512 MB.
#[test]
fn the_frame_queue_scales_with_ram() {
    const GIB: u64 = 1 << 30;
    assert_eq!(frame_queue_cap(None), 1 << 30);
    assert_eq!(frame_queue_cap(Some(32 * GIB)), 1 << 30);
    assert_eq!(frame_queue_cap(Some(16 * GIB)), 1 << 30);
    assert_eq!(frame_queue_cap(Some(8 * GIB)), 512 << 20);
    assert_eq!(frame_queue_cap(Some(4 * GIB)), 256 << 20);
    assert_eq!(frame_queue_cap(Some(0)), 1 << 30, "a 0-byte reading is unknown");
}

/// With 8 GB of RAM the queue drops frame writes past 512 MB (the writer held on the index).
#[test]
fn the_queue_drops_frames_past_the_scaled_cap() {
    let dir = tmpdir("cap");
    let dc = DiskCache::open(&dir, u64::MAX).unwrap();
    dc.flush();
    set_system_ram(Some(8 << 30));
    let index = dc.index.lock().unwrap();
    // 64 MB payloads (zeroed: not touched, so not committed).
    let mb64 = 64usize << 20;
    let taken = dc.enqueue(Kind::Frame, 1, vec![0; mb64]);
    // Wait until the writer holds the first one (blocked on the index).
    let t = std::time::Instant::now();
    while dc.queue.0.lock().unwrap().current.is_none() && t.elapsed() < std::time::Duration::from_secs(5) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let queued = (2..=10u128).filter(|k| dc.enqueue(Kind::Frame, *k, vec![0; mb64])).count();
    set_system_ram(None);
    // (only the first one is written)
    if let Ok(mut q) = dc.queue.0.lock() {
        q.frames.clear();
        q.frame_bytes = 0;
        q.pending_frames.retain(|k| *k == 1);
    }
    drop(index);
    assert!(taken);
    assert_eq!(queued, 8, "512 MB of 64 MB frames queued, the ninth dropped");
    dc.flush();
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Read `key`'s segmentation on another thread while `remove` runs between its file read and its
/// index update (`READ_PAUSE`); the read's result.
fn read_while(dc: &Arc<DiskCache>, key: u64, remove: impl FnOnce()) -> Option<effectcraft_effects::roto::FrameSeg> {
    let (read_tx, read_rx) = std::sync::mpsc::channel();
    let (go_tx, go_rx) = std::sync::mpsc::channel();
    *READ_PAUSE.lock().unwrap_or_else(PoisonError::into_inner) = Some((seg_key(key, 1.0), read_tx, go_rx));
    let reader = {
        let dc = dc.clone();
        std::thread::spawn(move || dc.get_seg(key, 1.0))
    };
    let reached = read_rx.recv_timeout(std::time::Duration::from_secs(10));
    *READ_PAUSE.lock().unwrap_or_else(PoisonError::into_inner) = None;
    assert!(reached.is_ok(), "the read never got to the entry's file");
    remove();
    let _ = go_tx.send(());
    reader.join().unwrap()
}

/// An entry removed while a read of it was under way stays out of the index
/// (no entry without a file): after the opening scan as in earlier versions, and during it too.
#[test]
fn an_entry_removed_during_a_read_stays_removed() {
    use effectcraft_effects::roto::FrameSeg;
    let dir = tmpdir("read-remove");
    let seg = FrameSeg { w: 2, h: 1, matte: vec![1, 0], refine: vec![0; 2], ..Default::default() };
    let (after, during) = (0x3434_0001u64, 0x3434_0002u64);
    {
        let dc = DiskCache::open(&dir, u64::MAX).unwrap();
        dc.put_seg(after, 1.0, &seg);
        dc.put_seg(during, 1.0, &seg);
        dc.flush();
        // After the scan: a Remove Background matte dropped while a render reads it.
        assert_eq!(read_while(&dc, after, || dc.remove_seg(after, 1.0)), Some(seg.clone()), "read before the removal");
        assert!(!dc.contains(Kind::Matte, seg_key(after, 1.0)), "the removed entry came back");
    }
    // During the scan.
    let held = hold();
    let dc = DiskCache::open(&dir, u64::MAX).unwrap();
    listed(&dc);
    assert_eq!(read_while(&dc, during, || dc.remove_seg(during, 1.0)), Some(seg.clone()));
    drop(held);
    dc.flush();
    assert!(!dc.contains(Kind::Matte, seg_key(during, 1.0)), "the entry removed during the scan came back");
    assert_eq!(dc.stats().entries, 0, "{:?}", dc.stats());
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A noisy 64 × 64 layer buffer (a few kB on disk, about the same for every seed).
fn layer(seed: u32) -> Buf {
    let mut img = Image::new(64, 64);
    for (i, p) in img.data.iter_mut().enumerate() {
        let v = ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) % 1000) as f32 / 999.0;
        *p = [v, v * 0.5, 1.0 - v, 1.0];
    }
    Buf { img, offset: [0.0, 0.0], scale: 1.0, draw_scale: 1.0 }
}

/// A smaller limit set while the opening scan runs evicts this session's
/// entries (as upstream's `lru_eviction_respects_the_limit` expects): least recently used first,
/// old entries read meanwhile included, and those don't come back from the scan's listing.
/// All of it once the scan has merged (the trimmer runs on the writer thread,
/// after the scan), the listed entries first.
#[test]
fn a_smaller_limit_during_the_scan_evicts_at_once() {
    let dir = tmpdir("limit");
    {
        let dc = DiskCache::open(&dir, u64::MAX).unwrap();
        for k in 100..104u128 {
            dc.put_layer_now(k, &layer(k as u32), &ReadFiles::default());
        }
    }
    let held = hold();
    let dc = DiskCache::open(&dir, u64::MAX).unwrap();
    listed(&dc); // (the scan has listed 100..104)
    assert!(dc.get_layer(100, None).is_some() && dc.get_layer(101, None).is_some(), "old entries read during the scan");
    for k in 0..6u128 {
        dc.put_layer_now(k, &layer(k as u32), &ReadFiles::default());
    }
    assert!(dc.get_layer(0, None).is_some(), "0 is the most recently used");
    // Least recently used first: 100, 101, 1, 2, 3, 4, 5, 0. Room for the last three.
    let size = |k: u128| std::fs::metadata(dc.path(Kind::Layer, k)).unwrap().len();
    let kept = size(4) + size(5) + size(0);
    let limit = kept + kept / 9 + 1;
    assert!(size(3) + kept > limit - limit / 10, "a fourth entry doesn't fit");
    dc.set_max_bytes(limit);
    let st = dc.stats();
    // Nothing yet: the trimmer runs on the writer thread, after the scan.
    assert_eq!((st.entries, st.evictions), (8, 0), "{st:?}");
    drop(held);
    dc.flush();
    let st = dc.stats();
    assert_eq!((st.entries, st.bytes, st.evictions), (3, kept, 7), "the listed 102 and 103 go at the merge: {st:?}");
    assert!([0, 4, 5].iter().all(|k| dc.contains(Kind::Layer, *k)));
    assert!(!dc.contains(Kind::Layer, 100) && !dc.contains(Kind::Layer, 101), "an evicted listed entry came back");
    for k in [100, 101, 102, 103, 1, 2, 3] {
        assert!(!dc.path(Kind::Layer, k).exists(), "{k} evicted");
    }
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A new cache (an empty folder) has nothing to scan: it is ready at open, so a
/// free-space reading applies at once (as upstream's `free_disk_space_caps_the_limit` expects,
/// which raced a held or slow scan of its empty folder).
#[test]
fn a_new_cache_needs_no_scan() {
    let dir = tmpdir("new");
    let held = hold();
    let dc = DiskCache::open(&dir, 1 << 30).unwrap();
    assert!(!dc.scanning(), "nothing to scan");
    dc.put_layer_now(1, &layer(1), &ReadFiles::default());
    let used = dc.stats().bytes;
    // 100 GB disk, 5 GB reserved, 5 GB and twice the cache free (exactly at the
    // reserve the trimmer would take the one entry down to the low mark).
    dc.set_disk_space(Some((100 << 30, (5 << 30) + used)));
    assert_eq!(dc.stats().limit_bytes, 2 * used);
    drop(held);
    dc.flush();
    assert_eq!(dc.stats().entries, 1);
    drop(dc);
    // A folder with entries is scanned.
    let held = hold();
    let dc = DiskCache::open(&dir, 1 << 30).unwrap();
    assert!(dc.scanning());
    drop(held);
    dc.flush();
    assert!(!dc.scanning() && dc.contains(Kind::Layer, 1));
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A clear during the opening scan forgets the queued writes and their
/// bytes, but not a queued drop (File ▸ Reload Footage): the drop still ends, so the file's later
/// entries aren't refused, and layer writes are taken again (the queue isn't left "full").
#[test]
fn a_clear_during_the_scan_keeps_the_queued_drops_and_frees_the_queue() {
    let dir = tmpdir("clear-drop");
    fake_entries(&dir, Kind::Layer, 4); // (an empty folder isn't scanned)
    let held = hold();
    let dc = DiskCache::open(&dir, u64::MAX).unwrap();
    assert!(dc.scanning());
    dc.put_layer(40, &Arc::new(layer(40)), &EntryFiles::default(), dc.drop_generation());
    dc.drop_files(["/footage/a.mov"]);
    assert!(dc.is_dropping());
    dc.clear();
    {
        let q = dc.queue.0.lock().unwrap();
        assert_eq!(q.job_bytes, 0, "the cleared write's bytes went with it");
        assert_eq!(q.jobs.len(), 1, "the drop stays queued");
    }
    drop(held);
    dc.flush();
    assert!(!dc.is_dropping(), "the queued drop ended");
    assert!(!dc.contains(Kind::Layer, 40), "the cleared write isn't written");
    dc.put_layer(41, &Arc::new(layer(41)), &EntryFiles::default(), dc.drop_generation());
    dc.flush();
    assert!(dc.contains(Kind::Layer, 41), "a later layer write is taken");
    drop(dc);
    let _ = std::fs::remove_dir_all(&dir);
}
