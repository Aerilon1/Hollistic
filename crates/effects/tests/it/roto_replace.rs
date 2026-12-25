//! `roto::replace_through` (a mask made again replaces the kept one): two
//! replaces of one key (an export's pre-stage and the editor's Propagate run the same passes) leave
//! the memory cache and the second-level store holding the same segmentation.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use effectcraft_effects::roto::{self, FrameSeg, SegStore};

/// A second-level store whose first `forget_segs` of `hold` waits until the test lets it go: the
/// replace holding it has swapped the memory copy and not yet touched the store.
#[derive(Default)]
struct Held {
    segs: Mutex<HashMap<u64, FrameSeg>>,
    hold: Mutex<Option<u64>>,
    /// (inside the held forget, let go)
    state: Mutex<(bool, bool)>,
    cv: Condvar,
}

impl SegStore for Held {
    fn get_seg(&self, key: u64, _: f64) -> Option<FrameSeg> {
        self.segs.lock().unwrap().get(&key).cloned()
    }
    fn put_seg(&self, key: u64, _: f64, seg: &FrameSeg) {
        self.segs.lock().unwrap().insert(key, seg.clone());
    }
    fn forget_segs(&self, keys: &[u64], _: f64) {
        let held = { self.hold.lock().unwrap().take_if(|k| keys.contains(k)).is_some() };
        if held {
            let mut s = self.state.lock().unwrap();
            s.0 = true;
            self.cv.notify_all();
            while !s.1 {
                let (g, t) = self.cv.wait_timeout(s, Duration::from_secs(30)).unwrap();
                s = g;
                if t.timed_out() {
                    break;
                }
            }
        }
        let mut m = self.segs.lock().unwrap();
        keys.iter().for_each(|k| {
            m.remove(k);
        });
    }
}

fn seg(v: u8) -> Arc<FrameSeg> {
    Arc::new(FrameSeg { w: 2, h: 1, matte: vec![v; 2], refine: vec![0; 2], ..Default::default() })
}

#[test]
fn two_replaces_of_one_key_leave_memory_and_the_store_alike() {
    let key = 0x2962_4e91_ace0_0001;
    let held = Arc::new(Held::default());
    let store: Arc<dyn SegStore> = held.clone();
    roto::set_seg_store(Some(Arc::downgrade(&store)));
    roto::replace_through(key, 1.0, seg(1));
    *held.hold.lock().unwrap() = Some(key);

    // A: swaps the memory copy, then waits inside the store.
    let a = std::thread::spawn(move || roto::replace_through(key, 1.0, seg(2)));
    {
        let mut s = held.state.lock().unwrap();
        while !s.0 {
            let (g, t) = held.cv.wait_timeout(s, Duration::from_secs(30)).unwrap();
            assert!(!t.timed_out(), "A reached the store");
            s = g;
        }
    }
    // B: the same key meanwhile (it either waits for A or runs through).
    let (tx, rx) = mpsc::channel();
    let b = std::thread::spawn(move || {
        roto::replace_through(key, 1.0, seg(3));
        let _ = tx.send(());
    });
    let _ = rx.recv_timeout(Duration::from_millis(300));
    {
        let mut s = held.state.lock().unwrap();
        s.1 = true;
        held.cv.notify_all();
    }
    a.join().unwrap();
    b.join().unwrap();

    let memory = roto::cached(key, 1.0).expect("in memory").matte.clone();
    let stored = held.get_seg(key, 1.0).expect("in the store").matte;
    roto::set_seg_store(None);
    drop(store);
    roto::forget([key]);
    assert_eq!(memory, stored, "the viewer's mask now is the one a restart reads");
}
