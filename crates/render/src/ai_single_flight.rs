//! One render at a time processes a footage frame through the AI chain
//! ([`crate::ai::FrameProcessor`]) for a layer cache. Playback proxies render the same frame
//! at the proxy scale beside the exact one, on the other background thread: both missed the
//! cache and both ran the chain (the same key at every scale), so every AI frame ahead went
//! through the GPU twice. The second render now waits for the first, then takes its result from
//! the cache (or processes when the first one cached nothing).

use std::collections::HashMap;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

/// The processed frames being made: (layer cache, key) → the thread making it.
static FLYING: Mutex<Option<HashMap<(usize, u64), ThreadId>>> = Mutex::new(None);
static LANDED: Condvar = Condvar::new();

/// The longest a render waits for another one's processed frame before it processes the frame
/// itself (a stuck worker shouldn't hold every render up).
const LIMIT: Duration = Duration::from_secs(120);

fn flying() -> MutexGuard<'static, Option<HashMap<(usize, u64), ThreadId>>> {
    FLYING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// This thread's claim on a processed frame, given up when dropped.
pub(crate) struct Claim(Option<(usize, u64)>, bool);

impl Claim {
    /// This render waited for another one's frame: only then is
    /// the cache worth a second look (a lookup counts a miss and restarts the miss's clock, which
    /// decides whether the processed frame goes to the disk cache).
    pub(crate) fn waited(&self) -> bool {
        self.1
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        let Some(k) = self.0 else { return };
        if let Some(m) = flying().as_mut() {
            m.remove(&k);
        }
        LANDED.notify_all();
    }
}

/// Claim the processed frame `key` of the layer cache `cache` (its address): waits while another
/// thread makes it (until it's done, this thread's frame job is cancelled or [`LIMIT`]). The
/// caller looks in the cache again after a wait ([`Claim::waited`]), then processes. A thread
/// that already makes a frame doesn't wait: a nested render, or a task rayon gave it while it
/// waits inside that frame's processing (two such threads
/// each waited for the other's frame until [`LIMIT`]).
pub(crate) fn claim(cache: usize, key: u64) -> Claim {
    let (k, me, t0) = ((cache, key), std::thread::current().id(), Instant::now());
    let (mut g, mut waited) = (flying(), false);
    loop {
        let m = g.get_or_insert_with(HashMap::new);
        match m.get(&k) {
            None => {
                m.insert(k, me);
                return Claim(Some(k), waited);
            }
            Some(_) if m.values().any(|t| *t == me) => return Claim(None, waited),
            Some(_) if crate::ai::cancelled() || t0.elapsed() >= LIMIT => return Claim(None, waited),
            Some(_) => {}
        }
        waited = true;
        g = LANDED.wait_timeout(g, Duration::from_millis(10)).unwrap_or_else(PoisonError::into_inner).0;
    }
}
