//! The frames the frame threads render, counted for `effectcraft-regress perf`
//! (preview playback speed, item 5): how many, and how many repeated a key already rendered
//! since [`start`]. Off until a measurement starts it: the app never keeps the keys.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use super::FrameKey;

static ON: AtomicBool = AtomicBool::new(false);
/// Frames rendered, and the keys seen, since [`start`].
static LOG: Mutex<Log> = Mutex::new(Log { renders: 0, again: 0, seen: None });
/// A measurement keeps at most this many keys (a long run counts on, repeats past it unseen).
const MAX_KEYS: usize = 1 << 20;

/// The counts, apart from the global switch, so a test counts its own
/// frames (the lib's other tests render frames on their own threads meanwhile).
struct Log {
    renders: u64,
    again: u64,
    /// `None` while off.
    seen: Option<HashSet<FrameKey>>,
}

impl Log {
    fn started() -> Log {
        Log { renders: 0, again: 0, seen: Some(HashSet::new()) }
    }

    fn note(&mut self, key: &FrameKey) {
        let Some(seen) = &mut self.seen else { return };
        self.renders += 1;
        let again = if seen.len() < MAX_KEYS { !seen.insert(*key) } else { seen.contains(key) };
        self.again += u64::from(again);
    }

    fn counts(&self) -> (u64, u64) {
        (self.renders, self.again)
    }
}

/// Start counting (again from zero).
pub fn start() {
    let mut l = LOG.lock().unwrap_or_else(PoisonError::into_inner);
    *l = Log::started();
    ON.store(true, Ordering::Relaxed);
}

/// Stop counting: (frames rendered, of them rendered again with a key seen before).
pub fn take() -> (u64, u64) {
    ON.store(false, Ordering::Relaxed);
    let mut l = LOG.lock().unwrap_or_else(PoisonError::into_inner);
    let r = l.counts();
    *l = Log { renders: 0, again: 0, seen: None };
    r
}

/// A frame of `key` finished rendering.
pub(crate) fn note(key: &FrameKey) {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    LOG.lock().unwrap_or_else(PoisonError::into_inner).note(key);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(frame: i64) -> FrameKey {
        FrameKey { revision: 1, content: 2, comp: 3, frame, scale: 1000, view: 0, opts: 0 }
    }

    #[test]
    fn renders_and_repeats_count_only_while_started() {
        let mut off = Log { renders: 0, again: 0, seen: None };
        off.note(&k(1));
        assert_eq!(off.counts(), (0, 0));
        let mut l = Log::started();
        l.note(&k(1));
        l.note(&k(2));
        l.note(&FrameKey { revision: 9, ..k(1) });
        assert_eq!(l.counts(), (3, 1), "a later revision of the same frame is the same frame");
    }

    #[test]
    fn the_switch_is_off_unless_a_measurement_starts_it() {
        // Only this test starts the global count; other tests' frame threads may add to it while on.
        note(&k(1));
        start();
        note(&k(1));
        note(&k(1));
        let (renders, again) = take();
        assert!(renders >= 2 && again >= 1, "{renders} {again}");
        note(&k(1));
        assert_eq!(take(), (0, 0), "nothing counts once taken");
    }
}
