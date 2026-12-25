//! Provisional viewer frames.
//!
//! A frame job whose ticket is provisional ([`Ticket::is_provisional`]: a draft's flow or Track
//! Layer field missing, a pending depth map, a shot still being found) drew a stand-in. The disk
//! cache never keeps it, but the RAM cache did, as the final frame of its key: the viewer's
//! keys fold neither the flow library's generation nor the layered fields, so the stand-in stayed
//! on screen after the real flow or map existed, until the content changed.
//!
//! Such a frame is still cached (the viewer shows it, playback plays it) but carries a mark: the
//! next request for its key renders it again once the flow or depth library moved (at most every
//! [`MIN_WAIT`]) or its wait is over. A final render clears the mark. The wait doubles each time
//! the frame comes back provisional again ([`FIRST_WAIT`] up to [`MAX_WAIT`]), so a stand-in that
//! stays one (a failed shot scan) doesn't keep the workers busy; while it is asked for, the viewer
//! looks again at least every [`FIRST_WAIT`] (a repaint, no render, unless it is due).
//!
//! [`Ticket::is_provisional`]: effectcraft_engine::render::ai::Ticket::is_provisional

use std::collections::HashMap;
use std::time::Duration;

use super::{Cache, FrameKey, Frames, Worker};

/// The first wait before a provisional frame is drawn again.
pub(super) const FIRST_WAIT: Duration = Duration::from_secs(1);

/// The longest wait between draws of a frame that stays provisional.
pub(super) const MAX_WAIT: Duration = Duration::from_secs(30);

/// The shortest time between draws of a provisional frame when its inputs moved (an analysis
/// storing flow after flow would otherwise draw it again at every one).
pub(super) const MIN_WAIT: Duration = Duration::from_millis(250);

/// What a stand-in waits for: the flow library's generation.
fn inputs() -> u64 {
    use effectcraft_engine::effects::flow_lib;
    flow_lib::generation().wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// One mark: when the frame was drawn, how long it waits, and [`inputs`] then.
#[derive(Clone, Copy)]
struct Mark {
    at: web_time::Instant,
    wait: Duration,
    inputs: u64,
}

/// The cached frames that are provisional.
#[derive(Default)]
pub(super) struct Marks(HashMap<FrameKey, Mark>);

impl Marks {
    /// Frame `k` was drawn and cached, `provisional` or final: its wait before it is drawn again
    /// (`None`: final, kept as any frame).
    pub(super) fn finished(&mut self, k: FrameKey, provisional: bool) -> Option<Duration> {
        if !provisional {
            self.0.remove(&k);
            return None;
        }
        let wait = self.0.get(&k).map_or(FIRST_WAIT, |m| m.wait.saturating_mul(2).clamp(FIRST_WAIT, MAX_WAIT));
        self.0.insert(k, Mark { at: web_time::Instant::now(), wait, inputs: inputs() });
        Some(wait)
    }

    /// For a cached frame `k` that is provisional: `Some(ZERO)` when a request should draw it
    /// again now, else how soon to look again. `None`: not provisional.
    pub(super) fn recheck(&self, k: &FrameKey) -> Option<Duration> {
        self.recheck_at(k, inputs())
    }

    /// [`Marks::recheck`] with the libraries at `now` ([`inputs`]).
    fn recheck_at(&self, k: &FrameKey, now: u64) -> Option<Duration> {
        let m = self.0.get(k)?;
        let since = m.at.elapsed();
        if since >= m.wait || (since >= MIN_WAIT && now != m.inputs) {
            return Some(Duration::ZERO);
        }
        Some((m.wait - since).min(FIRST_WAIT).max(MIN_WAIT.saturating_sub(since)).max(Duration::from_millis(50)))
    }

    /// The cached frame `k` is provisional and due: a request draws it again (tests).
    #[cfg(test)]
    pub(super) fn due(&self, k: &FrameKey) -> bool {
        self.recheck(k) == Some(Duration::ZERO)
    }

    /// The cached frame `k` is provisional (the idle pass doesn't write it
    /// to disk: there it would be a final frame).
    pub(super) fn contains(&self, k: &FrameKey) -> bool {
        self.0.contains_key(k)
    }

    /// Frame `k` left the cache.
    pub(super) fn removed(&mut self, k: &FrameKey) {
        if !self.0.is_empty() {
            self.0.remove(k);
        }
    }

    /// Frame `from` is cached as `to` now (an edit carried it to a new identity): its mark follows.
    pub(super) fn moved(&mut self, from: &FrameKey, to: FrameKey) {
        if let Some(m) = self.0.remove(from) {
            self.0.insert(to, m);
        }
    }

    /// Every frame left the cache.
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    /// Tests: frame `k`'s wait is over now.
    #[cfg(test)]
    pub(super) fn age(&mut self, k: &FrameKey) {
        if let Some(m) = self.0.get_mut(k)
            && let Some(then) = web_time::Instant::now().checked_sub(m.wait)
        {
            m.at = then;
        }
    }

    /// Tests: [`Marks::recheck`] with frame `k` drawn when the libraries were at `then` and are at
    /// `now`.
    #[cfg(test)]
    pub(super) fn recheck_moved(&mut self, k: &FrameKey, then: u64, now: u64) -> Option<Duration> {
        if let Some(m) = self.0.get_mut(k) {
            m.inputs = then;
        }
        self.recheck_at(k, now)
    }

    /// Tests: frame `k` was drawn [`MIN_WAIT`] ago (its wait not over).
    #[cfg(test)]
    pub(super) fn age_min(&mut self, k: &FrameKey) {
        if let Some(m) = self.0.get_mut(k)
            && let Some(then) = web_time::Instant::now().checked_sub(MIN_WAIT)
        {
            m.at = then;
        }
    }
}

impl Frames {
    /// The cached frame `key` stays as it is: final, or provisional and not due yet (then the
    /// viewer comes back when it may be). `false`: provisional and due, a request draws it again.
    /// Kept while a preview plays: the viewer asks for the frame on screen
    /// at every UI frame, and a due one was queued urgently each time, ahead of the frames
    /// playback needs next (a draft over many flow misses drew every frame twice). Drawn again
    /// once the preview stops.
    pub(super) fn provisional_kept(&self, key: &FrameKey) -> bool {
        let recheck = self.cache.lock().ok().and_then(|c| c.provisional.recheck(key));
        match recheck {
            Some(Duration::ZERO) => self.queue.lock().is_ok_and(|q| q.playing),
            Some(after) => {
                if let Some(ctx) = &self.ctx {
                    ctx.request_repaint_after(after);
                }
                true
            }
            None => true,
        }
    }
}

impl Worker {
    /// The frame job of `key` finished into the cache `c`: mark it provisional (drawn with a
    /// stand-in) or final. under the insert's lock, before the job's
    /// release (a request in between saw the old mark, due, and queued the frame once more); the
    /// release wakes the viewer, whose request of a provisional frame schedules its next look
    /// ([`Frames::provisional_kept`]).
    pub(super) fn mark_provisional(c: &mut Cache, key: FrameKey, provisional: bool) {
        // (Not cached: already evicted.)
        if c.map.contains_key(&key) {
            c.provisional.finished(key, provisional);
        }
    }
}
