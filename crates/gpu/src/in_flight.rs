//! Viewer frames the GPU hasn't finished yet, and a cap on them.
//!
//! Only the frames Auto measures wait for the device, so on a GPU-bound comp the
//! in-order queue filled with the whole look-ahead: a measured frame's time counted all the
//! frames before it, and a frame thread's blocking `poll(Wait)` held wgpu-core's resource lock
//! (`snatchable_lock.read()`) for as long as that backlog took. A surface present
//! (`snatchable_lock.write()`) waits for that lock, and every UI-thread queue call queues behind
//! the present: the UI stalled 0.1-1.8 s while the GPU composited Full frames.
//!
//! Now a frame thread waits, before recording a viewer frame, until fewer than `max` viewer
//! frames are submitted and unfinished ([`crate::Gpu::wait_display_room`]). The waits poll
//! without blocking (`PollType::Poll`), so they never hold that lock for longer than a poll.
//!
//! Two other placements were measured and dropped: a slot reserved *before* recording
//! held the frame's CPU part (decoding included) to `max` threads (seq-4k --gpu fell to 8 fps);
//! a wait *between* recording and submitting held every waiting thread's recorded
//! intermediates (pooled textures are reused only after their submit), and fx-1080 --gpu ran
//! out of video memory. Waiting before recording without a reservation lets a few threads pass
//! at once (the count moves at submit), so the queue can hold a little more than `max`; on a
//! GPU-bound comp the threads pass about one per finished frame.
//!
//! One waiter polls at a time ([`InFlight::poll_once`]), the others sleep until a
//! frame finishes. Right after Cache Before Playback every play thread waited at once (the idle
//! frames were in flight), and each polled every half millisecond: those polls take the queue's
//! lock a submit needs, and the play right after the prefill dropped frames
//! (`prefill_dropped_frames` 0-2 without the cap, 4-16 with it).

use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use web_time::Instant;

/// How long room or a frame is waited for at most. A finished submission's callback that never
/// comes (a lost device) must not hold every later frame back for long.
pub(crate) const WAIT_MAX: Duration = Duration::from_secs(2);

/// One wait between polls (the callbacks wake the waiters earlier).
const NAP: Duration = Duration::from_micros(500);

/// A readback's first sleep between polls ([`InFlight::recv_polling`]).
const READ_NAP_MIN: Duration = Duration::from_micros(50);

/// How long a readback yields between polls before it sleeps: a sleep here is
/// at least about half a millisecond, which a small readback (≈ 0.1 ms with a blocking wait)
/// would pay every time.
const READ_SPIN: Duration = Duration::from_micros(300);

/// When a viewer frame's GPU work (and the work submitted before it) finished:
/// set by its submission's callback ([`InFlight::submitted`]), so a frame thread can time a GPU
/// frame up to the GPU's finish without waiting for it (Adaptive's render times).
/// The callbacks run on the next device poll or submit, so the time is when that observed it.
#[derive(Clone, Debug, Default)]
pub struct FrameDone(Arc<OnceLock<Instant>>);

impl FrameDone {
    /// When the frame's GPU work finished (`None`: not yet).
    pub fn at(&self) -> Option<Instant> {
        self.0.get().copied()
    }

    /// The frame finished at `at` (its submission's callback; a test stands in for the GPU). Only
    /// the first call counts.
    pub fn set(&self, at: Instant) {
        let _ = self.0.set(at);
    }

    fn is_set(&self) -> bool {
        self.0.get().is_some()
    }
}

/// The viewer frames in flight on one device.
#[derive(Debug, Default)]
pub(crate) struct InFlight {
    /// Viewer frames submitted whose work hasn't finished.
    pending: Mutex<usize>,
    done: Condvar,
    /// Held by the waiter polling ([`InFlight::poll_once`]).
    poller: Mutex<()>,
}

impl InFlight {
    /// A viewer frame was just submitted on `queue`: it counts until its work (and all work
    /// submitted before it) finished. The returned flag is set then (with the time).
    pub(crate) fn submitted(self: &Arc<Self>, queue: &wgpu::Queue) -> FrameDone {
        if let Ok(mut p) = self.pending.lock() {
            *p += 1;
        }
        let flag = FrameDone::default();
        let (me, f) = (Arc::downgrade(self), flag.clone());
        queue.on_submitted_work_done(move || {
            f.set(Instant::now());
            if let Some(me) = me.upgrade() {
                me.finished();
            }
        });
        flag
    }

    fn finished(&self) {
        if let Ok(mut p) = self.pending.lock() {
            *p = p.saturating_sub(1);
        }
        self.done.notify_all();
    }

    /// Viewer frames submitted and not finished (diagnostics and tests).
    pub(crate) fn pending(&self) -> usize {
        self.pending.lock().map(|p| *p).unwrap_or_default()
    }

    /// Wait until fewer than `max` frames are in flight, calling `poll` (a non-blocking device
    /// poll, which runs the finished frames' callbacks) between naps; `healthy` false gives up
    /// waiting. Past [`WAIT_MAX`] the count starts again (a callback that never came).
    pub(crate) fn wait_room(&self, max: usize, poll: impl Fn(), healthy: impl Fn() -> bool) {
        let until = Instant::now() + WAIT_MAX;
        loop {
            {
                let Ok(mut p) = self.pending.lock() else { return };
                if *p < max.max(1) || !healthy() {
                    return;
                }
                if Instant::now() >= until {
                    log::warn!("gpu: viewer frames still in flight after {WAIT_MAX:?}; the count starts again");
                    *p = 0;
                    return;
                }
            }
            self.poll_once(&poll);
            self.nap();
        }
    }

    /// Run `poll` unless another waiter is polling (it runs the callbacks for everyone).
    fn poll_once(&self, poll: &impl Fn()) {
        if let Ok(_polling) = self.poller.try_lock() {
            poll();
        }
    }

    /// Wait until `flag` is set ([`InFlight::submitted`]), polling as [`InFlight::wait_room`]
    /// does, at most [`WAIT_MAX`].
    pub(crate) fn wait(&self, flag: &FrameDone, poll: impl Fn(), healthy: impl Fn() -> bool) {
        let until = Instant::now() + WAIT_MAX;
        while !flag.is_set() && Instant::now() < until && healthy() {
            self.poll_once(&poll);
            if flag.is_set() {
                return;
            }
            self.nap();
        }
    }

    /// Wait for a readback's map callback (its result arrives on `rx`) until
    /// `deadline`, polling the device without blocking (`poll`, one waiter at a time as
    /// [`InFlight::wait`] does): yielding for the first [`READ_SPIN`], then between sleeps that
    /// double from [`READ_NAP_MIN`] to [`NAP`].
    /// `healthy` runs every round (a retired context fails at once). `Ok(None)`: the deadline
    /// passed.
    ///
    /// A blocking `poll(Wait)` held wgpu-core's `snatchable_lock.read()` for the whole HAL wait; a
    /// surface present or a resource destroy waiting for the write lock then queued every other
    /// reader behind it, and the UI thread's `write_buffer` / `submit` waited for as long as the
    /// GPU took (100-600 ms while the compositor composited Full 4K: 1930 / 1900 follow-ups).
    pub(crate) fn recv_polling<T>(
        &self,
        rx: &std::sync::mpsc::Receiver<T>,
        deadline: Instant,
        poll: impl Fn() -> Result<(), String>,
        healthy: impl Fn() -> Result<(), String>,
    ) -> Result<Option<T>, String> {
        use std::sync::mpsc::TryRecvError;
        let (spin, mut nap) = (Instant::now() + READ_SPIN, READ_NAP_MIN);
        loop {
            healthy()?;
            if let Ok(_polling) = self.poller.try_lock() {
                poll()?;
            }
            match rx.try_recv() {
                Ok(v) => return Ok(Some(v)),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => return Err("GPU readback completion channel closed".into()),
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            if now < spin {
                std::thread::yield_now();
                continue;
            }
            // `thread::sleep` (a high-resolution timer on Windows), not a timed channel or condvar
            // wait, which round up to the system timer's tick.
            std::thread::sleep(nap.min(deadline - now));
            nap = (nap * 2).min(NAP);
        }
    }

    /// Sleep until a frame finishes or [`NAP`] passes.
    fn nap(&self) {
        if let Ok(p) = self.pending.lock() {
            let _ = self.done.wait_timeout(p, NAP);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wait returns once a frame finished (its callback), at once on a failed device or with
    /// room.
    #[test]
    fn a_finished_frame_makes_room_and_a_failed_device_never_waits() {
        let f = Arc::new(InFlight::default());
        if let Ok(mut p) = f.pending.lock() {
            *p = 2;
        }
        let t0 = Instant::now();
        f.wait_room(2, || {}, || false);
        f.wait_room(3, || {}, || true);
        assert!(t0.elapsed() < Duration::from_millis(100));
        let f2 = f.clone();
        let t = std::thread::spawn(move || f2.wait_room(2, || {}, || true));
        std::thread::sleep(Duration::from_millis(30));
        assert!(!t.is_finished(), "two in flight: waits");
        f.finished();
        assert!(t.join().is_ok());
        assert_eq!(f.pending(), 1);
    }

    /// Many waiters, one poll at a time; all of them go on once a frame finishes.
    #[test]
    fn waiters_poll_one_at_a_time() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let f = Arc::new(InFlight::default());
        if let Ok(mut p) = f.pending.lock() {
            *p = 1;
        }
        let polling = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)));
        let waiters: Vec<_> = (0..8)
            .map(|_| {
                let (f, polling) = (f.clone(), polling.clone());
                std::thread::spawn(move || {
                    let poll = || {
                        let now = polling.0.fetch_add(1, Ordering::SeqCst) + 1;
                        polling.1.fetch_max(now, Ordering::SeqCst);
                        polling.2.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(1));
                        polling.0.fetch_sub(1, Ordering::SeqCst);
                    };
                    f.wait_room(1, poll, || true);
                })
            })
            .collect();
        // Integration 3: the waiters may start late on a loaded machine; finish only once one polled.
        let started = std::time::Instant::now();
        while polling.2.load(Ordering::SeqCst) == 0 && started.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(60));
        f.finished();
        for w in waiters {
            assert!(w.join().is_ok());
        }
        assert!(polling.2.load(Ordering::SeqCst) > 0, "someone polled");
        assert_eq!(polling.1.load(Ordering::SeqCst), 1, "one poll at a time");
    }
}
