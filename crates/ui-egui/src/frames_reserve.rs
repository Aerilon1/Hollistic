//! The playback reserve:
//! while a preview plays, frames render on a second pool with one thread fewer than the
//! frame pool, so one core stays free for the UI thread and the audio feeder.
//!
//! A running-job limit in the queue alone frees no core: a frame's render runs parallel loops on
//! its pool, and an idle thread of that pool steals their work. So the playing frames get a pool
//! of their own ([`play_pool`]), and each pool's threads take jobs only on their side: the frame
//! pool's while stopped (idle caching, Cache Before Playback, exports' previews keep every
//! thread), the play pool's while playing. A turn that lands on the wrong side parks and is
//! handed to the right pool ([`Pools::spawn`] from `Worker::resume_parked`), so the switch takes
//! at most the frame each thread is rendering (a CPU frame can't stop part way).
//!
//! The new side starts no frame until the old side's frames are done
//! ([`Started`]). A frame's parallel loops run on every idle thread of its pool, so one frame
//! left on the frame pool kept all its threads busy while the play pool's threads started theirs:
//! at Play right after Cache Before Playback (the frame pool full of idle-cache frames) twice as
//! many threads as cores rendered, and the UI thread and the audio device lost their cores
//! (`prefill_dropped_frames` up). The frames those threads render can't finish sooner anyway:
//! the CPU is the same.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// Which frame pool this thread belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    /// Not a frame pool's thread (rayon's global pool, the UI thread, a test's thread).
    None,
    /// The frame pool (every preview render thread).
    Full,
    /// The play pool (one thread fewer).
    Play,
}

thread_local! {
    static SIDE: Cell<Side> = const { Cell::new(Side::None) };
}

/// The pool this thread belongs to.
pub(crate) fn side() -> Side {
    SIDE.get()
}

/// Mark this thread as one of `side`'s (the pools' start handlers).
pub(crate) fn mark(side: Side) {
    SIDE.set(side);
}

/// Whether a turn on this thread must not start a job: a frame pool's thread on the other side
/// than `playing` asks for, when the play pool exists (`reserve`). Other threads always may.
pub(crate) fn wrong_side(playing: bool, reserve: bool) -> bool {
    reserve
        && match side() {
            Side::None => false,
            Side::Full => playing,
            Side::Play => !playing,
        }
}

/// The frames rendering that started on each side (`[stopped, playing]`).
#[derive(Debug, Default)]
pub(crate) struct Started([AtomicUsize; 2]);

/// One started frame of a side; it counts until dropped (the end of its turn's job).
pub(crate) struct StartedFrame(Arc<Started>, usize);

impl Drop for StartedFrame {
    fn drop(&mut self) {
        self.0.0[self.1].fetch_sub(1, Ordering::SeqCst);
    }
}

/// The play pool, made at the first Play (`None` inside: no core to spare). Shared,
/// not copied into each worker: a worker made before the first Play (every idle-cache frame's,
/// and the turns its drain hands on) kept "no play pool", so its frame pool threads went on
/// rendering the played frames next to the play pool's.
pub(crate) type PlayPool = Arc<OnceLock<Option<Arc<rayon::ThreadPool>>>>;

/// The frame pool and the play pool.
#[derive(Clone, Default)]
pub(crate) struct Pools {
    pub(crate) full: Option<Arc<rayon::ThreadPool>>,
    pub(crate) play: PlayPool,
    /// Shared by every worker of one `Frames`.
    pub(crate) started: Arc<Started>,
}

impl Pools {
    /// The play pool exists (the frame pool has two threads or more).
    pub(crate) fn reserve(&self) -> bool {
        self.play().is_some()
    }

    fn play(&self) -> Option<&Arc<rayon::ThreadPool>> {
        self.play.get().and_then(Option::as_ref)
    }

    /// A frame starts on `playing`'s side (under the queue's lock, with the check of
    /// [`Pools::other_side_busy`]).
    pub(crate) fn start(&self, playing: bool) -> StartedFrame {
        let side = usize::from(playing);
        self.started.0[side].fetch_add(1, Ordering::SeqCst);
        StartedFrame(self.started.clone(), side)
    }

    /// Frames that started on the other side than `playing` still render.
    pub(crate) fn other_side_busy(&self, playing: bool) -> bool {
        self.started.0[usize::from(!playing)].load(Ordering::SeqCst) > 0
    }

    /// Run `job` on the pool of its side (`playing`: the play pool); rayon's global pool when the
    /// OS refused the threads.
    pub(crate) fn spawn(&self, playing: bool, job: impl FnOnce() + Send + 'static) {
        let pool = if playing { self.play().or(self.full.as_ref()) } else { self.full.as_ref() };
        match pool {
            Some(p) => p.spawn(job),
            None => rayon::spawn(job),
        }
    }

    /// The threads rendering at once on `playing`'s side.
    pub(crate) fn threads(&self, playing: bool) -> usize {
        let pool = if playing { self.play().or(self.full.as_ref()) } else { self.full.as_ref() };
        pool.map_or_else(rayon::current_num_threads, |p| p.current_num_threads())
    }
}

/// The play pool for a frame pool of `threads` (`None` below two: no core to spare).
#[cfg(test)]
pub(crate) fn play_pool(threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    play_pool_reserved(threads, false)
}

/// The threads of the play pool for a frame pool of `threads`: one fewer, or the same
/// number when the frame pool already gave up a whole core (`reserved`, a machine of 12 threads or
/// fewer), so idle caching and playback render on pools of one size.
pub(crate) fn play_threads(threads: usize, reserved: bool) -> usize {
    if reserved { threads } else { threads.saturating_sub(1) }
}

/// [`play_pool`] for a frame pool that may already hold its core back.
pub(crate) fn play_pool_reserved(threads: usize, reserved: bool) -> Option<Arc<rayon::ThreadPool>> {
    if threads < 2 {
        return None;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(play_threads(threads, reserved))
        .thread_name(|i| format!("ec-play-{i}"))
        .start_handler(|_| mark(Side::Play))
        .panic_handler(|_| log::error!("a frame render panicked; that frame was skipped"))
        .build()
        .ok()
        .map(Arc::new)
}

#[cfg(test)]
#[path = "tests_frames_reserve.rs"]
mod tests;
