//! [`FootageSource::decode_ahead`]: the frames an export's renders are about to ask
//! for, decoded ahead on a plain thread per movie (`ec-media-decode-ahead`), in the order they
//! were asked for, into the pool's frame cache. A render that asks for one finds it there, or
//! waits for it while it is being decoded ([`RENDER_WAIT`] at most) instead of decoding it a
//! second time.
//!
//! - Each request replaces the movie's queue (the planner sends the frames just ahead of the
//!   renders every time); an empty one drops it (the export ended or was cancelled).
//! - A thread starts on its movie's first request and ends after [`IDLE`] with nothing to do.
//!   At most [`MAX_THREADS`] run; a movie that isn't open yet is opened only under
//!   [`MAX_OPEN_MOVIES`] (and while a hardware decode session is free). Past a limit the request
//!   is dropped: the renders decode those frames themselves, as before.
//! - It decodes through the movie's usual decoder cursors ([`MAX_CURSORS`] at most), so the
//!   decoder is positioned for the renders' next frames too; frames already cached or being
//!   decoded are skipped. Errors are left to the render's own read (its decode reports them).
//!
//! Measured first: the movie decoder keeps its decoded pictures (filmcraft's
//! `GopCache`, at least 64 frames) under one lock held across seek and decode, so a frame's
//! decode serialises the cursor's readers; an export's renders spent 25-55 % of their render
//! time inside frame reads.

use std::cell::Cell;
use std::collections::VecDeque;

use super::*;

/// A decode-ahead thread with nothing to do for this long ends.
pub(super) const IDLE: Duration = Duration::from_secs(5);
/// Decode-ahead threads at most (one per movie).
pub(super) const MAX_THREADS: usize = MAX_OPEN_MOVIES;
/// A render waits at most this long for a frame a decode-ahead thread is decoding.
pub(super) const RENDER_WAIT: Duration = Duration::from_secs(2);
/// Decoded-ahead frames remembered for the hit counter (the set is cleared past this).
const DONE_MAX: usize = 256;

thread_local! {
    /// This thread is a decode-ahead thread.
    static SIDE: Cell<bool> = const { Cell::new(false) };
}

/// Whether this thread decodes ahead ([`Inner::frame_at`] skips cached and in-flight frames on
/// it and marks its decodes as [`CacheState::ahead`]).
pub(super) fn on_side_thread() -> bool {
    SIDE.with(Cell::get)
}

/// Note a frame a decode-ahead thread cached (for the hit counter).
pub(super) fn note_done(done: &mut HashSet<Key>, key: Key) {
    if done.len() >= DONE_MAX {
        done.clear();
    }
    done.insert(key);
}

/// One frame to decode ahead.
struct Req {
    footage: Footage,
    t: Tick,
    level: u8,
    size: Option<(u32, u32)>,
    float: FloatCurve,
    /// Hollistic: the frame as 8-bit levels (`frame8`), as an 8 bpc render reads footage
    /// without masks ([`effectcraft_render::AHEAD_LEVELS8`] in the request's level).
    q8: bool,
}

/// The decode-ahead queues by movie path (a path in the map has a running thread) and counters.
#[derive(Default)]
pub(super) struct Ahead {
    queues: Mutex<HashMap<Arc<str>, VecDeque<Req>>>,
    wake: Condvar,
    /// Frames the threads decoded.
    decoded: AtomicU64,
    /// Renders' reads answered by a frame a thread decoded.
    hits: AtomicU64,
}

impl Ahead {
    pub(super) fn hit(&self) {
        self.hits.fetch_add(1, Ordering::Relaxed);
    }

    /// (frames decoded ahead, renders' reads that found one).
    pub(super) fn counters(&self) -> (u64, u64) {
        (self.decoded.load(Ordering::Relaxed), self.hits.load(Ordering::Relaxed))
    }
}

/// Removes a decode-ahead thread's queue when the thread unwinds (an idle thread removes its own,
/// under the lock that new requests take).
struct Running<'a> {
    inner: &'a Inner,
    path: Arc<str>,
    removed: bool,
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        if !self.removed {
            lock(&self.inner.ahead.queues).remove(&self.path);
        }
        SIDE.with(|s| s.set(false));
    }
}

impl MediaPool {
    /// Movies with a decode-ahead thread now (tests and measurements).
    #[doc(hidden)]
    pub fn decode_ahead_threads(&self) -> usize {
        lock(&self.inner.ahead.queues).len()
    }

    /// [`FootageSource::decode_ahead`]: see the module docs. Returns at once.
    pub fn decode_ahead(&self, footage: &Footage, times: &[Tick], level: u8, size: Option<(u32, u32)>, float: FloatCurve) {
        if cfg!(target_arch = "wasm32") || footage.missing || !footage.has_video || footage.kind != FootageKind::Video || gif_anim::is_animated(footage) {
            return;
        }
        let i = &self.inner;
        let Some(first) = times.first() else {
            // Drop what is queued (the thread ends when idle).
            let path: Arc<str> = Inner::locate(footage, Tick::ZERO, float).key.path;
            if let Some(q) = lock(&i.ahead.queues).get_mut(&path) {
                q.clear();
            }
            return;
        };
        let loc = Inner::locate(footage, *first, float);
        if loc.media_t.is_none() {
            return;
        }
        let path = loc.key.path;
        let q8 = level & effectcraft_render::AHEAD_LEVELS8 != 0;
        let level = level & !effectcraft_render::AHEAD_LEVELS8;
        let reqs: VecDeque<Req> = times.iter().map(|t| Req { footage: footage.clone(), t: *t, level, size, float, q8 }).collect();
        let mut queues = lock(&i.ahead.queues);
        if let Some(q) = queues.get_mut(&path) {
            *q = reqs;
            drop(queues);
            i.ahead.wake.notify_all();
            return;
        }
        if queues.len() >= MAX_THREADS {
            return;
        }
        // A movie not open yet opens only under the open-movie limit.
        if !lock(&i.sources).contains_key(&path) && (lock(&i.movies).last.len() >= MAX_OPEN_MOVIES || thumbs_warm::hardware_sessions_full()) {
            return;
        }
        queues.insert(path.clone(), reqs);
        drop(queues);
        let (me, p) = (i.clone(), path.clone());
        let spawned = std::thread::Builder::new().name("ec-media-decode-ahead".into()).spawn(move || Inner::decode_ahead_thread(&me, p));
        if let Err(e) = spawned {
            lock(&i.ahead.queues).remove(&path);
            log::debug!("media: cannot start decoding ahead in {}: {e}", footage.path);
        }
    }
}

impl Inner {
    /// A movie's decode-ahead thread: its queue's frames in order, until [`IDLE`] passes with
    /// none.
    fn decode_ahead_thread(me: &Arc<Inner>, path: Arc<str>) {
        let mut running = Running { inner: me, path: path.clone(), removed: false };
        SIDE.with(|s| s.set(true));
        let mut idle_since = Instant::now();
        let mut q = lock(&me.ahead.queues);
        loop {
            let next = q.get_mut(&path).and_then(VecDeque::pop_front);
            match next {
                Some(r) => {
                    drop(q);
                    match Inner::frame_px(me, &r.footage, r.t, false, r.level, r.size, r.float, r.q8) {
                        Ok(_) => {
                            me.ahead.decoded.fetch_add(1, Ordering::Relaxed);
                        }
                        // cached or being decoded already: nothing to do
                        Err(MediaError::Cancelled) => {}
                        Err(e) => log::debug!("media: decoding {} at {:?} ahead: {e}", r.footage.path, r.t),
                    }
                    idle_since = Instant::now();
                    q = lock(&me.ahead.queues);
                }
                None => {
                    let left = IDLE.saturating_sub(idle_since.elapsed());
                    if left.is_zero() {
                        // (a request from now on starts a new thread)
                        q.remove(&path);
                        running.removed = true;
                        return;
                    }
                    q = me.ahead.wake.wait_timeout(q, left).unwrap_or_else(|e| e.into_inner()).0;
                }
            }
        }
    }
}
