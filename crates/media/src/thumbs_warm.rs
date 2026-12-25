//! Two ways into [`MediaPool`] beside playback's:
//!
//! - [`MediaPool::thumbnail_at`]: filmstrip frames, decoded as small as they can be (the fork's
//!   exact reduced decode, never upstream's per-size frames) through a decoder of their own, and
//!   handed only to the caller: the playback frame cache, its read-ahead, its sequential-playback
//!   detection and its decoder cursors stay as they were.
//! - [`MediaPool::warm`]: playback is about to cut to a clip whose file isn't open: open it, read
//!   its index and decode the frame the cut shows, on a plain thread, so the cut doesn't wait.

use std::cell::Cell;

use super::*;

thread_local! {
    /// This thread is decoding a thumbnail ([`ThumbDecode`]).
    static THUMB: Cell<bool> = const { Cell::new(false) };
}

/// While alive, the movie decodes of this thread go through the file's thumbnail decoder
/// ([`thumb_cursor`]) instead of its playback cursors.
struct ThumbDecode;

impl ThumbDecode {
    fn enter() -> Self {
        THUMB.with(|t| t.set(true));
        ThumbDecode
    }
}

impl Drop for ThumbDecode {
    fn drop(&mut self) {
        THUMB.with(|t| t.set(false));
    }
}

/// The source key of movie `path`'s thumbnail decoder while this thread decodes a thumbnail
/// (see [`Inner::video_source`]). It is a decoder cursor like the others: it counts as an open
/// movie ([`MAX_OPEN_MOVIES`]), closes when idle and goes with [`MediaPool::forget`].
pub(super) fn thumb_cursor(path: &str) -> Option<Arc<str>> {
    THUMB.with(Cell::get).then(|| cursor_key(path, "thumb").into())
}

/// Warm-ups running at once (more are skipped, not queued: the next repaint asks again).
pub(super) const MAX_WARMING: usize = 2;

/// What [`MediaPool::start_warm`] did.
pub(super) enum Warm {
    /// A warm-up thread started (its handle, for tests).
    Started(std::thread::JoinHandle<()>),
    /// Nothing to do: not a movie, missing, already open, opening or warming.
    Skipped,
    /// At a limit ([`MAX_WARMING`] warm-ups, [`MAX_OPEN_MOVIES`] open movies, every hardware
    /// decode session taken): worth asking again later.
    Busy,
}

/// Removes a finished warm-up from [`Inner::warming`], also when it panics.
struct Warming<'a> {
    inner: &'a Inner,
    path: Arc<str>,
}

impl Drop for Warming<'_> {
    fn drop(&mut self) {
        lock(&self.inner.warming).remove(&self.path);
    }
}

/// The reduced level [`Inner::frame_at`] decodes a movie frame of `footage` at when asked for
/// `level` (0 when its sides don't divide by 2^level).
fn effective_level(footage: &Footage, level: u8) -> u8 {
    let n = 1u32.checked_shl(u32::from(level)).unwrap_or(0);
    if matches!(level, 1 | 2) && n > 0 && footage.width.is_multiple_of(n) && footage.height.is_multiple_of(n) { level } else { 0 }
}

/// Whether every hardware decode session is taken (a movie opened now would decode in software
/// while a playing one waits for a session).
pub(super) fn hardware_sessions_full() -> bool {
    #[cfg(windows)]
    {
        crate::nvdec::enabled() && (crate::nvdec::sessions_full() || crate::mfdec::sessions_full())
    }
    #[cfg(not(windows))]
    {
        false
    }
}

impl MediaPool {
    /// A thumbnail of `footage` at source time `t` fitting in `max_side` × `max_side` (aspect
    /// kept). A movie's frame is decoded at the smallest reduced level still at least `max_side`
    /// large ([`effectcraft_render::thumbnail::level`]; pixel for pixel the resampled full
    /// frame) through the file's thumbnail decoder: no frame-cache insert (a frame already
    /// cached at that level or full size is used), no read-ahead, no in-flight entry, and the
    /// playback cursors and sequential-playback state don't move. Stills, image sequences and
    /// animations take the normal path (each is decoded and cached once).
    pub fn thumbnail_at(&self, footage: &Footage, t: Tick, max_side: u32) -> Result<Arc<Image>> {
        if !footage.has_video {
            return Err(MediaError::Unsupported(format!("{}: no video", footage.path)));
        }
        let mut loc = Inner::locate(footage, t, FloatCurve::Srgb);
        if loc.media_t.is_none() || gif_anim::is_animated(footage) {
            let img = Inner::frame_at(&self.inner, footage, t, false, 0, None, FloatCurve::Srgb)?;
            return Ok(effectcraft_render::thumbnail::fit(img, max_side));
        }
        loc.key.level = effective_level(footage, effectcraft_render::thumbnail::level(footage.width, footage.height, max_side));
        // Not on a rayon worker: while its decode waits on a parallel join the worker
        // can steal another job, whose movie decodes would then go to the thumbnail decoder too
        // (the flag is per thread). The playback path without read-ahead instead.
        if rayon::current_thread_index().is_some() {
            let img = Inner::frame_at(&self.inner, footage, t, false, loc.key.level, None, FloatCurve::Srgb)?;
            return Ok(effectcraft_render::thumbnail::fit(img, max_side));
        }
        let full = Key { level: 0, ..loc.key.clone() };
        // (looked at, not touched: a filmstrip doesn't keep playback's frames from eviction)
        let cached = {
            let c = lock(&self.inner.cache);
            // A compact entry's picture from the hot set, else made here (not kept).
            [&loc.key, &full].into_iter().find_map(|k| c.lru.map.get(k).map(|e| c.lru.hot.peek(k).map_or_else(|| e.img.clone(), super::Cached::Image)))
        };
        let img = match cached {
            Some(e) => e.picture(Vec::new()),
            None => {
                let _thumb = ThumbDecode::enter();
                match self.inner.decode(&loc, footage, false)? {
                    super::Pixels::F32(img) => img,
                    // (a thumbnail's key never asks for 8-bit levels, `Key::q8`)
                    super::Pixels::Q8(_) => return Err(crate::MediaError::Decode(format!("{}: 8-bit frame for a thumbnail", footage.path))),
                }
            }
        };
        Ok(effectcraft_render::thumbnail::fit(img, max_side))
    }

    /// Open movie `footage` and decode its frame at source time `t` (at reduced `level`, as
    /// [`MediaPool::frame_reduced`]; float footage as `float` says) into the frame cache, on a
    /// plain thread: playback is about to cut to it. The open goes through the normal path, so
    /// the file counts as an open movie, is marked used on the activity clock and its first
    /// decoder cursor ends up at `t`. Skipped (`None`), never queued: footage that isn't a movie,
    /// a file already open (its decoders serve the clips playing it; moving one would make them
    /// seek) or opening, [`MAX_WARMING`] warm-ups running, [`MAX_OPEN_MOVIES`] movies open, or
    /// every hardware decode session taken. Errors are logged at debug. Returns at once; the
    /// handle is for tests.
    pub fn warm(&self, footage: &Footage, t: Tick, level: u8, float: FloatCurve) -> Option<std::thread::JoinHandle<()>> {
        match self.start_warm(footage, t, level, float) {
            Warm::Started(h) => Some(h),
            Warm::Skipped | Warm::Busy => None,
        }
    }

    /// [`MediaPool::warm`], telling a skip for good from one at a limit (the
    /// playing preview asks again for a clip skipped at a limit).
    pub(super) fn start_warm(&self, footage: &Footage, t: Tick, level: u8, float: FloatCurve) -> Warm {
        if cfg!(target_arch = "wasm32") || footage.missing || !footage.has_video || footage.kind != FootageKind::Video || gif_anim::is_animated(footage) {
            return Warm::Skipped;
        }
        let i = &self.inner;
        let mut loc = Inner::locate(footage, t, float);
        if loc.media_t.is_none() {
            return Warm::Skipped;
        }
        loc.key.level = effective_level(footage, level);
        let path = loc.key.path.clone();
        if lock(&i.sources).contains_key(&path) {
            return Warm::Skipped;
        }
        if lock(&i.movies).last.len() >= MAX_OPEN_MOVIES || hardware_sessions_full() {
            return Warm::Busy;
        }
        {
            let mut w = lock(&i.warming);
            if w.contains(&path) {
                return Warm::Skipped;
            }
            if w.len() >= MAX_WARMING {
                return Warm::Busy;
            }
            w.insert(path.clone());
        }
        let (me, f, p) = (i.clone(), footage.clone(), path.clone());
        let spawned = std::thread::Builder::new().name("ec-media-warm".into()).spawn(move || {
            let _done = Warming { inner: &me, path: p };
            // A frame still cached from before the file closed: decode it anyway (not cached
            // again), so the decoder is positioned for the frames after it.
            let cached = lock(&me.cache).lru.map.contains_key(&loc.key);
            let warmed = if cached { me.decode(&loc, &f, false).map(drop) } else { Inner::frame_at(&me, &f, t, false, loc.key.level, None, float).map(drop) };
            if let Err(e) = warmed {
                log::debug!("media: warming {} at {:?}: {e}", f.path, t);
            }
        });
        match spawned {
            Ok(h) => Warm::Started(h),
            Err(e) => {
                lock(&i.warming).remove(&path);
                log::debug!("media: cannot start warming {}: {e}", footage.path);
                Warm::Skipped
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use super::*;

    /// A 2 s H.264 movie of `w` × `h` (ffmpeg, once, into `target/fixtures/media`; written to a
    /// temp name and renamed so concurrent tests never see a partial file). `None` without ffmpeg.
    fn movie(w: u32, h: u32) -> Option<PathBuf> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/fixtures/media");
        let out = dir.join(format!("pool_0710_{w}x{h}.mp4"));
        if out.exists() {
            return Some(out);
        }
        if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
            eprintln!("ffmpeg not found: skipping");
            return None;
        }
        std::fs::create_dir_all(&dir).unwrap();
        let tmp = dir.join(format!("pool_0710_tmp_{}_{:?}.mp4", std::process::id(), std::thread::current().id()).replace(['(', ')'], ""));
        let st = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", &format!("testsrc2=size={w}x{h}:rate=30:duration=2")])
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "30", "-an"])
            .arg(&tmp)
            .status()
            .unwrap();
        assert!(st.success(), "ffmpeg failed");
        std::fs::rename(&tmp, &out).unwrap();
        Some(out)
    }

    /// `n` copies of `src` in a fresh folder `name` (distinct files for the open-movie limit).
    fn copies(src: &Path, name: &str, n: usize) -> Vec<Footage> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target").join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        (0..n)
            .map(|k| {
                let p = dir.join(format!("m{k}.mp4"));
                std::fs::copy(src, &p).unwrap();
                crate::probe::probe(&p).unwrap()
            })
            .collect()
    }

    fn s(x: f64) -> Tick {
        Tick::from_seconds_f64(x)
    }

    /// The playback cursors' positions of `path`.
    fn cursors_of(pool: &MediaPool, path: &str) -> Vec<Tick> {
        lock(&pool.inner.cursors).get(path).map(|c| c.at.iter().map(|(t, _)| *t).collect()).unwrap_or_default()
    }

    #[test]
    fn thumbnails_leave_the_playback_path_alone() {
        let Some(src) = movie(640, 360) else { return };
        let f = copies(&src, "test-0710-thumbs", 1).remove(0);
        let pool = MediaPool::new();
        // Playback shows a frame: the file's cursor is at 0.5 s and its sequential-playback state
        // remembers the frame.
        pool.frame_at(&f, s(0.5)).unwrap();
        let (before, cursors) = (pool.stats(), cursors_of(&pool, &f.path));
        let last = lock(&pool.inner.cache).last.clone();
        assert_eq!(cursors.len(), 1);
        for k in 0..40 {
            let img = pool.thumbnail_at(&f, s(k as f64 * 0.045), 128).unwrap();
            assert_eq!((img.width, img.height), (128, 72), "thumbnail {k}");
        }
        let after = pool.stats();
        assert_eq!((after.bytes, after.frames), (before.bytes, before.frames), "no frame was cached");
        assert_eq!((after.hits, after.misses, after.prefetched), (before.hits, before.misses, before.prefetched), "nor read ahead");
        assert_eq!(cursors_of(&pool, &f.path), cursors, "the playback cursor didn't move");
        let c = lock(&pool.inner.cache);
        assert_eq!(c.last, last, "nor the sequential-playback state");
        assert!(c.inflight.is_empty());
        drop(c);
        let thumb: Arc<str> = cursor_key(&f.path, "thumb").into();
        assert!(lock(&pool.inner.sources).contains_key(&thumb), "thumbnails decode on their own decoder");
        assert!(lock(&pool.inner.movies).last.contains_key(&thumb), "which counts as an open movie");
        // A reduced level when the sides allow: at 160 the Quarter frame comes back as decoded,
        // pixel for pixel the reduced decode playback makes.
        let t = s(1.0);
        let small = pool.thumbnail_at(&f, t, 160).unwrap();
        assert_eq!((small.width, small.height), (160, 90));
        let reduced = pool.frame_reduced(&f, t, 2).unwrap();
        assert_eq!(small.data, reduced.data);
        // A frame playback cached already is used as it is.
        assert!(Arc::ptr_eq(&pool.thumbnail_at(&f, t, 160).unwrap(), &reduced));
        // Forgetting the file closes the thumbnail decoder too.
        pool.forget(&f.path);
        assert!(!lock(&pool.inner.sources).contains_key(&thumb));
    }

    /// A thumbnail asked for on a rayon worker never sets the thread's thumbnail
    /// flag (a stolen job's decodes would go to the thumbnail decoder): it takes the playback path
    /// without read-ahead, so the sequential-playback state stays and the image is the same.
    #[test]
    fn a_thumbnail_on_a_rayon_worker_skips_the_thumbnail_decoder() {
        let Some(src) = movie(640, 360) else { return };
        let f = copies(&src, "test-2080-thumbs-rayon", 1).remove(0);
        let pool = MediaPool::new();
        let want = pool.thumbnail_at(&f, s(1.0), 160).unwrap();
        pool.forget(&f.path);
        let last = lock(&pool.inner.cache).last.clone();
        let before = pool.stats();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let got = workers.install(|| {
            assert!(rayon::current_thread_index().is_some());
            pool.thumbnail_at(&f, s(1.0), 160).unwrap()
        });
        assert_eq!((got.width, got.height), (want.width, want.height));
        assert_eq!(got.data, want.data, "the same pixels as the thumbnail decoder's");
        let thumb: Arc<str> = cursor_key(&f.path, "thumb").into();
        assert!(!lock(&pool.inner.sources).contains_key(&thumb), "no thumbnail decoder opened");
        assert_eq!(lock(&pool.inner.cache).last, last, "the sequential-playback state stays");
        assert_eq!(pool.stats().prefetched, before.prefetched, "nothing read ahead");
    }

    #[test]
    fn warm_opens_and_caches_the_first_frame() {
        let Some(src) = movie(320, 240) else { return };
        let f = copies(&src, "test-0710-warm", 1).remove(0);
        let pool = MediaPool::new();
        let t = s(1.2);
        pool.warm(&f, t, 1, FloatCurve::Srgb).expect("a warm-up starts").join().unwrap();
        assert_eq!(pool.stats().open_movies, 1, "the file is open");
        assert!(lock(&pool.inner.warming).is_empty());
        assert_eq!(cursors_of(&pool, &f.path), [Inner::locate(&f, t, FloatCurve::Srgb).media_t.unwrap()], "its cursor is at the frame");
        let hits = pool.stats().hits;
        let img = pool.frame_reduced(&f, t, 1).unwrap();
        assert_eq!((img.width, img.height), (160, 120));
        assert_eq!(pool.stats().hits, hits + 1, "the cut's frame is a cache hit");
        // An open file isn't warmed again.
        assert!(pool.warm(&f, s(0.2), 0, FloatCurve::Srgb).is_none());
        // Neither are stills or missing footage.
        assert!(pool.warm(&Footage { kind: FootageKind::Still, ..f.clone() }, t, 0, FloatCurve::Srgb).is_none());
        assert!(pool.warm(&Footage { missing: true, path: "elsewhere.mp4".into(), ..f.clone() }, t, 0, FloatCurve::Srgb).is_none());
    }

    #[test]
    fn warm_respects_the_open_limit() {
        let Some(src) = movie(320, 240) else { return };
        let all = copies(&src, "test-0710-warm-limit", MAX_OPEN_MOVIES + 1);
        let pool = MediaPool::new();
        for f in &all[..MAX_OPEN_MOVIES] {
            pool.frame_at(f, Tick::ZERO).unwrap();
        }
        let before = pool.stats();
        assert_eq!(before.open_movies, MAX_OPEN_MOVIES);
        let ninth = &all[MAX_OPEN_MOVIES];
        assert!(pool.warm(ninth, s(1.0), 0, FloatCurve::Srgb).is_none(), "skipped, not queued");
        assert!(!<MediaPool as effectcraft_render::FootageSource>::warm(&pool, ItemId(0), ninth, s(1.0), 0, FloatCurve::Srgb), "busy: asked again later");
        assert!(<MediaPool as effectcraft_render::FootageSource>::warm(&pool, ItemId(0), &all[0], s(1.0), 0, FloatCurve::Srgb), "open already: done");
        let after = pool.stats();
        assert_eq!((after.opened, after.open_movies), (before.opened, before.open_movies), "nothing opened");
        assert!(!lock(&pool.inner.sources).contains_key(ninth.path.as_str()));
    }

    #[test]
    fn warm_never_blocks() {
        let Some(src) = movie(320, 240) else { return };
        let all = copies(&src, "test-0710-warm-blocks", 3);
        let pool = MediaPool::new();
        // The frame cache is held (as by a slow decode elsewhere): the warm-ups can't finish, the
        // calls must still return at once.
        let held = lock(&pool.inner.cache);
        let t0 = Instant::now();
        let a = pool.warm(&all[0], s(0.5), 0, FloatCurve::Srgb).expect("first");
        let b = pool.warm(&all[1], s(0.5), 0, FloatCurve::Srgb).expect("second");
        let elapsed = t0.elapsed();
        assert!(elapsed < Duration::from_millis(2), "{elapsed:?}");
        assert!(pool.warm(&all[2], s(0.5), 0, FloatCurve::Srgb).is_none(), "at most {MAX_WARMING} at once");
        assert!(pool.warm(&all[0], s(0.6), 0, FloatCurve::Srgb).is_none(), "one per file");
        // Through the trait, the one at the limit says "ask again", the other not.
        let warm = |f: &Footage| <MediaPool as effectcraft_render::FootageSource>::warm(&pool, ItemId(0), f, s(0.5), 0, FloatCurve::Srgb);
        assert!(!warm(&all[2]), "busy: the caller asks again");
        assert!(warm(&all[0]), "warming already: nothing to ask again");
        drop(held);
        a.join().unwrap();
        b.join().unwrap();
        assert!(lock(&pool.inner.warming).is_empty());
        assert_eq!(pool.stats().frames, 2, "both frames were cached once let through");
    }
}
