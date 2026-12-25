//! top-level comp canvases recycled per thread. `Renderer::comp_frame_cpu` takes
//! its zero-filled canvas from [`canvas`]; a caller done with a frame (the viewer's render job,
//! once it has made the display image) hands it back with [`recycle`]. Each thread keeps at most
//! one canvas, and all threads together at most [`BUDGET`] bytes, so idle workers don't hold much
//! memory. A recycled canvas is cleared to the same zero pixels a new one has.
//!
//! An export hands its frames back from its frame workers, while the next frame
//! renders on whichever export-pool thread is free: those go to a shared list ([`recycle_shared`],
//! inside the same [`BUDGET`]) that [`canvas`] reads after its own slot, until the export ends
//! ([`release_shared`]).

use std::cell::{Cell, RefCell};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

/// Bytes of recycled canvases kept across all threads.
pub const BUDGET: usize = 512 << 20;

/// Bytes currently kept (every thread's slot and the shared list).
static HELD: AtomicUsize = AtomicUsize::new(0);

/// Canvases handed back by [`recycle_shared`] (any thread takes them).
static SHARED: Mutex<Vec<Vec<Px>>> = Mutex::new(Vec::new());

/// (pixels, canvases allocated new) for every size so far, all threads (tests).
static FRESH_ALL: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A shared canvas of `n` pixels, if one is kept.
fn take_shared(n: usize) -> Option<Vec<Px>> {
    let mut list = lock(&SHARED);
    let i = list.iter().position(|v| v.len() == n)?;
    let v = list.swap_remove(i);
    HELD.fetch_sub(bytes(&v), Ordering::Relaxed);
    Some(v)
}

/// A thread's kept canvas pixels; gives its bytes back to [`HELD`] when the thread ends.
#[derive(Default)]
struct Slot(Option<Vec<Px>>);

impl Slot {
    fn take(&mut self) -> Option<Vec<Px>> {
        let v = self.0.take()?;
        HELD.fetch_sub(bytes(&v), Ordering::Relaxed);
        Some(v)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.take();
    }
}

thread_local! {
    static SLOT: RefCell<Slot> = RefCell::default();
    /// Canvases this thread allocated new (tests).
    static FRESH: Cell<u64> = const { Cell::new(0) };
}

fn bytes(v: &Vec<Px>) -> usize {
    v.capacity() * std::mem::size_of::<Px>()
}

/// A transparent `w` × `h` canvas: this thread's recycled one when it has that many pixels
/// (cleared), else a new one.
pub fn canvas(w: u32, h: u32) -> Image {
    let n = w as usize * h as usize;
    let kept = SLOT.try_with(|s| s.try_borrow_mut().ok().and_then(|mut s| s.take())).ok().flatten();
    // Else one of that size from the shared list.
    match kept.filter(|d| d.len() == n).or_else(|| take_shared(n)) {
        Some(mut data) => {
            data.par_iter_mut().for_each(|p| *p = [0.0; 4]);
            Image { width: w, height: h, data }
        }
        None => {
            let _ = FRESH.try_with(|f| f.set(f.get() + 1));
            let mut all = lock(&FRESH_ALL);
            match all.iter_mut().find(|(m, _)| *m == n) {
                Some((_, c)) => *c += 1,
                None => all.push((n, 1)),
            }
            drop(all);
            Image::new(w, h)
        }
    }
}

/// Keep `img`'s pixels for this thread's next [`canvas`] (dropped when the thread already keeps
/// one or the budget is used up).
pub fn recycle(img: Image) {
    let data = img.data;
    let b = bytes(&data);
    if data.is_empty() || HELD.fetch_add(b, Ordering::Relaxed) + b > BUDGET {
        HELD.fetch_sub(b, Ordering::Relaxed);
        return;
    }
    let kept = SLOT.try_with(|s| match s.try_borrow_mut() {
        Ok(mut s) if s.0.is_none() => {
            s.0 = Some(data);
            true
        }
        _ => false,
    });
    if !matches!(kept, Ok(true)) {
        HELD.fetch_sub(b, Ordering::Relaxed);
    }
}

/// Keep `img`'s pixels for any thread's next [`canvas`] of its size (dropped
/// when the budget is used up). For frames finished on another thread than the next render's
/// (an export's frame workers); [`release_shared`] lets them go.
pub fn recycle_shared(img: Image) {
    let data = img.data;
    let b = bytes(&data);
    if data.is_empty() || HELD.fetch_add(b, Ordering::Relaxed) + b > BUDGET {
        HELD.fetch_sub(b, Ordering::Relaxed);
        return;
    }
    lock(&SHARED).push(data);
}

/// The storage of a canvas [`recycle_shared`] kept, for `n` pixels the caller
/// writes in full (a GPU export frame's readback): empty, with room for `n`, not cleared.
pub fn spare(n: usize) -> Option<Vec<Px>> {
    let mut v = take_shared(n)?;
    v.clear();
    Some(v)
}

/// Exports streaming now (see [`SharedHold`]).
static STREAMING: AtomicUsize = AtomicUsize::new(0);

/// Held by every export for as long as it streams frames through
/// [`recycle_shared`]. [`release_shared`] ran at each export's end, so an export that ended
/// (another Output Module, another job) dropped the canvases a still-running export was about to
/// reuse and that one allocated its canvases again (11 for 3 workers in a loaded test run). The
/// kept canvases are now released when the last holder is dropped.
pub struct SharedHold(());

impl SharedHold {
    pub fn new() -> SharedHold {
        STREAMING.fetch_add(1, Ordering::AcqRel);
        SharedHold(())
    }
}

impl Default for SharedHold {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SharedHold {
    fn drop(&mut self) {
        if STREAMING.fetch_sub(1, Ordering::AcqRel) == 1 {
            release_shared();
        }
    }
}

/// Drop every canvas [`recycle_shared`] kept (an export's end: its frames' size
/// may never render again).
pub fn release_shared() {
    let list = std::mem::take(&mut *lock(&SHARED));
    let b: usize = list.iter().map(bytes).sum();
    HELD.fetch_sub(b, Ordering::Relaxed);
}

/// Canvases this thread allocated new so far (tests).
#[doc(hidden)]
pub fn fresh() -> u64 {
    FRESH.try_with(Cell::get).unwrap_or(0)
}

/// Canvases of `w` × `h` allocated new so far on every thread (tests).
#[doc(hidden)]
pub fn fresh_of(w: u32, h: u32) -> u64 {
    let n = w as usize * h as usize;
    lock(&FRESH_ALL).iter().find(|(m, _)| *m == n).map_or(0, |(_, c)| *c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shared list is process-wide: the tests that keep canvases in it take turns.
    static SHARED_TURN: Mutex<()> = Mutex::new(());

    #[test]
    fn a_recycled_canvas_is_reused_and_cleared() {
        let before = fresh();
        let mut a = canvas(7, 5);
        assert_eq!(fresh(), before + 1);
        a.data.iter_mut().for_each(|p| *p = [0.5, 0.25, 1.0, 1.0]);
        recycle(a);
        let b = canvas(7, 5);
        assert_eq!(fresh(), before + 1, "the kept canvas is reused");
        assert!(b == Image::new(7, 5), "cleared to a new canvas's pixels");
        recycle(b);
        // Another size: a new canvas (the kept one goes).
        let c = canvas(8, 5);
        assert_eq!(fresh(), before + 2);
        assert!(c == Image::new(8, 5));
    }

    /// A canvas handed back on one thread serves a render on another.
    #[test]
    fn a_shared_canvas_serves_another_thread_until_released() {
        let _turn = lock(&SHARED_TURN);
        let (w, h) = (13, 11);
        let mut a = canvas(w, h);
        a.data.iter_mut().for_each(|p| *p = [1.0; 4]);
        std::thread::spawn(move || recycle_shared(a)).join().expect("recycle thread");
        let b = std::thread::spawn(move || canvas(w, h)).join().expect("canvas thread");
        assert_eq!(fresh_of(w, h), 1, "the shared canvas was reused");
        assert!(b == Image::new(w, h), "cleared to a new canvas's pixels");
        recycle_shared(b);
        release_shared();
        let _c = std::thread::spawn(move || canvas(w, h)).join().expect("canvas thread");
        assert_eq!(fresh_of(w, h), 2, "released canvases are gone");
        // A GPU readback takes a kept canvas's storage, empty with room for its pixels.
        let n = (w * h) as usize;
        recycle_shared(Image::new(w, h));
        let s = spare(n).expect("a kept canvas");
        assert!(s.is_empty() && s.capacity() >= n);
        assert!(spare(n).is_none(), "taken once");
        release_shared();
    }

    /// An export ending while another still streams keeps the canvases; the last
    /// one to end lets them go.
    #[test]
    fn the_shared_canvases_go_when_the_last_export_ends() {
        let _turn = lock(&SHARED_TURN);
        let (w, h) = (17, 9);
        let first = SharedHold::new();
        let second = SharedHold::new();
        recycle_shared(canvas(w, h));
        assert_eq!(fresh_of(w, h), 1);
        drop(first);
        let b = canvas(w, h);
        assert_eq!(fresh_of(w, h), 1, "the other export's end kept the canvas");
        recycle_shared(b);
        drop(second);
        let _c = canvas(w, h);
        assert_eq!(fresh_of(w, h), 2, "the last export's end released it");
    }
}
