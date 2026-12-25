//! Waiting for the GPU with a deadline. NVENC's `nvEncLockBitstream` and NVDEC's
//! `cuvidMapVideoFrame` block until the hardware finishes the picture, with no timeout: a stalled
//! GPU hung an export (and the earlier review's gate, 178 min in `av1_8bit_and_10bit`) with no
//! error. NVENC now runs in its asynchronous mode and waits on each picture's completion
//! [`Event`] with a deadline; NVDEC asks `cuvidGetDecodeStatus` and polls ([`until`]). A stall
//! becomes an `NVENC …` / `NVDEC …` error (Automatic then exports in software).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// The longest wait for one picture, in seconds (default [`DEFAULT_SECS`]). Generous on purpose:
/// a 4K AV1 frame takes tens of milliseconds, seconds under a loaded GPU, never this long.
pub const WAIT_ENV: &str = "EFFECTCRAFT_NVCODEC_WAIT_SECS";

/// [`WAIT_ENV`]'s default.
pub const DEFAULT_SECS: u64 = 30;

/// The deadline for one picture: [`WAIT_ENV`] (1 … 3600 s), read once per process.
pub fn limit() -> Duration {
    static LIMIT: OnceLock<Duration> = OnceLock::new();
    *LIMIT.get_or_init(|| parse(std::env::var(WAIT_ENV).ok().as_deref()))
}

fn parse(v: Option<&str>) -> Duration {
    let secs = v.and_then(|s| s.trim().parse::<u64>().ok()).filter(|s| (1..=3600).contains(s)).unwrap_or(DEFAULT_SECS);
    Duration::from_secs(secs)
}

/// One non-blocking look at the hardware.
pub enum Poll<T> {
    Ready(T),
    Busy,
}

/// Call `attempt` until it is ready or `limit` has passed (`Err(())`: still busy at the deadline).
/// The first few milliseconds yield between attempts (a picture is usually done within them),
/// then it sleeps a millisecond at a time.
pub fn until<T, E>(limit: Duration, mut attempt: impl FnMut() -> Result<Poll<T>, E>) -> Result<Result<T, E>, ()> {
    let start = Instant::now();
    loop {
        match attempt() {
            Ok(Poll::Ready(v)) => return Ok(Ok(v)),
            Err(e) => return Ok(Err(e)),
            Ok(Poll::Busy) => {}
        }
        let waited = start.elapsed();
        if waited >= limit {
            return Err(());
        }
        if waited < Duration::from_millis(4) {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// A Win32 auto-reset event (NVENC's asynchronous mode signals one per finished
/// picture), closed when dropped.
pub struct Event(*mut c_void);

// SAFETY: an event handle may be waited on and closed from any thread.
unsafe impl Send for Event {}

/// What a wait on an [`Event`] came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waited {
    Signaled,
    TimedOut,
    Failed,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateEventW(attributes: *mut c_void, manual_reset: i32, initial_state: i32, name: *const u16) -> *mut c_void;
    fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
    fn CloseHandle(handle: *mut c_void) -> i32;
}

impl Event {
    /// A new auto-reset event, not signaled. `None` when Windows can't make one.
    pub fn new() -> Option<Event> {
        // SAFETY: no security attributes, no name: an anonymous auto-reset event.
        let h = unsafe { CreateEventW(std::ptr::null_mut(), 0, 0, std::ptr::null()) };
        (!h.is_null()).then_some(Event(h))
    }

    pub fn handle(&self) -> *mut c_void {
        self.0
    }

    /// Wait at most `limit` for the event (a signaled auto-reset event resets).
    pub fn wait(&self, limit: Duration) -> Waited {
        let ms = u32::try_from(limit.as_millis()).unwrap_or(u32::MAX - 1).min(u32::MAX - 1);
        // SAFETY: a live event handle owned by `self`.
        match unsafe { WaitForSingleObject(self.0, ms) } {
            0 => Waited::Signaled,
            0x102 => Waited::TimedOut,
            _ => Waited::Failed,
        }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: closes the handle `new` created, once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    /// A lock that never finishes gives up at the deadline (not much later); one that finishes
    /// after a few tries returns its value; an error is passed through at once.
    #[test]
    fn a_wait_that_never_finishes_ends_at_the_deadline() {
        let t = Instant::now();
        let mut tries = 0;
        let r: Result<Result<(), ()>, ()> = until(Duration::from_millis(60), || {
            tries += 1;
            Ok(Poll::Busy)
        });
        let took = t.elapsed();
        assert!(r.is_err(), "timed out");
        assert!(took >= Duration::from_millis(60) && took < Duration::from_secs(2), "{took:?}");
        assert!(tries > 5, "it kept asking: {tries}");
        let mut n = 0;
        assert_eq!(
            until(Duration::from_secs(5), || {
                n += 1;
                Ok::<_, ()>(if n < 4 { Poll::Busy } else { Poll::Ready(n) })
            }),
            Ok(Ok(4))
        );
        assert_eq!(until(Duration::from_secs(5), || Err::<Poll<()>, _>("bad")), Ok(Err("bad")));
    }

    /// An event nobody signals times out at the deadline; a signaled one is seen once (auto-reset).
    #[test]
    fn an_event_that_is_never_signaled_times_out() {
        let e = Event::new().unwrap();
        let t = Instant::now();
        assert_eq!(e.wait(Duration::from_millis(80)), Waited::TimedOut);
        let took = t.elapsed();
        assert!(took >= Duration::from_millis(70) && took < Duration::from_secs(2), "{took:?}");
        // SAFETY: a live event handle.
        assert_ne!(unsafe { SetEvent(e.handle()) }, 0);
        assert_eq!(e.wait(Duration::ZERO), Waited::Signaled);
        assert_eq!(e.wait(Duration::ZERO), Waited::TimedOut, "auto-reset");
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetEvent(handle: *mut c_void) -> i32;
    }

    #[test]
    fn the_limit_defaults_to_thirty_seconds() {
        assert_eq!(parse(None), Duration::from_secs(30));
        assert_eq!(parse(Some(" 5 ")), Duration::from_secs(5));
        assert_eq!(parse(Some("0")), Duration::from_secs(30));
        assert_eq!(parse(Some("x")), Duration::from_secs(30));
        assert_eq!(parse(Some("99999")), Duration::from_secs(30));
    }
}
