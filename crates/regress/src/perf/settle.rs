//! The wait between two workloads of one `perf` process.
//!
//! `sim::drain` only waits for `Frames::inflight() == 0`; whatever else a run leaves going after
//! its harness is dropped (the decoder and audio-ring threads, rayon jobs, a freed 4K cache being
//! returned to the OS) loaded the next workload: `audio-dyn` after `seq-4k` read `ui_max_ms`
//! 9.5 → 45.7 against `audio-dyn` alone (2020 writer, `perf --ab`, 5 idle pairs). So the next
//! workload starts once **this process** has used (almost) no CPU for a while, bounded.
//!
//! The process's CPU time is read with `Get-Process` (no `unsafe`, no crate); [`Settle`] is the
//! rule on the readings and [`wait_with`] the loop, both testable without a clock.

use std::time::{Duration, Instant};

/// Time between two readings (a reading itself takes about 0.3 s: a PowerShell start).
const POLL: Duration = Duration::from_millis(250);
/// A stretch counts as quiet when the process used at most this share of one core.
const QUIET_SHARE: f64 = 0.03;
/// Slack on a stretch (s of CPU time): a reading's own jitter.
const SLACK_S: f64 = 0.01;
/// How many quiet stretches in a row end the wait.
const QUIET_STRETCHES: u32 = 3;
/// The longest wait; after it the next workload starts anyway and the run says so.
pub const TIMEOUT: Duration = Duration::from_secs(60);
/// The wait when the CPU time can't be read (no PowerShell): a fixed settle.
const BLIND: Duration = Duration::from_secs(5);

/// The rule: the process is quiet once [`QUIET_STRETCHES`] consecutive stretches between readings
/// used at most [`QUIET_SHARE`] of one core (plus [`SLACK_S`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settle {
    last: Option<(f64, f64)>,
    quiet: u32,
}

impl Settle {
    /// A reading: the wall time (s, any origin) and the process's CPU time (s) at it. Returns
    /// whether the process has now been quiet long enough.
    pub fn reading(&mut self, wall_s: f64, cpu_s: f64) -> bool {
        if let Some((w0, c0)) = self.last {
            let (dw, dc) = (wall_s - w0, cpu_s - c0);
            if dw > 0.0 && dc <= dw * QUIET_SHARE + SLACK_S {
                self.quiet += 1;
            } else {
                self.quiet = 0;
            }
        }
        self.last = Some((wall_s, cpu_s));
        self.quiet >= QUIET_STRETCHES
    }
}

/// How a wait ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ended {
    /// Quiet after `0` s.
    Quiet(f64),
    /// Still busy after the timeout (s).
    TimedOut(f64),
    /// The CPU time can't be read: a fixed wait (s) was made instead.
    Blind(f64),
}

impl Ended {
    /// The line the run's notes get: only when the wait did not end the normal way.
    pub fn note(&self) -> Option<String> {
        match self {
            Ended::Quiet(_) => None,
            Ended::TimedOut(s) => Some(format!("the process still used CPU {s:.0} s after the previous run (settle timed out): this run may be loaded by it")),
            Ended::Blind(s) => Some(format!("the process's CPU time can't be read: waited {s:.0} s instead of until quiet")),
        }
    }
}

/// Waits until `read` (wall s, CPU s; `None`: unreadable) shows a quiet process, at most
/// `timeout`; `sleep` is called between readings.
pub fn wait_with(mut read: impl FnMut() -> Option<(f64, f64)>, mut sleep: impl FnMut(Duration), timeout: Duration, blind: Duration) -> Ended {
    let mut rule = Settle::default();
    let mut first = None;
    loop {
        let Some((wall, cpu)) = read() else {
            sleep(blind);
            return Ended::Blind(blind.as_secs_f64());
        };
        let t0 = *first.get_or_insert(wall);
        if rule.reading(wall, cpu) {
            return Ended::Quiet(wall - t0);
        }
        if wall - t0 >= timeout.as_secs_f64() {
            return Ended::TimedOut(wall - t0);
        }
        sleep(POLL);
    }
}

/// `run` once `wait` (normally [`quiet`]) has ended; the wait's note is
/// `run`'s (it was put on the run before, whose numbers it can't change).
pub fn before<T>(wait: impl FnOnce() -> Ended, run: impl FnOnce() -> T) -> (Option<String>, T) {
    let note = wait().note();
    (note, run())
}

/// This process's CPU time (s): `Get-Process`.
fn own_cpu_s() -> Option<f64> {
    let script = format!("(Get-Process -Id {}).TotalProcessorTime.TotalSeconds.ToString([cultureinfo]::InvariantCulture)", std::process::id());
    let mut c = std::process::Command::new("powershell.exe");
    c.args(["-NoProfile", "-Command", &script]);
    crate::proc::capture(c)?.trim().parse().ok()
}

/// Waits until this process is quiet (see the module), before a workload's run.
pub fn quiet() -> Ended {
    let t0 = Instant::now();
    let ended = wait_with(
        || {
            let cpu = own_cpu_s()?;
            Some((t0.elapsed().as_secs_f64(), cpu))
        },
        std::thread::sleep,
        TIMEOUT,
        BLIND,
    );
    eprintln!("perf: settled: {ended:?}");
    ended
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wait ended while the process still worked (`sim::drain` only looked at the frames in
    /// flight): a busy stretch restarts the count, and only quiet stretches in a row end the wait.
    #[test]
    fn a_busy_stretch_restarts_the_quiet_count() {
        let mut s = Settle::default();
        // (wall, cpu): quiet, quiet, BUSY (a core's worth), then quiet ones.
        let readings = [(0.0, 10.0), (0.5, 10.001), (1.0, 10.002), (1.5, 10.5), (2.0, 10.501), (2.5, 10.502), (3.0, 10.503)];
        let ends: Vec<bool> = readings.iter().map(|(w, c)| s.reading(*w, *c)).collect();
        assert_eq!(ends, [false, false, false, false, false, false, true]);
    }

    /// A thread that never rests keeps the process busy: the wait gives up at the timeout.
    #[test]
    fn a_busy_process_times_out_and_says_so() {
        let mut wall = 0.0;
        let mut cpu = 0.0;
        let ended = wait_with(
            || {
                wall += 0.5;
                cpu += 0.5; // one core busy
                Some((wall, cpu))
            },
            |_| {},
            Duration::from_secs(10),
            Duration::from_secs(1),
        );
        assert!(matches!(ended, Ended::TimedOut(s) if s >= 10.0), "{ended:?}");
        assert!(ended.note().is_some_and(|n| n.contains("timed out")));
    }

    /// A process that was busy and then rests ends the wait with the time it took.
    #[test]
    fn a_process_that_rests_ends_the_wait() {
        let mut wall = 0.0;
        let mut cpu = 0.0;
        let mut n = 0;
        let ended = wait_with(
            || {
                n += 1;
                wall += 0.5;
                if n <= 4 {
                    cpu += 0.5;
                }
                Some((wall, cpu))
            },
            |_| {},
            Duration::from_secs(60),
            Duration::from_secs(1),
        );
        // Readings 1..=4 busy (the first has no stretch before it), 5 to 7 quiet: 3.5 s - 0.5 s.
        assert_eq!(ended, Ended::Quiet(3.0), "{ended:?}");
        assert!(ended.note().is_none());
    }

    /// The wait ran after a run and its "may be loaded" note went on that run, not
    /// on the next one it described: the wait comes first and its note is the run's it preceded.
    #[test]
    fn the_wait_comes_before_the_run_and_its_note_is_that_runs() {
        let order = std::cell::RefCell::new(vec![]);
        let (note, ran) = before(
            || {
                order.borrow_mut().push("wait");
                Ended::TimedOut(60.0)
            },
            || {
                order.borrow_mut().push("run");
                7
            },
        );
        assert_eq!(*order.borrow(), ["wait", "run"]);
        assert_eq!(ran, 7);
        assert!(note.as_deref().is_some_and(|n| n.contains("this run may be loaded")), "{note:?}");
        let (quiet, _) = before(|| Ended::Quiet(2.0), || ());
        assert!(quiet.is_none());
    }

    /// Without a CPU reading the wait is a fixed one, and the note says so.
    #[test]
    fn an_unreadable_process_gets_a_fixed_wait() {
        let mut slept = vec![];
        let ended = wait_with(|| None, |d| slept.push(d), Duration::from_secs(60), Duration::from_secs(5));
        assert_eq!(ended, Ended::Blind(5.0));
        assert_eq!(slept, [Duration::from_secs(5)]);
        assert!(ended.note().is_some_and(|n| n.contains("can't be read")));
    }
}
