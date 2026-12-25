//! System RAM for a worker without CUDA (its models live in RAM): the profile's
//! facts ([`crate::profile::DeviceFacts`]) and the preemption memory guard's probe.
//!
//! Dependency-free and without `unsafe`, as upstream's `engine::sysinfo` reads it:
//! `/proc/meminfo` on Linux, PowerShell's `Win32_OperatingSystem` on Windows (about a second, so
//! [`RamWatch`] reads it in the background and the probe answers the last reading). A CUDA worker
//! never reads it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use effectcraft_ml_protocol::Vram;

use crate::memory::Probe;

/// How old a reading may get before the probe starts a new one.
pub const REFRESH: Duration = Duration::from_secs(30);

/// Total and available physical memory (`Vram` shape: `total`, `free` = available), when the
/// system reports them. Blocking (PowerShell on Windows).
pub fn read() -> Option<Vram> {
    read_system().map(|v| emulated(v, &effectcraft_ml_protocol::emulate::Emulation::active()))
}

/// `v` as the emulated machine reports it (`EFFECTCRAFT_EMULATE` with `ram`).
pub fn emulated(v: Vram, e: &effectcraft_ml_protocol::emulate::Emulation) -> Vram {
    let (total, free) = e.ram(v.total, v.free);
    Vram { total, free }
}

fn read_system() -> Option<Vram> {
    #[cfg(target_os = "linux")]
    {
        return parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?);
    }
    #[cfg(target_os = "windows")]
    {
        let mut c = std::process::Command::new("powershell");
        c.args(["-NoProfile", "-Command", "$o=Get-CimInstance Win32_OperatingSystem; \"$($o.TotalVisibleMemorySize) $($o.FreePhysicalMemory)\""]);
        // A console program started from a windowless worker would flash a console window.
        std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000); // CREATE_NO_WINDOW
        let out = c.output().ok()?;
        if !out.status.success() {
            return None;
        }
        return parse_kib_pair(&String::from_utf8_lossy(&out.stdout));
    }
    #[allow(unreachable_code)]
    None
}

/// `"<total KiB> <free KiB>"` (PowerShell's answer).
pub fn parse_kib_pair(text: &str) -> Option<Vram> {
    let mut it = text.split_whitespace().filter_map(|v| v.parse::<u64>().ok());
    let total = it.next()?.saturating_mul(1024);
    let free = it.next()?.saturating_mul(1024);
    (total > 0).then_some(Vram { total, free: free.min(total) })
}

/// `/proc/meminfo` (kB values): `MemTotal`, and `MemAvailable` (else `MemFree`).
pub fn parse_meminfo(text: &str) -> Option<Vram> {
    let field = |name: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.starts_with(name))?;
        line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb.saturating_mul(1024))
    };
    let total = field("MemTotal:")?;
    let free = field("MemAvailable:").or_else(|| field("MemFree:"))?;
    (total > 0).then_some(Vram { total, free: free.min(total) })
}

/// The last RAM reading, refreshed in the background once older than [`REFRESH`].
#[derive(Clone)]
pub struct RamWatch {
    latest: Arc<Mutex<Option<(Instant, Vram)>>>,
    busy: Arc<AtomicBool>,
    reader: Arc<dyn Fn() -> Option<Vram> + Send + Sync>,
}

impl RamWatch {
    /// A watch reading with `reader`, read once now (blocking).
    pub fn new(reader: Arc<dyn Fn() -> Option<Vram> + Send + Sync>) -> RamWatch {
        let first = reader().map(|v| (Instant::now(), v));
        RamWatch { latest: Arc::new(Mutex::new(first)), busy: Arc::default(), reader }
    }

    /// The last reading (`None`: the system never said).
    pub fn latest(&self) -> Option<Vram> {
        self.latest.lock().unwrap_or_else(PoisonError::into_inner).map(|(_, v)| v)
    }

    /// Start a new reading in the background when the last is older than [`REFRESH`].
    fn refresh(&self) {
        let stale = self.latest.lock().unwrap_or_else(PoisonError::into_inner).is_none_or(|(t, _)| t.elapsed() >= REFRESH);
        if !stale || self.busy.swap(true, Ordering::AcqRel) {
            return;
        }
        let (latest, busy, reader) = (self.latest.clone(), self.busy.clone(), self.reader.clone());
        let read = move || {
            if let Some(v) = reader() {
                *latest.lock().unwrap_or_else(PoisonError::into_inner) = Some((Instant::now(), v));
            }
            busy.store(false, Ordering::Release);
        };
        if std::thread::Builder::new().name("ml-ram".into()).spawn(read).is_err() {
            self.busy.store(false, Ordering::Release);
        }
    }

    /// A probe answering the last reading (and refreshing it in the background).
    pub fn probe(&self) -> Probe {
        let me = self.clone();
        Arc::new(move || {
            me.refresh();
            me.latest()
        })
    }
}

/// Physical CPU cores (ONNX Runtime's default intra-op thread count),
/// read once; `None` when the system doesn't say. the reading moved to
/// `effectcraft_ml_protocol::emulate::physical_cores` so the editor shares it (one PowerShell).
pub fn physical_cores() -> Option<usize> {
    effectcraft_ml_protocol::emulate::physical_cores()
}

/// ONNX Runtime's intra-op threads without an allowance: its own default
/// (`None`), except on an emulated machine, where that default (the physical cores) is the
/// emulated machine's ([`physical_cores`], asked only then).
pub fn ort_default_threads(e: &effectcraft_ml_protocol::emulate::Emulation, physical: impl FnOnce() -> Option<usize>) -> Option<usize> {
    e.cores?;
    physical()
}

/// ONNX Runtime's threads for an allowance of `threads` of the `logical`
/// cores: the same share of the `physical` ones (unknown: of the logical ones); `None` when the
/// share is all of them (ORT's default).
pub fn ort_threads(threads: usize, logical: usize, physical: Option<usize>) -> Option<usize> {
    let logical = logical.max(1);
    if threads >= logical {
        return None;
    }
    let physical = physical.filter(|p| *p > 0 && *p <= logical).unwrap_or(logical);
    Some((physical * threads).div_ceil(logical).clamp(1, physical))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn readings_parse() {
        assert_eq!(parse_kib_pair("16000000 8000000\r\n"), Some(Vram { total: 16_384_000_000, free: 8_192_000_000 }));
        assert_eq!(parse_kib_pair("garbage"), None);
        assert_eq!(parse_kib_pair("0 0"), None);
        let m = parse_meminfo("MemTotal:       16000000 kB\nMemFree:  1000 kB\nMemAvailable:    8000000 kB\n").unwrap();
        assert_eq!(m, Vram { total: 16_384_000_000, free: 8_192_000_000 });
        assert_eq!(parse_meminfo("MemTotal: 4 kB\nMemFree: 2 kB\n"), Some(Vram { total: 4096, free: 2048 }));
        assert_eq!(parse_meminfo(""), None);
    }

    /// CPU 75 % of 16 logical / 8 physical cores is 6 ORT threads, not 12
    /// (ORT's default is the physical cores); all of them is ORT's default.
    #[test]
    fn ort_threads_are_a_share_of_the_physical_cores() {
        assert_eq!(ort_threads(12, 16, Some(8)), Some(6));
        assert_eq!(ort_threads(8, 16, Some(8)), Some(4));
        assert_eq!(ort_threads(2, 16, Some(8)), Some(1));
        assert_eq!(ort_threads(16, 16, Some(8)), None);
        assert_eq!(ort_threads(6, 16, None), Some(6), "physical unknown: the logical share");
        assert_eq!(ort_threads(6, 16, Some(32)), Some(6), "a bogus count is ignored");
        assert_eq!(ort_threads(1, 0, Some(0)), None);
    }

    /// Without an allowance ORT keeps its default unless the machine is
    /// emulated; then it gets the emulated physical cores (and the probe is asked only then).
    #[test]
    fn ort_defaults_to_the_emulated_physical_cores() {
        use effectcraft_ml_protocol::emulate::Emulation;
        let never = || -> Option<usize> { panic!("the physical cores are read only under emulation") };
        assert_eq!(ort_default_threads(&Emulation::default(), never), None);
        assert_eq!(ort_default_threads(&Emulation::parse("ram=8").unwrap(), never), None);
        let e = Emulation::parse("cores=12").unwrap();
        assert_eq!(ort_default_threads(&e, || e.physical(Some(8), 16)), Some(6));
    }

    /// unset: the reading as it is; set: the emulated total with the same share free.
    #[test]
    fn the_reading_is_emulated_only_when_asked() {
        use effectcraft_ml_protocol::emulate::Emulation;
        let real = Vram { total: 32 << 30, free: 8 << 30 };
        assert_eq!(emulated(real, &Emulation::default()), real);
        assert_eq!(emulated(real, &Emulation::parse("ram=16").unwrap()), Vram { total: 16 << 30, free: 4 << 30 });
        assert_eq!(emulated(real, &Emulation::parse("vram=6").unwrap()), real);
    }

    /// The probe answers the last reading at once; nothing read: `None`.
    #[test]
    fn the_watch_answers_the_last_reading() {
        let w = RamWatch::new(Arc::new(|| Some(Vram { total: 8, free: 3 })));
        assert_eq!((w.probe())(), Some(Vram { total: 8, free: 3 }));
        let none = RamWatch::new(Arc::new(|| None));
        assert_eq!((none.probe())(), None);
    }
}
