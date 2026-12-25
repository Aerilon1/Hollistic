//! `EFFECTCRAFT_EMULATE=cores=12,ram=16,vram=6`: injected hardware readings so a
//! low-end PC can be measured on the main one (test / dev only).
//!
//! One parser for the editor (`engine::sysinfo` for cores, RAM and commit; `ui-egui` frames for
//! the pool size) and the worker (`ml::profile` facts and `ml::ram`, the card's total). Injected
//! readings, never a real limit (no job object): the machine still has all of its cores and
//! memory, only what the program is told changes. Unset, every reader returns exactly what it
//! was given. Keys may come in any order; `ram` and `vram` are gigabytes (decimals allowed),
//! `cores` is the logical thread count.

use crate::Vram;

/// The variable the editor and the worker read.
pub const VAR: &str = "EFFECTCRAFT_EMULATE";

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// What to report instead of the real machine (`None`: the real value).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Emulation {
    /// Logical cores / threads.
    pub cores: Option<usize>,
    /// Total physical memory, bytes.
    pub ram: Option<u64>,
    /// The card's total video memory, bytes.
    pub vram: Option<u64>,
}

fn gigabytes(key: &str, v: &str) -> Result<u64, String> {
    let gb: f64 = v.trim().parse().map_err(|_| format!("{key}={v:?} is not a number of gigabytes"))?;
    if !gb.is_finite() || gb <= 0.0 || gb > 1_048_576.0 {
        return Err(format!("{key}={v:?} must be more than 0 and at most 1048576 gigabytes"));
    }
    Ok((gb * GIB) as u64)
}

impl Emulation {
    /// `cores=12,ram=16,vram=6` (any subset, any order, any case; empty: nothing emulated).
    /// An unknown key, a repeated key or a bad number is an error naming it.
    pub fn parse(text: &str) -> Result<Emulation, String> {
        let mut e = Emulation::default();
        for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (key, value) = part.split_once('=').ok_or_else(|| format!("{part:?} is not key=value"))?;
            let key = key.trim().to_ascii_lowercase();
            let twice = |set: bool| if set { Err(format!("{key} is given twice")) } else { Ok(()) };
            match key.as_str() {
                "cores" => {
                    twice(e.cores.is_some())?;
                    let n: usize = value.trim().parse().map_err(|_| format!("cores={value:?} is not a whole number"))?;
                    if !(1..=4096).contains(&n) {
                        return Err(format!("cores={value:?} must be 1 to 4096"));
                    }
                    e.cores = Some(n);
                }
                "ram" => {
                    twice(e.ram.is_some())?;
                    e.ram = Some(gigabytes("ram", value)?);
                }
                "vram" => {
                    twice(e.vram.is_some())?;
                    e.vram = Some(gigabytes("vram", value)?);
                }
                other => return Err(format!("unknown key {other:?} (cores, ram, vram)")),
            }
        }
        Ok(e)
    }

    /// The emulation `get(VAR)` asks for: nothing when unset, empty or invalid (the invalid case
    /// is reported by [`startup_line`]).
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Emulation {
        Self::checked(get).unwrap_or_default()
    }

    fn checked(get: impl Fn(&str) -> Option<String>) -> Result<Emulation, String> {
        match get(VAR) {
            Some(v) => Emulation::parse(&v),
            None => Ok(Emulation::default()),
        }
    }

    /// The process's emulation (the environment, read once).
    pub fn active() -> Emulation {
        status().as_ref().copied().unwrap_or_default()
    }

    /// Nothing is emulated.
    pub fn is_off(&self) -> bool {
        *self == Emulation::default()
    }

    /// The thread count to report on a machine with `real`.
    pub fn cores(&self, real: usize) -> usize {
        self.cores.unwrap_or(real)
    }

    /// The memory reading to report: `ram` replaces the total and the available part keeps its
    /// share of the real total (a machine as busy as this one, only smaller).
    pub fn ram(&self, total: u64, available: u64) -> (u64, u64) {
        self.ram_own(total, available, 0)
    }

    /// [`Self::ram`] where the process itself uses `own` bytes: the other
    /// programs shrink with the machine, this one uses what it really uses (so its own growth
    /// lowers the emulated reading byte for byte, as on the small machine).
    pub fn ram_own(&self, total: u64, available: u64, own: u64) -> (u64, u64) {
        match self.ram {
            Some(t) if total > 0 => (t, scaled(available.saturating_add(own), t, total).saturating_sub(own).min(t)),
            _ => (total, available),
        }
    }

    /// A byte count that scales with the RAM total (the free commit) in the same proportion.
    pub fn with_ram(&self, real_total: u64, bytes: u64) -> u64 {
        self.with_ram_own(real_total, bytes, 0)
    }

    /// [`Self::with_ram`] of a free amount where the process itself holds
    /// `own` bytes of it (counted in full, as in [`Self::ram_own`]).
    pub fn with_ram_own(&self, real_total: u64, bytes: u64, own: u64) -> u64 {
        match self.ram {
            Some(t) if real_total > 0 => scaled(bytes.saturating_add(own), t, real_total).saturating_sub(own),
            _ => bytes,
        }
    }

    /// The physical cores to report for `real` physical of `real_logical`
    /// logical: the same cores-to-threads ratio at the emulated thread count (`cores=12` on an
    /// 8-core / 16-thread PC: 6), at least 1; unknown stays unknown.
    pub fn physical(&self, real: Option<usize>, real_logical: usize) -> Option<usize> {
        match (self.cores, real) {
            (Some(c), Some(p)) if p > 0 => Some(((c * p + real_logical.max(1) / 2) / real_logical.max(1)).clamp(1, c)),
            _ => real,
        }
    }

    /// The thread count rayon's (and Candle's) default pool would take on
    /// the emulated machine: the emulated cores, unless `RAYON_NUM_THREADS` is already set.
    pub fn rayon_threads(&self, rayon_env_set: bool) -> Option<usize> {
        self.cores.filter(|_| !rayon_env_set)
    }

    /// The card reading to report: `vram` replaces the total; free memory is what the card has
    /// (a real ballast shows), never more than the emulated total.
    pub fn vram(&self, real: Vram) -> Vram {
        match self.vram {
            Some(t) => Vram { total: t, free: real.free.min(t) },
            None => real,
        }
    }

    /// `cores 12, RAM 16 GB, VRAM 6 GB`.
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if let Some(c) = self.cores {
            parts.push(format!("cores {c}"));
        }
        if let Some(r) = self.ram {
            parts.push(format!("RAM {} GB", r as f64 / GIB));
        }
        if let Some(v) = self.vram {
            parts.push(format!("VRAM {} GB", v as f64 / GIB));
        }
        parts.join(", ")
    }
}

fn scaled(x: u64, num: u64, den: u64) -> u64 {
    u64::try_from(u128::from(x) * u128::from(num) / u128::from(den.max(1))).unwrap_or(u64::MAX)
}

fn status() -> &'static Result<Emulation, String> {
    static STATUS: std::sync::OnceLock<Result<Emulation, String>> = std::sync::OnceLock::new();
    STATUS.get_or_init(|| Emulation::checked(|k| std::env::var(k).ok()))
}

/// The line to log once at start: `emulating …` (every reading below is injected), or why the
/// variable was ignored; `None` when it is unset.
pub fn startup_line() -> Option<String> {
    match status() {
        Ok(e) if e.is_off() => None,
        Ok(e) => Some(format!("emulating {} ({VAR}): readings are injected, nothing is limited; this is not a real low-end run", e.describe())),
        Err(e) => Some(format!("{VAR} ignored: {e}")),
    }
}

/// The physical CPU cores, read
/// once (PowerShell's `Win32_Processor` on Windows, about a second; the emulated machine's under
/// `cores`); `None` when the system doesn't say. Asked by a hardware allowance below 100 % CPU, by
/// an emulated machine, and by a machine of 12 threads or fewer (the playback core reserve).
pub fn physical_cores() -> Option<usize> {
    *PHYSICAL_CORES.get_or_init(|| Emulation::active().physical(read_physical_cores(), std::thread::available_parallelism().map_or(1, std::num::NonZero::get)))
}

static PHYSICAL_CORES: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();

/// [`physical_cores`] without waiting: `Some` once the read has landed,
/// `None` until then. The first call starts the read on a thread of its own, so the UI thread (the
/// editor's frame pool at launch) never waits the second PowerShell takes.
pub fn physical_cores_if_read() -> Option<Option<usize>> {
    if let Some(c) = PHYSICAL_CORES.get() {
        return Some(*c);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if std::thread::Builder::new().name("ec-physical-cores".into()).spawn(physical_cores).is_err() {
            // No thread: the physical count stays unknown (today's pools).
            let _ = PHYSICAL_CORES.set(None);
        }
    });
    PHYSICAL_CORES.get().copied()
}

fn read_physical_cores() -> Option<usize> {
    #[cfg(target_os = "windows")]
    {
        let mut c = std::process::Command::new("powershell");
        c.args(["-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"]);
        std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000); // CREATE_NO_WINDOW
        let out = c.output().ok()?;
        if !out.status.success() {
            return None;
        }
        return String::from_utf8_lossy(&out.stdout).trim().parse::<usize>().ok().filter(|n| *n > 0);
    }
    #[allow(unreachable_code)]
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 1 << 30;

    #[test]
    fn parses_the_documented_form() {
        let e = Emulation::parse("cores=12,ram=16,vram=6").expect("parses");
        assert_eq!(e, Emulation { cores: Some(12), ram: Some(16 * G), vram: Some(6 * G) });
        assert_eq!(Emulation::parse(" VRAM = 5.5 , Cores=6 ").expect("parses"), Emulation { cores: Some(6), ram: None, vram: Some(G * 11 / 2) });
        assert_eq!(Emulation::parse("").expect("empty"), Emulation::default());
        assert!(Emulation::parse(",").expect("commas").is_off());
    }

    #[test]
    fn rejects_bad_input_naming_the_part() {
        for (text, needle) in [
            ("cores=0", "cores"),
            ("cores=x", "cores"),
            ("ram=0", "ram"),
            ("ram=-4", "ram"),
            ("ram=nan", "ram"),
            ("vram=abc", "vram"),
            ("cpu=4", "cpu"),
            ("cores", "key=value"),
            ("ram=8,ram=16", "twice"),
        ] {
            let err = Emulation::parse(text).expect_err(text);
            assert!(err.contains(needle), "{text}: {err}");
        }
    }

    #[test]
    fn unset_returns_every_reading_unchanged() {
        let off = Emulation::from_lookup(|_| None);
        assert!(off.is_off());
        assert_eq!(off.cores(20), 20);
        assert_eq!(off.ram(31 * G, 12 * G), (31 * G, 12 * G));
        assert_eq!(off.with_ram(31 * G, 40 * G), 40 * G);
        let card = Vram { total: 16 * G, free: 9 * G };
        assert_eq!(off.vram(card), card);
        // An invalid value emulates nothing too.
        assert!(Emulation::from_lookup(|_| Some("ram=oops".into())).is_off());
    }

    #[test]
    fn set_injects_each_reading() {
        let e = Emulation::parse("cores=12,ram=16,vram=6").expect("parses");
        assert_eq!(e.cores(32), 12);
        // 32 GB with half free: 16 GB with half free.
        assert_eq!(e.ram(32 * G, 16 * G), (16 * G, 8 * G));
        assert_eq!(e.ram(8 * G, 8 * G), (16 * G, 16 * G), "never more available than the total");
        assert_eq!(e.with_ram(32 * G, 20 * G), 10 * G);
        assert_eq!(e.vram(Vram { total: 16 * G, free: 15 * G }), Vram { total: 6 * G, free: 6 * G });
        assert_eq!(e.vram(Vram { total: 16 * G, free: 2 * G }), Vram { total: 6 * G, free: 2 * G }, "a real ballast shows");
        assert_eq!(e.describe(), "cores 12, RAM 16 GB, VRAM 6 GB");
        // A partial emulation leaves the other readings alone.
        let only = Emulation::parse("vram=6").expect("parses");
        assert_eq!(only.cores(8), 8);
        assert_eq!(only.ram(32 * G, 4 * G), (32 * G, 4 * G));
    }

    /// The process's own memory counts in full: on 16 of 32 GB with 12 GB
    /// available and 4 GB our own, the others' 16 GB become 8, so 16 − 8 − 4 = 4 GB is available
    /// (not the 6 a plain share gives); unset or `own` 0 is the plain reading.
    #[test]
    fn the_process_own_memory_counts_in_full() {
        let e = Emulation::parse("ram=16").expect("parses");
        assert_eq!(e.ram_own(32 * G, 12 * G, 4 * G), (16 * G, 4 * G));
        assert_eq!(e.ram_own(32 * G, 12 * G, 0), e.ram(32 * G, 12 * G));
        assert_eq!(e.ram_own(32 * G, G, 20 * G), (16 * G, 0), "never below 0");
        assert_eq!(e.with_ram_own(32 * G, 20 * G, 4 * G), 8 * G);
        let off = Emulation::default();
        assert_eq!(off.ram_own(32 * G, 12 * G, 4 * G), (32 * G, 12 * G));
        assert_eq!(off.with_ram_own(32 * G, 20 * G, 4 * G), 20 * G);
    }

    /// The editor's question never waits for PowerShell (about a second):
    /// the first call returns at once and the answer lands later, the same as the blocking read's.
    #[test]
    fn the_physical_core_read_never_blocks_its_caller() {
        let t = std::time::Instant::now();
        let first = physical_cores_if_read();
        assert!(t.elapsed() < std::time::Duration::from_millis(300), "waited {:?} (first {first:?})", t.elapsed());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let landed = loop {
            if let Some(p) = physical_cores_if_read() {
                break p;
            }
            assert!(std::time::Instant::now() < deadline, "the read never landed");
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert_eq!(landed, physical_cores());
    }

    /// Physical cores keep the machine's ratio; rayon follows the cores.
    #[test]
    fn physical_cores_and_rayon_follow_the_emulated_threads() {
        let e = Emulation::parse("cores=12").expect("parses");
        assert_eq!(e.physical(Some(8), 16), Some(6), "8 cores / 16 threads as 12 threads: 6 cores");
        assert_eq!(e.physical(Some(16), 16), Some(12), "no hyperthreading");
        assert_eq!(e.physical(None, 16), None);
        assert_eq!(Emulation::parse("cores=1").expect("parses").physical(Some(8), 16), Some(1));
        assert_eq!(Emulation::default().physical(Some(8), 16), Some(8));
        assert_eq!(e.rayon_threads(false), Some(12));
        assert_eq!(e.rayon_threads(true), None, "RAYON_NUM_THREADS wins");
        assert_eq!(Emulation::default().rayon_threads(false), None);
    }
}
