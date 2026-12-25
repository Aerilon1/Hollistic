//! The machine's NVIDIA cards, for the second AI GPU ([`crate::route`]).
//!
//! Read once per session from `nvidia-smi --query-gpu=…` ([`QUERY`]) on a thread of its own: no
//! CUDA context is opened (the main worker's start is unchanged) and no `unsafe` FFI (NVML) is
//! needed. The program is the driver's copy in System32, started without a console window and
//! killed after [`SMI_TIMEOUT`]; a driver that rejects the `compute_cap` field is asked again
//! without it. No answer (no NVIDIA driver, a timeout, an error) is an empty list: one card, the
//! path of before.

use std::path::PathBuf;
use std::time::{Duration, Instant};

/// One NVIDIA card as `nvidia-smi` lists it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Card {
    /// `nvidia-smi`'s index (PCI bus order).
    pub index: u32,
    /// `GPU-…`: what `CUDA_VISIBLE_DEVICES` takes.
    pub uuid: String,
    pub name: String,
    /// `00000000:05:00.0` as listed, lower case.
    pub bus: String,
    /// Bytes.
    pub vram_total: u64,
    /// `(7, 5)`; `None`: the driver didn't say.
    pub compute_cap: Option<(u32, u32)>,
}

impl Card {
    /// `NVIDIA GeForce RTX 2080 Ti` → `RTX 2080 Ti` (the queue's and the panel's short name).
    pub fn short_name(&self) -> String {
        let n = self.name.trim();
        let n = n.strip_prefix("NVIDIA ").unwrap_or(n);
        n.strip_prefix("GeForce ").unwrap_or(n).to_string()
    }
}

/// The fields asked, in order (`compute_cap` last: an older driver lacks it).
pub const QUERY: &str = "index,uuid,name,pci.bus_id,memory.total,compute_cap";
/// [`QUERY`] without `compute_cap`.
pub const QUERY_NO_CC: &str = "index,uuid,name,pci.bus_id,memory.total";
/// The longest `nvidia-smi` may take before it is killed.
pub const SMI_TIMEOUT: Duration = Duration::from_secs(5);

/// Parse `nvidia-smi --query-gpu=<QUERY> --format=csv,noheader,nounits` (`with_cc`) or of
/// [`QUERY_NO_CC`], sorted by PCI bus. Rows that don't parse (no `GPU-` UUID, no index) are left
/// out; `[N/A]` is `None` / 0; `memory.total` is MiB. A name with a comma keeps it (the fixed fields
/// are at both ends).
pub fn parse(csv: &str, with_cc: bool) -> Vec<Card> {
    let mut out: Vec<Card> = Vec::new();
    for line in csv.lines() {
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        let tail = if with_cc { 3 } else { 2 };
        if f.len() < 3 + tail {
            continue;
        }
        let (Ok(index), uuid) = (f[0].parse::<u32>(), f[1]) else { continue };
        if !uuid.starts_with("GPU-") {
            continue;
        }
        let name = f[2..f.len() - tail].join(", ");
        let bus = f[f.len() - tail].to_ascii_lowercase();
        let vram_total = f[f.len() - tail + 1].parse::<u64>().map_or(0, |mib| mib.saturating_mul(1 << 20));
        let compute_cap = if with_cc { f.last().and_then(|c| effectcraft_ml_protocol::kernels::parse_compute_cap(c)) } else { None };
        out.push(Card { index, uuid: uuid.to_string(), name, bus, vram_total, compute_cap });
    }
    out.sort_by(|a, b| a.bus.cmp(&b.bus));
    out
}

/// The driver's `nvidia-smi.exe` (System32), else the name for `PATH` (off Windows).
fn smi_program() -> PathBuf {
    if cfg!(windows) {
        let root = std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from("C:\\Windows"), PathBuf::from);
        root.join("System32").join("nvidia-smi.exe")
    } else {
        PathBuf::from("nvidia-smi")
    }
}

/// Run `nvidia-smi` with `query`; its stdout, `Err` with stderr / stdout when it failed. Killed
/// after `timeout`.
fn run_smi(query: &str, timeout: Duration) -> Result<String, String> {
    use std::io::Read;
    let mut c = std::process::Command::new(smi_program());
    c.args([format!("--query-gpu={query}"), "--format=csv,noheader,nounits".to_string()])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000); // CREATE_NO_WINDOW
    let mut child = c.spawn().map_err(|e| format!("nvidia-smi: {e}"))?;
    // The pipes are read on threads so a full pipe can't stall the wait.
    let take = |r: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut s = String::new();
            if let Some(mut r) = r {
                let _ = r.read_to_string(&mut s);
            }
            s
        })
    };
    let out = take(child.stdout.take().map(|r| Box::new(r) as Box<dyn Read + Send>));
    let err = take(child.stderr.take().map(|r| Box::new(r) as Box<dyn Read + Send>));
    let t0 = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if t0.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("nvidia-smi did not answer within {} s", timeout.as_secs()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => return Err(format!("nvidia-smi: {e}")),
        }
    };
    let (out, err) = (out.join().unwrap_or_default(), err.join().unwrap_or_default());
    if status.success() { Ok(out) } else { Err(if err.trim().is_empty() { out } else { err }) }
}

/// The cards, asked now (blocks up to twice [`SMI_TIMEOUT`]); empty when nothing answers. Never
/// call it on the UI thread: [`crate::route::Router`] runs it on a thread of its own.
pub fn list() -> (Vec<Card>, Duration) {
    let t0 = Instant::now();
    let cards = match run_smi(QUERY, SMI_TIMEOUT) {
        Ok(csv) => parse(&csv, true),
        // An older driver: "Field "compute_cap" is not a valid field to query."
        Err(e) if e.contains("compute_cap") => run_smi(QUERY_NO_CC, SMI_TIMEOUT).map(|csv| parse(&csv, false)).unwrap_or_default(),
        Err(e) => {
            log::info!("AI jobs GPU: no card list ({})", e.trim());
            Vec::new()
        }
    };
    (cards, t0.elapsed())
}
