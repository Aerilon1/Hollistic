//! Memory back-pressure for frames in flight.
//!
//! wgpu destroys a texture or buffer we drop only once the submissions that used it have
//! completed, and pooled textures released while other frames' encoders are open stay pending
//! until then. With several 4K frames in flight, the frames record work faster than the GPU
//! retires it, and freed-but-not-destroyed memory runs the device out of memory. Once the
//! allocator holds more than the cap and enough of that total is reclaimable (not held by the
//! upload cache, the texture pool, or live images), a frame submits its encoder and waits for its
//! own submission so wgpu frees what was dropped. Frames are not held back for memory that cannot
//! be reclaimed; a warning is logged once.
//!
//! wgpu has no safe query for the adapter's memory size (`max_buffer_size` is capped at `i32::MAX`
//! on Direct3D 12 and Linux/Mesa Vulkan), so the default cap is conservative per device type,
//! and lower on a discrete card whose memory the OS reports without `unsafe` (Linux's amdgpu
//! driver, in sysfs: a 2–4 GB card ran out of memory and took the system down);
//! Hollistic: on Windows the card's size comes from the NVIDIA driver (no CUDA context) or the
//! registry ([`vram`]), so a 2-4 GB card is capped from the first frame, and the editor's budgets
//! follow the card before the AI worker reports it ([`crate::GpuContext::vram_total`]).
//! `EFFECTCRAFT_GPU_MEMCAP_MB` overrides it (0 = off). Backends without an allocator report
//! (Metal, WebGPU, GL) are never gated.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

/// Check the allocator only every this many gate calls (effect calls and layers): the report
/// lists every allocation, and between checks a frame adds at most a few textures.
const EVERY: u64 = 8;

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

/// Overrides the default cap: whole MiB, 0 turns the gate off.
const MEMCAP_ENV: &str = "EFFECTCRAFT_GPU_MEMCAP_MB";

pub(crate) struct MemCap {
    cap: u64,
    hysteresis: u64,
    calls: AtomicU64,
    waits: AtomicU64,
    /// Reclaimable bytes remaining after the last wait: another wait fires only once reclaimable
    /// memory grows by `hysteresis` above this floor (or drops below it first).
    floor: AtomicU64,
    /// Set after the first over-cap sample where non-reclaimable memory alone exceeds the cap.
    warned: AtomicBool,
    /// The most the allocator held in any sample (what frames in flight are sized by).
    peak: AtomicU64,
    /// `waits` when the current measurement began ([`MemCap::restart`]).
    waits_before: AtomicU64,
    /// Hollistic: the card's dedicated memory ([ram]; None: not known).
    vram: Option<u64>,
    #[cfg(test)]
    timeout_ns: AtomicU64,
}

impl MemCap {
    pub(crate) fn new(info: &wgpu::AdapterInfo) -> MemCap {
        let env = std::env::var(MEMCAP_ENV).ok();
        Self::from_env(env.as_deref(), info.device_type, vram(info))
    }

    fn from_env(var: Option<&str>, device_type: wgpu::DeviceType, vram: Option<u64>) -> MemCap {
        let cap = cap_from_env(var, device_type, vram);
        MemCap {
            cap,
            hysteresis: default_hysteresis(cap),
            calls: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            floor: AtomicU64::new(0),
            warned: AtomicBool::new(false),
            peak: AtomicU64::new(0),
            waits_before: AtomicU64::new(0),
            vram,
            #[cfg(test)]
            timeout_ns: AtomicU64::new(crate::readback::TIMEOUT.as_nanos() as u64),
        }
    }

    /// The same cap with fresh counters (a test context sharing another's device).
    #[cfg(test)]
    pub(crate) fn fresh(&self) -> MemCap {
        MemCap {
            cap: self.cap,
            hysteresis: self.hysteresis,
            calls: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            floor: AtomicU64::new(0),
            warned: AtomicBool::new(false),
            peak: AtomicU64::new(0),
            waits_before: AtomicU64::new(0),
            vram: self.vram,
            timeout_ns: AtomicU64::new(self.timeout_ns.load(Relaxed)),
        }
    }

    pub(crate) fn cap(&self) -> u64 {
        self.cap
    }

    /// Hollistic: the card's dedicated memory as read at startup (None: not known).
    pub(crate) fn vram(&self) -> Option<u64> {
        self.vram
    }

    /// Remember an allocator sample: the peak only grows.
    pub(crate) fn note(&self, allocated: u64) {
        self.peak.fetch_max(allocated, Relaxed);
    }

    /// The most the allocator held in any sample so far.
    pub(crate) fn peak(&self) -> u64 {
        self.peak.load(Relaxed)
    }

    /// Begin a new measurement with `allocated` bytes in the allocator. The peak used to be the
    /// process's: after one export of several frames at once, every later export took a frame
    /// for ten times its size and rendered one at a time.
    pub(crate) fn restart(&self, allocated: u64) {
        self.peak.store(allocated, Relaxed);
        self.waits_before.store(self.waits.load(Relaxed), Relaxed);
    }

    /// Whether frames have had to wait for memory (the device ran over the cap) since
    /// [`MemCap::restart`].
    pub(crate) fn pressed(&self) -> bool {
        self.waits.load(Relaxed) > self.waits_before.load(Relaxed)
    }

    /// Whether to sample the allocator on this call.
    pub(crate) fn due(&self) -> bool {
        self.cap != 0 && self.calls.fetch_add(1, Relaxed).is_multiple_of(EVERY)
    }

    /// Whether `allocated` bytes in the allocator with `kept` non-reclaimable bytes (upload
    /// cache, pool free list, live frames) should trigger a submit and wait.
    pub(crate) fn should_wait(&self, allocated: u64, kept: u64) -> bool {
        if self.cap == 0 || allocated <= self.cap {
            self.floor.store(0, Relaxed);
            return false;
        }
        if kept > self.cap && !self.warned.swap(true, Relaxed) {
            log::warn!(
                target: "effectcraft_gpu",
                "gpu: {} MiB held by live frames, the upload cache and the texture pool is over the {} MiB memory cap: waiting cannot free it, so frames are not held back for it ({MEMCAP_ENV} sets the cap)",
                kept >> 20,
                self.cap >> 20,
            );
        }
        let reclaimable = allocated.saturating_sub(kept);
        let floor = self.floor.load(Relaxed);
        if reclaimable < floor {
            self.floor.store(reclaimable, Relaxed);
            return false;
        }
        reclaimable >= floor.saturating_add(self.hysteresis)
    }

    pub(crate) fn record_wait(&self, allocated_after: u64, kept_after: u64) {
        self.floor.store(allocated_after.saturating_sub(kept_after), Relaxed);
        let n = self.waits.fetch_add(1, Relaxed);
        if n == 0 {
            log::info!("gpu: allocator over the {} MiB memory cap, frames wait for the GPU to catch up", self.cap >> 20);
        }
    }

    pub(crate) fn wait_timeout(&self) -> Duration {
        #[cfg(test)]
        {
            Duration::from_nanos(self.timeout_ns.load(Relaxed))
        }
        #[cfg(not(test))]
        {
            crate::readback::TIMEOUT
        }
    }

    #[cfg(test)]
    pub(crate) fn waits(&self) -> u64 {
        self.waits.load(Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn warned(&self) -> bool {
        self.warned.load(Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn set_wait_timeout(&self, timeout: Duration) {
        self.timeout_ns.store(timeout.as_nanos() as u64, Relaxed);
    }
}

/// The cap from the `EFFECTCRAFT_GPU_MEMCAP_MB` value: whole MiB (0 turns the gate off), or the
/// default for `device_type` when unset, or (with a warning) when not a number or too large.
fn cap_from_env(var: Option<&str>, device_type: wgpu::DeviceType, vram: Option<u64>) -> u64 {
    let Some(v) = var else { return default_cap(device_type, vram) };
    match v.trim().parse::<u64>().ok().and_then(|mb| mb.checked_mul(MIB)) {
        Some(cap) => cap,
        None => {
            let cap = default_cap(device_type, vram);
            log::warn!(target: "effectcraft_gpu", "{MEMCAP_ENV}={v:?} is not a whole number of MiB that fits in 64 bits: using {} MiB", cap / MIB);
            cap
        }
    }
}

/// Discrete cards: 3 GiB, low enough to fire on 4–8 GB cards with headroom for the driver and
/// desktop while leaving ~1 GiB above the default 1.5 GiB upload cache + 256 MB pool (larger
/// cards can raise it with `EFFECTCRAFT_GPU_MEMCAP_MB`), and at most three quarters of the card's
/// memory when it is known (`vram`), so a 2 GB card gets 1.5 GiB. Integrated and software
/// adapters share system memory: 2 GiB, whatever their carve-out.
fn default_cap(t: wgpu::DeviceType, vram: Option<u64>) -> u64 {
    match t {
        // Hollistic: a known card past 5 GB keeps 2 GiB for the driver, the desktop and the AI
        // worker instead of capping at 3 GiB (a 6 GB GTX 1660 gets 4 GiB, an 8 GB card 6 GiB,
        // 16 GB 12 GiB): with 3 GiB the export rendered one frame at a time on any card.
        wgpu::DeviceType::DiscreteGpu => vram.map_or(3 * GIB, |v| (v / 4).saturating_mul(3).min((3 * GIB).max(v.saturating_sub(2 * GIB)))),
        _ => 2 * GIB,
    }
}

/// The adapter's dedicated memory in bytes, where the OS reports it without `unsafe` here: Linux's
/// sysfs (amdgpu); on Windows (Hollistic) the NVIDIA driver's own count (`effectcraft_nvcodec`'s
/// [`cards`](effectcraft_nvcodec::cards), no CUDA context) for an NVIDIA card, and the display
/// adapter's `HardwareInformation.qwMemorySize` in the registry otherwise (or when the driver
/// can't say). Read once per process; `None` for integrated and software adapters.
pub(crate) fn vram(info: &wgpu::AdapterInfo) -> Option<u64> {
    if info.device_type != wgpu::DeviceType::DiscreteGpu {
        return None;
    }
    let (bytes, source) = if cfg!(target_os = "linux") {
        (vram_in_sysfs(Path::new("/sys/class/drm"), info.vendor, info.device, &info.device_pci_bus_id), "sysfs")
    } else {
        windows_vram(info)
    };
    if let Some(b) = bytes {
        log::info!(target: "effectcraft_gpu", "gpu {}: {} MiB of video memory ({source})", info.name, b >> 20);
    }
    bytes
}

/// Hollistic: [`vram`] on Windows, and where it came from.
#[cfg(windows)]
fn windows_vram(info: &wgpu::AdapterInfo) -> (Option<u64>, &'static str) {
    /// The PCI vendor id of NVIDIA.
    const NVIDIA: u32 = 0x10de;
    if info.vendor == NVIDIA
        && let Ok(cards) = effectcraft_nvcodec::cards()
    {
        let cards: Vec<(String, String, Option<u64>)> = cards.into_iter().map(|c| (c.name, c.pci_bus_id, c.total_memory)).collect();
        if let Some(b) = pick_card(&cards, &info.name, &info.device_pci_bus_id) {
            return (Some(b), "NVIDIA driver");
        }
    }
    static REGISTRY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let text = REGISTRY.get_or_init(read_display_registry);
    (vram_in_registry(text, info.vendor, info.device), "registry")
}

#[cfg(not(windows))]
fn windows_vram(_info: &wgpu::AdapterInfo) -> (Option<u64>, &'static str) {
    (None, "")
}

/// Hollistic: the display adapters' `MatchingDeviceId` and `HardwareInformation.qwMemorySize`
/// as `reg query` prints them ("" when it can't run). `reg.exe` ships with every Windows; no
/// window opens.
#[cfg(windows)]
fn read_display_registry() -> String {
    use std::os::windows::process::CommandExt;
    const CLASS: &str = r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let query = |value: &str| {
        std::process::Command::new("reg")
            .args(["query", CLASS, "/s", "/v", value])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default()
    };
    format!("{}\n{}", query("MatchingDeviceId"), query("HardwareInformation.qwMemorySize"))
}

/// Hollistic: the memory of the NVIDIA card in `cards` (name, PCI bus id, bytes) that is the
/// adapter `name` at PCI address `bus` (wgpu's `device_pci_bus_id`, often empty on Direct3D 12):
/// the card at that address, else the cards of that name (the smaller when several).
#[cfg_attr(not(windows), allow(dead_code))]
fn pick_card(cards: &[(String, String, Option<u64>)], name: &str, bus: &str) -> Option<u64> {
    if let Some(at) = pci_address(bus) {
        let found = cards.iter().find(|(_, b, _)| pci_address(b) == Some(at));
        if let Some((_, _, bytes)) = found {
            return *bytes;
        }
    }
    let name = name.trim().to_lowercase();
    cards.iter().filter(|(n, _, _)| !name.is_empty() && n.trim().to_lowercase() == name).filter_map(|(_, _, b)| *b).min()
}

/// Hollistic: a PCI address (`0000:01:00.0`, CUDA's `00000000:01:00.0`) as (domain, bus, device,
/// function), so both spellings compare equal. `None` when it isn't one.
#[cfg_attr(not(windows), allow(dead_code))]
fn pci_address(s: &str) -> Option<(u32, u32, u32, u32)> {
    let s = s.trim();
    let (rest, func) = s.rsplit_once('.')?;
    let mut parts = rest.rsplitn(3, ':');
    let (dev, bus, domain) = (parts.next()?, parts.next()?, parts.next().unwrap_or("0"));
    let hex = |p: &str| u32::from_str_radix(p.trim(), 16).ok();
    Some((hex(domain)?, hex(bus)?, hex(dev)?, hex(func)?))
}

/// Hollistic: `HardwareInformation.qwMemorySize` of the display adapter whose `MatchingDeviceId`
/// names PCI `vendor` and `device`, in `reg query` output (`text`, both values' queries one after
/// the other). Two adapters of one model: the smaller. `None` when none matches or says.
#[cfg_attr(not(windows), allow(dead_code))]
fn vram_in_registry(text: &str, vendor: u32, device: u32) -> Option<u64> {
    let mut ids: std::collections::HashMap<&str, (u32, u32)> = std::collections::HashMap::new();
    let mut sizes: std::collections::HashMap<&str, u64> = std::collections::HashMap::new();
    let mut key = "";
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("HKEY_") {
            key = t;
            continue;
        }
        let mut cols = t.split_whitespace();
        let (Some(name), Some(kind), Some(value)) = (cols.next(), cols.next(), cols.next()) else { continue };
        if name.eq_ignore_ascii_case("MatchingDeviceId") {
            let v = value.to_ascii_lowercase();
            let id = |tag: &str| v.split('&').find_map(|p| p.rsplit('\\').next()?.strip_prefix(tag)).and_then(|h| u32::from_str_radix(h, 16).ok());
            if let (Some(ven), Some(dev)) = (id("ven_"), id("dev_")) {
                ids.insert(key, (ven, dev));
            }
        } else if name.eq_ignore_ascii_case("HardwareInformation.qwMemorySize") {
            let bytes = match kind {
                "REG_QWORD" => u64::from_str_radix(value.trim_start_matches("0x").trim_start_matches("0X"), 16).ok(),
                // Some drivers write it as 8 little-endian bytes.
                "REG_BINARY" if value.len() == 16 => u64::from_str_radix(value, 16).ok().map(u64::swap_bytes),
                _ => None,
            };
            if let Some(b) = bytes.filter(|b| *b > 0) {
                sizes.insert(key, b);
            }
        }
    }
    ids.iter().filter(|(_, id)| **id == (vendor, device)).filter_map(|(k, _)| sizes.get(k).copied()).min()
}

/// `mem_info_vram_total` (amdgpu) of the DRM card under `drm` whose PCI vendor and device ids are
/// `vendor` and `device`. Connector entries (`card1-DP-1`) are skipped. Variants of one model share
/// those ids (the RX 550 ships with 2 and 4 GB), so the card at PCI address `bus` (`uevent`'s
/// `PCI_SLOT_NAME`, wgpu's `device_pci_bus_id`) wins; without one, the smallest matching card.
fn vram_in_sysfs(drm: &Path, vendor: u32, device: u32, bus: &str) -> Option<u64> {
    let id = |path: &Path| std::fs::read_to_string(path).ok().and_then(|s| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok());
    let slot = |dev: &Path| {
        std::fs::read_to_string(dev.join("uevent")).ok()?.lines().find_map(|l| l.strip_prefix("PCI_SLOT_NAME=").map(|s| s.trim().to_ascii_lowercase()))
    };
    let mut cards: Vec<_> = std::fs::read_dir(drm)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("card") && !n.contains('-')))
        .collect();
    cards.sort();
    let found: Vec<(Option<String>, u64)> = cards
        .iter()
        .filter_map(|card| {
            let dev = card.join("device");
            if id(&dev.join("vendor")) != Some(vendor) || id(&dev.join("device")) != Some(device) {
                return None;
            }
            let bytes = std::fs::read_to_string(dev.join("mem_info_vram_total")).ok()?.trim().parse::<u64>().ok().filter(|&b| b > 0)?;
            Some((slot(&dev), bytes))
        })
        .collect();
    let bus = bus.trim().to_ascii_lowercase();
    found.iter().find(|(s, _)| !bus.is_empty() && s.as_deref() == Some(bus.as_str())).map(|&(_, b)| b).or_else(|| found.iter().map(|&(_, b)| b).min())
}

/// Minimum reclaimable bytes before a wait is worth draining an encoder (1/8 of the cap,
/// clamped between 1 MiB and 256 MiB, or 1/4 of caps smaller than 4 MiB).
fn default_hysteresis(cap: u64) -> u64 {
    if cap == 0 { 0 } else { (cap / 8).clamp(MIB.min(cap / 4), 256 * MIB) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_cadence() {
        assert_eq!(default_cap(wgpu::DeviceType::DiscreteGpu, None), 3 * GIB);
        assert_eq!(default_cap(wgpu::DeviceType::IntegratedGpu, None), 2 * GIB);
        let m = MemCap::from_env(None, wgpu::DeviceType::IntegratedGpu, None);
        assert_eq!(m.cap(), 2 * GIB);
        let due = (0..2 * EVERY).filter(|_| m.due()).count();
        assert_eq!(due, 2);
        let off = MemCap::from_env(Some("0"), wgpu::DeviceType::DiscreteGpu, None);
        assert_eq!(off.cap(), 0);
        assert!((0..EVERY).all(|_| !off.due()));
    }

    #[test]
    fn override_is_whole_mib_or_the_default() {
        let cap = |v| MemCap::from_env(Some(v), wgpu::DeviceType::DiscreteGpu, None).cap();
        assert_eq!(cap("2048"), 2 * GIB);
        assert_eq!(cap(" 8 "), 8 * MIB);
        assert_eq!(cap("17592186044415"), 17592186044415 * MIB, "the largest value that fits");
        for bad in ["", "lots", "-1", "1.5", "17592186044416", "99999999999999999999"] {
            assert_eq!(cap(bad), 3 * GIB, "{bad:?} falls back to the default");
        }
    }

    #[test]
    fn hysteresis_skips_non_reclaimable_and_unfreed_memory() {
        let m = MemCap::from_env(Some("2048"), wgpu::DeviceType::IntegratedGpu, None);
        // Upload cache + pool + live frames (2.15 GiB) sit over the 2 GiB cap with only 50 MiB
        // reclaimable: waiting would free almost nothing, so the gate must stay quiet.
        let kept = 2150 * MIB;
        assert!(!m.should_wait(kept + 50 * MIB, kept));
        assert!(!m.should_wait(kept + 200 * MIB, kept));
        // Once 256 MiB of dropped textures pile up, the gate fires.
        assert!(m.should_wait(kept + 256 * MIB, kept));
        // If a wait freed nothing (e.g. held by another thread's open encoder or timed out),
        // the floor prevents firing again until another 256 MiB of reclaimable memory accumulates.
        m.record_wait(kept + 256 * MIB, kept);
        assert!(!m.should_wait(kept + 256 * MIB, kept));
        assert!(!m.should_wait(kept + 400 * MIB, kept));
        assert!(m.should_wait(kept + 512 * MIB, kept));
        // Once the other thread finishes and reclaimable memory drops, the floor drops with it.
        assert!(!m.should_wait(kept + 16 * MIB, kept));
        assert!(m.should_wait(kept + (16 + 256) * MIB, kept));
    }

    #[test]
    fn a_new_render_measures_its_own_peak() {
        let m = MemCap::from_env(Some("2048"), wgpu::DeviceType::IntegratedGpu, None);
        m.note(2000 * MIB);
        m.record_wait(1900 * MIB, 0);
        assert!(m.pressed());
        assert_eq!(m.peak(), 2000 * MIB);
        m.restart(400 * MIB);
        assert!(!m.pressed());
        m.note(525 * MIB);
        m.note(410 * MIB);
        assert_eq!(m.peak(), 525 * MIB, "not what the last render needed");
        m.record_wait(500 * MIB, 0);
        assert!(m.pressed(), "its own waits count");
    }

    #[test]
    fn kept_memory_over_the_cap_warns_once_and_never_waits() {
        let m = MemCap::from_env(Some("8"), wgpu::DeviceType::IntegratedGpu, None);
        // Cap 8 MiB: kept alone over the cap with reclaimable under the hysteresis → no wait, warn once.
        assert!(!m.should_wait(20 * MIB, 20 * MIB));
        assert!(m.warned());
        assert!(!m.should_wait(20 * MIB, 20 * MIB));
        assert!(!m.should_wait(20 * MIB, 19 * MIB + MIB / 2));
        assert!(m.should_wait(20 * MIB, 4 * MIB), "16 MiB reclaimable is over the hysteresis");
    }

    /// A 2–4 GB card gets three quarters of its memory instead of the 3 GiB default; a
    /// larger card keeps the default, and an integrated GPU's carve-out doesn't lower its cap.
    #[test]
    fn known_video_memory_lowers_the_discrete_cap() {
        let d = wgpu::DeviceType::DiscreteGpu;
        assert_eq!(default_cap(d, Some(2 * GIB)), 3 * GIB / 2);
        assert_eq!(default_cap(d, Some(4 * GIB)), 3 * GIB);
        // Hollistic: past 5 GB the card keeps 2 GiB for everything else.
        assert_eq!(default_cap(d, Some(6 * GIB)), 4 * GIB);
        assert_eq!(default_cap(d, Some(8 * GIB)), 6 * GIB);
        assert_eq!(default_cap(d, Some(16 * GIB)), 12 * GIB, "three quarters of a big card");
        assert_eq!(default_cap(wgpu::DeviceType::IntegratedGpu, Some(GIB / 2)), 2 * GIB);
        assert_eq!(cap_from_env(None, d, Some(2 * GIB)), 3 * GIB / 2);
        assert_eq!(cap_from_env(Some("lots"), d, Some(2 * GIB)), 3 * GIB / 2, "a bad override falls back to it");
        assert_eq!(cap_from_env(Some("4096"), d, Some(2 * GIB)), 4 * GIB, "the override still wins");
    }

    /// Hollistic: the NVIDIA driver's card list is matched to wgpu's adapter by PCI address (both
    /// spellings), else by name; two cards of one name without an address: the smaller.
    #[test]
    fn the_nvidia_card_is_picked_by_address_then_name() {
        let cards = vec![
            ("NVIDIA GeForce RTX 5060 Ti".to_string(), "00000000:01:00.0".to_string(), Some(16 * GIB)),
            ("NVIDIA GeForce RTX 2080 Ti".to_string(), "00000000:05:00.0".to_string(), Some(22 * GIB)),
            ("NVIDIA GeForce GTX 1660".to_string(), "00000000:07:00.0".to_string(), Some(6 * GIB)),
            ("NVIDIA GeForce GTX 1660".to_string(), "00000000:08:00.0".to_string(), Some(4 * GIB)),
        ];
        assert_eq!(pick_card(&cards, "anything", "0000:05:00.0"), Some(22 * GIB), "Vulkan's spelling");
        assert_eq!(pick_card(&cards, "", "00000000:01:00.0"), Some(16 * GIB));
        assert_eq!(pick_card(&cards, "NVIDIA GeForce RTX 2080 Ti", ""), Some(22 * GIB), "Direct3D 12: no address");
        assert_eq!(pick_card(&cards, " nvidia geforce rtx 5060 ti ", "bogus"), Some(16 * GIB), "a bad address: the name");
        assert_eq!(pick_card(&cards, "NVIDIA GeForce GTX 1660", ""), Some(4 * GIB), "two of one name: the smaller");
        assert_eq!(pick_card(&cards, "NVIDIA GeForce GTX 1660", "0000:07:00.0"), Some(6 * GIB));
        assert_eq!(pick_card(&cards, "AMD Radeon", ""), None);
        assert_eq!(pick_card(&cards, "", ""), None);
        assert_eq!(pick_card(&[], "NVIDIA GeForce GTX 1660", "0000:07:00.0"), None);
        assert_eq!(pci_address("0000:0a:00.1"), Some((0, 10, 0, 1)));
        assert_eq!(pci_address("01:00.0"), Some((0, 1, 0, 0)));
        for bad in ["", "garbage", "0000:zz:00.0", "1.2.3"] {
            assert_eq!(pci_address(bad), None, "{bad:?}");
        }
    }

    /// Hollistic: the registry fallback reads `HardwareInformation.qwMemorySize` of the adapter
    /// whose `MatchingDeviceId` has wgpu's vendor and device ids (the text `reg query` prints).
    #[test]
    fn video_memory_is_read_from_the_matching_registry_adapter() {
        let k = r"HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
        let text = format!(
            "{k}\\0000\n    MatchingDeviceId    REG_SZ    PCI\\VEN_1002&DEV_164E&SUBSYS_D0001458&REV_C3\n\n\
             {k}\\0001\n    MatchingDeviceId    REG_SZ    pci\\ven_10de&dev_2184\n\n\
             {k}\\0002\n    MatchingDeviceId    REG_SZ    pci\\ven_1002&dev_73ff\n\n\
             End of search: 3 match(es) found.\n\n\
             {k}\\0000\n    HardwareInformation.qwMemorySize    REG_QWORD    0x20000000\n\n\
             {k}\\0001\n    HardwareInformation.qwMemorySize    REG_QWORD    0x180000000\n\n\
             {k}\\0002\n    HardwareInformation.qwMemorySize    REG_BINARY    0000000002000000\n\n\
             End of search: 3 match(es) found.\n"
        );
        assert_eq!(vram_in_registry(&text, 0x10de, 0x2184), Some(6 * GIB), "a GTX 1660");
        assert_eq!(vram_in_registry(&text, 0x1002, 0x164e), Some(GIB / 2));
        assert_eq!(vram_in_registry(&text, 0x1002, 0x73ff), Some(8 * GIB), "REG_BINARY, little-endian");
        assert_eq!(vram_in_registry(&text, 0x10de, 0x1e04), None, "no such adapter");
        assert_eq!(vram_in_registry("", 0x10de, 0x2184), None);
        assert_eq!(vram_in_registry("garbage\n    MatchingDeviceId\n    x y z\n", 0x10de, 0x2184), None);
        // A 6 GB card read this way gets its 4 GiB cap from the first frame (Hollistic: the card
        // less 2 GiB, under three quarters of it).
        let six = vram_in_registry(&text, 0x10de, 0x2184);
        assert_eq!(default_cap(wgpu::DeviceType::DiscreteGpu, six), 4 * GIB);
        assert_eq!(MemCap::from_env(None, wgpu::DeviceType::DiscreteGpu, six).vram(), Some(6 * GIB));
    }

    /// Hollistic: this machine's registry, read as the fallback reads it: every display adapter
    /// that names its PCI ids and memory is found by them (skips where `reg` prints nothing).
    #[test]
    #[cfg(windows)]
    fn this_machines_registry_names_its_adapters_memory() {
        let text = read_display_registry();
        let ids: Vec<(u32, u32)> = text
            .lines()
            .filter(|l| l.trim_start().starts_with("MatchingDeviceId"))
            .filter_map(|l| {
                let v = l.split_whitespace().nth(2)?.to_ascii_lowercase();
                let hex = |tag: &str| v.split('&').find_map(|p| p.rsplit('\\').next()?.strip_prefix(tag)).and_then(|h| u32::from_str_radix(h, 16).ok());
                Some((hex("ven_")?, hex("dev_")?))
            })
            .collect();
        if ids.is_empty() || !text.contains("qwMemorySize") {
            eprintln!("skipping: the registry lists no display adapter memory here");
            return;
        }
        let found: Vec<_> = ids.iter().map(|&(v, d)| (v, d, vram_in_registry(&text, v, d).map(|b| b >> 20))).collect();
        eprintln!("registry adapters (vendor, device, MiB): {found:x?}");
        assert!(found.iter().any(|(_, _, m)| m.is_some_and(|m| m >= 256)), "{found:?}");
    }

    #[test]
    fn video_memory_is_read_from_the_matching_drm_card() {
        let dir = std::env::temp_dir().join(format!("effectcraft-memcap-{}", std::process::id()));
        let card = |name: &str, vendor: &str, device: &str, vram: Option<&str>| {
            let dev = dir.join(name).join("device");
            std::fs::create_dir_all(&dev).unwrap();
            std::fs::write(dev.join("vendor"), vendor).unwrap();
            std::fs::write(dev.join("device"), device).unwrap();
            if let Some(v) = vram {
                std::fs::write(dev.join("mem_info_vram_total"), v).unwrap();
            }
        };
        // An integrated Intel GPU (no amdgpu file), the RX 550 and a connector entry.
        card("card0", "0x8086\n", "0x9bc5\n", None);
        card("card1", "0x1002\n", "0x699f\n", Some("4294967296\n"));
        std::fs::create_dir_all(dir.join("card1-DP-1")).unwrap();
        assert_eq!(vram_in_sysfs(&dir, 0x1002, 0x699f, ""), Some(4 * GIB));
        assert_eq!(vram_in_sysfs(&dir, 0x8086, 0x9bc5, ""), None, "no mem_info_vram_total");
        assert_eq!(vram_in_sysfs(&dir, 0x1002, 0x73bf, ""), None, "no such card");
        assert_eq!(vram_in_sysfs(&dir.join("missing"), 0x1002, 0x699f, ""), None);
        // A 2 GB RX 550 next to the 4 GB one: same ids, told apart by PCI address.
        card("card2", "0x1002\n", "0x699f\n", Some("2147483648\n"));
        std::fs::write(dir.join("card1/device/uevent"), "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:01:00.0\n").unwrap();
        std::fs::write(dir.join("card2/device/uevent"), "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n").unwrap();
        assert_eq!(vram_in_sysfs(&dir, 0x1002, 0x699f, "0000:01:00.0"), Some(4 * GIB));
        assert_eq!(vram_in_sysfs(&dir, 0x1002, 0x699f, "0000:03:00.0"), Some(2 * GIB));
        assert_eq!(vram_in_sysfs(&dir, 0x1002, 0x699f, ""), Some(2 * GIB), "unknown address: the smaller card");
        assert_eq!(vram_in_sysfs(&dir, 0x1002, 0x699f, "0000:09:00.0"), Some(2 * GIB), "no such address: the smaller card");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
