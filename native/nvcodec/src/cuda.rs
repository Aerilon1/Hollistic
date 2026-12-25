//! The CUDA driver API (`nvcuda.dll`, part of every NVIDIA driver): one primary context on the
//! NVIDIA GPU in the lowest PCI slot (the RTX 5060 Ti here, whichever card CUDA lists
//! first), device buffers and 2D copies.

use std::ffi::{c_char, c_void};
use std::marker::PhantomData;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use libloading::Library;

use crate::blob::Blob;
use crate::layout::cuda as L;
use crate::recover::{self, Fresh, Gen, Kind, Next, State, Use};
use crate::{Error, Result};

type CuInit = unsafe extern "system" fn(u32) -> i32;
type CuDeviceGetCount = unsafe extern "system" fn(*mut i32) -> i32;
type CuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
type CuDeviceGetName = unsafe extern "system" fn(*mut c_char, i32, i32) -> i32;
/// `cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev)`, e.g. "00000000:01:00.0".
type CuDeviceGetPciBusId = unsafe extern "system" fn(*mut c_char, i32, i32) -> i32;
type CuPrimaryCtxRetain = unsafe extern "system" fn(*mut *mut c_void, i32) -> i32;
type CuCtxPush = unsafe extern "system" fn(*mut c_void) -> i32;
type CuCtxPop = unsafe extern "system" fn(*mut *mut c_void) -> i32;
type CuMemAllocPitch = unsafe extern "system" fn(*mut u64, *mut usize, usize, usize, u32) -> i32;
type CuMemFree = unsafe extern "system" fn(u64) -> i32;
type CuMemcpy2D = unsafe extern "system" fn(*const c_void) -> i32;
type CuGetErrorName = unsafe extern "system" fn(i32, *mut *const c_char) -> i32;
type CuMemAllocHost = unsafe extern "system" fn(*mut *mut c_void, usize) -> i32;
type CuMemFreeHost = unsafe extern "system" fn(*mut c_void) -> i32;
/// `cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev)`.
type CuDeviceGetAttribute = unsafe extern "system" fn(*mut i32, i32, i32) -> i32;
/// `cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev)` (CUDA driver API; not in
/// dynlink_cuda.h).
type CuDeviceTotalMem = unsafe extern "system" fn(*mut usize, i32) -> i32;
/// `cuDriverGetVersion(int *driverVersion)`: 1000 × major + 10 × minor (13020 =
/// CUDA 13.2).
type CuDriverGetVersion = unsafe extern "system" fn(*mut i32) -> i32;
/// `cuCtxSynchronize(void)`: waits for the current context's work ([`CHECK_ENV`]).
type CuCtxSynchronize = unsafe extern "system" fn() -> i32;
/// `cuDevicePrimaryCtxReset_v2(CUdevice)` / `cuDevicePrimaryCtxRelease_v2(CUdevice)`.
type CuPrimaryCtxReset = unsafe extern "system" fn(i32) -> i32;
type CuPrimaryCtxRelease = unsafe extern "system" fn(i32) -> i32;
/// Hollistic: `cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev)` and
/// `cuCtxDestroy_v2(CUcontext ctx)`, for a context beside a faulted one a stalled session holds.
type CuCtxCreate = unsafe extern "system" fn(*mut *mut c_void, u32, i32) -> i32;
type CuCtxDestroy = unsafe extern "system" fn(*mut c_void) -> i32;

/// The test hook ([`crate::inject_fault`]): the next driver result checked reads
/// `CUDA_ERROR_ILLEGAL_ADDRESS`.
pub(crate) static INJECT: AtomicBool = AtomicBool::new(false);

/// Where the reset's log line goes ([`crate::set_log`]; standard error until set).
pub(crate) static LOG: OnceLock<fn(&str)> = OnceLock::new();

fn log_line(line: &str) {
    match LOG.get() {
        Some(f) => f(line),
        None => eprintln!("{line}"),
    }
}

/// Diagnostics for a CUDA fault in the codecs, read once per process:
/// `sync` waits for the GPU after every NVDEC / NVENC call that touches video memory, so the
/// call whose work faults is the one that reports it (a fault is sticky: otherwise whichever call
/// comes next in the context reports it); `sync-decode`, `sync-map`, `sync-encode`,
/// `sync-destroy` wait only at those calls ([`Site`]); `serial` lets one thread at a time use the
/// context. Words combine: `sync-map,serial`. Unset on users' machines.
pub const CHECK_ENV: &str = "EFFECTCRAFT_NVCODEC_CHECK";

/// The parsed [`CHECK_ENV`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Check {
    /// The [`Site`]s that wait (bits).
    pub sync: u8,
    pub serial: bool,
}

/// Where the `sync` check waits: after `cuvidDecodePicture`, after mapping /
/// copying / unmapping a decoded picture, around NVENC's upload and encode, before a hardware
/// decoder is destroyed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    Decode = 1,
    Map = 2,
    Encode = 4,
    Destroy = 8,
}

impl Check {
    pub fn parse(spec: &str) -> Check {
        let has = |w: &str| spec.split([',', ' ', ';']).any(|s| s.trim().eq_ignore_ascii_case(w));
        let site = |w: &str, s: Site| if has(w) { s as u8 } else { 0 };
        let all = if has("sync") { 0xf } else { 0 };
        let sync =
            all | site("sync-decode", Site::Decode) | site("sync-map", Site::Map) | site("sync-encode", Site::Encode) | site("sync-destroy", Site::Destroy);
        Check { sync, serial: has("serial") }
    }

    pub fn get() -> Check {
        static CHECK: OnceLock<Check> = OnceLock::new();
        *CHECK.get_or_init(|| std::env::var(CHECK_ENV).map(|v| Check::parse(&v)).unwrap_or_default())
    }
}

/// `serial`: the thread using the context and how deep (pushes nest).
static SERIAL: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)> = std::sync::Mutex::new((None, 0));
static SERIAL_FREE: std::sync::Condvar = std::sync::Condvar::new();

fn serial_enter() {
    let me = std::thread::current().id();
    let mut g = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    while g.0.is_some_and(|t| t != me) {
        g = SERIAL_FREE.wait(g).unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    *g = (Some(me), g.1 + 1);
}

fn serial_leave() {
    let mut g = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    g.1 = g.1.saturating_sub(1);
    if g.1 == 0 {
        g.0 = None;
        SERIAL_FREE.notify_all();
    }
}

/// The loaded driver and the shared context.
pub(crate) struct Cuda {
    _lib: Library,
    ctx_push: CuCtxPush,
    ctx_pop: CuCtxPop,
    mem_alloc_pitch: CuMemAllocPitch,
    mem_free: CuMemFree,
    memcpy_2d: CuMemcpy2D,
    error_name: CuGetErrorName,
    mem_alloc_host: CuMemAllocHost,
    mem_free_host: CuMemFreeHost,
    /// For [`Cuda::settle`] (`None`: the driver lacks it).
    ctx_sync: Option<CuCtxSynchronize>,
    /// The primary context's handle, generation and fault state ([`recover`]),
    /// and what resets it (`None`: the driver lacks it, so a fault keeps the codecs off).
    state: std::sync::Mutex<State>,
    retain: CuPrimaryCtxRetain,
    ctx_reset: Option<CuPrimaryCtxReset>,
    ctx_release: Option<CuPrimaryCtxRelease>,
    /// Hollistic: what makes a context beside a faulted one ([`Next::Replace`]; `None`: the
    /// driver lacks them, so such a fault keeps the codecs off).
    ctx_create: Option<CuCtxCreate>,
    ctx_destroy: Option<CuCtxDestroy>,
    dev: i32,
    /// The GPU's name, e.g. "NVIDIA GeForce RTX 5060 Ti".
    pub name: String,
    /// Its PCI bus id ("" when the driver doesn't say).
    pub pci_bus_id: String,
    /// How many CUDA devices there are, and whether the lowest-slot rule chose this one
    /// (else ordinal 0): the log says which.
    devices: usize,
    by_slot: bool,
    /// Compute capability, total memory and the driver's CUDA version (`None`
    /// where the driver didn't say), for [`crate::device_facts`].
    pub compute: Option<(u32, u32)>,
    pub total_memory: Option<u64>,
    pub driver_version: Option<u32>,
}

/// Look up `name` in `lib` as a function of type `T`.
///
/// # Safety
/// `T` must be the function's real signature.
unsafe fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    // SAFETY: the caller guarantees `T` matches the exported function.
    let s = unsafe { lib.get::<T>(name) }.map_err(|e| Error(format!("{}: {e}", String::from_utf8_lossy(name))))?;
    Ok(*s)
}

/// The lowercase PCI bus id of CUDA device `ordinal` (`None`: not available).
///
/// # Safety
/// `get` and `pci` must be the driver's `cuDeviceGet` / `cuDeviceGetPCIBusId` and the driver initialised.
unsafe fn bus_id(pci: Option<CuDeviceGetPciBusId>, get: CuDeviceGet, ordinal: i32) -> Option<String> {
    let pci = pci?;
    let mut dev = 0i32;
    let mut buf = [0 as c_char; 64];
    // SAFETY: valid out-pointers; `buf` is as long as the length passed.
    let ok = unsafe { get(&mut dev, ordinal) == L::SUCCESS as i32 && pci(buf.as_mut_ptr(), buf.len() as i32, dev) == L::SUCCESS as i32 };
    if !ok {
        return None;
    }
    let bytes: Vec<u8> = buf.iter().take_while(|&&b| b != 0).map(|&b| b as u8).collect();
    let id = String::from_utf8_lossy(&bytes).trim().to_lowercase();
    (!id.is_empty()).then_some(id)
}

/// The index of the device in the lowest PCI slot, when every device has a bus id
/// (the ids are fixed-width hex, so they compare as strings): the rule of `effectcraft_gpu`'s
/// `primary_index`, applied to CUDA's devices. `None` (then ordinal 0) when any bus id is unknown.
fn lowest_slot(buses: &[Option<String>]) -> Option<usize> {
    let all: Option<Vec<&String>> = buses.iter().map(Option::as_ref).collect();
    all?.into_iter().enumerate().min_by(|a, b| a.1.cmp(b.1)).map(|(i, _)| i)
}

/// Hollistic: a CUDA device's name, lowercase PCI bus id and memory ([`cards`]).
pub(crate) type Card = (String, String, Option<u64>);

/// Hollistic: every CUDA device's name, lowercase PCI bus id ("" when unknown) and memory
/// (`None`: the driver didn't say), read once per process with `cuInit` and the device queries
/// only. Unlike [`Cuda::get`] it creates no context, so nothing is allocated on any card.
pub(crate) fn cards() -> Result<Vec<Card>> {
    static CARDS: OnceLock<std::result::Result<Vec<Card>, String>> = OnceLock::new();
    CARDS.get_or_init(|| list_cards().map_err(|e| e.0)).clone().map_err(Error)
}

fn list_cards() -> Result<Vec<Card>> {
    // SAFETY: as in `Cuda::load`: loading the driver's CUDA library runs its DllMain only.
    let lib = unsafe { Library::new("nvcuda.dll") }.map_err(|e| Error(format!("no NVIDIA driver (nvcuda.dll): {e}")))?;
    // SAFETY: the signatures match the CUDA driver API (dynlink_cuda.h, the _v2 entry points).
    let (init, count, get, get_name) = unsafe {
        (
            sym::<CuInit>(&lib, b"cuInit\0")?,
            sym::<CuDeviceGetCount>(&lib, b"cuDeviceGetCount\0")?,
            sym::<CuDeviceGet>(&lib, b"cuDeviceGet\0")?,
            sym::<CuDeviceGetName>(&lib, b"cuDeviceGetName\0")?,
        )
    };
    // SAFETY: the signatures match the CUDA driver API (cuDeviceGetPCIBusId, cuDeviceTotalMem_v2);
    // both optional, as in `Cuda::load`.
    let (pci, total_mem) =
        unsafe { (sym::<CuDeviceGetPciBusId>(&lib, b"cuDeviceGetPCIBusId\0").ok(), sym::<CuDeviceTotalMem>(&lib, b"cuDeviceTotalMem_v2\0").ok()) };
    let ok = |r: i32, what: &str| if r == L::SUCCESS as i32 { Ok(()) } else { Err(Error(format!("{what}: error {r}"))) };
    // SAFETY: plain driver calls with valid out-pointers; `name` is as long as the length passed.
    unsafe {
        ok(init(0), "cuInit")?;
        let mut n = 0i32;
        ok(count(&mut n), "cuDeviceGetCount")?;
        let mut out = Vec::new();
        for ordinal in 0..n.clamp(0, 64) {
            let mut dev = 0i32;
            if get(&mut dev, ordinal) != L::SUCCESS as i32 {
                continue;
            }
            let mut name = [0 as c_char; 128];
            let name = if get_name(name.as_mut_ptr(), name.len() as i32, dev) == L::SUCCESS as i32 {
                let bytes: Vec<u8> = name.iter().take_while(|&&b| b != 0).map(|&b| b as u8).collect();
                String::from_utf8_lossy(&bytes).trim().to_string()
            } else {
                String::new()
            };
            let mut bytes = 0usize;
            let total = total_mem.filter(|f| f(&mut bytes, dev) == L::SUCCESS as i32 && bytes > 0).map(|_| bytes as u64);
            out.push((name, bus_id(pci, get, ordinal).unwrap_or_default(), total));
        }
        // The library stays loaded for the process (as `Cuda`'s does): unloading the driver's DLL
        // after cuInit is not something CUDA applications do.
        std::mem::forget(lib);
        Ok(out)
    }
}

impl Cuda {
    /// The process-wide CUDA context, created on first use.
    pub fn get() -> Result<&'static Cuda> {
        static CUDA: OnceLock<std::result::Result<Cuda, String>> = OnceLock::new();
        CUDA.get_or_init(|| Cuda::load().map_err(|e| e.0)).as_ref().map_err(|e| Error(e.clone()))
    }

    fn load() -> Result<Cuda> {
        // SAFETY: loading the NVIDIA driver's CUDA library runs its DllMain, which is what
        // every CUDA application does; nothing else in the process depends on it.
        let lib = unsafe { Library::new("nvcuda.dll") }.map_err(|e| Error(format!("no NVIDIA driver (nvcuda.dll): {e}")))?;
        // SAFETY: the signatures match the CUDA driver API (dynlink_cuda.h, the _v2 entry points).
        let (init, count, get, get_name, retain, ctx_push, ctx_pop, mem_alloc_pitch, mem_free, memcpy_2d, error_name, mem_alloc_host, mem_free_host) = unsafe {
            (
                sym::<CuInit>(&lib, b"cuInit\0")?,
                sym::<CuDeviceGetCount>(&lib, b"cuDeviceGetCount\0")?,
                sym::<CuDeviceGet>(&lib, b"cuDeviceGet\0")?,
                sym::<CuDeviceGetName>(&lib, b"cuDeviceGetName\0")?,
                sym::<CuPrimaryCtxRetain>(&lib, b"cuDevicePrimaryCtxRetain\0")?,
                sym::<CuCtxPush>(&lib, b"cuCtxPushCurrent_v2\0")?,
                sym::<CuCtxPop>(&lib, b"cuCtxPopCurrent_v2\0")?,
                sym::<CuMemAllocPitch>(&lib, b"cuMemAllocPitch_v2\0")?,
                sym::<CuMemFree>(&lib, b"cuMemFree_v2\0")?,
                sym::<CuMemcpy2D>(&lib, b"cuMemcpy2D_v2\0")?,
                sym::<CuGetErrorName>(&lib, b"cuGetErrorName\0")?,
                // Not in dynlink_cuda.h; CUDA driver API: cuMemAllocHost_v2(void**, size_t), cuMemFreeHost(void*).
                sym::<CuMemAllocHost>(&lib, b"cuMemAllocHost_v2\0")?,
                sym::<CuMemFreeHost>(&lib, b"cuMemFreeHost\0")?,
            )
        };
        // optional: a driver without it keeps CUDA's ordinal 0.
        // SAFETY: the signature matches the CUDA driver API (cuDeviceGetPCIBusId).
        let pci = unsafe { sym::<CuDeviceGetPciBusId>(&lib, b"cuDeviceGetPCIBusId\0") }.ok();
        // Optional, for the `sync` check only.
        // SAFETY: the signature matches the CUDA driver API (cuCtxSynchronize).
        let ctx_sync = unsafe { sym::<CuCtxSynchronize>(&lib, b"cuCtxSynchronize\0") }.ok();
        // optional: without them a fault keeps the codecs off for the process.
        // SAFETY: the signatures match the CUDA driver API (cuDevicePrimaryCtxReset_v2,
        // cuDevicePrimaryCtxRelease_v2; the unversioned names on older drivers).
        let (ctx_reset, ctx_release) = unsafe {
            (
                sym::<CuPrimaryCtxReset>(&lib, b"cuDevicePrimaryCtxReset_v2\0").or_else(|_| sym::<CuPrimaryCtxReset>(&lib, b"cuDevicePrimaryCtxReset\0")).ok(),
                sym::<CuPrimaryCtxRelease>(&lib, b"cuDevicePrimaryCtxRelease_v2\0")
                    .or_else(|_| sym::<CuPrimaryCtxRelease>(&lib, b"cuDevicePrimaryCtxRelease\0"))
                    .ok(),
            )
        };
        // Hollistic: optional, as the reset: without them a stalled session keeps the codecs off.
        // SAFETY: the signatures match the CUDA driver API (cuCtxCreate_v2, cuCtxDestroy_v2).
        let (ctx_create, ctx_destroy) = unsafe { (sym::<CuCtxCreate>(&lib, b"cuCtxCreate_v2\0").ok(), sym::<CuCtxDestroy>(&lib, b"cuCtxDestroy_v2\0").ok()) };
        let mut c = Cuda {
            ctx_sync,
            ctx_create,
            ctx_destroy,
            state: std::sync::Mutex::new(State::new(0)),
            retain,
            ctx_reset,
            ctx_release,
            dev: 0,
            _lib: lib,
            ctx_push,
            ctx_pop,
            mem_alloc_pitch,
            mem_free,
            memcpy_2d,
            error_name,
            mem_alloc_host,
            mem_free_host,
            name: String::new(),
            pci_bus_id: String::new(),
            devices: 0,
            by_slot: false,
            compute: None,
            total_memory: None,
            driver_version: None,
        };
        // Optional, as the bus id: a driver without one leaves that fact unknown.
        // SAFETY: the signatures match the CUDA driver API (cuDeviceGetAttribute,
        // cuDeviceTotalMem_v2, cuDriverGetVersion).
        let (attr, total_mem, driver_version) = unsafe {
            (
                sym::<CuDeviceGetAttribute>(&c._lib, b"cuDeviceGetAttribute\0").ok(),
                sym::<CuDeviceTotalMem>(&c._lib, b"cuDeviceTotalMem_v2\0").ok(),
                sym::<CuDriverGetVersion>(&c._lib, b"cuDriverGetVersion\0").ok(),
            )
        };
        // SAFETY: plain driver calls with valid out-pointers.
        unsafe {
            c.check(init(0), "cuInit")?;
            let mut n = 0i32;
            c.check(count(&mut n), "cuDeviceGetCount")?;
            if n < 1 {
                return Err(Error("no CUDA device".into()));
            }
            // The device in the lowest PCI slot (the rule `effectcraft_gpu` uses for the
            // window), not CUDA's ordinal 0: its default order lists the fastest card first, and that
            // flipped between the RTX 5060 Ti and the 2080 Ti across boots. Any device whose bus id is
            // unknown: ordinal 0, as before.
            let buses: Vec<Option<String>> = (0..n).map(|i| bus_id(pci, get, i)).collect();
            let picked = lowest_slot(&buses);
            let ordinal = picked.unwrap_or(0);
            (c.devices, c.by_slot) = (buses.len(), picked.is_some());
            let mut dev = 0i32;
            c.check(get(&mut dev, ordinal as i32), "cuDeviceGet")?;
            c.dev = dev;
            c.pci_bus_id = buses.get(ordinal).cloned().flatten().unwrap_or_default();
            let mut name = [0 as c_char; 128];
            if get_name(name.as_mut_ptr(), name.len() as i32, dev) == L::SUCCESS as i32 {
                let bytes: Vec<u8> = name.iter().take_while(|&&b| b != 0).map(|&b| b as u8).collect();
                c.name = String::from_utf8_lossy(&bytes).into_owned();
            }
            // The device's facts (plain driver calls with valid out-pointers).
            if let Some(attr) = attr {
                let (mut major, mut minor) = (0i32, 0i32);
                if attr(&mut major, L::ATTR_COMPUTE_MAJOR as i32, dev) == L::SUCCESS as i32
                    && attr(&mut minor, L::ATTR_COMPUTE_MINOR as i32, dev) == L::SUCCESS as i32
                    && major > 0
                {
                    c.compute = Some((major as u32, minor.max(0) as u32));
                }
            }
            if let Some(total_mem) = total_mem {
                let mut bytes = 0usize;
                if total_mem(&mut bytes, dev) == L::SUCCESS as i32 && bytes > 0 {
                    c.total_memory = Some(bytes as u64);
                }
            }
            if let Some(driver_version) = driver_version {
                let mut v = 0i32;
                if driver_version(&mut v) == L::SUCCESS as i32 && v > 0 {
                    c.driver_version = Some(v as u32);
                }
            }
            let mut ctx: *mut c_void = std::ptr::null_mut();
            c.check(retain(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            if ctx.is_null() {
                return Err(Error("no CUDA context".into()));
            }
            c.state = std::sync::Mutex::new(State::new(ctx as usize));
        }
        Ok(c)
    }

    /// The PCI bus id of the GPU in use (e.g. "00000000:01:00.0"; "" when unknown).
    pub fn bus_id(&self) -> &str {
        &self.pci_bus_id
    }

    /// Which rule chose this device, for the log (see [`pick_note`]).
    pub fn pick(&self) -> String {
        pick_note(self.devices, self.by_slot)
    }

    /// The context handle (what NVENC's CUDA device type takes; call it inside [`Cuda::enter`]).
    pub fn context(&self) -> *mut c_void {
        self.lock().ctx as *mut c_void
    }

    /// The context state.
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The driver's name for result `r` ("CUDA_ERROR_ILLEGAL_ADDRESS").
    fn describe(&self, r: i32) -> String {
        let mut p: *const c_char = std::ptr::null();
        // SAFETY: cuGetErrorName writes a pointer to a static string (or leaves it null).
        unsafe {
            if (self.error_name)(r, &mut p) == 0 && !p.is_null() { std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned() } else { format!("error {r}") }
        }
    }

    /// `Err` with the driver's error name unless `r` is `CUDA_SUCCESS`.
    /// A sticky result ([`recover::sticky`]) marks the context faulted.
    pub fn check(&self, r: i32, what: &str) -> Result<()> {
        let r = if INJECT.swap(false, Ordering::AcqRel) { recover::ILLEGAL_ADDRESS } else { r };
        if r == L::SUCCESS as i32 {
            return Ok(());
        }
        let msg = format!("{what}: {}", self.describe(r));
        if recover::sticky(r) {
            let off = self.lock().fault(&msg, std::time::Instant::now());
            if let Some(line) = off {
                log_line(&line);
            }
        }
        Err(Error(msg))
    }

    /// The generation a new session opens in: the current one, after resetting it
    /// when it faulted and nothing uses it any more ([`recover`]). `Err` while it is still in use
    /// (software for now) or when the hardware codecs are off.
    pub fn open(&self) -> Result<Gen> {
        let mut s = self.lock();
        match s.next() {
            Next::Healthy => Ok(s.epoch),
            Next::Wait(why) => Err(Error(why)),
            Next::Off(why) => Err(Error(format!("CUDA: hardware codecs are off for this session: {why}"))),
            next @ (Next::Reset | Next::Replace) => {
                // Hollistic: a context a stalled session holds is left as it is, and one made by
                // `cuCtxCreate` (not the primary one) is destroyed and made again.
                let (r, how) = match next {
                    Next::Replace => (self.create_context(), Fresh::Replace),
                    _ if s.created => (self.recreate_context(s.ctx), Fresh::Reset),
                    _ => (self.reset_context(), Fresh::Reset),
                };
                let line = s.reset_done(r, how, std::time::Instant::now());
                log_line(&line);
                match s.off() {
                    Some(why) => Err(Error(format!("CUDA: hardware codecs are off for this session: {why}"))),
                    None => Ok(s.epoch),
                }
            }
        }
    }

    /// Reset the primary context and retain it afresh: the new handle. Called by
    /// [`Cuda::open`] under the state lock with no call in flight and no encoder open.
    fn reset_context(&self) -> std::result::Result<usize, String> {
        let (Some(reset), Some(release)) = (self.ctx_reset, self.ctx_release) else {
            return Err("the driver has no cuDevicePrimaryCtxReset".into());
        };
        // SAFETY: plain driver calls on the device the context was retained on. Nothing uses the
        // context: no thread is inside a call section (`in_flight` is 0, and the lock held keeps
        // new ones out), no encoder session is open, and every other session and buffer of the old
        // generation is refused from now on (`State::may_enter`), so none touches its memory or
        // handles again. The reset keeps our retain, so it is released before the fresh retain.
        unsafe {
            let r = reset(self.dev);
            if r != L::SUCCESS as i32 {
                return Err(format!("cuDevicePrimaryCtxReset: {}", self.describe(r)));
            }
            let _ = release(self.dev);
            let mut ctx: *mut c_void = std::ptr::null_mut();
            let r = (self.retain)(&mut ctx, self.dev);
            if r != L::SUCCESS as i32 {
                return Err(format!("cuDevicePrimaryCtxRetain: {}", self.describe(r)));
            }
            if ctx.is_null() {
                return Err("cuDevicePrimaryCtxRetain: no context".into());
            }
            Ok(ctx as usize)
        }
    }

    /// Hollistic: a new context on the device, beside the faulted one ([`Next::Replace`]): the
    /// faulted one is never touched again, since a stalled session in it may still run. Called
    /// by [`Cuda::open`] under the state lock with no call in flight and no encoder open.
    fn create_context(&self) -> std::result::Result<usize, String> {
        let Some(create) = self.ctx_create else {
            return Err("the driver has no cuCtxCreate".into());
        };
        let mut ctx: *mut c_void = std::ptr::null_mut();
        // SAFETY: a plain driver call with a valid out-pointer on the device in use. It makes the
        // new context current on this thread, and the pop right after takes it off again, so
        // the thread is left as it was: every use pushes the context it needs (`enter_at`).
        unsafe {
            let r = create(&mut ctx, 0, self.dev);
            if r != L::SUCCESS as i32 {
                return Err(format!("cuCtxCreate: {}", self.describe(r)));
            }
            if ctx.is_null() {
                return Err("cuCtxCreate: no context".into());
            }
            let mut popped: *mut c_void = std::ptr::null_mut();
            let _ = (self.ctx_pop)(&mut popped);
        }
        Ok(ctx as usize)
    }

    /// Hollistic: a context [`Cuda::create_context`] made faulted with no stalled session in it:
    /// destroy it and make another. Called by [`Cuda::open`] under the state lock with no call in
    /// flight and no encoder open.
    fn recreate_context(&self, old: usize) -> std::result::Result<usize, String> {
        let Some(destroy) = self.ctx_destroy else {
            return Err("the driver has no cuCtxDestroy".into());
        };
        // SAFETY: `old` is the created context of the generation that just faulted. Nothing uses
        // it: no thread is inside a call section (`in_flight` is 0, and the lock held keeps new
        // ones out), no encoder session is open, no stalled session holds it, and every other
        // session and buffer of that generation is refused from now on (`State::may_enter`).
        let r = unsafe { destroy(old as *mut c_void) };
        if r != L::SUCCESS as i32 {
            return Err(format!("cuCtxDestroy: {}", self.describe(r)));
        }
        self.create_context()
    }

    /// A session of `epoch` and `kind` is open until the lease drops (`Err`: the
    /// context was reset since `epoch`).
    pub fn lease(&'static self, epoch: Gen, kind: Kind) -> Result<Lease> {
        let mut s = self.lock();
        if s.epoch != epoch {
            return Err(Error("CUDA: the GPU context was reset while the session opened".into()));
        }
        s.open(kind);
        Ok(Lease { cuda: self, epoch, kind })
    }

    /// A session of `epoch` can't work any more (its context faulted or was reset).
    pub fn lost(&self, epoch: Gen) -> bool {
        self.lock().lost(epoch)
    }

    /// The current context faulted and isn't reset yet, or the codecs are off.
    pub fn faulted(&self) -> bool {
        self.lock().faulted()
    }

    /// A session of `epoch` stalled (the GPU may still run it): that context is
    /// never reset ([`State::hold`]; holding twice is harmless).
    pub fn hold(&self, epoch: Gen) {
        self.lock().hold(epoch);
    }

    /// Hollistic: tests ([`crate::inject_stall`]): hold the current generation as a stalled session does.
    pub fn hold_current(&self) {
        let mut s = self.lock();
        let epoch = s.epoch;
        s.hold(epoch);
    }

    /// tests: stalled sessions holding the current generation's reset off.
    #[cfg(test)]
    pub fn held(&self) -> usize {
        self.lock().held()
    }

    /// Successful resets in this process.
    pub fn resets(&self) -> u64 {
        self.lock().resets
    }

    /// Why the hardware codecs are off for the process (`None`: they aren't).
    pub fn off(&self) -> Option<String> {
        self.lock().off().map(str::to_string)
    }

    /// Make the context current on this thread until the guard drops: a one-off call in the
    /// current generation (reset first when it faulted, [`Cuda::open`]).
    pub fn enter(&self) -> Result<CtxGuard<'_>> {
        let epoch = self.open()?;
        self.enter_at(epoch, Use::Work)
    }

    /// [`Cuda::enter`] for a session or buffer of `epoch`: refused once that
    /// generation was reset, and for work once it faulted ([`State::may_enter`]).
    pub fn enter_at(&self, epoch: Gen, use_: Use) -> Result<CtxGuard<'_>> {
        let serial = Check::get().serial;
        if serial {
            serial_enter();
        }
        let entered = {
            let mut s = self.lock();
            s.may_enter(epoch, use_).map(|()| {
                s.in_flight += 1;
                s.ctx
            })
        };
        let ctx = match entered {
            Ok(ctx) => ctx,
            Err(e) => {
                if serial {
                    serial_leave();
                }
                return Err(Error(e));
            }
        };
        // SAFETY: the context lives until a reset, and none happens while this section is in
        // flight (`State::next`).
        if let Err(e) = self.check(unsafe { (self.ctx_push)(ctx as *mut c_void) }, "cuCtxPushCurrent") {
            self.leave();
            if serial {
                serial_leave();
            }
            return Err(e);
        }
        Ok(CtxGuard(self, serial, PhantomData))
    }

    /// A call section ended.
    fn leave(&self) {
        let mut s = self.lock();
        s.in_flight = s.in_flight.saturating_sub(1);
    }

    /// The current generation (inside a call section: that section's).
    fn epoch(&self) -> Gen {
        self.lock().epoch
    }

    /// With the `sync` check at `site` ([`CHECK_ENV`]), wait for the context's work
    /// after `what` and report a fault as that call's (needs [`Cuda::enter`]); otherwise nothing.
    pub fn settle(&self, site: Site, what: &str) -> Result<()> {
        match self.ctx_sync {
            Some(sync) if Check::get().sync & site as u8 != 0 => {
                // SAFETY: a plain driver call on the current context.
                self.check(unsafe { sync() }, &format!("cuCtxSynchronize after {what}"))
            }
            _ => Ok(()),
        }
    }

    /// A pitched device buffer of `rows` rows of `row_bytes` bytes (needs [`Cuda::enter`]).
    pub fn alloc_pitch(&'static self, row_bytes: usize, rows: usize) -> Result<DeviceBuf> {
        let (mut ptr, mut pitch) = (0u64, 0usize);
        // SAFETY: valid out-pointers; the element size 16 is one CUDA accepts.
        self.check(unsafe { (self.mem_alloc_pitch)(&mut ptr, &mut pitch, row_bytes, rows, 16) }, "cuMemAllocPitch")?;
        Ok(DeviceBuf { cuda: self, epoch: self.epoch(), ptr, pitch })
    }

    /// Page-locked host memory of `len` bytes, zeroed (fast device-to-host copies; needs
    /// [`Cuda::enter`]).
    pub fn alloc_host(&'static self, len: usize) -> Result<HostBuf> {
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid out-pointer; the driver returns `len` bytes of pinned memory or fails.
        self.check(unsafe { (self.mem_alloc_host)(&mut p, len.max(1)) }, "cuMemAllocHost")?;
        if p.is_null() {
            return Err(Error("cuMemAllocHost returned null".into()));
        }
        // SAFETY: freshly allocated and `len` bytes long; zeroing initialises every byte.
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, len) };
        Ok(HostBuf { cuda: self, epoch: self.epoch(), ptr: p, len })
    }

    /// Copy `rows` rows of `row_bytes` from host memory (`src`, rows `src_pitch` apart) to the
    /// device at `dst` (rows `dst_pitch` apart). Needs [`Cuda::enter`].
    ///
    /// # Safety
    /// `dst` must be a live device allocation in this context of at least `rows` rows of
    /// `dst_pitch` bytes that the GPU isn't reading (the source side is checked here).
    pub unsafe fn upload(&self, src: &[u8], src_pitch: usize, dst: u64, dst_pitch: usize, row_bytes: usize, rows: usize) -> Result<()> {
        if rows == 0 || src.len() < src_pitch.saturating_mul(rows - 1).saturating_add(row_bytes) {
            return Err(Error("upload: source too small".into()));
        }
        let mut c = Blob::<{ L::MEMCPY2D_SIZE }>::zeroed();
        c.set_u32(L::CPY_SRC_MEMORY_TYPE, L::MEMORYTYPE_HOST);
        c.set_ptr(L::CPY_SRC_HOST, src.as_ptr().cast());
        c.set_u64(L::CPY_SRC_PITCH, src_pitch as u64);
        c.set_u32(L::CPY_DST_MEMORY_TYPE, L::MEMORYTYPE_DEVICE);
        c.set_u64(L::CPY_DST_DEVICE, dst);
        c.set_u64(L::CPY_DST_PITCH, dst_pitch as u64);
        c.set_u64(L::CPY_WIDTH_BYTES, row_bytes as u64);
        c.set_u64(L::CPY_HEIGHT, rows as u64);
        // SAFETY: the source range was checked above; the caller guarantees the destination.
        self.check(unsafe { (self.memcpy_2d)(c.as_ptr()) }, "cuMemcpy2D (upload)")
    }

    /// Copy `rows` rows of `row_bytes` from the device (`src`, rows `src_pitch` apart) into
    /// `dst` (tightly packed). Needs [`Cuda::enter`].
    ///
    /// # Safety
    /// `src` must be live device memory in this context (an allocation or a mapped surface) of
    /// at least `rows` rows of `src_pitch` bytes (the destination side is checked here).
    pub unsafe fn download(&self, src: u64, src_pitch: usize, dst: &mut [u8], row_bytes: usize, rows: usize) -> Result<()> {
        if dst.len() < row_bytes.saturating_mul(rows) {
            return Err(Error("download: destination too small".into()));
        }
        let mut c = Blob::<{ L::MEMCPY2D_SIZE }>::zeroed();
        c.set_u32(L::CPY_SRC_MEMORY_TYPE, L::MEMORYTYPE_DEVICE);
        c.set_u64(L::CPY_SRC_DEVICE, src);
        c.set_u64(L::CPY_SRC_PITCH, src_pitch as u64);
        c.set_u32(L::CPY_DST_MEMORY_TYPE, L::MEMORYTYPE_HOST);
        c.set_ptr(L::CPY_DST_HOST, dst.as_mut_ptr().cast());
        c.set_u64(L::CPY_DST_PITCH, row_bytes as u64);
        c.set_u64(L::CPY_WIDTH_BYTES, row_bytes as u64);
        c.set_u64(L::CPY_HEIGHT, rows as u64);
        // SAFETY: the destination range was checked above; the caller guarantees the source.
        self.check(unsafe { (self.memcpy_2d)(c.as_ptr()) }, "cuMemcpy2D (download)")
    }
}

/// The context is current on this thread; popped on drop. Not `Send`: the pop must happen on
/// the thread that pushed.
/// The `bool`: it holds the `serial` check's turn.
pub(crate) struct CtxGuard<'a>(&'a Cuda, bool, PhantomData<*const ()>);

impl Drop for CtxGuard<'_> {
    fn drop(&mut self) {
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: pops the context pushed by `Cuda::enter` on this thread.
        let _ = unsafe { (self.0.ctx_pop)(&mut p) };
        self.0.leave();
        if self.1 {
            serial_leave();
        }
    }
}

/// A pitched device allocation, freed on drop.
pub(crate) struct DeviceBuf {
    cuda: &'static Cuda,
    /// After a reset of its generation the memory is gone: not freed again.
    epoch: Gen,
    pub ptr: u64,
    pub pitch: usize,
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if let Ok(_g) = self.cuda.enter_at(self.epoch, Use::Cleanup) {
            // SAFETY: `ptr` came from cuMemAllocPitch and is freed once.
            let _ = unsafe { (self.cuda.mem_free)(self.ptr) };
        }
    }
}

// SAFETY: a CUDA primary context may be made current on any thread (push/pop around each use);
// the function pointers are plain driver entry points.
unsafe impl Send for Cuda {}
// SAFETY: as above; the struct is immutable after loading except the context state, which is
// behind its mutex.
unsafe impl Sync for Cuda {}
// SAFETY: a device pointer is just an address in the shared context.
unsafe impl Send for DeviceBuf {}

/// Page-locked host memory, freed on drop.
pub(crate) struct HostBuf {
    cuda: &'static Cuda,
    /// As [`DeviceBuf`]'s. Read and written only while its context can't be
    /// reset: a decoder's inside its calls, an encoder's while the encoder is open.
    epoch: Gen,
    ptr: *mut c_void,
    len: usize,
}

impl HostBuf {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` points at `len` initialised bytes owned by this buffer.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, borrowed mutably through `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        if let Ok(_g) = self.cuda.enter_at(self.epoch, Use::Cleanup) {
            // SAFETY: frees the allocation once.
            let _ = unsafe { (self.cuda.mem_free_host)(self.ptr) };
        }
    }
}

// SAFETY: plain memory owned by this buffer.
unsafe impl Send for HostBuf {}

/// An open hardware session, counted in its generation (an encoder's holds a
/// reset off, [`recover`]).
pub(crate) struct Lease {
    cuda: &'static Cuda,
    pub epoch: Gen,
    kind: Kind,
}

impl Lease {
    /// The session can't work any more ([`Cuda::lost`]).
    pub fn lost(&self) -> bool {
        self.cuda.lost(self.epoch)
    }

    /// The session is leaked after a stall (the GPU may still run it): its context is never reset
    /// ([`State::hold`]).
    pub fn hold(&self) {
        self.cuda.hold(self.epoch);
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.cuda.lock().close(self.epoch, self.kind);
    }
}

/// The rule that chose the CUDA device, as the log words it: `devices` CUDA devices,
/// `by_slot` = every bus id was known and [`lowest_slot`] picked, else CUDA's ordinal 0.
fn pick_note(devices: usize, by_slot: bool) -> String {
    match (devices, by_slot) {
        (0 | 1, _) => "the only CUDA device".to_string(),
        (n, true) => format!("the lowest PCI slot of {n} CUDA devices"),
        (n, false) => format!("CUDA device 0 of {n}: a bus id is unknown"),
    }
}

#[cfg(test)]
mod tests {
    use super::{Check, Site, lowest_slot, pick_note};

    /// The diagnostics knob: either word, both, any separator or case; unset or
    /// unknown words are off.
    #[test]
    fn the_check_knob_parses_its_words() {
        assert_eq!(Check::parse(""), Check::default());
        assert_eq!(Check::parse("sync"), Check { sync: 0xf, serial: false });
        assert_eq!(Check::parse("SERIAL"), Check { sync: 0, serial: true });
        assert_eq!(Check::parse("sync, serial"), Check { sync: 0xf, serial: true });
        assert_eq!(Check::parse("sync-map;sync-destroy"), Check { sync: Site::Map as u8 | Site::Destroy as u8, serial: false });
        assert_eq!(Check::parse("syncserial;fast"), Check::default());
    }

    fn ids(v: &[&str]) -> Vec<Option<String>> {
        v.iter().map(|s| (!s.is_empty()).then(|| s.to_string())).collect()
    }

    /// A video-memory ballast for reproducing codec faults under memory pressure:
    /// holds `EFFECTCRAFT_HOLD_GB` (default 12) GB of the codecs' GPU for `EFFECTCRAFT_HOLD_SECS`
    /// (default 300) seconds, in 256 MB blocks (each written once, so it is resident).
    /// `cargo test --profile gate --manifest-path native/nvcodec/Cargo.toml --lib hold_vram -- --ignored --nocapture`.
    #[test]
    #[ignore = "a video-memory ballast for reproducing faults, not a check"]
    fn hold_vram() {
        #![allow(clippy::unwrap_used)]
        let var = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (gb, secs) = (var("EFFECTCRAFT_HOLD_GB", 12), var("EFFECTCRAFT_HOLD_SECS", 300));
        let cuda = super::Cuda::get().unwrap();
        let _g = cuda.enter().unwrap();
        let block = vec![0x5au8; 1 << 20];
        let mut held = Vec::new();
        for _ in 0..gb * 4 {
            match cuda.alloc_pitch(1 << 20, 256) {
                Ok(b) => {
                    // SAFETY: `b` was just allocated for 256 rows of `b.pitch` ≥ 1 MB.
                    unsafe { cuda.upload(&block, 0, b.ptr, b.pitch, 1 << 20, 1) }.unwrap();
                    held.push(b);
                }
                Err(e) => {
                    eprintln!("stopped at {} MB: {e}", held.len() * 256);
                    break;
                }
            }
        }
        eprintln!("holding {} MB for {secs} s", held.len() * 256);
        std::thread::sleep(std::time::Duration::from_secs(secs));
    }

    /// The same two cards in both of CUDA's orders (the 5060 Ti at bus 01, the 2080 Ti
    /// at bus 05): the 5060 Ti is picked either way, and a lone card is device 0.
    #[test]
    fn the_device_in_the_lowest_pci_slot_is_used() {
        assert_eq!(lowest_slot(&ids(&["00000000:01:00.0", "00000000:05:00.0"])), Some(0));
        assert_eq!(lowest_slot(&ids(&["00000000:05:00.0", "00000000:01:00.0"])), Some(1));
        assert_eq!(lowest_slot(&ids(&["00000000:0a:00.0", "00000000:02:00.0"])), Some(1));
        assert_eq!(lowest_slot(&ids(&["00000000:01:00.0"])), Some(0));
    }

    /// A device without a bus id (or none at all): the caller keeps ordinal 0.
    #[test]
    fn an_unknown_bus_id_keeps_cudas_own_order() {
        assert_eq!(lowest_slot(&ids(&["00000000:05:00.0", ""])), None);
        assert_eq!(lowest_slot(&[]), None);
    }

    /// The log names the rule: lowest slot, the only device, or the ordinal-0 fallback.
    #[test]
    fn the_pick_is_worded_by_its_rule() {
        assert_eq!(pick_note(2, true), "the lowest PCI slot of 2 CUDA devices");
        assert_eq!(pick_note(1, true), "the only CUDA device");
        assert_eq!(pick_note(2, false), "CUDA device 0 of 2: a bus id is unknown");
    }
}
