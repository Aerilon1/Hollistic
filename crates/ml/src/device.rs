//! The worker's compute devices, set up once on the main thread **before** stdin is read.
//!
//! Why first: on Windows, synchronous I/O on a pipe handle is serialised, so while a thread
//! waits in `ReadFile` on the stdin pipe, a DLL whose start-up queries the standard input
//! (`GetFileType`) blocks until the next request arrives. Every DLL the worker needs is
//! therefore loaded here: Candle's CUDA libraries are import-table dependencies (loaded with the
//! exe), ONNX Runtime and, in a CUDA build, its CUDA provider are loaded by [`init`]. Later
//! plans that load more libraries lazily (cuDNN sub-libraries, …) must load them here too.
//!
//! - **Candle**: with the `cuda` feature, CUDA device 0, verified by a tiny matmul; else (or
//!   when that fails, or with `--cpu`) the CPU, and [`Device::error`] says why.
//!   The check also runs Candle's own kernels (PTX, JIT-compiled by the driver) and
//!   loads one function of every module the models use, so kernels built for another card fail
//!   here rather than in the first job; [`Device::kernels`] reports the card and the verdict.
//!   A CUDA build delay-loads cuBLAS and cuRAND (the worker's build.rs), so the exe
//!   starts without them and they load inside `Device::new_cuda`, still on this thread. A
//!   delay-loaded DLL missing at its first call is an exception that kills the process, so CUDA is
//!   opened only when the host gave no reason for the CPU (`--cpu-reason`: the DLLs are missing or
//!   one didn't load) and every [`CUDA_WORKER_IMPORTS`] DLL is on the loader's search path
//!   ([`missing_dlls_in`]); otherwise no CUDA device is opened in this process ([`cuda_blocked`]).
//! - **ONNX Runtime**: `ort::init_from(<ort dir>/onnxruntime.dll)`; in a CUDA build the CUDA
//!   execution provider is registered for every session with the CPU provider as fallback.
//!   Without the DLL the worker still runs and reports "ort unavailable".

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use effectcraft_ml_protocol::GpuKernels;
use effectcraft_ml_protocol::{OrtInfo, Versions, Vram};

use crate::config::Config;

/// Built with the `cuda` feature.
pub const CUDA_BUILD: bool = cfg!(feature = "cuda");

/// The Candle version this worker is built against (Cargo.toml).
pub const CANDLE_VERSION: &str = "0.11";
/// The `ort` crate version (Cargo.toml).
pub const ORT_CRATE_VERSION: &str = "2.0.0-rc.13";

/// ONNX Runtime's library in the `--ort-dir` folder.
pub const ORT_DLL: &str = if cfg!(windows) {
    "onnxruntime.dll"
} else if cfg!(target_os = "macos") {
    "libonnxruntime.dylib"
} else {
    "libonnxruntime.so"
};

/// ONNX Runtime's provider libraries loaded up front in a CUDA build (see the module docs). Only the
/// shared one: `onnxruntime_providers_cuda.dll` fails to initialise (error 1114) when it is loaded on
/// its own instead of by ONNX Runtime, so registering the CUDA provider on an empty session builder
/// is what loads it, still on the main thread before stdin is read.
pub const ORT_PROVIDER_DLLS: &[&str] = &["onnxruntime_providers_shared.dll"];

/// The DLL lists the host probes before it starts a CUDA-built worker. They live in the protocol
/// crate so `aibridge` (which can't depend on this crate) reads the same lists.
pub use effectcraft_ml_protocol::{CUDA_DRIVER_DLL, CUDA_WORKER_IMPORTS};

/// The devices the worker runs on.
pub struct Device {
    /// Where Candle models run.
    pub candle: candle_core::Device,
    /// `"cuda:<GPU name>"` or `"cpu"`.
    pub label: String,
    /// Why Candle runs on the CPU in a CUDA build.
    pub error: Option<String>,
    pub ort: OrtInfo,
    /// Keeps the ONNX Runtime environment alive for the worker's lifetime.
    ort_env: Option<Arc<ort::environment::Environment>>,
    /// Device 0 and the kernel self-test (`ready` / `hello`; `bf16` for 3424).
    pub kernels: GpuKernels,
}

impl Device {
    /// A CPU-only device without ONNX Runtime (tests).
    pub fn cpu() -> Device {
        Device {
            candle: candle_core::Device::Cpu,
            label: "cpu".into(),
            error: None,
            ort: OrtInfo { error: Some("ONNX Runtime not loaded".into()), ..OrtInfo::default() },
            ort_env: None,
            kernels: GpuKernels::default(),
        }
    }

    pub fn is_cuda(&self) -> bool {
        self.candle.is_cuda()
    }

    /// Free and total video memory now (CUDA only).
    pub fn vram(&self) -> Option<Vram> {
        vram_of(&self.candle)
    }

    pub fn versions(&self) -> Versions {
        Versions {
            worker: env!("CARGO_PKG_VERSION").into(),
            candle: CANDLE_VERSION.into(),
            ort: ORT_CRATE_VERSION.into(),
            onnxruntime: self.ort.version.clone(),
        }
    }

    pub fn has_ort(&self) -> bool {
        self.ort_env.is_some()
    }

    /// A second handle on the same devices (tests: another engine, e.g. with
    /// another registry, without initialising ONNX Runtime again).
    #[cfg(test)]
    pub(crate) fn share(&self) -> Device {
        Device {
            candle: self.candle.clone(),
            label: self.label.clone(),
            error: self.error.clone(),
            ort: self.ort.clone(),
            ort_env: self.ort_env.clone(),
            kernels: self.kernels.clone(),
        }
    }
}

/// Set up Candle and ONNX Runtime. Never fails: what doesn't work is reported in the result.
pub fn init(config: &Config) -> Device {
    let (candle, label, error, kernels) = candle_device(config.cpu, config.cpu_reason.as_deref());
    match &error {
        Some(e) => log::warn!("Candle on {label}: {e}"),
        None => log::info!("Candle on {label}"),
    }
    let (mut ort, ort_env) = init_ort(config.ort_dir.as_deref());
    // The provider's DLLs load on a PC without a card too, and every model then failed on its
    // first run: ONNX Runtime uses CUDA only where a card opened.
    if CUDA_BUILD && ort.cuda && cuda_blocked_or_absent(&candle, error.as_deref()) {
        ort.cuda = false;
        ort.error = Some("no CUDA card opened".into());
    }
    match &ort.error {
        Some(e) if !ort.available => log::warn!("ONNX Runtime unavailable: {e}"),
        Some(e) => log::warn!("ONNX Runtime {} without CUDA: {e}", ort.version.as_deref().unwrap_or("?")),
        None => log::info!("ONNX Runtime {} (CUDA: {})", ort.version.as_deref().unwrap_or("?"), ort.cuda),
    }
    Device { candle, label, error, ort, ort_env, kernels }
}

/// Whether no CUDA device could be opened at all ([`cuda_blocked`], or the driver's own error). A
/// card that opened but failed the kernel self-test still runs ONNX Runtime's models.
fn cuda_blocked_or_absent(candle: &candle_core::Device, error: Option<&str>) -> bool {
    !candle.is_cuda() && (cuda_blocked() || error.is_some_and(|e| e.contains("CUDA device 0")))
}

/// A 2×2 matmul with a known answer: the device really computes.
/// And Candle's own kernels (an affine, the f32 ↔ f16 casts): the matmul is cuBLAS,
/// which runs on any card, while these load Candle's PTX, which fails on a card it wasn't built for.
pub fn verify(dev: &candle_core::Device) -> candle_core::Result<()> {
    let a = candle_core::Tensor::new(&[[1f32, 2.], [3., 4.]], dev)?;
    let got = a.matmul(&a)?.to_vec2::<f32>()?;
    if got != [[7f32, 10.], [15., 22.]] {
        candle_core::bail!("the test matmul returned {got:?}");
    }
    let got = a.affine(2.0, 1.0)?.to_dtype(candle_core::DType::F16)?.to_dtype(candle_core::DType::F32)?.to_vec2::<f32>()?;
    if got != [[3f32, 5.], [7., 9.]] {
        candle_core::bail!("the test affine returned {got:?}");
    }
    Ok(())
}

/// Whether bf16 kernels load and compute on `dev` (a cast and an add: below sm_80
/// Candle's PTX has the bf16 casts but no bf16 arithmetic). Never fails the device.
pub fn bf16_ok(dev: &candle_core::Device) -> bool {
    let sum = || -> candle_core::Result<Vec<f32>> {
        let x = candle_core::Tensor::new(&[1f32, 2.], dev)?.to_dtype(candle_core::DType::BF16)?;
        (&x + &x)?.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()
    };
    matches!(sum(), Ok(v) if v == [2f32, 4.])
}

/// Device 0's bf16 from the fit (compute 8.0+ and sm_80+ kernels that load there,
/// [`effectcraft_ml_protocol::precision::bf16_fits`]), not from the probe: a transient probe failure
/// must not move a bf16 card to f16. A failed probe on such a card is a warning (returned).
pub fn bf16_verdict(cc: Option<(u32, u32)>, arch: Option<&str>, probed: bool) -> (bool, Option<String>) {
    let fits = matches!((cc, arch), (Some(cc), Some(a)) if effectcraft_ml_protocol::precision::bf16_fits(cc, a));
    let warning = (fits && !probed).then(|| "the bf16 probe failed on a card whose kernels have bf16; keeping bf16".to_string());
    (fits, warning)
}

fn candle_device(force_cpu: bool, cpu_reason: Option<&str>) -> (candle_core::Device, String, Option<String>, GpuKernels) {
    if !CUDA_BUILD {
        return (candle_core::Device::Cpu, "cpu".into(), None, GpuKernels::default());
    }
    let none = GpuKernels { kernel_arch: kernel_arch(), ..GpuKernels::default() };
    // The host's reason first; the file check is the backstop for a worker started by hand.
    let missing = if cfg!(windows) { missing_dlls_in(CUDA_WORKER_IMPORTS, &loader_dirs_now(), exe_machine()) } else { vec![] };
    if let Some(why) = cpu_verdict(cpu_reason, &missing) {
        CUDA_BLOCKED.store(true, Ordering::SeqCst);
        let kernels =
            GpuKernels { kernel_probe: Some(effectcraft_ml_protocol::KernelProbe::fail(effectcraft_ml_protocol::ProbeKind::Other, why.clone())), ..none };
        return (candle_core::Device::Cpu, "cpu".into(), Some(why), kernels);
    }
    if force_cpu {
        return (candle_core::Device::Cpu, "cpu".into(), Some("--cpu".into()), none);
    }
    // A driver bug must not take the worker down: the CPU still works.
    match std::panic::catch_unwind(cuda_device) {
        Ok(Ok((dev, label, kernels))) => (dev, label, None, kernels),
        Ok(Err((e, kernels))) => (candle_core::Device::Cpu, "cpu".into(), Some(e), *kernels),
        Err(_) => (candle_core::Device::Cpu, "cpu".into(), Some("CUDA initialisation panicked (see the log)".into()), none),
    }
}

/// Set when the CUDA DLLs are missing or the host said one won't load: no CUDA
/// device may be opened in this process (a delay-loaded DLL that fails is a crash).
static CUDA_BLOCKED: AtomicBool = AtomicBool::new(false);

/// Whether [`init`] found that CUDA must not be opened here.
pub fn cuda_blocked() -> bool {
    CUDA_BLOCKED.load(Ordering::SeqCst)
}

/// Why Candle runs on the CPU before CUDA is tried: the host's reason, else the CUDA
/// DLLs `missing` from the loader's path (`None`: try the GPU).
pub fn cpu_verdict(host_reason: Option<&str>, missing: &[String]) -> Option<String> {
    match host_reason {
        Some(r) => Some(r.to_string()),
        None if !missing.is_empty() => Some(effectcraft_ml_protocol::cuda_dlls_missing_reason(missing)),
        None => None,
    }
}

/// The folders the Windows loader searches for a DLL loaded by name (safe search
/// order): the exe's folder, System32, System, Windows, the current folder, then `PATH` (which the
/// host starts with the runtime's CUDA and ONNX Runtime folders).
pub fn loader_dirs(exe_dir: Option<&Path>, sysroot: &Path, cwd: Option<&Path>, path: Option<&std::ffi::OsStr>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = exe_dir.map(Path::to_path_buf).into_iter().collect();
    dirs.extend([sysroot.join("System32"), sysroot.join("System"), sysroot.to_path_buf()]);
    dirs.extend(cwd.map(Path::to_path_buf));
    dirs.extend(path.map(|p| std::env::split_paths(p).collect::<Vec<_>>()).unwrap_or_default());
    dirs
}

fn loader_dirs_now() -> Vec<PathBuf> {
    let exe = std::env::current_exe().ok();
    let sysroot = std::env::var_os("SystemRoot").filter(|v| !v.is_empty()).map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
    let cwd = std::env::current_dir().ok();
    loader_dirs(exe.as_deref().and_then(Path::parent), &sysroot, cwd.as_deref(), std::env::var_os("PATH").as_deref())
}

fn exe_machine() -> Option<u16> {
    std::env::current_exe().ok().and_then(|e| pe_machine(&e))
}

/// A PE file's machine type (`0x8664` for x64), from its first 4 KiB.
pub fn pe_machine(path: &Path) -> Option<u16> {
    use std::io::Read;
    let mut head = Vec::with_capacity(4096);
    std::fs::File::open(path).ok()?.take(4096).read_to_end(&mut head).ok()?;
    let at = |o: usize, n: usize| head.get(o..o.checked_add(n)?);
    if at(0, 2)? != b"MZ" {
        return None;
    }
    let pe = usize::try_from(u32::from_le_bytes(at(0x3c, 4)?.try_into().ok()?)).ok()?;
    if at(pe, 4)? != b"PE\0\0" {
        return None;
    }
    Some(u16::from_le_bytes(at(pe.checked_add(4)?, 2)?.try_into().ok()?))
}

/// The DLLs of `names` in none of `dirs`, as the loader looks: the first file of the
/// name whose machine type is `machine` (a 32-bit copy on `PATH` is passed over; `None`: any).
pub fn missing_dlls_in(names: &[&str], dirs: &[PathBuf], machine: Option<u16>) -> Vec<String> {
    let found = |name: &str| dirs.iter().map(|d| d.join(name)).any(|p| p.is_file() && machine.is_none_or(|m| pe_machine(&p).is_none_or(|got| got == m)));
    names.iter().filter(|n| !found(n)).map(|n| n.to_string()).collect()
}

/// One f32 function of every kernel module the models use besides the affine and
/// cast ones [`verify`] runs: loading a module JIT-compiles its PTX, so a card the kernels don't fit
/// fails here, Turing pays its JIT at start (the driver caches it) and Candle keeps the modules.
#[cfg(feature = "cuda")]
fn load_kernels(dev: &candle_core::Device) -> candle_core::Result<()> {
    use candle_core::cuda_backend::kernels as k;
    let cuda = dev.as_cuda_device()?;
    for (name, module) in [
        ("badd_f32", &k::BINARY),
        ("ucopy_f32", &k::UNARY),
        ("fast_sum_f32", &k::REDUCE),
        ("gather_u32_f32", &k::INDEXING),
        ("conv1d_f32", &k::CONV),
        ("fill_f32", &k::FILL),
        ("where_u8_f32", &k::TERNARY),
    ] {
        cuda.get_or_load_func(name, module)?;
    }
    Ok(())
}

/// The PTX target Candle's kernels were built for (`sm_120a`, `sm_75`).
#[cfg(feature = "cuda")]
pub fn kernel_arch() -> Option<String> {
    effectcraft_ml_protocol::kernels::ptx_target(candle_core::cuda_backend::kernels::AFFINE.ptx())
}

#[cfg(not(feature = "cuda"))]
pub fn kernel_arch() -> Option<String> {
    None
}

/// The CUDA driver's error code inside a Candle error (`None`: none).
#[cfg(feature = "cuda")]
fn cuda_code(e: &candle_core::Error, depth: usize) -> Option<u32> {
    use candle_core::Error as E;
    use candle_core::cuda_backend::CudaError;
    if depth > 8 {
        return None;
    }
    match e {
        E::Cuda(b) => match b.downcast_ref::<CudaError>()? {
            CudaError::Cuda(d) | CudaError::Load { cuda: d, .. } => Some(d.0 as u32),
            _ => None,
        },
        E::WithBacktrace { inner, .. } | E::Context { inner, .. } | E::WithPath { inner, .. } => cuda_code(inner, depth + 1),
        _ => None,
    }
}

/// A CUDA device's identity (compute capability, UUID, PCI address, name), read
/// before the self-test so a failure still reports them.
#[cfg(feature = "cuda")]
fn identity(dev: &candle_core::Device, k: &mut GpuKernels) {
    use candle_core::cuda_backend::cudarc::driver::sys::CUdevice_attribute as A;
    let Ok(cuda) = dev.as_cuda_device() else { return };
    let ctx = cuda.cuda_stream().context().clone();
    k.gpu_name = ctx.name().ok();
    k.compute_cap = ctx.compute_capability().ok().map(|(ma, mi)| format!("{ma}.{mi}"));
    k.gpu_uuid = ctx.uuid().ok().map(|u| effectcraft_ml_protocol::kernels::gpu_uuid(&u.bytes.map(|b| b as u8)));
    let attr = |a: A| ctx.attribute(a).ok().and_then(|v| u32::try_from(v).ok());
    if let (Some(dom), Some(bus), Some(slot)) =
        (attr(A::CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID), attr(A::CU_DEVICE_ATTRIBUTE_PCI_BUS_ID), attr(A::CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID))
    {
        k.pci_bus_id = Some(format!("{dom:04x}:{bus:02x}:{slot:02x}"));
    }
}

/// CUDA device 0, its identity and the kernel self-test; on failure the reason and what was read.
#[cfg(feature = "cuda")]
#[allow(clippy::type_complexity)]
fn cuda_device() -> Result<(candle_core::Device, String, GpuKernels), (String, Box<GpuKernels>)> {
    use effectcraft_ml_protocol::kernels::{judge, parse_compute_cap};
    let mut k = GpuKernels { kernel_arch: kernel_arch(), ..GpuKernels::default() };
    let dev = match candle_core::Device::new_cuda(0) {
        Ok(d) => d,
        Err(e) => return Err((format!("CUDA device 0: {e}"), Box::new(k))),
    };
    identity(&dev, &mut k);
    let name = k.gpu_name.clone().unwrap_or_else(|| "GPU 0".into());
    let cc = k.compute_cap.as_deref().and_then(parse_compute_cap);
    if let Err(e) = verify(&dev).and_then(|()| load_kernels(&dev)) {
        // The first line only: a backtrace (RUST_BACKTRACE) follows it.
        let text = e.to_string();
        let first = text.lines().next().unwrap_or_default();
        let probe = judge(Some((first, cuda_code(&e, 0))), cc, k.kernel_arch.as_deref());
        let why = format!("{name}: {}", probe.reason.as_deref().unwrap_or(first));
        k.kernel_probe = Some(probe);
        return Err((why, Box::new(k)));
    }
    k.kernel_probe = Some(effectcraft_ml_protocol::KernelProbe::pass());
    // From the fit; the probe only warns.
    let (bf16, warning) = bf16_verdict(cc, k.kernel_arch.as_deref(), bf16_ok(&dev));
    if let Some(w) = warning {
        log::warn!("{name}: {w}");
    }
    k.bf16 = Some(bf16);
    Ok((dev, format!("cuda:{name}"), k))
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::type_complexity)]
fn cuda_device() -> Result<(candle_core::Device, String, GpuKernels), (String, Box<GpuKernels>)> {
    Err(("built without CUDA".into(), Box::default()))
}

#[cfg(feature = "cuda")]
pub fn vram_of(dev: &candle_core::Device) -> Option<Vram> {
    let c = dev.as_cuda_device().ok()?;
    let (free, total) = c.cuda_stream().context().mem_get_info().ok()?;
    // The emulated card total ([`effectcraft_ml_protocol::emulate`]).
    Some(effectcraft_ml_protocol::emulate::Emulation::active().vram(Vram { total: total as u64, free: free as u64 }))
}

#[cfg(not(feature = "cuda"))]
pub fn vram_of(_dev: &candle_core::Device) -> Option<Vram> {
    None
}

/// A CUDA device as probed now.
#[derive(Clone, Debug)]
pub struct CudaCard {
    /// The device's number (the worker's order: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, set by the host).
    pub device: u32,
    pub name: String,
    pub vram: Vram,
    /// `"7.5"` and `"GPU-…"` (the router picks and pins cards by them).
    pub compute_cap: Option<String>,
    pub uuid: Option<String>,
}

/// Every CUDA device that answers, `primary` (device 0) first. Generative Fill uses
/// them all; every other command stays on device 0. The other devices are read through a context of
/// their own on a short-lived thread, so the caller's thread keeps its current context; a card that
/// fails is left out.
#[cfg(feature = "cuda")]
pub fn cuda_cards(primary: &candle_core::Device) -> Vec<CudaCard> {
    cuda_cards_except(primary, &[])
}

/// [`cuda_cards`] without the ordinals in `skip` (device 0 is never skipped): no
/// context is opened on them (the second AI card while its own worker is busy).
#[cfg(feature = "cuda")]
pub fn cuda_cards_except(primary: &candle_core::Device, skip: &[u32]) -> Vec<CudaCard> {
    // No CUDA DLLs: opening a device would crash the worker.
    if cuda_blocked() {
        return Vec::new();
    }
    fn card(device: u32, dev: &candle_core::Device) -> Option<CudaCard> {
        let vram = vram_of(dev)?;
        let name = dev.as_cuda_device().ok().and_then(|c| c.cuda_stream().context().name().ok()).unwrap_or_else(|| format!("GPU {device}"));
        let mut k = GpuKernels::default();
        identity(dev, &mut k);
        Some(CudaCard { device, name, vram, compute_cap: k.compute_cap, uuid: k.gpu_uuid })
    }
    let mut cards: Vec<CudaCard> = card(0, primary).into_iter().collect();
    for ordinal in (1..MAX_CARDS).filter(|o| !skip.contains(o)) {
        let read = std::thread::spawn(move || candle_core::Device::new_cuda(ordinal as usize).ok().and_then(|dev| card(ordinal, &dev)));
        if let Ok(Some(c)) = read.join() {
            cards.push(c);
        }
    }
    cards
}

#[cfg(not(feature = "cuda"))]
pub fn cuda_cards(_primary: &candle_core::Device) -> Vec<CudaCard> {
    Vec::new()
}

/// See the CUDA build's.
#[cfg(not(feature = "cuda"))]
pub fn cuda_cards_except(_primary: &candle_core::Device, _skip: &[u32]) -> Vec<CudaCard> {
    Vec::new()
}

/// Reads device `device`'s memory through a context of its own, made on a short-lived
/// thread as in [`cuda_cards`] (`None`: the device doesn't answer).
#[cfg(feature = "cuda")]
pub fn card_probe(device: u32) -> Option<crate::memory::Probe> {
    if cuda_blocked() {
        return None;
    }
    let dev = std::thread::spawn(move || candle_core::Device::new_cuda(device as usize).ok()).join().ok().flatten()?;
    Some(Arc::new(move || vram_of(&dev)))
}

#[cfg(not(feature = "cuda"))]
pub fn card_probe(_device: u32) -> Option<crate::memory::Probe> {
    None
}

/// The most CUDA devices [`cuda_cards`] looks for.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const MAX_CARDS: u32 = 4;

fn unavailable(error: String) -> (OrtInfo, Option<Arc<ort::environment::Environment>>) {
    (OrtInfo { available: false, version: None, cuda: false, error: Some(error) }, None)
}

fn init_ort(dir: Option<&Path>) -> (OrtInfo, Option<Arc<ort::environment::Environment>>) {
    let Some(dir) = dir else {
        return unavailable("ort unavailable: no ONNX Runtime folder is set (--ort-dir / EFFECTCRAFT_ORT_DIR)".into());
    };
    let dll = dir.join(ORT_DLL);
    if !dll.is_file() {
        return unavailable(format!("ort unavailable: {} not found", dll.display()));
    }
    match std::panic::catch_unwind(|| load_ort(dir, &dll)) {
        Ok(r) => r,
        Err(_) => unavailable(format!("ort unavailable: loading {} panicked (see the log)", dll.display())),
    }
}

fn load_ort(dir: &Path, dll: &Path) -> (OrtInfo, Option<Arc<ort::environment::Environment>>) {
    let builder = match ort::init_from(dll) {
        Ok(b) => b,
        Err(e) => return unavailable(format!("ort unavailable: {e}")),
    };
    // ONNX Runtime's messages go to the worker's log, not to stderr ([`ort_log`]).
    let builder = builder.with_name("effectcraft-ml").with_logger(Arc::new(ort_log));
    #[cfg(feature = "cuda")]
    let builder = builder.with_execution_providers([ort::ep::CUDA::default().build(), ort::ep::CPU::default().build()]);
    let _ = builder.commit();
    let env = match ort::environment::Environment::current() {
        Ok(env) => env,
        Err(e) => return unavailable(format!("ort unavailable: creating the environment failed: {e}")),
    };
    // A custom logger gets every level: keep warnings and errors.
    env.set_log_level(ort::logging::LogLevel::Warning);
    log::debug!("ONNX Runtime build: {}", ort::info());
    let version = file_version(dll).or_else(|| runtime_version(ort::info()));
    let (cuda, error) = cuda_provider(dir);
    (OrtInfo { available: true, version, cuda, error }, Some(env))
}

/// ONNX Runtime's log in the worker's log. cuDNN reports "No execution plans support the
/// graph" for every algorithm it can't use while it picks kernels for a new input size (2 000+
/// lines for the first 4K frame, harmless): logged once. (ort passes the code location as the
/// category too, so only the location is logged.)
fn ort_log(level: ort::logging::LogLevel, _category: &str, _id: &str, location: &str, message: &str) {
    use ort::logging::LogLevel;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NO_PLANS: AtomicU64 = AtomicU64::new(0);
    if message.contains("No execution plans support the graph") {
        if NO_PLANS.fetch_add(1, Ordering::Relaxed) == 0 {
            log::info!("ONNX Runtime: cuDNN skips algorithms that don't support a convolution while it picks kernels (normal; not logged again)");
        }
        return;
    }
    match level {
        LogLevel::Fatal | LogLevel::Error => log::error!("ONNX Runtime ({location}): {message}"),
        LogLevel::Warning => log::warn!("ONNX Runtime ({location}): {message}"),
        LogLevel::Info | LogLevel::Verbose => log::debug!("ONNX Runtime ({location}): {message}"),
    }
}

/// "1.28" (major.minor) from a Windows DLL's version resource (`VS_FIXEDFILEINFO`, found by its
/// signature).
pub fn file_version(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    version_resource(&bytes)
}

fn version_resource(bytes: &[u8]) -> Option<String> {
    const SIGNATURE: [u8; 4] = 0xFEEF_04BDu32.to_le_bytes();
    let at = bytes.windows(4).position(|w| w == SIGNATURE)?;
    let dword = |off: usize| -> Option<u32> {
        let b = bytes.get(at.checked_add(off)?..at.checked_add(off)?.checked_add(4)?)?;
        Some(u32::from_le_bytes([*b.first()?, *b.get(1)?, *b.get(2)?, *b.get(3)?]))
    };
    // Signature, struct version, then the file version's high dword (major << 16 | minor).
    // ONNX Runtime stamps the build date in the low dword (1.24.26.203 for a 1.24.1 built on
    // 2026-02-03), so only major.minor mean anything.
    let ms = dword(8)?;
    (ms != 0).then(|| format!("{}.{}", ms >> 16, ms & 0xffff))
}

/// "1.28.0" from ONNX Runtime's build string (`git-branch=rel-1.28.0, …`).
pub fn runtime_version(info: &str) -> Option<String> {
    let rest = info.split("git-branch=rel-").nth(1)?;
    let v: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    (!v.is_empty()).then_some(v)
}

/// Whether the CUDA execution provider loads (its DLL and the CUDA/cuDNN DLLs it imports): an
/// empty session builder registers it, which loads them now (main thread, before stdin).
#[cfg(feature = "cuda")]
fn cuda_provider(dir: &Path) -> (bool, Option<String>) {
    use ort::ep::ExecutionProvider;
    match ort::ep::CUDA::default().is_available() {
        Ok(true) => {}
        Ok(false) => return (false, Some("this ONNX Runtime has no CUDA execution provider".into())),
        Err(e) => return (false, Some(e.to_string())),
    }
    for name in ORT_PROVIDER_DLLS {
        let p = dir.join(name);
        if p.is_file()
            && let Err(e) = ort::util::preload_dylib(&p)
        {
            return (false, Some(format!("{name}: {e}")));
        }
    }
    let registered = ort::session::Session::builder()
        .map_err(|e| e.to_string())
        .and_then(|b| b.with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()]).map_err(|e| e.to_string()));
    match registered {
        Ok(_) => (true, None),
        Err(e) => (false, Some(format!("CUDA execution provider: {e}"))),
    }
}

#[cfg(not(feature = "cuda"))]
fn cuda_provider(_dir: &Path) -> (bool, Option<String>) {
    (false, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cpu_computes_the_test_matmul() {
        verify(&candle_core::Device::Cpu).unwrap();
        // The bf16 probe's arithmetic (on the CPU every dtype computes).
        assert!(bf16_ok(&candle_core::Device::Cpu));
    }

    /// bf16 follows the fit; a failed probe on a bf16 card keeps bf16 and warns.
    #[test]
    fn bf16_follows_the_fit_not_the_probe() {
        assert_eq!(bf16_verdict(Some((12, 0)), Some("sm_120a"), true), (true, None));
        let (bf16, warning) = bf16_verdict(Some((12, 0)), Some("sm_120a"), false);
        assert!(bf16 && warning.as_deref().is_some_and(|w| w.contains("bf16")), "{warning:?}");
        assert_eq!(bf16_verdict(Some((7, 5)), Some("sm_75"), false), (false, None));
        assert_eq!(bf16_verdict(Some((12, 0)), Some("sm_75"), false), (false, None), "the sm75 worker on a bf16 card");
        assert_eq!(bf16_verdict(None, Some("sm_120a"), true), (false, None), "an unknown card has no fit");
    }

    /// A file the loader would take: `MZ`, the PE offset, `PE\0\0` and the machine.
    fn fake_dll(path: &Path, machine: u16) {
        let mut b = vec![0u8; 0x200];
        b[..2].copy_from_slice(b"MZ");
        b[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        b[0x80..0x84].copy_from_slice(b"PE\0\0");
        b[0x84..0x86].copy_from_slice(&machine.to_le_bytes());
        std::fs::write(path, b).unwrap();
    }

    /// The backstop before Candle opens the GPU of a delay-loading build: every CUDA
    /// DLL on the loader's path, of the exe's machine type.
    #[test]
    fn the_cuda_dll_check_follows_the_loader() {
        let root = std::env::temp_dir().join(format!("ec-ml-dlls-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (exe, cuda, x86) = (root.join("exe"), root.join("cuda"), root.join("x86"));
        for d in [&exe, &cuda, &x86] {
            std::fs::create_dir_all(d).unwrap();
        }
        const X64: u16 = 0x8664;
        let names = CUDA_WORKER_IMPORTS;
        let dirs = loader_dirs(Some(&exe), &root.join("win"), None, Some(std::ffi::OsStr::new(&format!("{};{}", x86.display(), cuda.display()))));
        assert_eq!(dirs.first(), Some(&exe), "the exe's folder first");
        assert_eq!(dirs.last(), Some(&cuda), "PATH last, in order");
        assert_eq!(missing_dlls_in(names, &dirs, Some(X64)), names, "nothing there");
        fake_dll(&cuda.join("cublas64_13.dll"), X64);
        fake_dll(&cuda.join("curand64_10.dll"), X64);
        assert_eq!(missing_dlls_in(names, &dirs, Some(X64)), ["cublasLt64_13.dll"], "only cublasLt missing still blocks");
        // A 32-bit copy earlier on PATH is passed over; alone it doesn't count.
        fake_dll(&x86.join("cublasLt64_13.dll"), 0x014c);
        assert_eq!(missing_dlls_in(names, &dirs, Some(X64)), ["cublasLt64_13.dll"], "another machine's build");
        fake_dll(&cuda.join("cublasLt64_13.dll"), X64);
        assert_eq!(missing_dlls_in(names, &dirs, Some(X64)), Vec::<String>::new(), "all there");
        assert_eq!(pe_machine(&cuda.join("cublas64_13.dll")), Some(X64));
        assert_eq!(pe_machine(&root.join("none.dll")), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The host's reason wins; missing DLLs give the fix; nothing: the GPU is tried.
    #[test]
    fn the_cpu_verdict_names_why() {
        assert_eq!(cpu_verdict(None, &[]), None);
        let v = cpu_verdict(None, &["cublasLt64_13.dll".into()]).unwrap();
        assert!(v.starts_with("the graphics card's AI files are missing (cublasLt64_13.dll)") && v.contains("Help ▸ AI Add-ons"), "{v}");
        assert_eq!(cpu_verdict(Some("a CUDA DLL in X won't load"), &["a.dll".into()]).as_deref(), Some("a CUDA DLL in X won't load"));
    }

    #[test]
    fn a_cpu_build_reports_cpu_and_a_missing_runtime_gracefully() {
        let dir = std::env::temp_dir().join(format!("ec-ml-noort-{}", std::process::id()));
        let d = init(&Config { ort_dir: Some(dir.clone()), cpu: !CUDA_BUILD, ..Config::default() });
        if !CUDA_BUILD {
            assert_eq!(d.label, "cpu");
            assert_eq!(d.error, None);
            assert_eq!(d.vram(), None);
            // A CPU build has no kernel facts to report.
            assert_eq!(d.kernels, GpuKernels::default());
            assert_eq!(kernel_arch(), None);
        }
        assert!(!d.ort.available);
        assert!(d.ort.error.as_deref().is_some_and(|e| e.contains("not found")), "{:?}", d.ort);
        let none = init(&Config { cpu: true, ..Config::default() });
        assert!(none.ort.error.as_deref().is_some_and(|e| e.contains("--ort-dir")));
        assert_eq!(none.versions().candle, CANDLE_VERSION);
    }

    /// The GPU: `cargo test -p effectcraft-ml --features cuda --lib -- --ignored live_cuda` (needs
    /// the CUDA DLLs on `PATH`).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "live: needs the CUDA runtime"]
    fn live_cuda_device() {
        let d = init(&Config::default());
        assert!(d.label.starts_with("cuda:"), "{} {:?}", d.label, d.error);
        assert!(d.vram().is_some_and(|v| v.total > 0 && v.free <= v.total));
        verify(&d.candle).unwrap();
        // The card and the self-test's verdict.
        let k = &d.kernels;
        assert_eq!(k.kernel_probe, Some(effectcraft_ml_protocol::KernelProbe::pass()), "{k:?}");
        assert!(k.compute_cap.is_some() && k.gpu_uuid.as_deref().is_some_and(|u| u.starts_with("GPU-")) && k.pci_bus_id.is_some(), "{k:?}");
        assert!(k.kernel_arch.as_deref().is_some_and(|a| a.starts_with("sm_")), "{k:?}");
        assert!(k.bf16.is_some(), "{k:?}");
    }

    #[test]
    fn runtime_versions_come_from_the_build_string() {
        assert_eq!(runtime_version("ORT Build Info: git-branch=rel-1.28.0, git-commit-id=abc, build type=Release").as_deref(), Some("1.28.0"));
        assert_eq!(runtime_version("ORT Build Info: git-branch=main"), None);
    }

    #[test]
    fn version_resources_are_found_by_signature() {
        let mut b = vec![0u8; 40];
        b.extend_from_slice(&0xFEEF_04BDu32.to_le_bytes());
        b.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        b.extend_from_slice(&((1u32 << 16) | 28).to_le_bytes());
        b.extend_from_slice(&(2u32 << 16).to_le_bytes());
        assert_eq!(version_resource(&b).as_deref(), Some("1.28"));
        // Truncated after the signature: no panic, no version.
        assert_eq!(version_resource(&b[..48]), None);
        assert_eq!(version_resource(b"no resource here"), None);
        // This test binary itself has no version resource but must not panic either.
        let _ = file_version(&std::env::current_exe().unwrap());
    }
}

/// Test only (`--hold-vram`): video memory held for the worker's lifetime so the
/// free memory every consumer sees is what a smaller card would have.
#[derive(Default)]
pub struct Ballast {
    // Dropping the tensors frees the memory.
    held: Vec<candle_core::Tensor>,
    bytes: u64,
}

impl Ballast {
    /// Bytes held.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// The ballast is allocated in pieces of this size.
const BALLAST_CHUNK: u64 = 1 << 30;

/// The piece sizes (bytes) that make up a ballast of `want` bytes on a card with
/// `free` bytes free; an error (never a panic) when the card has less than asked, or `want` is 0.
pub fn ballast_plan(want: u64, free: u64) -> Result<Vec<u64>, String> {
    if want == 0 {
        return Err("a ballast of 0 bytes holds nothing".into());
    }
    if free < want {
        let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
        return Err(format!("the card has {:.1} GB free, not the {:.1} GB asked for", gb(free), gb(want)));
    }
    let mut pieces = vec![BALLAST_CHUNK; usize::try_from(want / BALLAST_CHUNK).unwrap_or(0)];
    if !want.is_multiple_of(BALLAST_CHUNK) {
        pieces.push(want % BALLAST_CHUNK);
    }
    Ok(pieces)
}

/// Allocate and hold `want` bytes on the worker's CUDA device (Candle's safe
/// `Tensor::zeros`). Errors when the worker runs on the CPU or the card has less free than asked.
pub fn hold_vram(device: &Device, want: u64) -> Result<Ballast, String> {
    if !device.is_cuda() {
        return Err("--hold-vram needs the CUDA device, and the worker runs on the CPU".into());
    }
    // The emulated card is smaller than the real one: the real free memory decides.
    let real_free = real_free(device).ok_or("the card's free memory can't be read")?;
    let mut ballast = Ballast::default();
    for piece in ballast_plan(want, real_free)? {
        let len = usize::try_from(piece).map_err(|e| e.to_string())?;
        let t = candle_core::Tensor::zeros(len, candle_core::DType::U8, &device.candle).map_err(|e| format!("allocating {} MiB: {e}", piece >> 20))?;
        ballast.held.push(t);
        ballast.bytes += piece;
    }
    Ok(ballast)
}

#[cfg(feature = "cuda")]
fn real_free(device: &Device) -> Option<u64> {
    let c = device.candle.as_cuda_device().ok()?;
    c.cuda_stream().context().mem_get_info().ok().map(|(free, _)| free as u64)
}

#[cfg(not(feature = "cuda"))]
fn real_free(_device: &Device) -> Option<u64> {
    None
}

#[cfg(test)]
mod ballast_tests {
    use super::*;

    const G: u64 = 1 << 30;

    #[test]
    fn the_plan_splits_into_pieces_and_refuses_more_than_free() {
        assert_eq!(ballast_plan(2 * G + G / 2, 16 * G).unwrap(), vec![G, G, G / 2]);
        assert_eq!(ballast_plan(G, G).unwrap(), vec![G]);
        assert_eq!(ballast_plan(10 * G, 16 * G).unwrap().iter().sum::<u64>(), 10 * G);
        let e = ballast_plan(10 * G, 4 * G).unwrap_err();
        assert!(e.contains("4.0 GB free") && e.contains("10.0 GB"), "{e}");
        assert!(ballast_plan(0, G).is_err());
    }

    #[test]
    fn a_cpu_worker_refuses_the_ballast() {
        assert!(hold_vram(&Device::cpu(), G).is_err());
    }
}
