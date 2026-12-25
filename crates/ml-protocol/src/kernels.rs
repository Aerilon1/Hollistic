//! What the worker's Candle kernels can do on CUDA device 0, sent in `ready` (the
//! host picks the worker exe from it before any request) and in `hello` (the status, the system
//! check). Every field is optional: an older worker sends none of them.
//!
//! Candle's kernels are PTX built by `nvcc --ptx` for one architecture (`CUDA_COMPUTE_CAP`):
//! `sm_120a` (an arch-specific target, cc 12.0 only) for the main worker, plain `sm_75` (JIT
//! compiled forward onto any newer card) for `effectcraft-ml-worker-sm75.exe`.

use serde::{Deserialize, Serialize};

/// The kernel facts of a worker (flattened into [`crate::Ready`] and [`crate::HelloReply`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuKernels {
    /// Device 0's compute capability, `"7.5"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_cap: Option<String>,
    /// The PTX target the kernels were built for (`"sm_120a"`, `"sm_75"`); `None` in a CPU build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_arch: Option<String>,
    /// bf16 kernels load and compute on device 0 (`None`: not probed, e.g. Candle on the CPU).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bf16: Option<bool>,
    /// The start-up self-test of the kernels on device 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_probe: Option<KernelProbe>,
    /// Device 0's UUID, `"GPU-1a2b3c4d-…"` (what `CUDA_VISIBLE_DEVICES` takes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_uuid: Option<String>,
    /// Device 0's PCI address, `"0000:01:00"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pci_bus_id: Option<String>,
    /// Device 0's name (also when the kernels failed and Candle runs on the CPU).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_name: Option<String>,
}

/// The kernel self-test's verdict.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KernelProbe {
    pub pass: bool,
    /// Why it failed (absent on a pass).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<ProbeKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// What kind of failure the self-test met. It only words the message: the host decides from the
/// compute capability and the kernel arch ([`kernel_arch_fits`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ProbeKind {
    /// The kernels aren't built for this card.
    Arch,
    /// The driver can't load them (older than the toolkit's PTX, no JIT).
    Driver,
    /// Anything else (out of memory, a cuBLAS failure, …).
    Other,
}

impl KernelProbe {
    pub fn pass() -> KernelProbe {
        KernelProbe { pass: true, kind: None, reason: None }
    }

    pub fn fail(kind: ProbeKind, reason: impl Into<String>) -> KernelProbe {
        KernelProbe { pass: false, kind: Some(kind), reason: Some(reason.into()) }
    }
}

/// The CUDA driver's error codes the self-test sorts (`CUresult`; 35 is the runtime API's
/// "insufficient driver", which a cuBLAS call can surface).
pub mod cu {
    pub const OUT_OF_MEMORY: u32 = 2;
    pub const INSUFFICIENT_DRIVER: u32 = 35;
    pub const INVALID_IMAGE: u32 = 200;
    pub const NO_BINARY_FOR_GPU: u32 = 209;
    pub const INVALID_PTX: u32 = 218;
    pub const JIT_COMPILER_NOT_FOUND: u32 = 221;
    pub const UNSUPPORTED_PTX_VERSION: u32 = 222;
    pub const JIT_COMPILATION_DISABLED: u32 = 223;
    pub const NOT_FOUND: u32 = 500;
    pub const SYSTEM_DRIVER_MISMATCH: u32 = 803;
}

/// The kind of a CUDA error code (`None`: not a CUDA driver error).
pub fn probe_kind(code: Option<u32>) -> ProbeKind {
    match code {
        Some(
            cu::UNSUPPORTED_PTX_VERSION | cu::JIT_COMPILER_NOT_FOUND | cu::JIT_COMPILATION_DISABLED | cu::INSUFFICIENT_DRIVER | cu::SYSTEM_DRIVER_MISMATCH,
        ) => ProbeKind::Driver,
        Some(cu::INVALID_PTX | cu::NO_BINARY_FOR_GPU | cu::INVALID_IMAGE | cu::NOT_FOUND) => ProbeKind::Arch,
        _ => ProbeKind::Other,
    }
}

/// The verdict of the self-test: `error` is `None` on success, else the error's text and its
/// CUDA code. `cc` is device 0's compute capability, `arch` the kernels' PTX target. A failure
/// on a card the kernels can't fit is an arch failure whatever the code said.
pub fn judge(error: Option<(&str, Option<u32>)>, cc: Option<(u32, u32)>, arch: Option<&str>) -> KernelProbe {
    let Some((text, code)) = error else { return KernelProbe::pass() };
    let card = cc.map(|(ma, mi)| format!("compute {ma}.{mi}")).unwrap_or_else(|| "compute capability unknown".into());
    let built = arch.map(|a| format!("this worker has {a}")).unwrap_or_else(|| "this worker's kernel target is unknown".into());
    let misfit = matches!((cc, arch), (Some(cc), Some(a)) if !kernel_arch_fits(cc, a));
    let kind = if misfit { ProbeKind::Arch } else { probe_kind(code) };
    let reason = match kind {
        ProbeKind::Arch => format!("kernels not built for this GPU ({card}; {built}): {text}"),
        ProbeKind::Driver => format!("update the NVIDIA driver: it can't load this worker's kernels ({card}; {built}): {text}"),
        ProbeKind::Other => format!("the GPU self-test failed ({card}; {built}): {text}"),
    };
    KernelProbe::fail(kind, reason)
}

/// The PTX target of a `.ptx` text (`.target sm_120a` → `"sm_120a"`).
pub fn ptx_target(ptx: &str) -> Option<String> {
    ptx.lines().find_map(|l| {
        let rest = l.trim_start().strip_prefix(".target")?;
        let t: String = rest.trim_start().chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
        (!t.is_empty()).then_some(t)
    })
}

/// `"7.5"` → `(7, 5)`.
pub fn parse_compute_cap(s: &str) -> Option<(u32, u32)> {
    let (ma, mi) = s.trim().split_once('.')?;
    Some((ma.parse().ok()?, mi.parse().ok()?))
}

/// A model job's error that is a kernel missing from this worker build (`CUDA_ERROR_NOT_FOUND`
/// when Candle looks a function up), said plainly; `None` for any other error.
/// — a card without bf16 is named with the build (its speech models no longer run bf16 there,
/// [`crate::precision`], so the hint no longer blames bf16).
pub fn missing_kernel_hint(message: &str, k: &GpuKernels) -> Option<String> {
    if !message.contains("CUDA_ERROR_NOT_FOUND") {
        return None;
    }
    let cc = k.compute_cap.as_deref().unwrap_or("?");
    Some(if k.bf16 == Some(false) {
        format!(
            "a GPU kernel this model needs isn't in this ML worker build ({}) for this GPU (compute {cc}) ({message})",
            k.kernel_arch.as_deref().unwrap_or("?")
        )
    } else {
        format!("a GPU kernel this model needs isn't in this ML worker build ({}) ({message})", k.kernel_arch.as_deref().unwrap_or("?"))
    })
}

/// Whether kernels built for PTX target `arch` (`sm_75`, `sm_120a`, `sm_121f`) load on a card of
/// compute capability `cc`: a plain target JITs forward onto any newer card, an arch-specific
/// (`a`) one runs only on its own capability, a family (`f`) one on its major with an equal or
/// higher minor. An unreadable target fits nothing.
pub fn kernel_arch_fits(cc: (u32, u32), arch: &str) -> bool {
    let a = arch.trim().to_ascii_lowercase();
    let a = a.strip_prefix("sm_").or_else(|| a.strip_prefix("compute_")).unwrap_or(&a);
    let (num, suffix) = match a.char_indices().find(|(_, c)| !c.is_ascii_digit()) {
        Some((i, _)) => (&a[..i], &a[i..]),
        None => (a, ""),
    };
    let Ok(base) = num.parse::<u32>() else { return false };
    let card = cc.0 * 10 + cc.1;
    match suffix {
        "" => card >= base,
        "a" => card == base,
        "f" => cc.0 == base / 10 && card >= base,
        _ => false,
    }
}

/// A CUDA UUID in `nvidia-smi`'s form, `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`.
pub fn gpu_uuid(bytes: &[u8; 16]) -> String {
    let h: Vec<String> = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!("GPU-{}-{}-{}-{}-{}", h[0..4].concat(), h[4..6].concat(), h[6..8].concat(), h[8..10].concat(), h[10..16].concat())
}
