//! ONNX Runtime sessions for the frame models, and the frame transport around them.
//!
//! - **Sessions**: one per registry model, loaded on first use through [`Engine::model`] (so
//!   `unload`, `hello`'s `loaded` and idle unloading cover them), on the CUDA execution provider
//!   with the CPU provider as fallback (CPU only without CUDA). ONNX Runtime handles every input
//!   size in one session (the models have dynamic height and width); the first run at a new
//!   size picks the cuDNN convolution algorithms (seconds), later runs at that size are fast,
//!   which [`OnnxModel::seen`] lets callers report. An out-of-memory error answers `oom` (the
//!   caller unloads the session: ONNX Runtime's memory arena never shrinks).
//! - **Frames** ([`read_frame`], [`write_frame`]): the files the host and the worker exchange in
//!   the shared temp folder: float16 little-endian, row-major `height × width × channels`,
//!   straight colour (what `effectcraft_aibridge::pixels` writes).
//! - **Tensors** ([`to_tensor`], [`to_frame`]): picked channels of a frame as a padded image
//!   tensor in the model's precision and layout (`H'`, `W'` = the size padded up to the model's
//!   multiple, zero or reflect padding), and an output tensor cropped back into a frame. Image
//!   inputs are NCHW (`1 × C × H × W`) or, when the model says so by its input shape, NHWC
//!   (`1 × H × W × C`: the pixel-interleaved frames need no transposing on the CPU).

use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use half::f16;
use half::slice::HalfFloatSliceExt;
use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{TensorElementType, TensorRef};
use rayon::prelude::*;

use crate::engine::{Engine, JobError};

/// First runs of any ONNX model at a new input size so far ([`OnnxModel::seen`]).
static NEW_SHAPES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`NEW_SHAPES`]: a job during which it moved ran a model at a new size (its run
/// time includes picking the convolution algorithms, so it says nothing about memory pressure).
pub(crate) fn new_shapes() -> u64 {
    NEW_SHAPES.load(Ordering::SeqCst)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The largest frame side the worker accepts (16K).
pub const MAX_SIDE: u32 = 16_384;

/// Element type of a model's image tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    F16,
    F32,
}

/// Memory order of an image tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// `1 × C × H × W` (planes).
    Nchw,
    /// `1 × H × W × C` (pixels).
    Nhwc,
}

impl Layout {
    /// The layout of an image input with `dims` (−1 = dynamic): NHWC when its last axis is a
    /// fixed channel count (1–4) and its second isn't, else NCHW.
    pub fn of(dims: &[i64]) -> Layout {
        match dims {
            [_, c1, _, c3] if (1..=4).contains(c3) && !(1..=4).contains(c1) => Layout::Nhwc,
            _ => Layout::Nchw,
        }
    }

    /// The shape of a `channels × ph × pw` image tensor.
    pub fn shape(self, channels: usize, pw: usize, ph: usize) -> Vec<usize> {
        match self {
            Layout::Nchw => vec![1, channels, ph, pw],
            Layout::Nhwc => vec![1, ph, pw, channels],
        }
    }

    /// Index of channel `k` at `(x, y)` in such a tensor.
    #[inline]
    pub fn index(self, channels: usize, pw: usize, ph: usize, k: usize, x: usize, y: usize) -> usize {
        match self {
            Layout::Nchw => (k * ph + y) * pw + x,
            Layout::Nhwc => (y * pw + x) * channels + k,
        }
    }

    /// (channels, height, width) of a tensor shape in this layout.
    pub fn split(self, shape: &[usize]) -> Option<(usize, usize, usize)> {
        match (self, shape) {
            (Layout::Nchw, [1, c, h, w]) => Some((*c, *h, *w)),
            (Layout::Nhwc, [1, h, w, c]) => Some((*c, *h, *w)),
            _ => None,
        }
    }
}

/// One input of a model: its name and dimensions (−1 = dynamic).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input {
    pub name: String,
    pub dims: Vec<i64>,
}

/// A loaded ONNX model.
pub struct OnnxModel {
    pub id: String,
    session: Mutex<Session>,
    /// `cuda` or `cpu`.
    pub provider: &'static str,
    /// The element type of the first input (the model's precision).
    pub elem: Elem,
    pub inputs: Vec<Input>,
    pub outputs: Vec<String>,
    /// Layout of the image inputs (from the first input's shape) and outputs.
    pub layout: Layout,
    /// Input sizes already run (the first run at a size picks the convolution algorithms).
    seen: Mutex<HashSet<(usize, usize)>>,
    /// Outputs go to pinned host memory (CUDA; off after it failed where ordinary memory works).
    pinned: AtomicBool,
    /// Runs shrink the CUDA arena afterwards ([`Tuning::shrink_arena`], CUDA only).
    shrink_arena: bool,
    /// The session options it was opened with (a `preload` must open it as its
    /// command would).
    pub tuning: Tuning,
}

impl OnnxModel {
    /// Whether a run at `(height, width)` happened before (and notes it).
    pub fn seen(&self, size: (usize, usize)) -> bool {
        let new = lock(&self.seen).insert(size);
        if new {
            // For the slowdown detector (a first run at a size is slow by design).
            NEW_SHAPES.fetch_add(1, Ordering::SeqCst);
        }
        !new
    }

    pub fn input(&self, name: &str) -> Option<&Input> {
        self.inputs.iter().find(|i| i.name == name)
    }

    /// tests: ends a session opened by [`open_profiled`]; its profile file.
    #[cfg(test)]
    pub(crate) fn end_profiling(&self) -> Option<String> {
        lock(&self.session).end_profiling().ok().filter(|s| !s.is_empty())
    }

    /// Run with `inputs` (name, values, shape) and return the first output (its shape and
    /// values in the model's precision). On CUDA the output lands in pinned (page-locked) host
    /// memory, which the device copies into about twice as fast as into ordinary memory (when a
    /// run with pinned memory fails and one with ordinary memory works, ordinary from then on).
    pub fn run(&self, inputs: &[(&str, &Planes, Vec<usize>)]) -> Result<(Vec<usize>, Planes), JobError> {
        self.run_view(inputs, |shape, v| (shape.to_vec(), v.to_planes()))
    }

    /// [`run`](Self::run), handing the output to `f` where it lies (no copy: a
    /// 4K output is 50 MB, 5 ms to copy).
    pub fn run_view<R>(&self, inputs: &[(&str, &Planes, Vec<usize>)], f: impl FnOnce(&[usize], View<'_>) -> R) -> Result<R, JobError> {
        let mut f = Some(f);
        let mut out = None;
        {
            let mut sink = |shape: &[usize], v: View<'_>| {
                if let Some(f) = f.take() {
                    out = Some(f(shape, v));
                }
            };
            if !self.pinned.load(Ordering::Relaxed) {
                self.run_into(inputs, false, &mut sink)?;
            } else {
                match self.run_into(inputs, true, &mut sink) {
                    Err(JobError::Failed(kind, why)) if kind != effectcraft_ml_protocol::ErrorKind::Oom => {
                        self.run_into(inputs, false, &mut sink)?;
                        log::warn!("{}: output into pinned memory failed ({why}); ordinary memory from now on", self.id);
                        self.pinned.store(false, Ordering::Relaxed);
                    }
                    r => r?,
                }
            }
        }
        out.ok_or_else(|| JobError::internal(format!("{}: the run gave no output", self.id)))
    }

    /// [`run`](Self::run) with the output in pinned (`pinned`) or ordinary host memory, handed
    /// to `sink`.
    fn run_into(&self, inputs: &[(&str, &Planes, Vec<usize>)], pinned: bool, sink: &mut dyn FnMut(&[usize], View<'_>)) -> Result<(), JobError> {
        let out_name = self.outputs.first().cloned().ok_or_else(|| JobError::internal(format!("{} has no output", self.id)))?;
        // A counted model lock: no checkpoint may nest a job while it is held.
        let mut session = crate::engine::ModelGuard::lock(&self.session);
        let mut binding = session.create_binding()?;
        for (name, planes, shape) in inputs {
            match planes {
                Planes::F16(d) => binding.bind_input(*name, &*TensorRef::from_array_view((shape.clone(), d.as_slice()))?)?,
                Planes::F32(d) => binding.bind_input(*name, &*TensorRef::from_array_view((shape.clone(), d.as_slice()))?)?,
            }
        }
        let host = if pinned {
            MemoryInfo::new(AllocationDevice::CUDA_PINNED, 0, AllocatorType::Device, MemoryType::CPUOutput)?
        } else {
            MemoryInfo::new(AllocationDevice::CPU, 0, AllocatorType::Device, MemoryType::Default)?
        };
        binding.bind_output_to_device(out_name.as_str(), &host)?;
        // The arena gives back what this run grew it by ([`Tuning::shrink_arena`]).
        // Options of the run's own, which its job's cancel terminates.
        let opts = Arc::new(if self.shrink_arena { arena_shrink_options()? } else { ort::session::RunOptions::new()? });
        let live = crate::engine::inflight::begin(opts.clone());
        let outputs = stopped_as_cancel(session.run_binding_with_options(&binding, &opts), &live)?;
        let out = outputs.get(&out_name).ok_or_else(|| JobError::internal(format!("{}: no output {out_name}", self.id)))?;
        match out.dtype().tensor_type() {
            Some(TensorElementType::Float16) => {
                let (shape, data) = out.try_extract_tensor::<f16>()?;
                sink(&dims(shape), View::F16(data));
                Ok(())
            }
            Some(TensorElementType::Float32) => {
                let (shape, data) = out.try_extract_tensor::<f32>()?;
                sink(&dims(shape), View::F32(data));
                Ok(())
            }
            other => Err(JobError::internal(format!("{}: unexpected output type {other:?}", self.id))),
        }
    }
}

impl OnnxModel {
    /// A run of a small model with float32 and int64 inputs (name, values,
    /// shape) that returns **every** output, as float32 (name, shape, values), in the model's
    /// output order: the Silero voice detector has two outputs (the probability and its
    /// recurrent state) and an int64 sample-rate input. Outputs go to ordinary host memory.
    #[allow(clippy::type_complexity)]
    pub fn run_outputs(
        &self,
        floats: &[(&str, &[f32], Vec<usize>)],
        ints: &[(&str, &[i64], Vec<usize>)],
    ) -> Result<Vec<(String, Vec<usize>, Vec<f32>)>, JobError> {
        let mut session = crate::engine::ModelGuard::lock(&self.session);
        let mut binding = session.create_binding()?;
        for (name, d, shape) in floats {
            binding.bind_input(*name, &*TensorRef::from_array_view((shape.clone(), *d))?)?;
        }
        for (name, d, shape) in ints {
            binding.bind_input(*name, &*TensorRef::from_array_view((shape.clone(), *d))?)?;
        }
        let host = MemoryInfo::new(AllocationDevice::CPU, 0, AllocatorType::Device, MemoryType::Default)?;
        for o in &self.outputs {
            binding.bind_output_to_device(o.as_str(), &host)?;
        }
        // The arena shrinks after these runs too ([`Tuning::shrink_arena`]);
        // And a cancel terminates the run.
        let opts = Arc::new(if self.shrink_arena { arena_shrink_options()? } else { ort::session::RunOptions::new()? });
        let live = crate::engine::inflight::begin(opts.clone());
        let outputs = stopped_as_cancel(session.run_binding_with_options(&binding, &opts), &live)?;
        let mut v = Vec::with_capacity(self.outputs.len());
        for o in &self.outputs {
            let out = outputs.get(o).ok_or_else(|| JobError::internal(format!("{}: no output {o}", self.id)))?;
            let (shape, data) = out.try_extract_tensor::<f32>()?;
            v.push((o.clone(), dims(shape), data.to_vec()));
        }
        Ok(v)
    }
}

/// A run's result; a run its job's cancel terminated is [`JobError::Cancelled`],
/// not a model error.
pub(crate) fn stopped_as_cancel<T, E>(r: Result<T, E>, live: &crate::engine::inflight::Live) -> Result<T, JobError>
where
    JobError: From<E>,
{
    match r {
        Err(_) if live.stopped() => Err(JobError::Cancelled),
        r => r.map_err(JobError::from),
    }
}

/// Run options that shrink GPU 0's arena when the run ends.
fn arena_shrink_options() -> Result<ort::session::RunOptions, JobError> {
    let mut opts = ort::session::RunOptions::new()?;
    opts.set(ARENA_SHRINKAGE.0, ARENA_SHRINKAGE.1)?;
    Ok(opts)
}

/// ONNX Runtime's run option (`kOrtRunOptionsConfigEnableMemoryArenaShrinkage`)
/// and the device whose arena shrinks (the worker runs on GPU 0).
pub const ARENA_SHRINKAGE: (&str, &str) = ("memory.enable_memory_arena_shrinkage", "gpu:0");

/// Tensor data borrowed in a model's precision (a run's output where it lies).
#[derive(Clone, Copy, Debug)]
pub enum View<'a> {
    F16(&'a [f16]),
    F32(&'a [f32]),
}

impl View<'_> {
    pub fn len(&self) -> usize {
        match self {
            View::F16(v) => v.len(),
            View::F32(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Value `i` as `f32` (0 outside).
    #[inline]
    pub fn at(&self, i: usize) -> f32 {
        match self {
            View::F16(v) => v.get(i).map_or(0.0, |x| x.to_f32()),
            View::F32(v) => v.get(i).copied().unwrap_or(0.0),
        }
    }

    /// An owned copy.
    pub fn to_planes(self) -> Planes {
        match self {
            View::F16(v) => Planes::F16(v.to_vec()),
            View::F32(v) => Planes::F32(v.to_vec()),
        }
    }
}

fn dims(shape: &ort::value::Shape) -> Vec<usize> {
    shape.iter().map(|d| (*d).max(0) as usize).collect()
}

/// Tensor data in a model's precision.
#[derive(Clone, Debug, PartialEq)]
pub enum Planes {
    F16(Vec<f16>),
    F32(Vec<f32>),
}

impl Planes {
    /// The data borrowed.
    pub fn view(&self) -> View<'_> {
        match self {
            Planes::F16(v) => View::F16(v),
            Planes::F32(v) => View::F32(v),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Planes::F16(v) => v.len(),
            Planes::F32(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `n` copies of `value`.
    pub fn filled(elem: Elem, n: usize, value: f32) -> Planes {
        match elem {
            Elem::F16 => Planes::F16(vec![f16::from_f32(value); n]),
            Elem::F32 => Planes::F32(vec![value; n]),
        }
    }

    /// Value `i` as `f32` (0 outside).
    #[inline]
    pub fn at(&self, i: usize) -> f32 {
        match self {
            Planes::F16(v) => v.get(i).map_or(0.0, |x| x.to_f32()),
            Planes::F32(v) => v.get(i).copied().unwrap_or(0.0),
        }
    }
}

/// The model `id` from the registry, loaded once (CUDA when the worker has it). `missing_model`
/// when its file isn't there.
pub fn load(engine: &Engine, id: &str) -> Result<Arc<OnnxModel>, JobError> {
    load_with(engine, id, Tuning::default())
}

/// CUDA execution provider options for a model's session (the defaults suit RIFE:
/// NHWC made it slower). The upscalers' convolution stacks run about 30 % faster in NHWC
/// (Compact at 1080p: 163 → 115 ms). cuDNN's fused convolution + bias saves another 10 % but
/// plans again on every change of frame size (1.2 s each; a 4× request alternates sizes), so it
/// isn't used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tuning {
    /// cuDNN convolutions in NHWC (the CUDA EP converts the model's NCHW tensors once).
    pub prefer_nhwc: bool,
    /// Threads of the session's CPU operators (0: ONNX Runtime's default, one per core).
    /// GMFSS's synthesis graph needs 1: ONNX Runtime's CPU `ScatterND` with `reduction="add"`
    /// races between threads (lost updates).
    pub intra_threads: usize,
    /// After each run the CUDA arena gives back the chunks it no longer uses
    /// (run option `memory.enable_memory_arena_shrinkage`), so a model's memory between runs is
    /// its weights, not its largest frame's activations (RIFE 4.25 at 1080p kept ~15.8 GB).
    pub shrink_arena: bool,
    /// cuDNN's convolution workspace: `Some(false)` keeps it small
    /// (`cudnn_conv_use_max_workspace` 0; slower algorithms may be picked), `None`: ONNX
    /// Runtime's default.
    pub conv_max_workspace: Option<bool>,
    /// The CUDA arena's limit in bytes (`gpu_mem_limit`). A backstop only: an
    /// allocation over it fails the run.
    pub memory_limit: Option<u64>,
    /// TensorFloat-32 for the CUDA provider's float32 convolutions and matmuls
    /// (off for the frame models: their float32 parts are memory-bound and measured faster
    /// without it). ClearVoice's restore network needs it to keep up with the Python bridge
    /// (torch's cuDNN default): 1.24-1.29x its time with it, 1.47-1.54x without.
    pub tf32: bool,
    /// cuDNN's convolution algorithms picked by its heuristics instead of an
    /// exhaustive timed search (a small card's first run: less time and memory in the search).
    pub heuristic_search: bool,
}

/// The least arena limit a small card's session gets (below it a session can't
/// even hold a small network's weights).
pub const MIN_SESSION_LIMIT: u64 = 512 * 1024 * 1024;

/// A small card's arena limit for a new session: the room a job may take
/// (`job_vram`) less what the other loaded models hold (`others`), never more than the card less
/// the reserve, never under [`MIN_SESSION_LIMIT`].
pub fn session_limit(job_vram: u64, others: u64, total: u64, reserve: u64) -> u64 {
    job_vram.saturating_sub(others).min(total.saturating_sub(reserve)).max(MIN_SESSION_LIMIT)
}

/// `tuning` on a card under 8 GiB (`fail_fast`): the heuristic search and the
/// arena limit `limit` (the smaller one if `tuning` has its own), so an allocation over it fails
/// as `oom` into the retry levels instead of spilling into system memory; else `tuning` as it is.
/// GPU turn (RTX 2080 Ti as a 6 GB card): the heuristic ran Sidon, ClearVoice, RIFE, Compact and
/// depth as fast as the exhaustive search, with equal or lower peaks (ClearVoice 0.9 vs 1.7 GB);
/// GMFSS's first exhaustive run at 1080p was still searching after 9 minutes at 21 GB. The old
/// 96 s Sidon chunk with no limit on a card with 6 GB free spilled with no result after 160 s.
pub fn fail_fast(tuning: Tuning, fail_fast: bool, limit: Option<u64>) -> Tuning {
    if !fail_fast {
        return tuning;
    }
    let memory_limit = match (tuning.memory_limit, limit) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    Tuning { heuristic_search: true, memory_limit, ..tuning }
}

/// The frame models' arena choice (see `docs/ai-runtime.md` § Video memory): the
/// arena shrinks after each run, ONNX Runtime's workspace and limit stay as they were. Chosen
/// before the live measurement (`vision::tests_memory`), which compares the other options.
pub const FRAME_ARENA: Tuning =
    Tuning { prefer_nhwc: false, intra_threads: 0, shrink_arena: true, conv_max_workspace: None, memory_limit: None, tf32: false, heuristic_search: false };

/// `tuning` with `threads` CPU threads unless it sets its own (GMFSS's 1).
pub fn with_threads(tuning: Tuning, threads: Option<usize>) -> Tuning {
    match threads {
        Some(n) if tuning.intra_threads == 0 => Tuning { intra_threads: n, ..tuning },
        _ => tuning,
    }
}

/// [`load`] with session options `tuning` (used when the model isn't loaded yet).
pub fn load_with(engine: &Engine, id: &str, tuning: Tuning) -> Result<Arc<OnnxModel>, JobError> {
    load_via(engine, id, tuning, false)
}

/// [`load_with`] through an optimised copy of the export ([`open_with_copy`],
/// [`copy_for`]): for graphs whose session build is long (ClearVoice's).
pub fn load_with_copy(engine: &Engine, id: &str, tuning: Tuning) -> Result<Arc<OnnxModel>, JobError> {
    load_via(engine, id, tuning, true)
}

fn load_via(engine: &Engine, id: &str, tuning: Tuning, copy: bool) -> Result<Arc<OnnxModel>, JobError> {
    if !engine.device.has_ort() {
        let why = engine.device.ort.error.clone().unwrap_or_else(|| "ONNX Runtime is not loaded".into());
        return Err(JobError::internal(format!("frame models need ONNX Runtime: {why}")));
    }
    let (spec, path) = engine.require(id)?;
    let size = spec.size;
    let cuda = engine.device.ort.cuda;
    // The hardware allowance's CPU threads (a session that needs one keeps it).
    let tuning = with_threads(tuning, engine.ort_threads());
    // In the engine's cache folder (none: no copy).
    let copy = copy.then(|| engine.onnx_cache()).flatten().and_then(|dir| copy_for(engine, &dir, &path, &spec.sha256, cuda, tuning));
    engine.model(id, || {
        // A small card's session fails fast (sized once room was made for it).
        let tuning = engine.session_tuning(tuning);
        let t0 = std::time::Instant::now();
        let m = match &copy {
            Some(c) => open_with_copy(id, &path, c, cuda, tuning)?,
            None => open_with(id, &path, cuda, tuning)?,
        };
        log::info!(
            "{id}: ONNX session on {} in {} ms ({}, {:?} inputs {:?}, {tuning:?})",
            m.provider,
            t0.elapsed().as_millis(),
            path.display(),
            m.layout,
            m.inputs
        );
        Ok((m, size))
    })
}

/// The optimised copy of the export at `path` in the cache folder `dir`
/// for this engine's ONNX Runtime and device ([`super::ort_cache::copy_path`]).
pub fn copy_for(engine: &Engine, dir: &Path, path: &Path, sha256: &str, cuda: bool, tuning: Tuning) -> Option<std::path::PathBuf> {
    let ort = format!("{}|{}", engine.device.ort.version.as_deref().unwrap_or("?"), ort::info());
    let key = super::ort_cache::Key { sha256, ort: &ort, device: &engine.device.label, cuda, tuning };
    // A copy under the name of before is adopted, not rebuilt.
    super::ort_cache::resolve(dir, path, &key)
}

/// A session for the ONNX file at `path`.
pub fn open(id: &str, path: &Path, cuda: bool) -> Result<OnnxModel, JobError> {
    open_with(id, path, cuda, Tuning::default())
}

/// [`open`] with session options `tuning`.
pub fn open_with(id: &str, path: &Path, cuda: bool, tuning: Tuning) -> Result<OnnxModel, JobError> {
    open_at(id, path, cuda, tuning, GraphOptimizationLevel::All, None)
}

/// [`open_with`] through the optimised copy at `copy` ([`super::ort_cache`]: the
/// worker's cache folder, never next to the export): read without optimising when it is there
/// (ClearVoice's sessions: 2.9 / 5.1 s instead of 7.1 / 7.6 s from the exports, 5060 Ti, other
/// lanes building); otherwise built from the export at `path` and written there for
/// the next time. a copy that isn't whole or fails to open is removed and
/// rebuilt; one that can't be written (or a build that fails while writing it) only costs the next
/// build its time; the cache stays bounded ([`super::ort_cache::prune`]).
pub fn open_with_copy(id: &str, path: &Path, copy: &Path, cuda: bool, tuning: Tuning) -> Result<OnnxModel, JobError> {
    use super::ort_cache;
    if copy.is_file() {
        if ort_cache::looks_whole(copy) {
            match open_at(id, copy, cuda, tuning, GraphOptimizationLevel::Disable, None) {
                Ok(m) => {
                    ort_cache::touch(copy);
                    return Ok(m);
                }
                Err(e) => log::warn!("{id}: the optimised copy {} failed to open ({e:?}); rebuilding it", copy.display()),
            }
        } else {
            log::warn!("{id}: the optimised copy {} isn't whole; rebuilding it", copy.display());
        }
        let _ = std::fs::remove_file(copy);
    }
    let Some(dir) = copy.parent() else { return open_with(id, path, cuda, tuning) };
    if let Err(e) = std::fs::create_dir_all(dir) {
        log::warn!("{id}: no optimised copy ({}: {e})", dir.display());
        return open_with(id, path, cuda, tuning);
    }
    let part = ort_cache::part_path(copy);
    let m = match open_at(id, path, cuda, tuning, GraphOptimizationLevel::All, Some(&part)) {
        Ok(m) => m,
        Err(e) => {
            let _ = std::fs::remove_file(&part);
            log::warn!("{id}: the session that writes the optimised copy {} failed ({e:?}); opening the export alone", copy.display());
            return open_with(id, path, cuda, tuning);
        }
    };
    let written = if ort_cache::looks_whole(&part) { std::fs::rename(&part, copy) } else { Err(std::io::Error::other("not an ORT-format file")) };
    match written {
        Ok(()) => ort_cache::prune(dir, copy, ort_cache::CAP),
        Err(e) => {
            log::warn!("{id}: the optimised copy {} could not be written: {e}", copy.display());
            let _ = std::fs::remove_file(&part);
        }
    }
    Ok(m)
}

/// A session for `path` at optimisation `level`, the optimised graph written to `save`.
fn open_at(id: &str, path: &Path, cuda: bool, tuning: Tuning, level: GraphOptimizationLevel, save: Option<&Path>) -> Result<OnnxModel, JobError> {
    open_profiled_at(id, path, cuda, tuning, level, save, None)
}

/// tests: [`open_with`] with ONNX Runtime's per-node profile written under `prefix`
/// ([`OnnxModel::end_profiling`] names the file).
#[cfg(test)]
pub(crate) fn open_profiled(id: &str, path: &Path, cuda: bool, tuning: Tuning, prefix: &Path) -> Result<OnnxModel, JobError> {
    open_profiled_at(id, path, cuda, tuning, GraphOptimizationLevel::All, None, Some(prefix))
}

/// [`open_at`], profiled into `profile` when given.
fn open_profiled_at(
    id: &str,
    path: &Path,
    cuda: bool,
    tuning: Tuning,
    level: GraphOptimizationLevel,
    save: Option<&Path>,
    profile: Option<&Path>,
) -> Result<OnnxModel, JobError> {
    let err = |e: ort::Error<ort::session::builder::SessionBuilder>| JobError::from_message(e.to_string());
    // The environment's providers (`device::init`) are replaced by this session's own.
    let builder = Session::builder()?.with_optimization_level(level).map_err(err)?.with_no_environment_execution_providers().map_err(err)?;
    let mut builder = builder.with_execution_providers(providers(cuda, tuning)).map_err(err)?;
    if let Some(p) = save {
        builder = builder.with_config_entry("session.save_model_format", "ORT").map_err(err)?.with_optimized_model_path(p).map_err(err)?;
    }
    if let Some(p) = profile {
        builder = builder.with_profiling(p).map_err(err)?;
    }
    // GMFSS — a session whose CPU operators must run on one thread.
    if tuning.intra_threads > 0 {
        builder = builder.with_intra_threads(tuning.intra_threads).map_err(err)?;
    }
    // Hollistic: the processor runs float32; a float16 export is converted first ([`super::onnx_f32`]:
    // the cutout's encoder runs in 0.6 of the time).
    let wide = if cuda { None } else { std::fs::read(path).ok().and_then(|b| super::onnx_f32::to_f32(&b)) };
    let session = match wide {
        Some(bytes) => builder.commit_from_memory(&bytes)?,
        None => builder.commit_from_file(path)?,
    };
    let inputs: Vec<Input> = session
        .inputs()
        .iter()
        .map(|i| Input { name: i.name().to_string(), dims: i.dtype().tensor_shape().map(|s| s.iter().copied().collect()).unwrap_or_default() })
        .collect();
    let outputs: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
    let elem = match session.inputs().first().and_then(|i| i.dtype().tensor_type()) {
        Some(TensorElementType::Float16) => Elem::F16,
        Some(TensorElementType::Float32) => Elem::F32,
        other => return Err(JobError::internal(format!("{id}: unsupported input type {other:?}"))),
    };
    let layout = inputs.first().map_or(Layout::Nchw, |i| Layout::of(&i.dims));
    Ok(OnnxModel {
        id: id.to_string(),
        session: Mutex::new(session),
        provider: if cuda { "cuda" } else { "cpu" },
        elem,
        inputs,
        outputs,
        layout,
        seen: Mutex::new(HashSet::new()),
        pinned: AtomicBool::new(cuda),
        shrink_arena: cuda && tuning.shrink_arena,
        tuning,
    })
}

/// The execution providers of a session: CUDA (memory arena grown only by what is asked, so
/// the video memory a frame size needs is what stays allocated) then the CPU, or the CPU only.
#[cfg(feature = "cuda")]
fn providers(cuda: bool, tuning: Tuning) -> Vec<ort::ep::ExecutionProviderDispatch> {
    use ort::ep;
    let mut v = vec![];
    if cuda {
        // TF32 off: the float32 parts of the frame models (RIFE's warps) are memory-bound and
        // measured faster in full precision.
        let mut c = ep::CUDA::default().with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested).with_tf32(tuning.tf32);
        if tuning.prefer_nhwc {
            c = c.with_prefer_nhwc(true);
        }
        // The arena options ([`Tuning`]).
        if let Some(max) = tuning.conv_max_workspace {
            c = c.with_conv_max_workspace(max);
        }
        if let Some(limit) = tuning.memory_limit {
            c = c.with_memory_limit(usize::try_from(limit).unwrap_or(usize::MAX));
        }
        if tuning.heuristic_search {
            c = c.with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic);
        }
        v.push(c.build());
    }
    v.push(ep::CPU::default().build());
    v
}

#[cfg(not(feature = "cuda"))]
fn providers(_cuda: bool, _tuning: Tuning) -> Vec<ort::ep::ExecutionProviderDispatch> {
    vec![ort::ep::CPU::default().build()]
}

/// `n` rounded up to a multiple of `mul`.
pub fn pad_to(n: usize, mul: usize) -> usize {
    let mul = mul.max(1);
    n.div_ceil(mul).saturating_mul(mul)
}

/// How the padded border is filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pad {
    /// Zeros (RIFE: what its reference implementation does).
    Zero,
    /// Mirrored without repeating the edge (`dcb|abcd|cba`).
    Reflect,
}

/// The index `i` of a padded row/column mapped into `0..n` (reflect).
fn reflect(i: usize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let m = i % period;
    if m < n { m } else { period - m }
}

/// A frame file: `w × h × c` float16 values, row-major, little-endian.
pub fn read_frame(path: &Path, w: usize, h: usize, c: usize) -> Result<Vec<f16>, JobError> {
    let bad = |e: std::io::Error| JobError::bad_request(format!("{}: {e}", path.display()));
    let n = w.saturating_mul(h).saturating_mul(c);
    let len = std::fs::metadata(path).map_err(bad)?.len();
    if len != (n as u64).saturating_mul(2) {
        return Err(JobError::bad_request(format!("{}: {len} bytes, expected {} for {w}×{h}×{c} float16", path.display(), n.saturating_mul(2))));
    }
    let mut data = vec![f16::ZERO; n];
    // Large frames read in parallel parts.
    effectcraft_ml_protocol::exchange::read_into(path, bytemuck::cast_slice_mut(&mut data)).map_err(bad)?;
    if cfg!(target_endian = "big") {
        data.par_iter_mut().for_each(|v| *v = f16::from_bits(u16::from_le(v.to_bits())));
    }
    Ok(data)
}

/// Write `data` as a frame file.
pub fn write_frame(path: &Path, data: &[f16]) -> Result<(), JobError> {
    let res = if cfg!(target_endian = "big") {
        let le: Vec<f16> = data.par_iter().map(|v| f16::from_bits(v.to_bits().to_le())).collect();
        write_exchange_file(path, bytemuck::cast_slice::<f16, u8>(&le))
    } else {
        write_exchange_file(path, bytemuck::cast_slice::<f16, u8>(data))
    };
    res.map_err(|e| JobError::internal(format!("{}: {e}", path.display())))
}

/// Write `data` as an unsigned 16-bit frame file (`upscale`'s default output).
pub fn write_frame_u16(path: &Path, data: &[u16]) -> Result<(), JobError> {
    let res = if cfg!(target_endian = "big") {
        let le: Vec<u16> = data.par_iter().map(|v| v.to_le()).collect();
        write_exchange_file(path, bytemuck::cast_slice::<u16, u8>(&le))
    } else {
        write_exchange_file(path, bytemuck::cast_slice::<u16, u8>(data))
    };
    res.map_err(|e| JobError::internal(format!("{}: {e}", path.display())))
}

/// Write a file of the exchange folder: [`effectcraft_ml_protocol::exchange::write`]
/// (overwritten in place, temporary, large files in parallel parts).
pub fn write_exchange_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    effectcraft_ml_protocol::exchange::write(path, bytes)
}

/// Channels `pick` (indices into the frame's `c` channels; one per tensor channel) of the
/// `w × h × c` frame as a `pw × ph` image tensor (`pw ≥ w`, `ph ≥ h`) in `layout`, padded by
/// `pad`, in precision `elem`.
pub fn to_tensor(frame: &[f16], (w, h, c): (usize, usize, usize), pick: &[usize], (pw, ph): (usize, usize), pad: Pad, elem: Elem, layout: Layout) -> Planes {
    let n = pick.len();
    if layout == Layout::Nhwc && pad == Pad::Zero && elem == Elem::F16 {
        // The common case (RIFE): pixels copied row by row, the padding left at zero.
        let mut out = vec![f16::ZERO; n * pw * ph];
        // All channels in order (RGB frames): whole rows copied.
        let all = n == c && pick.iter().enumerate().all(|(i, &k)| i == k);
        out.par_chunks_mut((pw * n).max(1)).zip(frame.par_chunks((w * c).max(1))).for_each(|(o, src)| {
            if all && let Some(d) = o.get_mut(..src.len()) {
                d.copy_from_slice(src);
                return;
            }
            for (op, sp) in o.chunks_exact_mut(n.max(1)).zip(src.chunks_exact(c.max(1))) {
                for (d, &ch) in op.iter_mut().zip(pick) {
                    *d = sp.get(ch).copied().unwrap_or(f16::ZERO);
                }
            }
        });
        return Planes::F16(out);
    }
    if layout == Layout::Nhwc && pad == Pad::Zero && elem == Elem::F32 && n == c && pick.iter().enumerate().all(|(i, &k)| i == k) {
        // All channels in order into a float32 model (frames above 1920×1080): whole rows
        // converted (vectorised), the padding left at zero.
        let mut out = vec![0f32; n * pw * ph];
        out.par_chunks_mut((pw * n).max(1)).zip(frame.par_chunks((w * c).max(1))).for_each(|(o, src)| {
            if let Some(d) = o.get_mut(..src.len()) {
                src.convert_to_f32_slice(d);
            }
        });
        return Planes::F32(out);
    }
    if let (Layout::Nchw, Pad::Zero, Elem::F16, &[k0, k1, k2]) = (layout, pad, elem, pick)
        && pw >= w
        && ph >= h
    {
        // The common case for NCHW models: each source row spread into a row of
        // each of the three planes in one pass, the padding left at zero.
        let mut out = vec![f16::ZERO; 3 * pw * ph];
        let (p0, rest) = out.split_at_mut(pw * ph);
        let (p1, p2) = rest.split_at_mut(pw * ph);
        let rows = p0.par_chunks_mut(pw.max(1)).zip(p1.par_chunks_mut(pw.max(1))).zip(p2.par_chunks_mut(pw.max(1)));
        rows.zip(frame.par_chunks((w * c).max(1))).for_each(|(((r0, r1), r2), src)| {
            for (((d0, d1), d2), sp) in r0.iter_mut().zip(r1.iter_mut()).zip(r2.iter_mut()).zip(src.chunks_exact(c.max(1))) {
                *d0 = sp.get(k0).copied().unwrap_or(f16::ZERO);
                *d1 = sp.get(k1).copied().unwrap_or(f16::ZERO);
                *d2 = sp.get(k2).copied().unwrap_or(f16::ZERO);
            }
        });
        return Planes::F16(out);
    }
    let src = |x: usize, y: usize, ch: usize| -> f16 {
        let (sx, sy) = match pad {
            Pad::Zero if x >= w || y >= h => return f16::ZERO,
            Pad::Zero => (x, y),
            Pad::Reflect => (reflect(x, w), reflect(y, h)),
        };
        frame.get((sy * w + sx) * c + ch).copied().unwrap_or(f16::ZERO)
    };
    // Output row `r` (a padded row of one plane, or a row of interleaved pixels).
    let row = |r: usize, put: &mut dyn FnMut(usize, f16)| match layout {
        Layout::Nchw => {
            let (p, y) = (r / ph.max(1), r % ph.max(1));
            let ch = pick.get(p).copied().unwrap_or(0);
            for x in 0..pw {
                put(x, src(x, y, ch));
            }
        }
        Layout::Nhwc => {
            for x in 0..pw {
                for (k, &ch) in pick.iter().enumerate() {
                    put(x * n + k, src(x, r, ch));
                }
            }
        }
    };
    let row_len = (if layout == Layout::Nchw { pw } else { pw * n }).max(1);
    match elem {
        Elem::F16 => {
            let mut out = vec![f16::ZERO; n * pw * ph];
            out.par_chunks_mut(row_len).enumerate().for_each(|(r, o)| {
                row(r, &mut |i, v| {
                    if let Some(d) = o.get_mut(i) {
                        *d = v;
                    }
                })
            });
            Planes::F16(out)
        }
        Elem::F32 => {
            let mut out = vec![0f32; n * pw * ph];
            out.par_chunks_mut(row_len).enumerate().for_each(|(r, o)| {
                row(r, &mut |i, v| {
                    if let Some(d) = o.get_mut(i) {
                        *d = v.to_f32();
                    }
                })
            });
            Planes::F32(out)
        }
    }
}

/// [`to_frame`] without alpha, reusing the tensor's memory when it already is the frame's layout
/// (float16 NHWC with 3 channels: the rows below the frame are cut off, a wider tensor's rows
/// are moved together).
pub fn into_frame(img: Planes, layout: Layout, tc: usize, (pw, ph): (usize, usize), (w, h): (usize, usize)) -> Vec<f16> {
    match img {
        Planes::F16(mut v) if layout == Layout::Nhwc && tc == 3 && pw >= w && ph >= h && v.len() >= pw * ph * 3 => {
            if pw != w {
                for y in 1..h {
                    v.copy_within(y * pw * 3..(y * pw + w) * 3, y * w * 3);
                }
            }
            v.truncate(w * h * 3);
            v.par_iter_mut().for_each(|x| *x = x.max(f16::ZERO));
            v
        }
        // A float32 model (frames above 1920×1080): rows converted (vectorised), then clamped.
        Planes::F32(v) if layout == Layout::Nhwc && tc == 3 && pw >= w && ph >= h && v.len() >= pw * ph * 3 => {
            let mut out = vec![f16::ZERO; w * h * 3];
            out.par_chunks_mut((w * 3).max(1)).zip(v.par_chunks((pw * 3).max(1))).for_each(|(o, src)| {
                if let Some(s) = src.get(..o.len()) {
                    o.convert_from_f32_slice(s);
                }
                for x in o.iter_mut() {
                    *x = x.max(f16::ZERO);
                }
            });
            out
        }
        other => to_frame(&other, None, layout, tc, (pw, ph), (w, h)),
    }
}

/// An element of a tensor's data.
trait Value: Copy + Send + Sync {
    fn f(self) -> f32;
    /// As float16, clamped at 0.
    fn h0(self) -> f16;
}

impl Value for f16 {
    #[inline]
    fn f(self) -> f32 {
        self.to_f32()
    }
    #[inline]
    fn h0(self) -> f16 {
        // NaN becomes 0, as in the float32 path (`f32::max` returns the other value).
        if self > f16::ZERO { self } else { f16::ZERO }
    }
}

impl Value for f32 {
    #[inline]
    fn f(self) -> f32 {
        self
    }
    #[inline]
    fn h0(self) -> f16 {
        f16::from_f32(self.max(0.0))
    }
}

/// The top-left `w × h` of an image tensor (`layout`, `tc ≥ 3` channels, `pw × ph`) as a frame:
/// its first three channels as colour, clamped at 0, and with `alpha` (a tensor of the same
/// form whose first three channels hold the alpha plane as grey) a fourth channel, their mean
/// clamped to 0..1.
pub fn to_frame(img: &Planes, alpha: Option<&Planes>, layout: Layout, tc: usize, (pw, ph): (usize, usize), (w, h): (usize, usize)) -> Vec<f16> {
    fn go<T: Value>(img: &[T], alpha: Option<&[T]>, layout: Layout, tc: usize, (pw, ph): (usize, usize), (w, h): (usize, usize)) -> Vec<f16> {
        let c = if alpha.is_some() { 4 } else { 3 };
        let mut out = vec![f16::ZERO; w * h * c];
        let get = |d: &[T], i: usize| d.get(i).map_or(0.0, |v| v.f());
        // A row of plane `k` (NCHW).
        fn rows<T>(d: &[T], k: usize, y: usize, (pw, ph): (usize, usize), w: usize) -> Option<&[T]> {
            let at = (k * ph + y) * pw;
            d.get(at..at + w)
        }
        let plane = |d, k, y| rows(d, k, y, (pw, ph), w);
        out.par_chunks_mut((w * c).max(1)).enumerate().for_each(|(y, row)| {
            // NCHW: the planes' rows zipped (the common case; no index arithmetic per value).
            if layout == Layout::Nchw
                && let (Some(r0), Some(r1), Some(r2)) = (plane(img, 0, y), plane(img, 1, y), plane(img, 2, y))
            {
                match alpha.map(|a| (plane(a, 0, y), plane(a, 1, y), plane(a, 2, y))) {
                    None => {
                        for (((px, v0), v1), v2) in row.chunks_exact_mut(c).zip(r0).zip(r1).zip(r2) {
                            for (d, v) in px.iter_mut().zip([v0, v1, v2]) {
                                *d = v.h0();
                            }
                        }
                        return;
                    }
                    Some((Some(a0), Some(a1), Some(a2))) => {
                        let rows = row.chunks_exact_mut(c).zip(r0).zip(r1).zip(r2).zip(a0.iter().zip(a1).zip(a2));
                        for ((((px, v0), v1), v2), ((b0, b1), b2)) in rows {
                            for (d, v) in px.iter_mut().zip([v0, v1, v2]) {
                                *d = v.h0();
                            }
                            if let Some(d) = px.get_mut(3) {
                                *d = f16::from_f32(((b0.f() + b1.f() + b2.f()) / 3.0).clamp(0.0, 1.0));
                            }
                        }
                        return;
                    }
                    Some(_) => {}
                }
            }
            for (x, px) in row.chunks_exact_mut(c).enumerate() {
                let at = |k: usize| layout.index(tc, pw, ph, k, x, y);
                for (k, v) in px.iter_mut().take(3).enumerate() {
                    *v = f16::from_f32(get(img, at(k)).max(0.0));
                }
                if let (Some(a), Some(v)) = (alpha, px.get_mut(3)) {
                    *v = f16::from_f32(((get(a, at(0)) + get(a, at(1)) + get(a, at(2))) / 3.0).clamp(0.0, 1.0));
                }
            }
        });
        out
    }
    match (img, alpha) {
        (Planes::F16(i), None) => go(i, None, layout, tc, (pw, ph), (w, h)),
        (Planes::F32(i), None) => go(i, None, layout, tc, (pw, ph), (w, h)),
        (Planes::F16(i), Some(Planes::F16(a))) => go(i, Some(a), layout, tc, (pw, ph), (w, h)),
        (Planes::F32(i), Some(Planes::F32(a))) => go(i, Some(a), layout, tc, (pw, ph), (w, h)),
        // One model's passes share a precision; mixed ones are converted.
        (i, Some(a)) => {
            let f = |p: &Planes| (0..p.len()).map(|k| p.at(k)).collect::<Vec<f32>>();
            go(&f(i), Some(&f(a)), layout, tc, (pw, ph), (w, h))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: usize, h: usize, c: usize) -> Vec<f16> {
        (0..w * h * c).map(|i| f16::from_f32(i as f32)).collect()
    }

    fn values(p: &Planes) -> Vec<f32> {
        (0..p.len()).map(|i| p.at(i)).collect()
    }

    #[test]
    fn padding_rounds_up_to_the_multiple() {
        assert_eq!(pad_to(1080, 64), 1088);
        assert_eq!(pad_to(1920, 64), 1920);
        assert_eq!(pad_to(1, 64), 64);
        assert_eq!(pad_to(0, 64), 0);
        assert_eq!(pad_to(5, 0), 5);
    }

    #[test]
    fn layouts_come_from_the_input_shape() {
        assert_eq!(Layout::of(&[1, 3, -1, -1]), Layout::Nchw);
        assert_eq!(Layout::of(&[1, -1, -1, 3]), Layout::Nhwc);
        assert_eq!(Layout::of(&[-1, -1, -1, 4]), Layout::Nhwc);
        assert_eq!(Layout::of(&[1, 3, 64, 3]), Layout::Nchw, "ambiguous: the usual one");
        assert_eq!(Layout::of(&[]), Layout::Nchw);
        assert_eq!(Layout::Nhwc.shape(3, 8, 4), [1, 4, 8, 3]);
        assert_eq!(Layout::Nchw.split(&[1, 3, 4, 8]), Some((3, 4, 8)));
        assert_eq!(Layout::Nhwc.split(&[1, 4, 8, 3]), Some((3, 4, 8)));
        assert_eq!(Layout::Nhwc.split(&[2, 4, 8, 3]), None);
    }

    #[test]
    fn tensors_take_the_picked_channels_with_zero_or_reflect_padding() {
        // 3×2 RGBA: value = (y·3 + x)·4 + channel.
        let f = frame(3, 2, 4);
        let z = values(&to_tensor(&f, (3, 2, 4), &[0, 3], (4, 3), Pad::Zero, Elem::F32, Layout::Nchw));
        assert_eq!(&z[..12], &[0., 4., 8., 0., 12., 16., 20., 0., 0., 0., 0., 0.]);
        assert_eq!(&z[12..16], &[3., 7., 11., 0.]);
        let r = values(&to_tensor(&f, (3, 2, 4), &[1], (5, 4), Pad::Reflect, Elem::F32, Layout::Nchw));
        // Row 0: x 0 1 2 | 1 0 → channel 1 of (y·3+x).
        assert_eq!(&r[..5], &[1., 5., 9., 5., 1.]);
        // Rows 2, 3 mirror rows 0 and 1 (h = 2: 0 1 | 0 1).
        assert_eq!(&r[10..15], &r[..5]);
        assert_eq!(&r[15..20], &r[5..10]);
        let h = to_tensor(&f, (3, 2, 4), &[2], (3, 2), Pad::Zero, Elem::F16, Layout::Nchw);
        assert!(matches!(h, Planes::F16(_)));
        assert_eq!(values(&h), [2., 6., 10., 14., 18., 22.]);
        // NHWC: pixels with their picked channels, padded at the right and bottom.
        let n = values(&to_tensor(&f, (3, 2, 4), &[3, 3, 3], (4, 3), Pad::Zero, Elem::F16, Layout::Nhwc));
        assert_eq!(&n[..12], &[3., 3., 3., 7., 7., 7., 11., 11., 11., 0., 0., 0.]);
        assert_eq!(&n[12..15], &[15., 15., 15.]);
        assert!(n[24..].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn frames_take_the_top_left_of_the_tensors() {
        // A 3-channel 4×3 NCHW tensor: value = index − 5 (negatives clamp to 0).
        let t = Planes::F32((0..3 * 3 * 4).map(|i| i as f32 - 5.0).collect());
        let f = to_frame(&t, None, Layout::Nchw, 3, (4, 3), (2, 2));
        let got: Vec<f32> = f.iter().map(|v| v.to_f32()).collect();
        assert_eq!(got, [0., 7., 19., 0., 8., 20., 0., 11., 23., 0., 12., 24.]);
        // NHWC with alpha: the alpha tensor's three channels averaged and clamped to 0..1.
        let n = Planes::F16((0..3 * 2 * 2).map(|i| f16::from_f32(i as f32 * 0.1)).collect());
        let f = to_frame(&n, Some(&n), Layout::Nhwc, 3, (2, 2), (1, 2));
        let got: Vec<f32> = f.iter().map(|v| (v.to_f32() * 100.0).round() / 100.0).collect();
        assert_eq!(got, [0.0, 0.1, 0.2, 0.1, 0.6, 0.7, 0.8, 0.7]);
        // A tensor smaller than it claims reads as zeros instead of panicking.
        let short = Planes::F16(vec![f16::ONE; 2]);
        assert_eq!(to_frame(&short, None, Layout::Nhwc, 3, (2, 2), (2, 2)).iter().filter(|v| v.to_f32() == 1.0).count(), 2);
    }

    #[test]
    fn frames_reuse_an_nhwc_tensor_and_agree_with_the_general_path() {
        // 3-channel NHWC 4×3 tensor cropped to 3×2, negatives clamped.
        let t: Vec<f16> = (0..4 * 3 * 3).map(|i| f16::from_f32(i as f32 - 4.0)).collect();
        for (pw, w) in [(4, 3), (4, 4)] {
            let general = to_frame(&Planes::F16(t.clone()), None, Layout::Nhwc, 3, (pw, 3), (w, 2));
            assert_eq!(into_frame(Planes::F16(t.clone()), Layout::Nhwc, 3, (pw, 3), (w, 2)), general, "{pw} {w}");
            // float32 (frames above 1920×1080), NaN to 0 like the general path
            let mut f: Vec<f32> = t.iter().map(|v| v.to_f32()).collect();
            f[5] = f32::NAN;
            let general = to_frame(&Planes::F32(f.clone()), None, Layout::Nhwc, 3, (pw, 3), (w, 2));
            assert_eq!(into_frame(Planes::F32(f), Layout::Nhwc, 3, (pw, 3), (w, 2)), general, "f32 {pw} {w}");
        }
        // Other forms go the general way.
        let n = Planes::F32((0..3 * 2 * 2).map(|i| i as f32).collect());
        assert_eq!(into_frame(n.clone(), Layout::Nchw, 3, (2, 2), (1, 1)), to_frame(&n, None, Layout::Nchw, 3, (2, 2), (1, 1)));
    }

    #[test]
    fn the_fast_and_the_general_tensor_paths_agree() {
        // RGB frames (all channels in order: the row-copy and row-convert paths).
        let rgb = frame(5, 3, 3);
        for layout in [Layout::Nhwc, Layout::Nchw] {
            let fast = to_tensor(&rgb, (5, 3, 3), &[0, 1, 2], (8, 4), Pad::Zero, Elem::F16, layout);
            let wide = to_tensor(&rgb, (5, 3, 3), &[0, 1, 2], (8, 4), Pad::Zero, Elem::F32, layout);
            assert_eq!(values(&fast), values(&wide), "{layout:?}");
            assert!(matches!(wide, Planes::F32(_)));
        }
        let f = frame(5, 3, 4);
        for pick in [[0usize, 1, 2], [3, 3, 3]] {
            for layout in [Layout::Nhwc, Layout::Nchw] {
                let fast = to_tensor(&f, (5, 3, 4), &pick, (8, 4), Pad::Zero, Elem::F16, layout);
                let slow = to_tensor(&f, (5, 3, 4), &pick, (8, 4), Pad::Zero, Elem::F32, layout);
                assert_eq!(values(&fast), values(&slow), "{layout:?}");
            }
        }
    }

    /// The NCHW rows path of `to_frame` gives what indexing each value gives (colour clamped
    /// at 0, NaN to 0, alpha the clamped mean), and a short tensor still reads as zeros.
    #[test]
    fn nchw_frames_agree_with_indexing() {
        let (pw, ph, w, h) = (5usize, 4usize, 3usize, 2usize);
        let n = 3 * pw * ph;
        let raw: Vec<f32> = (0..n).map(|i| if i == 7 { f32::NAN } else { i as f32 * 0.02 - 0.3 }).collect();
        let al: Vec<f32> = (0..n).map(|i| i as f32 * 0.03 - 0.2).collect();
        for (img, a) in [
            (Planes::F32(raw.clone()), Planes::F32(al.clone())),
            (Planes::F16(raw.iter().map(|v| f16::from_f32(*v)).collect()), Planes::F16(al.iter().map(|v| f16::from_f32(*v)).collect())),
        ] {
            for alpha in [None, Some(&a)] {
                let got = to_frame(&img, alpha, Layout::Nchw, 3, (pw, ph), (w, h));
                let c = if alpha.is_some() { 4 } else { 3 };
                for y in 0..h {
                    for x in 0..w {
                        for k in 0..3 {
                            let v = img.at(Layout::Nchw.index(3, pw, ph, k, x, y));
                            let want = if v > 0.0 { f16::from_f32(v) } else { f16::ZERO };
                            assert_eq!(got[(y * w + x) * c + k], want, "{x} {y} {k}");
                        }
                        if alpha.is_some() {
                            let m = (0..3).map(|k| a.at(Layout::Nchw.index(3, pw, ph, k, x, y))).sum::<f32>() / 3.0;
                            assert_eq!(got[(y * w + x) * c + 3], f16::from_f32(m.clamp(0.0, 1.0)));
                        }
                    }
                }
            }
        }
        let short = Planes::F16(vec![f16::ONE; 4]);
        assert_eq!(to_frame(&short, None, Layout::Nchw, 3, (2, 2), (2, 2)).iter().filter(|v| v.to_f32() == 1.0).count(), 4, "the first plane only");
    }

    #[test]
    fn frame_files_round_trip_and_wrong_sizes_are_refused() {
        let dir = std::env::temp_dir().join(format!("ec-ml-frames-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("f.bin");
        let f = frame(4, 2, 3);
        write_frame(&p, &f).unwrap();
        assert_eq!(read_frame(&p, 4, 2, 3).unwrap(), f);
        let e = read_frame(&p, 4, 2, 4).unwrap_err();
        assert!(matches!(e, JobError::Failed(effectcraft_ml_protocol::ErrorKind::BadRequest, _)), "{e}");
        assert!(read_frame(&dir.join("none.bin"), 1, 1, 3).is_err());
        // Overwritten in place: a smaller frame leaves no tail of the larger one.
        write_frame(&p, &frame(2, 2, 3)).unwrap();
        assert_eq!(read_frame(&p, 2, 2, 3).unwrap(), frame(2, 2, 3));
        write_frame(&p, &frame(3, 3, 3)).unwrap();
        assert_eq!(read_frame(&p, 3, 3, 3).unwrap(), frame(3, 3, 3));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reflect_mirrors_without_repeating_the_edge() {
        let idx: Vec<usize> = (0..8).map(|i| reflect(i, 3)).collect();
        assert_eq!(idx, [0, 1, 2, 1, 0, 1, 2, 1]);
        assert_eq!(reflect(5, 1), 0);
    }
}
