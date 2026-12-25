//! GPU attempts in error scopes, with which error they met.
//!
//! [`Gpu::within_scopes`] is upstream's `within_memory` with a typed error: an out-of-memory (or
//! internal) error, a validation error (a texture whose allocation failed elsewhere, one over the
//! device's limits) or a retired context. Callers back off only for real out-of-memory errors.
//!
//! The accelerator calls the CPU renderer makes (a frame, a chain of effects, an Advanced 3D
//! scene, a particle simulation) run in scopes of their own ([`Gpu::scoped`]): on the export's
//! frame threads and Auto's CPU side nothing else scoped them, so a failed allocation reached the
//! device's uncaptured handler (wgpu's default panics the thread; the app's retires the GPU
//! compositor for the session). A failure there returns `None` (the CPU renders that part) and is
//! passed on to an enclosing [`Gpu::within_scopes`] on the same thread, whose caller then retries
//! on the CPU.

use std::cell::{Cell, RefCell};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::Gpu;

/// Why a scoped GPU attempt failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScopeError {
    /// The GPU ran out of memory, or an internal error (some drivers report a failed allocation
    /// as one: Adreno's `ERROR_INITIALIZATION_FAILED`).
    OutOfMemory(String),
    /// A validation error: a texture over the device's limits, or one whose allocation failed
    /// on another thread reaching this one through a shared cache.
    Validation(String),
    /// The context is retired (device lost, a readback timed out).
    Retired(String),
}

impl ScopeError {
    pub fn is_out_of_memory(&self) -> bool {
        matches!(self, ScopeError::OutOfMemory(_))
    }

    /// What it was, for the log ("the GPU ran out of memory", "GPU validation error", …).
    pub fn kind(&self) -> &'static str {
        match self {
            ScopeError::OutOfMemory(_) => "the GPU ran out of memory",
            ScopeError::Validation(_) => "GPU validation error",
            ScopeError::Retired(_) => "the GPU context is retired",
        }
    }
}

impl std::fmt::Display for ScopeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (ScopeError::OutOfMemory(m) | ScopeError::Validation(m) | ScopeError::Retired(m)) = self;
        f.write_str(m)
    }
}

thread_local! {
    /// The first failure a nested [`Gpu::scoped`] call met inside the innermost running
    /// [`Gpu::within_scopes`] of this thread (it fell back itself; the enclosing attempt fails).
    static NESTED: RefCell<Option<ScopeError>> = const { RefCell::new(None) };
    /// How many [`Gpu::within_scopes`] run on this thread (a failure is passed on only inside one).
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// One running [`Gpu::within_scopes`] in [`DEPTH`] (left by a panic too).
struct Depth;

impl Depth {
    fn enter() -> Depth {
        DEPTH.set(DEPTH.get().saturating_add(1));
        Depth
    }
}

impl Drop for Depth {
    fn drop(&mut self) {
        DEPTH.set(DEPTH.get().saturating_sub(1));
    }
}

/// Test hook ([`Gpu::fail_next_scoped_calls`]): (context address, scoped calls left to fail).
static INJECTED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static ANY_INJECTED: AtomicBool = AtomicBool::new(false);

impl Gpu {
    /// Run `f` in this thread's out-of-memory, internal-error and validation scopes. A failed
    /// result is discarded and cached allocations are released; callers can retry with a fresh
    /// CPU renderer. A failure a nested accelerator call met and fell back from counts too.
    pub fn within_scopes<T>(&self, f: impl FnOnce() -> T) -> Result<T, ScopeError> {
        if let Err(error) = self.ctx.check_health() {
            // Upstream's #3357 (queued jobs may still own this context after the
            // UI detached it. Release its working caches before CPU fallback adds host-memory
            // pressure.
            self.ctx.discard_kept();
            return Err(ScopeError::Retired(error));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let outer = NESTED.take();
            let oom = self.ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let internal = self.ctx.device.push_error_scope(wgpu::ErrorFilter::Internal);
            let validation = self.ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let depth = Depth::enter();
            let out = f();
            drop(depth);
            let validation = pollster::block_on(validation.pop());
            let internal = pollster::block_on(internal.pop());
            let oom = pollster::block_on(oom.pop());
            let nested = NESTED.replace(outer);
            // Upstream's typed scope observations, before they are combined.
            self.scoped_observations.report_scopes(oom.is_some(), internal.is_some(), validation.is_some());
            let failed = internal
                .or(oom)
                .map(|e| ScopeError::OutOfMemory(e.to_string()))
                .or_else(|| validation.map(|e| ScopeError::Validation(e.to_string())))
                .or(nested);
            match failed {
                Some(e) => {
                    // Upstream's #1319 cleanup: the work's textures go back to the pool when
                    // dropped, so drop them first; then forget everything kept for reuse.
                    drop(out);
                    self.ctx.discard_kept();
                    Err(e)
                }
                None => self.finish_scopes(out),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let out = f();
            self.finish_scopes(out)
        }
    }

    /// Upstream's `finish_memory_attempt` (retirement without a scoped error (for
    /// example, a readback timeout) releases the same retained resources as a rejected
    /// allocation before the caller retries.
    fn finish_scopes<T>(&self, out: T) -> Result<T, ScopeError> {
        match self.ctx.check_health() {
            Ok(()) => Ok(out),
            Err(error) => {
                // Dropping the result can return leased textures to the pool.
                drop(out);
                self.ctx.discard_kept();
                Err(ScopeError::Retired(error))
            }
        }
    }

    /// An accelerator call in scopes of its own: `None` when it failed (the caller renders that
    /// part on the CPU, as for any call the GPU declines), and an enclosing
    /// [`Gpu::within_scopes`] on this thread fails with it. `what` names the call in the log.
    pub(crate) fn scoped<T>(&self, what: &str, f: impl FnOnce() -> Option<T>) -> Option<T> {
        let r = self.within_scopes(|| {
            let out = f();
            self.injected_failure();
            out
        });
        match r {
            Ok(out) => out,
            // Declined as before (`check_health`): the caller already knows how to go on.
            Err(ScopeError::Retired(_)) => None,
            Err(e) => {
                log::warn!(target: "effectcraft_gpu", "{} in {what} ({e}); it renders on the CPU", e.kind());
                if DEPTH.get() > 0 {
                    NESTED.with(|n| {
                        let mut n = n.borrow_mut();
                        if n.is_none() {
                            *n = Some(e);
                        }
                    });
                }
                None
            }
        }
    }

    /// Tests: the next `n` scoped accelerator calls on this device ([`Gpu::scoped`]: a frame, a
    /// chain of effects, an Advanced 3D scene, a particle simulation) each meet a real validation
    /// error, as if a texture they used were invalid.
    #[doc(hidden)]
    pub fn fail_next_scoped_calls(&self, n: usize) {
        let me = std::sync::Arc::as_ptr(&self.ctx) as usize;
        let mut l = INJECTED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        l.retain(|(c, _)| *c != me);
        if n > 0 {
            l.push((me, n));
        }
        ANY_INJECTED.store(!l.is_empty(), Ordering::Release);
    }

    /// Tests: how many of [`Gpu::fail_next_scoped_calls`]'s failures are still to come.
    #[doc(hidden)]
    pub fn scoped_failures_left(&self) -> usize {
        let me = std::sync::Arc::as_ptr(&self.ctx) as usize;
        let l = INJECTED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        l.iter().filter(|(c, _)| *c == me).map(|(_, n)| *n).sum()
    }

    /// [`Gpu::fail_next_scoped_calls`]: raise one validation error here if one is due.
    fn injected_failure(&self) {
        if !ANY_INJECTED.load(Ordering::Acquire) {
            return;
        }
        let me = std::sync::Arc::as_ptr(&self.ctx) as usize;
        let due = {
            let mut l = INJECTED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let due = l.iter_mut().find(|(c, n)| *c == me && *n > 0).map(|(_, n)| *n -= 1).is_some();
            l.retain(|(_, n)| *n > 0);
            ANY_INJECTED.store(!l.is_empty(), Ordering::Release);
            due
        };
        if due {
            // A zero-sized texture is a validation error in the scope this runs in.
            let _ = self.ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("injected failure (test)"),
                size: wgpu::Extent3d { width: 0, height: 0, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
        }
    }
}
