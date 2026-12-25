//! The flow module's command list: buffers (sizes, uploads), kernel runs with
//! their parameter blocks, clears, and the readback at the end, recorded first and then executed
//! in one submission ([`Graph::execute`]). Every buffer is allocated for one pair and released
//! afterwards (no residency); [`Graph::bytes`] is the exact tally of what the pair allocates.
//!
//! The synthesis's additions: buffers kept alive by the caller between graphs
//! ([`Graph::external`]: a pair's resident frames and field), the integer accumulator binding of
//! [`crate::fx_sig::atomics`] ([`Graph::run_acc`]), and buffers handed back instead of read back
//! ([`Graph::execute_keep`]).
//!
//! An estimator's buffers kept between pairs ([`Pool`]: taken by size, cleared
//! before use, so a graph reads exactly what fresh zeroed buffers would give), and stage marks
//! ([`Graph::mark`]) a profiling run submits and waits at, timing each stage on the wall clock.

use super::pipes::{RO, RW};
use crate::context::GpuContext;
use crate::fx_sig::atomics::Pipes as FlowPipes;

/// A buffer of the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct B(usize);

/// One kernel's parameter block (`Params` in the WGSL).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Params {
    pub(crate) u: [[u32; 4]; 4],
    pub(crate) f: [[f32; 4]; 8],
}

/// Bytes of a parameter block (`Params` is 192 bytes; each sits at a 256-byte offset).
const PARAMS_BYTES: u64 = 192;

impl Params {
    fn bytes(&self, out: &mut Vec<u8>) {
        for r in &self.u {
            for v in r {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for r in &self.f {
            for v in r {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
}

// A kernel run is much larger than a clear; the list is short-lived (one pair).
#[allow(clippy::large_enum_variant)]
enum Op {
    Run {
        kernel: &'static str,
        params: Params,
        ro: [Option<B>; RO],
        rw: [Option<B>; RW],
        acc: Option<B>,
        groups: [u32; 3],
    },
    Clear(B),
    /// The end of a stage (profiling only).
    Mark(String),
}

/// Buffers an estimator keeps on its device between pairs: the storage buffers by
/// size (a graph of the same size takes the same set again), the parameter block, the dummies and
/// the readback staging. After each graph it holds exactly that graph's buffers (a size change
/// drops the rest).
#[derive(Default)]
pub(crate) struct Pool {
    free: std::collections::HashMap<u64, Vec<wgpu::Buffer>>,
    shape: Option<(usize, usize, usize, usize, usize)>,
    params: Option<wgpu::Buffer>,
    staging: Option<wgpu::Buffer>,
    dummies: Option<[wgpu::Buffer; 4]>,
    /// Storage buffers created through the pool so far (tests).
    pub(crate) created: usize,
}

impl Pool {
    /// Drop pooled storage buffers when the flow graph shape changes so another size starts clean,
    /// while preserving pooled buffers on same-shape cache hits.
    pub(crate) fn set_shape(&mut self, shape: (usize, usize, usize, usize, usize)) {
        if self.shape != Some(shape) {
            self.free.clear();
            self.shape = Some(shape);
        }
    }

    /// Bytes the pool holds.
    pub(crate) fn bytes(&self) -> u64 {
        let free: u64 = self.free.values().flatten().map(wgpu::Buffer::size).sum();
        let one = |b: &Option<wgpu::Buffer>| b.as_ref().map_or(0, wgpu::Buffer::size);
        free + one(&self.params) + one(&self.staging) + self.dummies.as_ref().map_or(0, |d| d.iter().map(wgpu::Buffer::size).sum())
    }

    /// Give `buf` (a storage buffer) back for a later graph.
    pub(crate) fn give(&mut self, buf: wgpu::Buffer) {
        self.free.entry(buf.size()).or_default().push(buf);
    }

    fn take(&mut self, size: u64) -> Option<wgpu::Buffer> {
        self.free.get_mut(&size).and_then(Vec::pop)
    }
}

/// How a graph runs: with an estimator's [`Pool`], and/or timing its stages.
#[derive(Default)]
pub(crate) struct Exec<'p> {
    pub(crate) pool: Option<&'p mut Pool>,
    /// Profiling: (stage, ms) per [`Graph::mark`], after a first `setup`, then `readback`.
    pub(crate) stages: Option<&'p mut Vec<(String, f64)>>,
}

struct Buf {
    bytes: u64,
    init: Option<Vec<u8>>,
    /// A buffer the caller owns (not allocated, not counted).
    ext: Option<wgpu::Buffer>,
}

#[derive(Default)]
pub(crate) struct Graph {
    bufs: Vec<Buf>,
    ops: Vec<Op>,
}

/// Workgroups of 16 × 16 covering `w × h`.
pub(crate) fn groups16(w: usize, h: usize) -> [u32; 3] {
    [w.div_ceil(16) as u32, h.div_ceil(16) as u32, 1]
}

impl Graph {
    /// A zeroed buffer of `floats` f32.
    pub(crate) fn buf(&mut self, floats: usize) -> B {
        self.bufs.push(Buf { bytes: (floats.max(1) * 4) as u64, init: None, ext: None });
        B(self.bufs.len() - 1)
    }

    /// A buffer the caller keeps (a resident pair's): used as it is.
    pub(crate) fn external(&mut self, buf: &wgpu::Buffer) -> B {
        self.bufs.push(Buf { bytes: buf.size(), init: None, ext: Some(buf.clone()) });
        B(self.bufs.len() - 1)
    }

    /// A buffer holding `data`.
    pub(crate) fn upload(&mut self, data: &[f32]) -> B {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        if bytes.is_empty() {
            bytes.extend_from_slice(&[0; 4]);
        }
        self.bufs.push(Buf { bytes: bytes.len() as u64, init: Some(bytes), ext: None });
        B(self.bufs.len() - 1)
    }

    /// Run `kernel` with `params`, read-only buffers `ro` (bindings 1…) and read-write `rw`
    /// (bindings 7, 8).
    pub(crate) fn run(&mut self, kernel: &'static str, params: Params, ro: &[B], rw: &[B], groups: [u32; 3]) {
        self.run_acc(kernel, params, ro, rw, None, groups);
    }

    /// [`Graph::run`] with `acc` as the integer accumulator (`at_acc`).
    pub(crate) fn run_acc(&mut self, kernel: &'static str, params: Params, ro: &[B], rw: &[B], acc: Option<B>, groups: [u32; 3]) {
        let mut r = [None; RO];
        for (slot, b) in r.iter_mut().zip(ro) {
            *slot = Some(*b);
        }
        let mut w = [None; RW];
        for (slot, b) in w.iter_mut().zip(rw) {
            *slot = Some(*b);
        }
        self.ops.push(Op::Run { kernel, params, ro: r, rw: w, acc, groups });
    }

    /// Zero `b`.
    pub(crate) fn clear(&mut self, b: B) {
        self.ops.push(Op::Clear(b));
    }

    /// The end of stage `name` (a profiling run submits and waits here).
    pub(crate) fn mark(&mut self, name: impl Into<String>) {
        self.ops.push(Op::Mark(name.into()));
    }

    /// Bytes of every buffer the graph allocates (storage, uploads, parameters, readback staging
    /// for `reads` floats).
    pub(crate) fn bytes(&self, read_floats: usize) -> u64 {
        let runs = self.ops.iter().filter(|o| matches!(o, Op::Run { .. })).count() as u64;
        self.bufs.iter().filter(|b| b.ext.is_none()).map(|b| b.bytes).sum::<u64>() + runs * 256 + (read_floats * 4) as u64 + 3 * 16
    }

    /// Kernel runs recorded.
    pub(crate) fn runs(&self) -> usize {
        self.ops.iter().filter(|o| matches!(o, Op::Run { .. })).count()
    }

    /// Record, submit and read back `reads` (each buffer whole). Any validation or allocation
    /// error, a missing kernel or a failed readback is an `Err` (the caller falls back to the CPU).
    pub(crate) fn execute(&self, ctx: &GpuContext, pipes: &FlowPipes, reads: &[B]) -> Result<Vec<Vec<f32>>, String> {
        self.execute_keep(ctx, pipes, reads, &[]).map(|(r, _)| r)
    }

    /// [`Graph::execute`], also handing back the buffers of `keep` (to keep them
    /// resident, or to bind them in a later pass) instead of releasing them.
    pub(crate) fn execute_keep(&self, ctx: &GpuContext, pipes: &FlowPipes, reads: &[B], keep: &[B]) -> Result<(Vec<Vec<f32>>, Vec<wgpu::Buffer>), String> {
        self.execute_with(ctx, pipes, reads, keep, Exec::default())
    }

    /// [`Graph::execute_keep`] the way `ex` says.
    pub(crate) fn execute_with(
        &self,
        ctx: &GpuContext,
        pipes: &FlowPipes,
        reads: &[B],
        keep: &[B],
        mut ex: Exec<'_>,
    ) -> Result<(Vec<Vec<f32>>, Vec<wgpu::Buffer>), String> {
        let d = &ctx.device;
        let oom = d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.record(ctx, pipes, reads, keep, &mut ex)));
        let v_err = pollster::block_on(validation.pop());
        let o_err = pollster::block_on(oom.pop());
        if let Some(e) = v_err.or(o_err) {
            return Err(format!("GPU flow: {e}"));
        }
        result.map_err(|_| "GPU flow: the backend panicked".to_string())?
    }

    fn record(&self, ctx: &GpuContext, pipes: &FlowPipes, reads: &[B], keep: &[B], ex: &mut Exec<'_>) -> Result<(Vec<Vec<f32>>, Vec<wgpu::Buffer>), String> {
        let d = &ctx.device;
        if pipes.ro > RO || pipes.rw > RW {
            return Err(format!("GPU flow: a module with {} / {} storage bindings (the graph has {RO} / {RW})", pipes.ro, pipes.rw));
        }
        let t0 = web_time::Instant::now();
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        // Buffers from the pool are cleared first (fresh ones are zeroed by wgpu).
        let mut cleared: Vec<usize> = vec![];
        let mut bufs: Vec<wgpu::Buffer> = Vec::with_capacity(self.bufs.len());
        for (i, b) in self.bufs.iter().enumerate() {
            if let Some(e) = &b.ext {
                bufs.push(e.clone());
                continue;
            }
            let size = b.bytes.div_ceil(4) * 4;
            let buf = match ex.pool.as_deref_mut().and_then(|p| p.take(size)) {
                Some(buf) => {
                    if b.init.is_none() {
                        cleared.push(i);
                    }
                    buf
                }
                None => {
                    if let Some(p) = ex.pool.as_deref_mut() {
                        p.created += 1;
                    }
                    d.create_buffer(&wgpu::BufferDescriptor { label: Some("flow"), size, usage, mapped_at_creation: false })
                }
            };
            if let Some(init) = &b.init {
                ctx.queue.write_buffer(&buf, 0, init);
            }
            bufs.push(buf);
        }
        let dummy = |label| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: 16, usage, mapped_at_creation: false });
        let [ro_dummy, rw0, rw1, acc_dummy] = match ex.pool.as_deref_mut().and_then(|p| p.dummies.take()) {
            Some(ds) => ds,
            None => [dummy("flow dummy ro"), dummy("flow dummy rw0"), dummy("flow dummy rw1"), dummy("flow dummy acc")],
        };
        let rw_dummy = [rw0, rw1];
        let align = u64::from(d.limits().min_uniform_buffer_offset_alignment).max(256);
        let runs = self.runs() as u64;
        let mut params = Vec::with_capacity((runs * align) as usize);
        for op in &self.ops {
            if let Op::Run { params: p, .. } = op {
                let start = params.len();
                p.bytes(&mut params);
                params.resize(start + align as usize, 0);
            }
        }
        if params.is_empty() {
            params.resize(align as usize, 0);
        }
        let ubuf = match ex.pool.as_deref_mut().and_then(|p| p.params.take()).filter(|u| u.size() == params.len() as u64) {
            Some(u) => u,
            None => d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("flow params"),
                size: params.len() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };
        ctx.queue.write_buffer(&ubuf, 0, &params);
        let get = |b: B| bufs.get(b.0).ok_or_else(|| "GPU flow: a buffer index out of range".to_string());
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flow") });
        for i in &cleared {
            enc.clear_buffer(get(B(*i))?, 0, None);
        }
        // profiling: submit and wait at each mark; the buffers, uploads and clears
        // are the first stage (`setup`).
        let mut lap = t0;
        let mut stage = |enc: &mut wgpu::CommandEncoder, name: &str, lap: &mut web_time::Instant| -> Result<(), String> {
            if let Some(st) = ex.stages.as_deref_mut() {
                ctx.queue.submit([std::mem::replace(enc, d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flow") })).finish()]);
                ctx.poll_readbacks(wgpu::PollType::Wait { submission_index: None, timeout: Some(crate::readback::TIMEOUT) })?;
                st.push((name.to_string(), lap.elapsed().as_secs_f64() * 1e3));
                *lap = web_time::Instant::now();
            }
            Ok(())
        };
        stage(&mut enc, "setup", &mut lap)?;
        let mut k = 0u64;
        let max = d.limits().max_compute_workgroups_per_dimension;
        for op in &self.ops {
            match op {
                Op::Clear(b) => enc.clear_buffer(get(*b)?, 0, None),
                Op::Mark(name) => stage(&mut enc, name, &mut lap)?,
                Op::Run { kernel, ro, rw, acc, groups, .. } => {
                    let pipe = pipes.get(kernel).ok_or_else(|| format!("kernel {kernel} unavailable"))?;
                    if groups.iter().any(|g| *g > max) {
                        return Err(format!("GPU flow: {kernel} needs {groups:?} workgroups (limit {max})"));
                    }
                    let mut entries = vec![wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &ubuf,
                            offset: k * align,
                            size: wgpu::BufferSize::new(PARAMS_BYTES),
                        }),
                    }];
                    // The module's own binding counts (bindings 1…ro, then rw), and
                    // the accumulator when it has one.
                    if ro.iter().skip(pipes.ro).any(Option::is_some) || rw.iter().skip(pipes.rw).any(Option::is_some) || (acc.is_some() && !pipes.acc) {
                        return Err(format!("GPU flow: {kernel} binds more buffers than its module has"));
                    }
                    for (i, b) in ro.iter().take(pipes.ro).enumerate() {
                        let buf = match b {
                            Some(b) => get(*b)?,
                            None => &ro_dummy,
                        };
                        entries.push(wgpu::BindGroupEntry { binding: 1 + i as u32, resource: buf.as_entire_binding() });
                    }
                    for (i, b) in rw.iter().take(pipes.rw).enumerate() {
                        let buf = match b {
                            Some(b) => get(*b)?,
                            None => &rw_dummy[i],
                        };
                        entries.push(wgpu::BindGroupEntry { binding: 1 + (pipes.ro + i) as u32, resource: buf.as_entire_binding() });
                    }
                    if pipes.acc {
                        let acc_buf = match acc {
                            Some(b) => get(*b)?,
                            None => &acc_dummy,
                        };
                        entries.push(wgpu::BindGroupEntry { binding: crate::fx_sig::atomics::ACC_BINDING, resource: acc_buf.as_entire_binding() });
                    }
                    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(kernel), layout: &pipes.bgl, entries: &entries });
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(kernel), timestamp_writes: None });
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
                    drop(pass);
                    k += 1;
                }
            }
        }
        let total: u64 = reads.iter().map(|b| self.bufs.get(b.0).map_or(0, |x| x.bytes)).sum();
        let staging_size = total.max(4).div_ceil(4) * 4;
        let staging = match ex.pool.as_deref_mut().and_then(|p| p.staging.take()).filter(|s| s.size() == staging_size) {
            Some(s) => s,
            None => d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("flow readback"),
                size: staging_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };
        let mut at = 0u64;
        for b in reads {
            let n = self.bufs.get(b.0).map_or(0, |x| x.bytes);
            enc.copy_buffer_to_buffer(get(*b)?, 0, &staging, at, n);
            at += n;
        }
        let submission = ctx.queue.submit([enc.finish()]);
        let kept = keep.iter().map(|b| get(*b).cloned()).collect::<Result<Vec<_>, _>>()?;
        // Converted straight from the mapped staging buffer (no copy of the bytes
        // first), waiting for this submission only.
        let sizes: Vec<usize> = reads.iter().map(|b| self.bufs.get(b.0).map_or(0, |x| x.bytes) as usize).collect();
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(reads.len());
        if total > 0 {
            let mut convert = |bytes: &[u8]| {
                let mut at = 0usize;
                for n in &sizes {
                    if let Some(chunk) = bytes.get(at..at + n) {
                        out.push(chunk.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect());
                    }
                    at += n;
                }
            };
            ctx.read_rows(&staging, total as usize, total as usize, 1, Some(submission), &mut convert)?;
        } else {
            out.resize(reads.len(), vec![]);
        }
        if out.len() != reads.len() {
            return Err("GPU flow: short readback".into());
        }
        if let Some(st) = ex.stages.as_deref_mut() {
            st.push(("readback".into(), lap.elapsed().as_secs_f64() * 1e3));
        }
        // This graph's own buffers go back to the pool (the kept ones stay out).
        if let Some(p) = ex.pool.as_deref_mut() {
            for (i, (b, buf)) in self.bufs.iter().zip(bufs).enumerate() {
                if b.ext.is_none() && !keep.iter().any(|kb| kb.0 == i) {
                    p.give(buf);
                }
            }
            p.params = Some(ubuf);
            p.staging = Some(staging);
            let [rw0, rw1] = rw_dummy;
            p.dummies = Some([ro_dummy, rw0, rw1, acc_dummy]);
        }
        Ok((out, kept))
    }
}
