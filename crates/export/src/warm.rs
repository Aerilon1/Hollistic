//! Exports read pre-rendered work.
//!
//! An export's layer cache sits on the session's persistent disk cache ([`crate::JobOptions::disk`],
//! attached in `Cx::new`): a memory miss reads the layer entry an earlier export or idle
//! pre-rendering ([`prerender`]) wrote, and the job's slow layers are written for the next one
//! (the disk cache's minimum-cost rule). Layer entries are exact `f32` buffers, so a warm export
//! writes the same bytes as a cold one.
//!
//! The entries are salted per backend ([`export_salt`]): with a GPU accelerator active, runs of
//! GPU-capable effects inside a cached layer run on the GPU, whose results differ slightly from
//! the CPU's, so an export only reads entries made on the compositor it renders on (the job
//! picks its compositor, so the salt follows the job's choice). The viewer's
//! entries (unsalted, rendered on whichever compositor Auto picked) are never read. (the
//! footage salt is gone: each entry checks the files it was made of.)

use effectcraft_render::cache::derive;

use crate::Job;
use crate::pipeline::Cx;

/// The disk salt of `job`'s layer entries: the compositor its frames render on (`gpu`: the named
/// GPU, else the CPU; see the module notes) and the proxies in use.
pub fn export_salt(job: &Job, gpu: bool) -> u64 {
    let gpu = gpu.then_some(job.accel).flatten();
    let backend = match gpu {
        // FNV-1a of the adapter name: stable across runs (a std hasher's isn't promised to be).
        Some(a) => a.name().bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)),
        None => 0x1970_c0de,
    };
    let salt = derive(0x1970_e4b0, backend);
    match proxies_in_use(job) {
        Some(p) => derive(salt, p),
        None => salt,
    }
}

/// Which proxies the job's Render Settings ▸ Proxy Use puts in play (as
/// `Renderer::proxy_for` decides): the layer keys hash each item's proxy and Use Proxy switch
/// but not this setting, so without it a Use All Proxies export left proxy frames (a footage
/// layer's cached Echo input, a layer an effect reads) that a Use No Proxies export then read.
/// `None` for a project without proxies (its entries serve every Proxy Use).
fn proxies_in_use(job: &Job) -> Option<u64> {
    let fnv = |h: u64, v: u64| v.to_le_bytes().iter().fold(h, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3));
    let mut used = job.project.items.iter().filter_map(|(id, it)| {
        let px = it.proxy.as_deref()?;
        let on = job.settings.proxy_use.uses(matches!(it.kind, effectcraft_project::ItemKind::Comp(_)), px.enabled) && px.footage.has_video;
        Some((id.0, u64::from(on)))
    });
    let first = used.next()?;
    Some(std::iter::once(first).chain(used).fold(0xcbf2_9ce4_8422_2325, |h, (id, on)| fnv(fnv(h, id), on)))
}

/// Idle pre-rendering for export (Settings ▸ Previews ▸ Pre-render Full resolution for export,
/// pass 3): output frames `frames` of `job` (indices in its Render Settings' span) render as
/// the export would, into its layer cache and disk cache only; the pictures are dropped and
/// nothing is written to `job.path`. `go` is asked before each frame (`false` stops). Returns
/// how many frames rendered.
pub fn prerender(job: &Job, frames: &[u64], go: &mut dyn FnMut() -> bool) -> usize {
    let cx = Cx::new(job);
    let Some(comp) = cx.comp() else { return 0 };
    let mut n = 0;
    for &i in frames {
        if !go() {
            break;
        }
        drop(cx.frame(comp, i));
        n += 1;
    }
    n
}
