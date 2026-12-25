//! Every effect kernel family compiles on this backend. The checkpoint gate runs this test
//! with `WGPU_BACKEND=dx12`: Direct3D 12 compiles WGSL through the legacy FXC compiler, which
//! rejects kernels that write a dynamically indexed vector component. A kernel it rejects is only
//! logged as `kernel … unavailable` at start-up and its effect renders on the CPU, so nothing else
//! fails: this test is what notices, including for kernels that arrive in an upstream merge.

use crate::tests::gpu;

/// Every `pub(crate) const KERNELS` family of `crates/gpu/src` (`adv3d.rs`'s private list is left
/// out). A new family goes here when it is added.
fn families() -> Vec<(&'static str, &'static [&'static str])> {
    vec![
        ("fx_ai_filters", crate::fx_ai_filters::KERNELS),
        ("fx_color", crate::fx_color::KERNELS),
        ("fx_distort", crate::fx_distort::KERNELS),
        ("fx_extra", crate::fx_extra::KERNELS),
        ("fx_gen2", crate::fx_gen2::KERNELS),
        ("fx_generate", crate::fx_generate::KERNELS),
        ("fx_key", crate::fx_key::KERNELS),
        ("fx_light", crate::fx_light::KERNELS),
        ("fx_lut", crate::fx_lut::KERNELS),
        ("fx_noise", crate::fx_noise::KERNELS),
        ("fx_particles", crate::fx_particles::KERNELS),
        ("fx_pixel2", crate::fx_pixel2::KERNELS),
        ("fx_sig", crate::fx_sig::KERNELS),
        ("fx_sim", crate::fx_sim::KERNELS),
        ("fx_stylize", crate::fx_stylize::KERNELS),
        ("fx_text", crate::fx_text::KERNELS),
        ("fx_time", crate::fx_time::KERNELS),
        ("fx_tone", crate::fx_tone::KERNELS),
        ("fx_transition", crate::fx_transition::KERNELS),
        ("fx_warp", crate::fx_warp::KERNELS),
        ("inpaint", crate::inpaint::KERNELS), // upstream's Content-Aware Fill kernels
    ]
}

/// All kernels of all families are present on the shared test device. The failure message lists
/// every missing kernel, grouped by family, so the gate (and a known-failures reason) can name it.
/// With no adapter the test prints `dx12 kernels: SKIPPED (no adapter)` (the gate shows it as
/// SKIPPED rather than a silent pass).
#[test]
fn all_kernels_compile() {
    let Some(g) = gpu() else {
        eprintln!("dx12 kernels: SKIPPED (no adapter)");
        return;
    };
    let mut total = 0;
    let mut missing = Vec::new();
    for (family, kernels) in families() {
        for k in kernels {
            total += 1;
            if !g.ctx.has_kernel(k) {
                missing.push(format!("{family}::{k}"));
            }
        }
    }
    // The base module's effect kernels, Classic 3D and the sky are in no
    // `families()` list; build every lazy kernel, then no kernel may be unavailable.
    for k in BASE_KERNELS {
        total += 1;
        if !g.ctx.has_kernel(k) {
            missing.push(format!("base::{k}"));
        }
    }
    g.ctx.build_all_kernels();
    for (k, why) in g.ctx.unavailable_kernels() {
        let name = format!("{k} ({why})");
        if !missing.iter().any(|m| m.ends_with(&format!("::{k}"))) {
            missing.push(name);
        }
    }
    eprintln!("dx12 kernels: {total} kernels checked on {}", g.ctx.name);
    assert!(missing.is_empty(), "kernels unavailable on {}: {}", g.ctx.name, missing.join(", "));
}

/// Kernels outside `families()` whose FXC failure would otherwise only log:
/// `context::EFFECT_ENTRIES` (built on first use), `EXT_ENTRIES` and `adv3d::SKY_KERNELS` (built
/// with the context).
const BASE_KERNELS: &[&str] =
    &["box_h", "box_v", "directional", "glow_bright", "glow_combine", "shadow_make", "shadow_combine", "pointwise", "classic3d", "adv_sky"];

/// The list above names every family in `crates/gpu/src` (a family added later can't be skipped).
#[test]
fn the_family_list_is_complete() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let listed: Vec<&str> = families().iter().map(|(f, _)| *f).collect();
    let mut found = Vec::new();
    for e in std::fs::read_dir(&dir).expect("src is readable").flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some(stem) = name.strip_suffix(".rs").filter(|s| *s != "tests_custom_kernels") else { continue };
        if std::fs::read_to_string(e.path()).is_ok_and(|s| s.contains("pub(crate) const KERNELS:")) {
            found.push(stem.to_string());
        }
    }
    found.sort();
    let mut want: Vec<String> = listed.iter().map(|s| s.to_string()).collect();
    want.sort();
    assert_eq!(found, want, "every `pub(crate) const KERNELS` file is in tests_custom_kernels::families()");
}

/// The self-contained flow module (`fx_sig/flow`, its own shader module and
/// pipelines) builds every kernel on this backend; under the gate's `WGPU_BACKEND=dx12` that is
/// FXC. A kernel it rejects would only make GPU flow fall back to the CPU, so this test is what
/// notices.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn flow_module_compiles() {
    let Some(g) = gpu() else {
        eprintln!("dx12 flow kernels: SKIPPED (no adapter)");
        return;
    };
    use crate::fx_sig::flow::pipes;
    let p = pipes::pipes(&g.ctx).expect("the flow shader module builds");
    let missing: Vec<&str> = pipes::KERNELS.iter().copied().filter(|k| p.get(k).is_none()).collect();
    // The synthesis's module (the atomics prelude and the splat, normalise, pull-
    // push, fail-safe and Motion Weighted kernels).
    let s = pipes::synth_pipes(&g.ctx).expect("the flow synthesis module builds");
    let synth_missing: Vec<&str> = pipes::SYNTH_KERNELS.iter().copied().filter(|k| s.get(k).is_none()).collect();
    eprintln!("dx12 flow kernels: {} flow kernels checked on {}", pipes::KERNELS.len() + pipes::SYNTH_KERNELS.len(), g.ctx.name);
    assert!(missing.is_empty(), "flow kernels unavailable on {}: {} ({:?})", g.ctx.name, missing.join(", "), p.missing);
    assert!(synth_missing.is_empty(), "flow synthesis kernels unavailable on {}: {} ({:?})", g.ctx.name, synth_missing.join(", "), s.missing);
    // The line map's module.
    use crate::fx_sig::flow::structure;
    let l = structure::pipes(&g.ctx).expect("the flow line module builds");
    let lines_missing: Vec<&str> = structure::KERNELS.iter().copied().filter(|k| l.get(k).is_none()).collect();
    eprintln!("dx12 flow kernels: {} line kernels checked on {}", structure::KERNELS.len(), g.ctx.name);
    assert!(lines_missing.is_empty(), "flow line kernels unavailable on {}: {} ({:?})", g.ctx.name, lines_missing.join(", "), l.missing);
}

/// Facet Trace's module (`fx_sig/facet.rs`: the atomics prelude, the source and
/// output textures) builds every kernel on this backend (FXC under the gate's dx12 step).
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn facet_module_compiles() {
    let Some(g) = gpu() else {
        eprintln!("dx12 facet kernels: SKIPPED (no adapter)");
        return;
    };
    use crate::fx_sig::facet;
    let p = facet::pipes(&g.ctx).expect("the Facet Trace module builds");
    let missing: Vec<&str> = facet::KERNELS.iter().copied().filter(|k| p.get(k).is_none()).collect();
    eprintln!("dx12 facet kernels: {} kernels checked on {}", facet::KERNELS.len(), g.ctx.name);
    assert!(missing.is_empty(), "Facet Trace kernels unavailable on {}: {} ({:?})", g.ctx.name, missing.join(", "), p.missing);
}
