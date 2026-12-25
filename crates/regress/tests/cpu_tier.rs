//! The golden workflows' CPU tier inside `cargo test`: one test per workflow in
//! `crates/regress/workflows/`, against the references in `..\regression\refs\cpu\` (read only;
//! outputs and media go under `target\regress\`). A missing reference skips loudly (decision R7;
//! `effectcraft-regress bless <workflow> --tier cpu --reason "…"` makes one); a STALE reference
//! or any failed check fails. The AI stand-ins are process-wide, so the runner serialises the
//! workflows on their mutex.
//!
//! The gate leaves this test out of its tests step (its exe can't be relinked while it runs) and
//! runs the same workflows in its own `cpu` step instead.

use effectcraft_regress::refs::Dirs;
use effectcraft_regress::workflow::{self, Outcome};
use effectcraft_regress::{hooks, report};

/// The folders the commands' default outputs go to in `%TEMP%` (depth maps, fills,
/// Auto Captions' short-lived WAV pieces). A workflow run passes its own `outputDir`, so nothing
/// new may appear there. (Fixed names: other tests' `ec-<pid>` folders can't make this flaky.)
const TEMP_FOLDERS: &[&str] = &["effectcraft-depth", "effectcraft-fill", "effectcraft-speech"];

/// Every path under those folders.
fn temp_listing() -> std::collections::BTreeSet<std::path::PathBuf> {
    let mut out = std::collections::BTreeSet::new();
    let mut stack: Vec<std::path::PathBuf> = TEMP_FOLDERS.iter().map(|f| std::env::temp_dir().join(f)).collect();
    while let Some(p) = stack.pop() {
        if let Ok(rd) = std::fs::read_dir(&p) {
            for e in rd.flatten() {
                out.insert(e.path());
                stack.push(e.path());
            }
        }
    }
    out
}

/// The workflows with a test below.
const TESTED: &[&str] = &[
    "animation-pipeline",
    "beat-markers",
    "classic-upscale",
    "colour-emoji",
    "cutout-and-fill",
    "export-matrix",
    "nle-edit",
    "particles-behind-3d",
    "roundtrip-undo",
    "sequence-edit",
    "signature-looks",
];

/// The `%TEMP%` listing is only meaningful with one workflow at a time (the runner serialises
/// the workflows itself, but the listings are taken around it).
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn run(name: &str) {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let all = workflow::load_dir(&workflow::workflows_dir()).unwrap_or_else(|e| panic!("{e}"));
    let wf = all.iter().find(|w| w.name == name).unwrap_or_else(|| panic!("no workflow `{name}` in {}", workflow::workflows_dir().display()));
    let runner = hooks::runner().unwrap_or_else(|e| panic!("{e}"));
    let before = temp_listing();
    let r = runner.run(wf, &Dirs::test("cpu"));
    let new: Vec<_> = temp_listing().difference(&before).cloned().collect();
    assert!(new.is_empty(), "{name}: the run wrote to %TEMP% instead of its own folder: {new:?}");
    for k in r.known_failures() {
        eprintln!("{name}: known failure (unchanged): {k}");
    }
    for k in r.now_passing() {
        eprintln!("{name}: remove from known-failures.json (now passing): regress workflow:{name} {k}");
    }
    eprintln!("{name}: {} in {:.1} s ({})", r.outcome().label(), r.secs, report::worst_check(&r));
    match r.outcome() {
        Outcome::Pass => {}
        Outcome::Skip => {
            eprintln!("SKIP {name}: no reference — bless it: cargo run -p effectcraft-regress --profile gate -- bless {name} --tier cpu --reason \"…\"")
        }
        other => panic!("{name}: {}\n  {}\noutputs: {}", other.label(), r.failures().join("\n  "), r.dir.display()),
    }
}

#[test]
fn sequence_edit() {
    run("sequence-edit");
}

#[test]
fn animation_pipeline() {
    run("animation-pipeline");
}

#[test]
fn export_matrix() {
    run("export-matrix");
}

/// W5: W1 and W2 through undo-all / redo-all, save and reopen, auto-save.
#[test]
fn roundtrip_undo_cpu() {
    run("roundtrip-undo");
}

/// Every look of Radiant Glow, Flicker, Jolt and Bokeh Blur, and determinism.
#[test]
fn signature_looks_cpu() {
    run("signature-looks");
}

/// Remove Background propagation on the animation character
/// (stand-in models). the test was missing, so the guard below failed.
#[test]
fn cutout_and_fill_cpu() {
    run("cutout-and-fill");
}

/// An edit made only with the Edit timeline's, the clip menu's and the
/// Inspector's commands (title, keyframed Position, mask, dissolve, adjustment clip), exported
/// and checked frame for frame.
#[test]
fn nle_edit_cpu() {
    run("nle-edit");
}

/// The fork's CPU workflows that had no test, so `every_cpu_workflow_has_a_test` failed
/// (Detect Beats, Classic upscale, colour emoji, particles behind 3D
/// layers).
#[test]
fn beat_markers_cpu() {
    run("beat-markers");
}

#[test]
fn classic_upscale_cpu() {
    run("classic-upscale");
}

#[test]
fn colour_emoji_cpu() {
    run("colour-emoji");
}

#[test]
fn particles_behind_3d_cpu() {
    run("particles-behind-3d");
}

#[test]
fn every_cpu_workflow_has_a_test() {
    let all = workflow::load_dir(&workflow::workflows_dir()).unwrap_or_else(|e| panic!("{e}"));
    let cpu: Vec<&str> = all.iter().filter(|w| w.tiers.iter().any(|t| t == "cpu")).map(|w| w.name.as_str()).collect();
    assert_eq!(cpu, TESTED, "add a #[test] for each CPU workflow (and to TESTED)");
}
