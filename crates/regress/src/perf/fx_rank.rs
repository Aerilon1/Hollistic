//! `effectcraft-regress fx-rank`: what each effect look the user's projects use
//! costs per frame, CPU and GPU, to pick the slowest effects (one round per
//! measurement).
//!
//! Each look is applied alone to `perf`'s 1080p take (`workloads::take`) in a 1080p comp of its
//! own, built from commands as a user would; `--frames` consecutive frames from 1 s in render
//! one after another (no layer cache, so every frame renders its effect; one warm-up frame
//! first). A row is the median frame time minus the same comp's without an effect (the decode
//! and the composite), so it is the effect's own cost. CPU rows render on the CPU compositor;
//! `--gpu` renders on the GPU compositor and reads each frame back, as an export does.
//!
//! The looks: `fx-1080`'s stack (Radiant Glow ▸ Hype, Bokeh Blur ▸ Hex Bokeh City, Jolt ▸
//! Earthquake), `animation-pipeline`'s Radiant Glow ▸ Soft Halo and every look of the
//! `signature-looks` workflow.

use std::process::ExitCode;
use std::time::Instant;

use effectcraft_engine::Session;
use effectcraft_engine::project::ItemId;
use effectcraft_render::{Backend, RenderOpts, Renderer};
use serde_json::json;

use super::workloads;

pub const USAGE: &str = "usage: effectcraft-regress fx-rank [--gpu] [--frames N] [--only TEXT]";

/// `--frames` default: frames per look (after the warm-up).
const DEFAULT_FRAMES: usize = 4;

/// The looks measured (see the module docs).
pub const LOOKS: &[&str] = &[
    // fx-1080
    "ec.stylize.radiantglow/hype",
    "ec.blur.bokeh/hex-bokeh-city",
    // animation-pipeline
    "ec.stylize.radiantglow/soft-halo",
    // signature-looks (the rest)
    "ec.blur.bokeh/anamorphic-oval",
    "ec.blur.bokeh/bubble-rims",
    "ec.blur.bokeh/defocus-pull",
    "ec.blur.bokeh/soft-dream",
    "ec.stylize.flicker/candle",
    "ec.stylize.flicker/fluorescent",
    "ec.stylize.flicker/hologram",
    "ec.stylize.flicker/old-film",
    "ec.stylize.flicker/power-surge",
    "ec.stylize.flicker/strobe-hit",
    "ec.stylize.flicker/subtle-life",
    "ec.stylize.radiantglow/anamorphic-streak",
    "ec.stylize.radiantglow/atmospheric",
    "ec.stylize.radiantglow/dreamy",
    "ec.stylize.radiantglow/neon",
    "ec.stylize.radiantglow/sun-wrap",
];

#[derive(Debug, PartialEq)]
pub struct Args {
    pub gpu: bool,
    pub frames: usize,
    pub only: Option<String>,
}

pub fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut a = Args { gpu: false, frames: DEFAULT_FRAMES, only: None };
    let mut it = args.iter();
    while let Some(x) = it.next() {
        match x.as_str() {
            "--gpu" => a.gpu = true,
            "--frames" => a.frames = it.next().and_then(|v| v.parse::<usize>().ok()).filter(|n| (1..=100).contains(n)).ok_or("--frames: 1 to 100")?,
            "--only" => a.only = Some(it.next().cloned().ok_or("--only: some text of the look's id")?),
            other => return Err(format!("unknown argument `{other}`\n{USAGE}")),
        }
    }
    Ok(a)
}

pub fn fx_rank_cmd(args: &[String]) -> ExitCode {
    match parse_args(args).and_then(|a| run(&a)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("fx-rank: {e}");
            ExitCode::FAILURE
        }
    }
}

fn ex(s: &mut Session, cmd: &str, params: serde_json::Value) -> Result<serde_json::Value, String> {
    s.execute(cmd, params).map_err(|e| format!("{cmd}: {e}"))
}

fn id(v: &serde_json::Value, ptr: &str) -> Result<u64, String> {
    v.pointer(ptr).and_then(serde_json::Value::as_u64).ok_or_else(|| format!("no id at {ptr} in {v}"))
}

/// A 1080p comp of the take with `look` on it (none: the baseline).
fn build(run_dir: &std::path::Path, take: &std::path::Path, look: Option<&str>) -> Result<(Session, ItemId), String> {
    let mut s = crate::session::cpu_session(run_dir)?;
    let item = id(&ex(&mut s, "file.import", json!({"paths": [take.to_string_lossy()]}))?, "/items/0")?;
    let c = id(&ex(&mut s, "comp.new", json!({"name": "FX", "width": 1920, "height": 1080, "frameRate": 30, "duration": 10.0}))?, "/comp")?;
    let l = id(&ex(&mut s, "layer.addItem", json!({"comp": c, "item": item}))?, "/layer")?;
    if let Some(look) = look {
        ex(&mut s, "effect.applyWithLook", json!({"comp": c, "layers": [l], "look": crate::sig_looks::look(look)}))?;
    }
    Ok((s, ItemId(c)))
}

/// Median ms of `frames` consecutive frames of `comp` from 1 s in (after one warm-up frame).
fn frame_ms(s: &Session, comp: ItemId, frames: usize, gpu: Option<&effectcraft_gpu::Gpu>) -> Result<f64, String> {
    let project = &*s.project;
    let mut p = project.clone();
    p.settings.gpu_acceleration = gpu.is_some();
    let rate = p.comp(comp).ok_or("no comp")?.frame_rate;
    let opts = RenderOpts { backend: if gpu.is_some() { Backend::Gpu } else { Backend::Cpu }, ..Default::default() };
    let mut ms = Vec::with_capacity(frames);
    for i in 0..=frames {
        let mut r = Renderer::new(&p, s.footage.as_ref(), opts);
        r.expr = s.expr.as_deref();
        let t = rate.tick_of(30 + i as i64);
        let t0 = Instant::now();
        let img = match gpu {
            Some(g) => {
                r.accel = Some(g);
                effectcraft_render::Accelerator::comp_frame(g, &r, comp, t).ok_or("the GPU declined the frame")?
            }
            None => r.comp_frame(comp, t),
        };
        std::hint::black_box(&img);
        if i > 0 {
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    ms.sort_by(f64::total_cmp);
    Ok(ms.get(ms.len() / 2).copied().unwrap_or(0.0))
}

fn run(a: &Args) -> Result<(), String> {
    let store = crate::refs::Store::locate()?;
    store.ensure()?;
    if a.gpu && super::app_running() {
        return Err("--gpu: close Hollistic first (it shares the GPU)".into());
    }
    let gpu = if a.gpu { Some(effectcraft_gpu::Gpu::try_headless().map_err(|e| format!("--gpu: no usable GPU adapter ({e})"))?) } else { None };
    let run_dir = store.out().join(format!("fx-rank-{}", crate::report::run_id()));
    std::fs::create_dir_all(&run_dir).map_err(|e| format!("{}: {e}", run_dir.display()))?;
    effectcraft_media::set_hardware_decode(false);
    let take = workloads::take(&store.media(), 1920, 1080)?;
    let tier = match &gpu {
        Some(g) => format!("GPU ({})", effectcraft_render::Accelerator::name(g)),
        None => "CPU".into(),
    };
    println!("fx-rank: {tier}, 1080p, {} frame(s) per look, machine: {}", a.frames, super::state_line(&super::machine_state()));
    let (s, c) = build(&run_dir, &take, None)?;
    let base = frame_ms(&s, c, a.frames, gpu.as_ref())?;
    println!("  baseline (the take, no effect): {base:.1} ms");
    let mut rows = vec![];
    for look in LOOKS.iter().filter(|l| a.only.as_deref().is_none_or(|o| l.contains(o))) {
        let (s, c) = build(&run_dir, &take, Some(look))?;
        let ms = frame_ms(&s, c, a.frames, gpu.as_ref())?;
        eprintln!("fx-rank: {look}: {ms:.1} ms");
        rows.push((ms - base, ms, *look));
    }
    rows.sort_by(|x, y| y.0.total_cmp(&x.0));
    println!("  {:<42} {:>10} {:>10}", "look (slowest first)", "effect ms", "frame ms");
    for (fx, ms, look) in rows {
        println!("  {look:<42} {fx:>10.1} {ms:>10.1}");
    }
    let _ = std::fs::remove_dir_all(&run_dir);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fx_rank_arguments_parse_and_bad_ones_are_refused() {
        let a = |s: &[&str]| parse_args(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert_eq!(a(&[]).unwrap(), Args { gpu: false, frames: DEFAULT_FRAMES, only: None });
        assert_eq!(a(&["--gpu", "--frames", "2", "--only", "bokeh"]).unwrap(), Args { gpu: true, frames: 2, only: Some("bokeh".into()) });
        assert!(a(&["--frames", "0"]).is_err());
        assert!(a(&["--frames"]).is_err());
        assert!(a(&["--nope"]).is_err());
        assert!(LOOKS.iter().all(|l| l.starts_with("ec.") && l.contains('/')), "every row is effect/look");
    }
}
