//! `effectcraft-cli retime-bench`: measures frame-interpolation and optical-flow
//! methods on animation test material and writes a JSON report and a Markdown table, so every Flow
//! Retime package has a number to move. See `docs/retime-bench.md`.
//!
//! - `retime-bench run --set <synthetic|jumps|warps|name|dir> [--data DIR] [--method m1,m2,…]
//!   [--split train|test|all] [--max N] [--size 1080[,2160]] [--out DIR] [--compare OLD.json]
//!   [--reference DIR]`
//! - `retime-bench datasets`: the public sets (never downloaded by the bench)
//! - `retime-bench events`: the synthetic event clips (cut, dissolve, flash, smear,
//!   subtitled pan): detection against their exact ranges, `event-flicker` with the events'
//!   handling off and on, and the overlay's exactness
//! - `retime-bench regions`: the mixed-timing clips (a pan on 1's with a character on
//!   2's, with an effect on 3's): `stutter` and `flicker` with Drawings ▸ Auto and ▸ Per region, and
//!   the analysis time of a 10-second 1080p shot from warm thumbs, both ways; and
//!   Timing ▸ Keep drawn feel against Smooth: `drawn-cadence` and the background's stutter
//! - `retime-bench blur`: the motion-blur set (synthetic pans and moving cels with a
//!   ground-truth blur of 256 sub-frames): `vblur` (Flow Retime's one-pass vector blur), `pmb-ai-8`
//!   (Pixel Motion Blur's 8 AI samples) and `pmb` (upstream's vector synthesis), PSNR and ms
//! - `retime-bench sweep --grid GRID.json [--set synthetic] [--split train]
//!   [--objective metric=weight,…] [--max N] [--out DIR]`: the `*-tuned` rows over a grid or a
//!   seeded random search of `flow::Tuning`'s constants ([`sweep`])
//! - `retime-bench prepare-clip <png-dir> --name N [--drop 1]`: a shot drawn on 1's → triplets
//!
//! The data folder is `--data`, else `<modelsDir>\bench\retime\` from `runtime.json`; the built-in
//! `synthetic` set needs none.

pub mod methods;
pub mod metrics;
pub mod report;
pub mod sets;
// Sweeps over `flow::Tuning`.
pub mod sweep;
pub mod synth;

use std::path::{Path, PathBuf};
use std::time::Instant;

use effectcraft_raster::Image;
use serde_json::{Map, Value, json};

use super::{Args, Failure, write_line};
use methods::{Ctx, Method, Run};
use sets::{Set, Split};

const USAGE: &str = "retime-bench run --set <synthetic|jumps|warps|name|dir> [--data DIR] [--method m1,m2] [--split train|test|all] [--max N] \
                     [--size 1080[,2160]] [--out DIR] [--compare OLD.json] [--reference DIR] | datasets | events | regions | blur | sweep --grid GRID.json [--set synthetic] [--split train] [--objective m=w,…] | prepare-clip <png-dir> --name N [--drop 1]";

/// Report format version.
pub const REPORT_VERSION: u32 = 1;
/// Runs of the timing pass (median).
const TIMING_RUNS: usize = 3;

/// The data folder: `--data`, else `<modelsDir>\bench\retime` from `runtime.json`.
pub fn data_dir(opt: Option<&str>, models_dir: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(d) = opt {
        return Ok(PathBuf::from(d));
    }
    models_dir
        .map(|m| m.join("bench").join("retime"))
        .ok_or_else(|| "no bench data folder: pass --data DIR, or set modelsDir in runtime.json (the bench then reads <modelsDir>\\bench\\retime\\)".into())
}

fn models_dir() -> Option<PathBuf> {
    let cfg = effectcraft_host::config_dir();
    effectcraft_aibridge::runtime::Runtime::locate(cfg.as_deref()).models_dir().map(Path::to_path_buf)
}

/// Which split(s) to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitSel {
    One(Split),
    All,
}

impl SplitSel {
    pub fn parse(s: Option<&str>) -> Result<SplitSel, String> {
        match s.unwrap_or("all") {
            "train" => Ok(SplitSel::One(Split::Train)),
            "test" => Ok(SplitSel::One(Split::Test)),
            "all" => Ok(SplitSel::All),
            o => Err(format!("--split: train, test or all, not {o}")),
        }
    }
    fn name(self) -> &'static str {
        match self {
            SplitSel::One(s) => s.name(),
            SplitSel::All => "all",
        }
    }
}

/// `--method m1,m2,…` (default: every method).
pub fn parse_methods(s: Option<&str>) -> Result<Vec<&'static Method>, String> {
    let Some(s) = s else { return Ok(methods::METHODS.iter().collect()) };
    s.split(',')
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(|n| {
            methods::find(n).ok_or_else(|| format!("unknown method {n} (known: {})", methods::METHODS.iter().map(|m| m.name).collect::<Vec<_>>().join(", ")))
        })
        .collect()
}

/// `--size 1080[,2160]`: the timing pass's frame heights (16:9).
pub fn parse_sizes(s: Option<&str>) -> Result<Vec<u32>, String> {
    let Some(s) = s else { return Ok(vec![1080]) };
    s.split(',')
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(|n| match n {
            "1080" => Ok(1080),
            "2160" => Ok(2160),
            "0" | "none" => Ok(0),
            o => Err(format!("--size: 1080 or 2160, not {o}")),
        })
        .filter(|r| r != &Ok(0))
        .collect()
}

/// What a `run` measures.
pub struct Plan<'a> {
    pub set: &'a Set,
    pub methods: Vec<&'static Method>,
    pub split: SplitSel,
    pub max: Option<usize>,
    pub sizes: Vec<u32>,
    pub ctx: Ctx,
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// One method on one item: its metrics (or `{"skip": reason}`), and the output frame of an
/// interp row (for nothing else than the caller's use).
fn measure(m: &Method, ctx: &Ctx, it: &sets::Item) -> Value {
    match m.run {
        Run::Interp(f) => {
            let Some(gt) = &it.gt else { return json!({"skip": "no ground-truth frame"}) };
            let _ = methods::take_warp();
            let t0 = Instant::now();
            let out = match f(ctx, &it.a, &it.b, it.t) {
                Ok(o) => o,
                Err(e) => return json!({"skip": e}),
            };
            let ms = ms_since(t0);
            let warp = methods::take_warp();
            if (out.width, out.height) != (gt.width, gt.height) {
                return json!({"skip": format!("output {}x{}, ground truth {}x{}", out.width, out.height, gt.width, gt.height)});
            }
            let metric = || -> Result<Value, String> {
                let (chamfer, ghosts) = metrics::line_ghosting(&out, gt)?;
                let mut v = json!({
                    "psnr": metrics::psnr(&out, gt)?,
                    "ssim": metrics::ssim(&out, gt)?,
                    "flicker": metrics::flicker(&[&it.a, &out, &it.b])?,
                    "palette": metrics::palette(&out, gt, &it.a, &it.b)?,
                    "lineChamfer": chamfer,
                    "lineGhosts": ghosts,
                    "ms": ms,
                });
                if let Some(w) = warp {
                    v["warp"] = json!(w);
                }
                Ok(v)
            };
            metric().unwrap_or_else(|e| json!({"skip": e}))
        }
        Run::Flow(f) => {
            let Some(gt) = &it.flow else { return json!({"skip": "no ground-truth flow"}) };
            let _ = methods::take_matches();
            let t0 = Instant::now();
            let out = match f(ctx, &it.a, &it.b) {
                Ok(o) => o,
                Err(e) => return json!({"skip": e}),
            };
            let ms = ms_since(t0);
            let matches = methods::take_matches();
            let metric = || -> Result<Value, String> {
                let (epe, bad3) = metrics::epe(&out.fw, &gt.fw, gt.occ_fw.as_deref())?;
                let mut v = json!({"epe": epe, "bad3": bad3, "ms": ms});
                if let (Some(p), Some(g)) = (&out.occ_fw, &gt.occ_fw) {
                    v["occF1"] = json!(metrics::occlusion_f1(p, g)?);
                    // The two sides of the F1.
                    let (prec, rec) = metrics::occlusion_pr(p, g)?;
                    v["occP"] = json!(prec);
                    v["occR"] = json!(rec);
                    // The counts, for the pooled F1 over items (`report::summarize`).
                    let (tp, fp, fneg) = metrics::occlusion_counts(p, g)?;
                    v["occCounts"] = json!([tp, fp, fneg]);
                }
                // A row with segment matching: its accuracy and recall.
                if let Some(m) = &matches {
                    let (acc, recall) = metrics::segment_matches(&m.labels_a, &m.labels_b, m.w, &m.pairs, &gt.fw, gt.occ_fw.as_deref())?;
                    v["matchAcc"] = json!(acc);
                    v["matchRecall"] = json!(recall);
                }
                Ok(v)
            };
            metric().unwrap_or_else(|e| json!({"skip": e}))
        }
    }
}

/// Median ms of a method on `a`, `b` resampled to a 16:9 frame `height` px tall.
/// and, for a row that times its stages, one more profiled run ([`stage_json`]).
fn time_at(m: &Method, ctx: &Ctx, a: &Image, b: &Image, height: u32) -> Option<(f64, Option<Value>)> {
    let w = height * 16 / 9;
    let (a, b) = (effectcraft_raster::resample(a, w, height), effectcraft_raster::resample(b, w, height));
    let mut v = vec![];
    for _ in 0..TIMING_RUNS {
        let t0 = Instant::now();
        let ok = match m.run {
            Run::Interp(f) => f(ctx, &a, &b, 0.5).is_ok(),
            Run::Flow(f) => f(ctx, &a, &b).is_ok(),
        };
        if !ok {
            return None;
        }
        v.push(ms_since(t0));
    }
    v.sort_by(f64::total_cmp);
    let median = v.get(v.len() / 2).copied()?;
    let t0 = Instant::now();
    let (ok, stages) = methods::profiled(|| match m.run {
        Run::Interp(f) => f(ctx, &a, &b, 0.5).is_ok(),
        Run::Flow(f) => f(ctx, &a, &b).is_ok(),
    });
    let total = ms_since(t0);
    Some((median, (ok && !stages.is_empty()).then(|| stage_json(total, &stages))))
}

/// A profiled run's stages as `{total, stages: [[name, ms], …]}`, stages of one
/// name (the two directions' levels) summed, in first-seen order.
pub(crate) fn stage_json(total: f64, stages: &[(String, f64)]) -> Value {
    let mut by: Vec<(String, f64)> = vec![];
    for (n, ms) in stages {
        match by.iter_mut().find(|(m, _)| m == n) {
            Some(e) => e.1 += ms,
            None => by.push((n.clone(), *ms)),
        }
    }
    json!({"total": total, "stages": by.iter().map(|(n, ms)| json!([n, ms])).collect::<Vec<_>>()})
}

/// Run the bench: the report as JSON (without date and machine; [`run_cmd`] adds them).
pub fn bench(plan: &Plan<'_>, mut progress: impl FnMut(&str)) -> Result<Value, String> {
    let refs: Vec<&sets::ItemRef> = plan
        .set
        .items
        .iter()
        .filter(|i| match plan.split {
            SplitSel::One(s) => i.split == s,
            SplitSel::All => true,
        })
        .take(plan.max.unwrap_or(usize::MAX))
        .collect();
    if refs.is_empty() {
        return Err(format!("set {} has no {} items", plan.set.name, plan.split.name()));
    }
    let mut items = vec![];
    let mut first: Option<sets::Item> = None;
    for r in &refs {
        progress(&r.name);
        let it = plan.set.load(r)?;
        let ctx = Ctx { item: r.name.clone(), ..plan.ctx.clone() };
        let mut results = Map::new();
        for m in &plan.methods {
            results.insert(m.name.to_string(), measure(m, &ctx, &it));
        }
        items.push(json!({"name": r.name, "split": r.split.name(), "size": [it.a.width, it.a.height], "results": results}));
        if first.is_none() {
            first = Some(it);
        }
    }
    let mut methods = vec![];
    for m in &plan.methods {
        let mut s = report::summarize(m.name, m.kind(), &items);
        if let Some(it) = first.as_ref().filter(|_| s["items"].as_u64().unwrap_or(0) > 0) {
            let ctx = Ctx { item: it.name.clone(), ..plan.ctx.clone() };
            let mut at = Map::new();
            let mut stages_at = Map::new();
            for &h in &plan.sizes {
                // The reference row has renders at the item's size only.
                if m.name == "reference" {
                    continue;
                }
                progress(&format!("{} @{h}p", m.name));
                if let Some((ms, stages)) = time_at(m, &ctx, &it.a, &it.b, h) {
                    at.insert(h.to_string(), json!(ms));
                    if let Some(st) = stages {
                        stages_at.insert(h.to_string(), st);
                    }
                }
            }
            s["msAt"] = Value::Object(at);
            // per-stage timings (a timing field: `strip_timing` drops it).
            if !stages_at.is_empty() {
                s["msStages"] = Value::Object(stages_at);
            }
        }
        methods.push(s);
    }
    let clips: Vec<Value> = plan.set.clips.iter().map(|c| json!({"name": c.name, "frames": c.frames.len(), "drawnOn": c.drawn_on})).collect();
    let mut r = json!({
        "tool": "effectcraft-cli retime-bench",
        "reportVersion": REPORT_VERSION,
        "set": plan.set.name,
        "layout": plan.set.layout,
        "split": plan.split.name(),
        "metricVersions": {
            "psnr": metrics::PSNR_V1, "ssim": metrics::SSIM_V1, "epe": metrics::EPE_V1, "flicker": metrics::FLICKER_V1,
            "palette": metrics::PALETTE_V1, "lines": metrics::LINES_V1, "occ": metrics::OCC_V1, "match": metrics::MATCH_V1, "warp": metrics::WARP_V1,
        },
        "methods": methods,
        "items": items,
        "clips": clips,
    });
    if plan.set.layout == "synthetic" {
        r["synthVersion"] = json!(synth::SYNTH_VERSION);
    }
    Ok(r)
}

/// The machine: the GPU (first discrete adapter, else any) and the CPU.
fn machine() -> Value {
    let desc = wgpu::InstanceDescriptor::new_without_display_handle();
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    let infos: Vec<wgpu::AdapterInfo> = adapters.iter().map(wgpu::Adapter::get_info).collect();
    let pick = infos.iter().find(|i| i.device_type == wgpu::DeviceType::DiscreteGpu).or_else(|| infos.first());
    json!({"gpu": pick.map(|i| i.name.clone()), "backend": pick.map(|i| format!("{:?}", i.backend)), "cpu": std::env::var("PROCESSOR_IDENTIFIER").ok()})
}

fn run_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    let set_name = args.opt("--set").ok_or_else(|| Failure::Usage(format!("retime-bench run needs --set\n{USAGE}")))?;
    let data = args.opt("--data");
    let set = sets::open(set_name, || data_dir(data, models_dir().as_deref()))?;
    let reference = args.opt("--reference").map(PathBuf::from);
    let ai = {
        let cfg = effectcraft_host::config_dir();
        let rt = effectcraft_aibridge::runtime::Runtime::locate(cfg.as_deref());
        Some(methods::AiEnv { installed: effectcraft_aibridge::runtime::interp_models_installed(&rt), config_dir: cfg })
    };
    let max = args.num("--max")?.map(|n| n.max(1.0) as usize);
    let plan = Plan {
        set: &set,
        methods: parse_methods(args.opt("--method")).map_err(Failure::Usage)?,
        split: SplitSel::parse(args.opt("--split")).map_err(Failure::Usage)?,
        max,
        sizes: parse_sizes(args.opt("--size")).map_err(Failure::Usage)?,
        ctx: Ctx { item: String::new(), reference, ai, ..Ctx::default() },
    };
    let mut r = bench(&plan, |s| {
        if !json_out {
            say!("  {s}");
        }
    })?;
    let date = report::today();
    r["date"] = json!(date);
    r["machine"] = machine();
    let out = PathBuf::from(args.opt("--out").unwrap_or("."));
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let stem = format!("retime-bench-{}-{date}", set.name);
    let (jp, mp) = (out.join(format!("{stem}.json")), out.join(format!("{stem}.md")));
    let text = serde_json::to_string_pretty(&r).map_err(|e| e.to_string())?;
    std::fs::write(&jp, text).map_err(|e| format!("{}: {e}", jp.display()))?;
    let md = report::markdown(&r);
    std::fs::write(&mp, &md).map_err(|e| format!("{}: {e}", mp.display()))?;
    let deltas = match args.opt("--compare") {
        Some(c) => {
            let old: Value = serde_json::from_str(&std::fs::read_to_string(c).map_err(|e| format!("{c}: {e}"))?).map_err(|e| format!("{c}: {e}"))?;
            let mut d = report::compare(&old, &r);
            let same = report::strip_timing(&old) == report::strip_timing(&r);
            d.push(format!("apart from timings, date and machine the reports are {}", if same { "identical" } else { "different" }));
            d
        }
        None => vec![],
    };
    if json_out {
        say!("{}", json!({"json": jp, "markdown": mp, "compare": deltas}));
    } else {
        say!("{md}");
        for d in &deltas {
            say!("{d}");
        }
        say!("wrote {} and {}", jp.display(), mp.display());
    }
    Ok(())
}

fn prepare_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    let dir = args.pos.get(1).ok_or_else(|| Failure::Usage(format!("prepare-clip needs a PNG folder\n{USAGE}")))?;
    let name = args.opt("--name").ok_or_else(|| Failure::Usage(format!("prepare-clip needs --name\n{USAGE}")))?;
    let drop = args.num("--drop")?.unwrap_or(1.0).clamp(1.0, 8.0) as usize;
    let frames = sets::pngs(Path::new(dir))?;
    let set = sets::prepare_clip(&frames, name, drop)?;
    let target = data_dir(args.opt("--data"), models_dir().as_deref())?.join(name);
    std::fs::create_dir_all(&target).map_err(|e| format!("{}: {e}", target.display()))?;
    let path = target.join("bench.json");
    let text = serde_json::to_string_pretty(&sets::to_manifest(&set, &target)).map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    if json_out {
        say!("{}", json!({"manifest": path, "triplets": set.items.len()}));
    } else {
        say!("wrote {} ({} triplets from {} frames)", path.display(), set.items.len(), frames.len());
    }
    Ok(())
}

/// `retime-bench events`: one row per event clip.
fn events_cmd(json_out: bool) -> Result<(), Failure> {
    let rows = methods::event_bench(|_| {})?;
    let opt = |v: Option<usize>| v.map_or("-".to_string(), |n| n.to_string());
    if json_out {
        let v: Vec<Value> = rows
            .iter()
            .map(|r| {
                json!({"clip": r.name, "exact": r.exact, "found": r.found.iter().map(|(k, a, b)| json!([k, a, b])).collect::<Vec<_>>(),
                    "eventFlickerOff": r.flicker_off, "eventFlickerOn": r.flicker_on, "overlayMissesOff": r.overlay_off, "overlayMissesOn": r.overlay_on})
            })
            .collect();
        say!("{}", json!({"metric": metrics::EVENT_FLICKER_V1, "clips": v}));
        return Ok(());
    }
    say!("| clip | detected | exact | event-flicker off | on | overlay px off | on |");
    say!("|---|---|---|---|---|---|---|");
    for r in &rows {
        let found: Vec<String> = r.found.iter().map(|(k, a, b)| format!("{k} {a}-{b}")).collect();
        say!(
            "| {} | {} | {} | {:.2} | {:.2} | {} | {} |",
            r.name,
            found.join(", "),
            if r.exact { "yes" } else { "NO" },
            r.flicker_off,
            r.flicker_on,
            opt(r.overlay_off),
            opt(r.overlay_on)
        );
    }
    say!("{}", metrics::EVENT_FLICKER_V1);
    Ok(())
}

/// `retime-bench regions`: one row per mixed-timing clip, then the analysis time.
fn regions_cmd(json_out: bool) -> Result<(), Failure> {
    let rows = methods::region_bench(|_| {})?;
    let (auto_ms, region_ms) = methods::analysis_timing(5);
    if json_out {
        let v: Vec<Value> = rows
            .iter()
            .map(|r| {
                json!({"clip": r.name, "regions": r.regions, "stutterAuto": r.stutter_auto, "stutterPerRegion": r.stutter_region, "flickerAuto": r.flicker_auto, "flickerPerRegion": r.flicker_region,
                    "cameraStutterSmooth": r.bg_stutter_smooth, "cameraStutterKeep": r.bg_stutter_keep, "rowsStutterSmooth": r.rows_stutter_smooth, "rowsStutterKeep": r.rows_stutter_keep, "drawnCadenceSmooth": r.cadence_smooth, "drawnCadenceKeep": r.cadence_keep, "drawnCadenceSource": r.cadence_source, "drawnCadenceExact": r.cadence_exact})
            })
            .collect();
        say!(
            "{}",
            json!({"metric": metrics::STUTTER_V1, "cadenceMetric": metrics::DRAWN_CADENCE_V1, "clips": v, "analysisMs": {"auto": auto_ms, "perRegion": region_ms}})
        );
        return Ok(());
    }
    say!("| clip | regions | stutter Auto | Per region | flicker Auto | Per region |");
    say!("|---|---|---|---|---|---|");
    for r in &rows {
        say!("| {} | {} | {:.4} | {:.4} | {:.3} | {:.3} |", r.name, r.regions, r.stutter_auto, r.stutter_region, r.flicker_auto, r.flicker_region);
    }
    say!("{}", metrics::STUTTER_V1);
    // Timing ▸ Keep drawn feel against Smooth (both Per region).
    say!("| clip | camera stutter Smooth | Keep | whole rows Smooth | Keep | drawn-cadence Smooth | Keep | source | Keep exact |");
    say!("|---|---|---|---|---|---|---|---|---|");
    for r in &rows {
        say!(
            "| {} | {:.5} | {:.5} | {:.5} | {:.5} | {:.3} | {:.3} | {:.3} | {} |",
            r.name,
            r.bg_stutter_smooth,
            r.bg_stutter_keep,
            r.rows_stutter_smooth,
            r.rows_stutter_keep,
            r.cadence_smooth,
            r.cadence_keep,
            r.cadence_source,
            r.cadence_exact
        );
    }
    say!("{}", metrics::DRAWN_CADENCE_V1);
    say!("analysis of a 10 s 1080p shot (264 warm thumbs, median of 5, interleaved): Auto {auto_ms:.1} ms, Per region {region_ms:.1} ms");
    Ok(())
}

/// `retime-bench blur`: one row per scene and method, then the acceptance at
/// 1080p (`vblur` at least 10× faster than `pmb-ai-8` per frame, its PSNR within 1 dB of it or
/// better).
fn blur_cmd(json_out: bool) -> Result<(), Failure> {
    let cfg = effectcraft_host::config_dir();
    let rt = effectcraft_aibridge::runtime::Runtime::locate(cfg.as_deref());
    let ctx = Ctx { ai: Some(methods::AiEnv { installed: effectcraft_aibridge::runtime::interp_models_installed(&rt), config_dir: cfg }), ..Ctx::default() };
    let rows = methods::blur_bench(&ctx, |_| {})?;
    let at = |method: &str| rows.iter().filter(|r| r.method == method && r.size.0 >= 1920).find_map(|r| r.psnr.zip(r.ms));
    let accept = match (at("vblur"), at("pmb-ai-8")) {
        (Some((pv, mv)), Some((pa, ma))) => Some((ma / mv.max(1e-6), pv - pa)),
        _ => None,
    };
    if json_out {
        let v: Vec<Value> = rows
            .iter()
            .map(|r| json!({"scene": r.scene, "size": [r.size.0, r.size.1], "method": r.method, "on": r.on, "psnr": r.psnr, "ms": r.ms, "skip": r.skip}))
            .collect();
        say!(
            "{}",
            json!({"shutter": methods::BLUR_SPAN * 360.0, "gtSamples": methods::BLUR_GT_SAMPLES, "rows": v, "acceptance": accept.map(|(x, d)| json!({"speedup": x, "psnrDelta": d, "met": x >= 10.0 && d >= -1.0}))})
        );
        return Ok(());
    }
    say!("| scene | size | method | on | PSNR dB | ms |");
    say!("|---|---|---|---|---|---|");
    for r in &rows {
        match (&r.skip, r.psnr) {
            (Some(why), _) => say!("| {} | {}x{} | {} | {} | SKIP: {why} | |", r.scene, r.size.0, r.size.1, r.method, r.on),
            (None, Some(p)) => {
                say!("| {} | {}x{} | {} | {} | {p:.2} | {} |", r.scene, r.size.0, r.size.1, r.method, r.on, r.ms.map_or(String::new(), |m| format!("{m:.1}")))
            }
            _ => {}
        }
    }
    match accept {
        Some((x, d)) => {
            say!("1080p: vblur {x:.1}x faster than pmb-ai-8, PSNR {d:+.2} dB against it: {}", if x >= 10.0 && d >= -1.0 { "met" } else { "NOT met" })
        }
        None => say!("1080p acceptance: not measured (vblur or pmb-ai-8 skipped)"),
    }
    Ok(())
}

/// `retime-bench sweep`: every trial's metrics and score, the best, written as
/// `retime-bench-sweep-<set>-<date>.json` / `.md` ([`sweep`]).
fn sweep_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    let grid_path = args.opt("--grid").ok_or_else(|| {
        Failure::Usage(format!(
            "retime-bench sweep needs --grid GRID.json
{USAGE}"
        ))
    })?;
    let text = std::fs::read_to_string(grid_path).map_err(|e| format!("{grid_path}: {e}"))?;
    let grid = sweep::parse_grid(&text).map_err(Failure::Usage)?;
    let obj = sweep::parse_objective(args.opt("--objective").unwrap_or(sweep::DEFAULT_OBJECTIVE)).map_err(Failure::Usage)?;
    let data = args.opt("--data");
    let set = sets::open(args.opt("--set").unwrap_or("synthetic"), || data_dir(data, models_dir().as_deref()))?;
    let split = SplitSel::parse(Some(args.opt("--split").unwrap_or("train"))).map_err(Failure::Usage)?;
    let max = args.num("--max")?.map(|n| n.max(1.0) as usize);
    let cfg = effectcraft_host::config_dir();
    let rt = effectcraft_aibridge::runtime::Runtime::locate(cfg.as_deref());
    let ctx = Ctx { ai: Some(methods::AiEnv { installed: effectcraft_aibridge::runtime::interp_models_installed(&rt), config_dir: cfg }), ..Ctx::default() };
    let mut r = sweep::sweep(&set, &grid, &obj, split, max, &ctx, |s| {
        if !json_out {
            say!("  {s}");
        }
    })?;
    let date = report::today();
    r["date"] = json!(date);
    r["machine"] = machine();
    let out = PathBuf::from(args.opt("--out").unwrap_or("."));
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let stem = format!("retime-bench-sweep-{}-{date}", set.name);
    let (jp, mp) = (out.join(format!("{stem}.json")), out.join(format!("{stem}.md")));
    let text = serde_json::to_string_pretty(&r).map_err(|e| e.to_string())?;
    std::fs::write(&jp, text).map_err(|e| format!("{}: {e}", jp.display()))?;
    let md = sweep::markdown(&r);
    std::fs::write(&mp, &md).map_err(|e| format!("{}: {e}", mp.display()))?;
    if json_out {
        say!("{}", json!({"json": jp, "markdown": mp, "best": r["best"]}));
    } else {
        say!("{md}");
        say!("wrote {} and {}", jp.display(), mp.display());
    }
    Ok(())
}

/// `retime-bench …`.
pub fn run(args: &Args, json_out: bool) -> Result<(), Failure> {
    match args.pos.first().map(String::as_str) {
        Some("run") => run_cmd(args, json_out),
        Some("events") => events_cmd(json_out),
        Some("regions") => regions_cmd(json_out),
        Some("blur") => blur_cmd(json_out),
        Some("sweep") => sweep_cmd(args, json_out),
        Some("prepare-clip") => prepare_cmd(args, json_out),
        Some("datasets") => {
            for (name, source, size, licence) in sets::DATASETS {
                say!("{name}: {source}; {size}; {licence}");
            }
            say!("The bench never downloads them. Put a set under the data folder (--data, or <modelsDir>\\bench\\retime\\) yourself.");
            Ok(())
        }
        _ => Err(Failure::Usage(USAGE.into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(a: &[&str]) -> Result<Args, String> {
        Args::parse(a.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn args() {
        let a = parse(&[
            "retime-bench",
            "run",
            "--set",
            "synthetic",
            "--data",
            "D:/b",
            "--method",
            "blend,block",
            "--split",
            "test",
            "--max",
            "3",
            "--size",
            "1080,2160",
            "--out",
            "o",
            "--compare",
            "old.json",
            "--reference",
            "refs",
            "--json",
        ])
        .unwrap();
        assert_eq!(a.pos, ["retime-bench", "run"]);
        assert_eq!((a.opt("--set"), a.opt("--data"), a.opt("--reference")), (Some("synthetic"), Some("D:/b"), Some("refs")));
        assert_eq!(parse_methods(a.opt("--method")).unwrap().iter().map(|m| m.name).collect::<Vec<_>>(), ["blend", "block"]);
        assert_eq!(SplitSel::parse(a.opt("--split")).unwrap(), SplitSel::One(Split::Test));
        assert_eq!(parse_sizes(a.opt("--size")).unwrap(), [1080, 2160]);
        let p = parse(&["retime-bench", "prepare-clip", "pngs", "--name", "shot", "--drop", "1"]).unwrap();
        assert_eq!((p.pos.len(), p.opt("--name"), p.opt("--drop")), (3, Some("shot"), Some("1")));
        assert!(parse_methods(Some("nope")).unwrap_err().contains("unknown method nope"));
        assert!(SplitSel::parse(Some("dev")).is_err());
        assert!(parse_sizes(Some("720")).is_err());
        // No data folder: a message naming both ways to give one, not a panic.
        let e = data_dir(None, None).unwrap_err();
        assert!(e.contains("--data") && e.contains("runtime.json"), "{e}");
        assert_eq!(data_dir(None, Some(Path::new("M:/models"))).unwrap(), Path::new("M:/models").join("bench").join("retime"));
        let e = sets::open("atd", || data_dir(None, None)).unwrap_err();
        assert!(e.contains("--data"), "{e}");
    }

    /// Every `--option` this module reads is declared (main.rs's own check scans only main.rs).
    #[test]
    fn every_option_read_is_declared() {
        for code in [include_str!("mod.rs"), include_str!("methods.rs"), include_str!("sets.rs"), include_str!("report.rs"), include_str!("sweep.rs")] {
            let code = code.split("#[cfg(test)]").next().unwrap_or("");
            for rest in code.split("opt(\"--").skip(1).chain(code.split("num(\"--").skip(1)) {
                let name: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '-').collect();
                let opt = format!("--{name}");
                assert!(super::super::VALUED.contains(&opt.as_str()), "{opt} is read but not in VALUED");
            }
        }
    }

    /// A row with stages (a fake timing source: it sleeps its stages).
    fn staged(_: &Ctx, a: &Image, _: &Image) -> Result<methods::FlowOut, String> {
        for (name, ms) in [("seed", 12u64), ("L1 refine", 6), ("L0 refine", 9), ("L0 refine", 9), ("readback", 4)] {
            let t = Instant::now();
            std::thread::sleep(std::time::Duration::from_millis(ms));
            methods::record([(name.to_string(), ms_since(t))]);
        }
        Ok(methods::FlowOut { fw: vec![[0.0; 2]; (a.width * a.height) as usize], occ_fw: None })
    }

    static STAGED: Method = Method { name: "staged", run: Run::Flow(staged) };

    /// The report has the per-stage columns of a row that times its stages, and
    /// their sum is within 10 % of that run's total; the stages aren't part of the comparison.
    #[test]
    fn stage_timings_are_reported() {
        let set = sets::synthetic();
        let plan = Plan { set: &set, methods: vec![&STAGED], split: SplitSel::One(Split::Test), max: Some(1), sizes: vec![90], ctx: Ctx::default() };
        let r = bench(&plan, |_| {}).unwrap();
        let st = &r["methods"][0]["msStages"]["90"];
        let names: Vec<&str> = st["stages"].as_array().unwrap().iter().map(|s| s[0].as_str().unwrap()).collect();
        assert_eq!(names, ["seed", "L1 refine", "L0 refine", "readback"], "one entry per name, in order");
        let sum: f64 = st["stages"].as_array().unwrap().iter().map(|s| s[1].as_f64().unwrap()).sum();
        let total = st["total"].as_f64().unwrap();
        assert!((sum - total).abs() <= 0.1 * total, "stages {sum} ms of {total} ms");
        assert!(st["stages"][2][1].as_f64().unwrap() >= 18.0, "both L0 refine stages summed");
        let md = report::markdown(&r);
        for col in ["| method | size | seed | refine | readback | sum | other | total |", "| staged | 90p |"] {
            assert!(md.contains(col), "{col} missing from\n{md}");
        }
        assert!(report::strip_timing(&r)["methods"][0].get("msStages").is_none());
    }

    fn quick_plan(set: &Set) -> Plan<'_> {
        Plan {
            set,
            methods: parse_methods(Some("hold,blend,pixel-motion,zero,block,rife4.25,dis,dis-warp")).unwrap(),
            split: SplitSel::One(Split::Test),
            max: Some(2),
            sizes: vec![],
            ctx: Ctx::default(),
        }
    }

    #[test]
    fn report_is_deterministic() {
        let set = sets::synthetic();
        let a = bench(&quick_plan(&set), |_| {}).unwrap();
        let b = bench(&quick_plan(&set), |_| {}).unwrap();
        assert_eq!(report::strip_timing(&a), report::strip_timing(&b));
        assert_eq!(a["items"].as_array().map(Vec::len), Some(2));
        let rife = a["methods"].as_array().unwrap().iter().find(|m| m["name"] == "rife4.25").unwrap();
        assert_eq!((rife["items"].as_u64(), rife["skip"].as_str()), (Some(0), Some("model missing: rife4.25")));
        assert!(a["methods"][1]["splits"]["test"]["psnr"]["mean"].as_f64().is_some());
    }

    /// 1160 acceptance on the whole synthetic test split (slow: run with `--ignored`): block
    /// flow beats zero flow on EPE, and Pixel Motion leaves fewer ghost lines than a blend.
    #[test]
    #[ignore = "bench: slow CPU scenes, minutes"]
    fn baseline_acceptance() {
        let set = sets::synthetic();
        let plan = Plan { max: None, methods: parse_methods(Some("blend,pixel-motion,zero,block")).unwrap(), ..quick_plan(&set) };
        let r = bench(&plan, |_| {}).unwrap();
        let mean = |m: &str, k: &str| r["methods"].as_array().unwrap().iter().find(|x| x["name"] == m).unwrap()["splits"]["all"][k]["mean"].as_f64().unwrap();
        assert!(mean("block", "epe") < mean("zero", "epe"), "{}", report::markdown(&r));
        assert!(mean("pixel-motion", "lineGhosts") < mean("blend", "lineGhosts"), "{}", report::markdown(&r));
    }
}

/// Sweeps, the tuned rows and the pooled occlusion F1.
#[cfg(test)]
mod tests_tuning {
    use super::*;

    fn grid() -> sweep::Grid {
        sweep::parse_grid(
            r#"{"methods": ["cel-synth-tuned"], "params": {"holdBelow": [0, 0.2, 0.35], "paletteSnap": [6, 12]}, "random": {"trials": 3, "seed": 7}}"#,
        )
        .unwrap()
    }

    /// Two runs of a small seeded grid give the same trials, scores and winner; trial 0 is the
    /// defaults and scores 0.
    #[test]
    fn sweep_is_deterministic() {
        let g = grid();
        assert_eq!(sweep::trials(&g).len(), 3);
        assert_eq!(sweep::trials(&g), sweep::trials(&g));
        let full = sweep::Grid { random: None, ..g.clone() };
        assert_eq!(sweep::trials(&full).len(), 6, "every combination");
        let set = sets::synthetic();
        let obj = sweep::parse_objective(sweep::DEFAULT_OBJECTIVE).unwrap();
        let run = || sweep::sweep(&set, &g, &obj, SplitSel::One(Split::Test), Some(1), &Ctx::default(), |_| {}).unwrap();
        let (a, b) = (run(), run());
        assert_eq!(report::strip_timing(&a), report::strip_timing(&b));
        let trials = a["trials"].as_array().unwrap();
        let distinct = {
            let mut seen = vec![effectcraft_flow::Tuning::DEFAULT];
            for p in sweep::trials(&g) {
                let t = effectcraft_flow::Tuning::DEFAULT.with(&Value::Object(p)).unwrap();
                if !seen.contains(&t) {
                    seen.push(t);
                }
            }
            seen.len()
        };
        assert_eq!(trials.len(), distinct, "the defaults, then each new tuning once: {a}");
        assert_eq!((trials[0]["params"].as_object().map(Map::len), trials[0]["score"].as_f64()), (Some(0), Some(0.0)));
        assert!(a["best"]["trial"].as_u64().is_some());
        assert!(sweep::markdown(&a).contains(" | defaults |"), "{}", sweep::markdown(&a));
        assert!(trials.iter().all(|t| t["score"].as_f64().is_some_and(|s| s.abs() <= 3.0)), "each term at most its weight");
        // A field the tuning doesn't have is refused by name.
        let e = sweep::parse_grid(r#"{"params": {"holdBelw": [0]}}"#).unwrap_err();
        assert!(e.contains("holdBelw"), "{e}");
        assert!(sweep::parse_objective("psnr").is_err() && sweep::parse_objective("cel-synth-tuned.psnr=2").is_ok());
    }

    /// At `Tuning::DEFAULT` (Tracking Prep None, as those rows run) the tuned row is what the
    /// app makes: Cel Synth at Good with its look and hold on the packed field
    /// (`cel-synth-rigid-0`, which runs it through the flow library), bit for bit; and
    /// `dis-tuned` is `dis-refined`. (On `9443456e`, before the defaults moved, this was the
    /// untuned build's output.)
    #[test]
    fn tuning_defaults_reproduce_todays_output() {
        let it = synth::triplet(6);
        let tuning = effectcraft_flow::Tuning { tracking_prep: effectcraft_flow::Prep::None, ..effectcraft_flow::Tuning::DEFAULT };
        let ctx = Ctx { item: "cel-006".into(), tuning, ..Ctx::default() };
        let (Run::Interp(tuned), Some(Run::Interp(rigid0))) =
            (methods::find("cel-synth-tuned").unwrap().run, methods::find("cel-synth-rigid-0").map(|m| m.run))
        else {
            panic!("interp rows")
        };
        assert_eq!(tuned(&ctx, &it.a, &it.b, 0.5).unwrap(), rigid0(&ctx, &it.a, &it.b, 0.5).unwrap());
        let (Run::Flow(dt), Some(Run::Flow(dr))) = (methods::find("dis-tuned").unwrap().run, methods::find("dis-refined").map(|m| m.run)) else {
            panic!("flow rows")
        };
        assert_eq!(dt(&ctx, &it.a, &it.b).unwrap(), dr(&ctx, &it.a, &it.b).unwrap());
    }

    /// The pooled F1 sums the counts: an item without occlusions (F1 1 by definition) pulls the
    /// per-item mean up, not the pooled value.
    #[test]
    fn occlusion_pr_reports_pooled_and_mean() {
        // Item 1: 4 true occluded pixels, 2 found, 2 false. Item 2: nothing occluded or predicted.
        let gt1 = [true, true, true, true, false, false, false, false];
        let p1 = [true, true, false, false, true, true, false, false];
        let none = [false; 8];
        assert_eq!(metrics::occlusion_counts(&p1, &gt1).unwrap(), (2, 2, 2));
        let f1 = metrics::occlusion_f1(&p1, &gt1).unwrap();
        assert!((f1 - 0.5).abs() < 1e-12 && metrics::occlusion_f1(&none, &none).unwrap() == 1.0);
        let item = |name: &str, p: &[bool], g: &[bool]| {
            let (tp, fp, fneg) = metrics::occlusion_counts(p, g).unwrap();
            json!({"name": name, "split": "test", "results": {"m": {"occF1": metrics::occlusion_f1(p, g).unwrap(), "occCounts": [tp, fp, fneg]}}})
        };
        let items = [item("a", &p1, &gt1), item("b", &none, &none)];
        let s = report::summarize("m", methods::Kind::Flow, &items);
        let (mean, pooled) = (s["splits"]["all"]["occF1"]["mean"].as_f64().unwrap(), s["splits"]["all"]["occF1Pooled"]["mean"].as_f64().unwrap());
        assert!((mean - 0.75).abs() < 1e-12, "mean {mean}");
        assert!((pooled - 0.5).abs() < 1e-12, "pooled {pooled}");
        assert_eq!(metrics::pooled_f1(&[]), 1.0);
    }
}

/// 1170 acceptance on the whole synthetic test split (slow: `--ignored`).
#[cfg(test)]
mod tests_segments {
    use super::*;

    fn mean(r: &Value, m: &str, k: &str) -> f64 {
        r["methods"].as_array().into_iter().flatten().find(|x| x["name"] == m).and_then(|x| x["splits"]["all"][k]["mean"].as_f64()).unwrap_or(f64::NAN)
    }

    #[test]
    #[ignore = "bench: slow CPU scenes, minutes"]
    fn dis_beats_block_on_epe() {
        let set = sets::synthetic();
        let plan = Plan {
            set: &set,
            methods: parse_methods(Some("block,dis")).unwrap(),
            split: SplitSel::One(Split::Test),
            max: None,
            sizes: vec![],
            ctx: Ctx::default(),
        };
        let r = bench(&plan, |_| {}).unwrap();
        assert!(mean(&r, "dis", "epe") < mean(&r, "block", "epe"), "{}", report::markdown(&r));
        let again = bench(&plan, |_| {}).unwrap();
        assert_eq!(report::strip_timing(&r), report::strip_timing(&again), "deterministic");
    }
}

/// The refined flow on the whole synthetic test split (slow: `--ignored`). The
/// plan's exit criterion is EPE ≤ 0.7 × block and occlusion F1 ≥ 0.6 on the occluding scenes; on
/// 2026-10-16 the CPU reference reaches 0.77 × and F1 ≈ 0.3 (the large-jump and crossing cels
/// need segment matching, and edge-aware smoothness, see docs/retime-bench.md).
/// These asserts guard what is reached so far.
#[cfg(test)]
mod tests_edges {
    use super::*;

    fn mean(r: &Value, m: &str, k: &str) -> f64 {
        r["methods"].as_array().into_iter().flatten().find(|x| x["name"] == m).and_then(|x| x["splits"]["all"][k]["mean"].as_f64()).unwrap_or(f64::NAN)
    }

    #[test]
    #[ignore = "bench: slow CPU scenes, minutes"]
    fn refined_flow_on_the_test_split() {
        let set = sets::synthetic();
        let plan = Plan {
            set: &set,
            methods: parse_methods(Some("block,dis,dis-refined")).unwrap(),
            split: SplitSel::One(Split::Test),
            max: None,
            sizes: vec![],
            ctx: Ctx::default(),
        };
        let r = bench(&plan, |_| {}).unwrap();
        let (block, dis, refined) = (mean(&r, "block", "epe"), mean(&r, "dis", "epe"), mean(&r, "dis-refined", "epe"));
        assert!(refined < dis && refined < 0.8 * block, "{}", report::markdown(&r));
        assert!(mean(&r, "dis-refined", "occF1") > 0.25, "{}", report::markdown(&r));
    }

    /// Occlusion F1 on the occluding (crossing) scenes of both splits, for the record.
    #[test]
    #[ignore = "bench: slow CPU scenes, minutes"]
    fn occlusion_f1_on_crossing_scenes() {
        let mut f1 = vec![];
        for i in (4..synth::SCENES).step_by(5) {
            let it = synth::triplet(i);
            let f = effectcraft_flow::estimate(&it.a, &it.b, &effectcraft_flow::FlowOpts::good()).unwrap();
            f1.push(metrics::occlusion_f1(&f.occ_fw, &it.flow.occ_fw).unwrap());
        }
        let m = f1.iter().sum::<f64>() / f1.len() as f64;
        println!("occlusion F1 on the crossing scenes: {m:.3} ({f1:.2?})");
        assert!(m > 0.2, "{m}");
    }
}
