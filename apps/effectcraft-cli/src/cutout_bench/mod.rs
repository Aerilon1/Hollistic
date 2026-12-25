//! `effectcraft-cli cutout-bench`: measures Remove Background against Roto Brush and
//! upstream's Object Matte on the user's clips with hand-made ground truth, and writes a JSON
//! report and a Markdown table (how to make
//! the data: `docs/cutout-bench.md`).
//!
//! - `cutout-bench run [--data DIR] [--methods roto2,roto3,roto4,objectmatte,autocutout]
//!   [--out DIR]`
//!
//! The data folder is `--data`, else `<modelsDir>\bench\cutout\` from `runtime.json`; one folder
//! per clip: its frames (PNG / JPEG, in name order), `gt\NNNNN.png` (the ground-truth mattes of
//! some frames, `NNNNN` the frame's index from 0: white or opaque = the object) and `clip.json`
//! (`{"kind": "live" | "animation", "fps": 24}`). The bench never downloads anything. Each method runs
//! in a headless session with the ML worker, driven by the scripted user ([`policy`]): J&F per
//! action, seconds of compute, actions to J&F ≥ 0.95 ([`metrics`]).

pub mod metrics;
pub mod policy;
pub mod report;

use std::path::{Path, PathBuf};

use effectcraft_effects::autocutout::score::{Click, next_click};
use effectcraft_engine::Session;
use effectcraft_engine::project::ItemId;
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{Args, Failure, write_line};
use metrics::Mask;
use policy::Subject;

const USAGE: &str = "cutout-bench run [--data DIR] [--methods roto2,roto3,roto4,objectmatte,autocutout] [--out DIR]";

/// The methods (`--methods` names): Roto Brush 2.0 / 3.0 / 4.0, upstream's Object Matte, Remove Background.
pub const METHODS: [&str; 5] = ["roto2", "roto3", "roto4", "objectmatte", "autocutout"];

/// `--methods m1,m2` (default: all).
pub fn parse_methods(s: Option<&str>) -> Result<Vec<&'static str>, String> {
    let Some(s) = s else { return Ok(METHODS.to_vec()) };
    s.split(',')
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(|n| METHODS.iter().copied().find(|m| *m == n).ok_or_else(|| format!("unknown method {n} (known: {})", METHODS.join(", "))))
        .collect()
}

/// The data folder: `--data`, else `<modelsDir>\bench\cutout` from `runtime.json`.
pub fn data_dir(opt: Option<&str>, models_dir: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(d) = opt {
        return Ok(PathBuf::from(d));
    }
    models_dir
        .map(|m| m.join("bench").join("cutout"))
        .ok_or_else(|| "no bench data folder: pass --data DIR, or set modelsDir in runtime.json (the bench then reads <modelsDir>\\bench\\cutout\\)".into())
}

fn models_dir() -> Option<PathBuf> {
    let cfg = effectcraft_host::config_dir();
    effectcraft_aibridge::runtime::Runtime::locate(cfg.as_deref()).models_dir().map(Path::to_path_buf)
}

/// One clip of the data folder.
#[derive(Clone, Debug)]
pub struct Clip {
    pub name: String,
    pub kind: String,
    pub fps: f64,
    pub frames: Vec<PathBuf>,
    /// The ground-truth frames: (frame index, matte), by index.
    pub truths: Vec<(usize, Mask)>,
    pub size: (usize, usize),
}

/// A matte PNG as a mask: the alpha when the file has transparency, else the grey (≥ 50 %).
pub fn read_matte(path: &Path) -> Result<Mask, String> {
    let img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?.to_rgba8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let alpha = img.pixels().any(|p| p.0[3] < 255);
    let on = img
        .pixels()
        .map(|p| {
            let [r, g, b, a] = p.0;
            if alpha { a >= 128 } else { (u32::from(r) * 299 + u32::from(g) * 587 + u32::from(b) * 114) / 1000 >= 128 }
        })
        .collect();
    Ok(Mask { w, h, on })
}

fn is_frame(p: &Path) -> bool {
    p.is_file() && p.extension().and_then(|e| e.to_str()).is_some_and(|e| ["png", "jpg", "jpeg"].contains(&e.to_ascii_lowercase().as_str()))
}

/// Read clip folder `dir` (see the module docs).
pub fn load_clip(dir: &Path) -> Result<Clip, String> {
    let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("clip").to_string();
    let meta: Value = std::fs::read_to_string(dir.join("clip.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    let kind = meta.get("kind").and_then(Value::as_str).unwrap_or("live").to_string();
    let fps = meta.get("fps").and_then(Value::as_f64).filter(|f| f.is_finite() && *f > 0.0).unwrap_or(24.0);
    let mut frames: Vec<PathBuf> =
        std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| is_frame(p)).collect();
    frames.sort();
    let first = frames.first().ok_or_else(|| format!("{}: no frames (PNG or JPEG)", dir.display()))?;
    let size = image::image_dimensions(first).map_err(|e| format!("{}: {e}", first.display()))?;
    let size = (size.0 as usize, size.1 as usize);
    let gt = dir.join("gt");
    let mut truths = vec![];
    for e in std::fs::read_dir(&gt).map_err(|e| format!("{}: {e} (the ground-truth mattes go in gt\\NNNNN.png)", gt.display()))?.flatten() {
        let p = e.path();
        let Some(i) = p.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse::<usize>().ok()) else { continue };
        if !is_frame(&p) {
            continue;
        }
        if i >= frames.len() {
            return Err(format!("{}: frame {i} is past the clip's {} frames", p.display(), frames.len()));
        }
        let m = read_matte(&p)?;
        if (m.w, m.h) != size {
            return Err(format!("{}: {}×{}, the frames are {}×{}", p.display(), m.w, m.h, size.0, size.1));
        }
        truths.push((i, m));
    }
    truths.sort_by_key(|t| t.0);
    if truths.is_empty() {
        return Err(format!("{}: no ground-truth matte", gt.display()));
    }
    Ok(Clip { name, kind, fps, frames, truths, size })
}

/// Every clip folder under `data` (by name).
pub fn load_clips(data: &Path) -> Result<Vec<Clip>, String> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(data)
        .map_err(|e| format!("{}: {e} (make the clips first: docs/cutout-bench.md)", data.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    let clips: Vec<Clip> = dirs.iter().map(|d| load_clip(d)).collect::<Result<_, _>>()?;
    if clips.is_empty() {
        return Err(format!("{}: no clip folders (docs/cutout-bench.md)", data.display()));
    }
    Ok(clips)
}

/// A method in a headless session on one clip.
struct EngineSubject<'a> {
    s: Session,
    clip: &'a Clip,
    method: &'static str,
    comp: ItemId,
    layer: u64,
    effect: Option<u64>,
    acts: usize,
}

fn id_of(v: &Value, k: &str) -> Result<u64, String> {
    v.get(k).and_then(Value::as_u64).ok_or_else(|| format!("no `{k}` in {v}"))
}

impl<'a> EngineSubject<'a> {
    fn new(mut s: Session, clip: &'a Clip, method: &'static str) -> Result<EngineSubject<'a>, String> {
        let first = clip.frames.first().ok_or("no frames")?.display().to_string();
        let ex = |s: &mut Session, c: &str, p: Value| s.execute(c, p).map_err(|e| format!("{c}: {e}"));
        let imp = ex(&mut s, "file.import", json!({"paths": [first], "sequence": true, "frameRate": clip.fps}))?;
        let item = imp.get("items").and_then(|v| v.get(0)).and_then(Value::as_u64).ok_or_else(|| format!("the import made no item: {imp}"))?;
        let dur = clip.frames.len() as f64 / clip.fps;
        let c = ex(&mut s, "comp.new", json!({"name": clip.name, "width": clip.size.0, "height": clip.size.1, "frameRate": clip.fps, "duration": dur}))?;
        let comp = ItemId(id_of(&c, "comp")?);
        let l = ex(&mut s, "layer.addItem", json!({"comp": comp.0, "item": item}))?;
        let layer = id_of(&l, "layer")?;
        Ok(EngineSubject { s, clip, method, comp, layer, effect: None, acts: 0 })
    }

    fn exec(&mut self, c: &str, mut p: Value) -> Result<Value, String> {
        p["comp"] = json!(self.comp.0);
        p["layer"] = json!(self.layer);
        if let Some(u) = self.effect {
            p["effect"] = json!(u);
        }
        let r = self.s.execute(c, p).map_err(|e| format!("{c}: {e}"))?;
        if let Some(m) = r.get("mask").filter(|m| matches!(m["state"].as_str(), Some("failed" | "unavailable"))) {
            return Err(format!("{c}: {}", m["error"].as_str().unwrap_or("no mask")));
        }
        Ok(r)
    }

    /// The comp time of frame `i` (the middle of the frame).
    fn time(&self, i: usize) -> f64 {
        (i as f64 + 0.5) / self.clip.fps
    }

    fn set_param(&mut self, id: &str, v: Value) -> Result<(), String> {
        let uid = self.effect.ok_or("no effect yet")?;
        let prop = {
            let comp = self.s.project.comp(self.comp).ok_or("the comp is gone")?;
            let l = comp.layers.iter().find(|l| l.id.0 == self.layer).ok_or("the layer is gone")?;
            l.props.find_group(uid).and_then(|g| g.get(id)).map(|p| p.uid).ok_or_else(|| format!("no `{id}` on the effect"))?
        };
        self.s.execute("prop.set", json!({"layer": self.layer, "prop": prop, "value": v})).map(|_| ()).map_err(|e| e.to_string())
    }
}

impl Subject for EngineSubject<'_> {
    fn act(&mut self, gt: usize, c: &Click) -> Result<bool, String> {
        let (frame, truth) = self.clip.truths.get(gt).map(|(i, m)| (*i, m)).ok_or("no such ground-truth frame")?;
        let n = self.clip.frames.len();
        let t = self.time(frame);
        let first = self.acts == 0;
        self.acts += 1;
        match self.method {
            "autocutout" => {
                let r = if first {
                    self.exec("cutout.pick", json!({"time": t, "point": [c.x, c.y], "wait": true}))?
                } else {
                    self.exec("cutout.point", json!({"time": t, "x": c.x, "y": c.y, "positive": c.positive, "wait": true}))?
                };
                if first {
                    self.effect = Some(id_of(&r, "effect")?);
                }
                self.exec("cutout.propagate", json!({"wait": true}))?;
                Ok(true)
            }
            "objectmatte" => {
                // One point, then one box: Object Matte takes no more.
                let reach = |k: usize| k.min(600);
                let r = if first {
                    self.exec("objectMatte.apply", json!({"point": [c.x, c.y], "frame": frame, "before": reach(frame), "after": reach(n - 1 - frame)}))?
                } else {
                    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
                    for (i, on) in truth.on.iter().enumerate() {
                        if *on {
                            let (x, y) = (i % truth.w, i / truth.w);
                            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                        }
                    }
                    let inside = next_click(&vec![false; truth.on.len()], &truth.on, truth.w, truth.h).ok_or("an empty ground truth")?;
                    let b = [x0.saturating_sub(2) as f32, y0.saturating_sub(2) as f32, (x1 + 3) as f32, (y1 + 3) as f32];
                    self.exec(
                        "objectMatte.apply",
                        json!({"point": [inside.x, inside.y], "box": b, "frame": frame, "before": reach(frame), "after": reach(n - 1 - frame)}),
                    )?
                };
                self.effect = Some(id_of(&r, "effect")?);
                self.exec("objectMatte.propagate", json!({"wait": true}))?;
                Ok(first)
            }
            roto => {
                let version = match roto {
                    "roto2" => 1,
                    "roto3" => 2,
                    _ => 3,
                };
                let r = c.radius.clamp(2.0, 40.0) * 0.6;
                let kind = if c.positive { "fg" } else { "bg" };
                let out = self.exec("roto.stroke", json!({"kind": kind, "points": [[c.x, c.y], [c.x + 0.5, c.y]], "frame": frame, "radius": r}))?;
                if first {
                    self.effect = Some(id_of(&out, "effect")?);
                    self.set_param("version", json!(version))?;
                    self.exec("roto.span", json!({"start": 0, "end": n.saturating_sub(1)}))?;
                }
                self.exec("roto.propagate", json!({"wait": true}))?;
                Ok(true)
            }
        }
    }

    fn masks(&mut self) -> Result<Vec<Mask>, String> {
        let (w, h) = self.clip.size;
        let times: Vec<f64> = self.clip.truths.iter().map(|(i, _)| self.time(*i)).collect();
        times
            .into_iter()
            .map(|t| {
                let img = self.s.render(self.comp, Tick::from_seconds_f64(t), effectcraft_render::RenderOpts::default());
                if (img.width as usize, img.height as usize) != (w, h) {
                    return Err(format!("rendered {}×{}, the clip is {w}×{h}", img.width, img.height));
                }
                Ok(Mask { w, h, on: img.data.iter().map(|p| p[3] >= 0.5).collect() })
            })
            .collect()
    }
}

/// The trained model the app's Settings ▸ Roto Brush chose (`prefs`: the settings file's text).
pub fn chosen_roto_model(prefs: Option<&str>) -> String {
    prefs.map(effectcraft_engine::prefs::Prefs::from_json).unwrap_or_default().roto.model
}

/// Load `model` for session `s`, as the app does when it reads its settings:
/// a headless session never does, so Roto Brush 2.0 / 3.0 and Object Matte would otherwise run on
/// the classic engine and the bench would compare Remove Background with something the app doesn't run.
fn use_roto_model(s: &mut Session, model: &str) -> Result<(), String> {
    s.execute("roto.model.select", json!({"id": model, "wait": true})).map(|_| ()).map_err(|e| format!("Roto Brush's model {model}: {e}"))
}

fn run_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    let methods = parse_methods(args.opt("--methods")).map_err(Failure::Usage)?;
    let data = data_dir(args.opt("--data"), models_dir().as_deref())?;
    let clips = load_clips(&data)?;
    let roto_model = {
        let prefs = effectcraft_host::config_dir().and_then(|d| std::fs::read_to_string(d.join(effectcraft_engine::prefs::PREFS_FILE)).ok());
        chosen_roto_model(prefs.as_deref())
    };
    let mut rows = vec![];
    for clip in &clips {
        let truths: Vec<Mask> = clip.truths.iter().map(|(_, m)| m.clone()).collect();
        for m in &methods {
            if !json_out {
                say!("{} ({}, {} frames, {} ground truth): {m}…", clip.name, clip.kind, clip.frames.len(), truths.len());
            }
            let mut s = super::session(args)?;
            use_roto_model(&mut s, &roto_model)?;
            let mut subject = EngineSubject::new(s, clip, m)?;
            let run = policy::run(&mut subject, &truths, metrics::TARGET, metrics::MAX_ACTIONS);
            if let (Some(why), false) = (&run.stopped, json_out) {
                say!("  stopped: {why}");
            }
            rows.push(report::Row { clip: clip.name.clone(), kind: clip.kind.clone(), method: m, run });
        }
    }
    let out = PathBuf::from(args.opt("--out").unwrap_or("."));
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let (jp, mp) = (out.join("cutout-bench.json"), out.join("cutout-bench.md"));
    let mut report_json = report::json(&rows, &data.display().to_string());
    report_json["rotoModel"] = json!(roto_model);
    let text = serde_json::to_string_pretty(&report_json).unwrap_or_default();
    std::fs::write(&jp, text).map_err(|e| format!("{}: {e}", jp.display()))?;
    let md = format!("{}\nRoto Brush 2.0 / 3.0 and Object Matte ran on the model Settings chose: `{roto_model}`.\n", report::markdown(&rows));
    std::fs::write(&mp, &md).map_err(|e| format!("{}: {e}", mp.display()))?;
    if json_out {
        say!("{}", json!({"json": jp, "markdown": mp}));
    } else {
        say!("{md}");
    }
    Ok(())
}

pub fn run(args: &Args, json_out: bool) -> Result<(), Failure> {
    match args.pos.first().map(String::as_str) {
        Some("run") => run_cmd(args, json_out),
        _ => Err(Failure::Usage(USAGE.into())),
    }
}

#[cfg(test)]
mod tests;
