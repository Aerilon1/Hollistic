//! `inspect-layout` — each visible layer's comp-space bounding box at one or more times,
//! with warnings for boxes that run off the canvas and for text that overlaps text.
//!
//! ```text
//! effectcraft-cli inspect-layout --project P.ecproj [--comp C | --all-comps] (--time S | --times a,b | --every S)
//!     [--margin PX] [--off-canvas text|all|none] [--overlap text|all|none] [--json]
//! ```
//!
//! The boxes come from the scripting object model, so they are exactly what a script reads:
//! `layer.sourceRectAtTime(t)` carried through the layer's transform and its parents by
//! `layer.sourcePointToComp`. Exit status: 0 no warnings, 3 warnings, 1 error.

use std::io::Write;

use serde_json::{Value, json};

use crate::frames::{CompInfo, time_list};
use crate::{Args, Failure, backend, emit, reference, usage_err, write_line};

/// A layer's box in comp pixels, at one time.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LayerBox {
    pub index: u64,
    pub name: String,
    pub kind: String,
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

/// Which layers a check covers (`--off-canvas`, `--overlap`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Scope {
    Text,
    All,
    None,
}

/// A layout problem.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Warning {
    /// The box passes `edge` by `px` (past the margin, when there is one).
    OffCanvas {
        layer: LayerBox,
        edge: &'static str,
        px: f64,
    },
    Overlap {
        a: LayerBox,
        b: LayerBox,
    },
}

/// Pixels of slack before a box counts as past an edge or overlapping (rounding in the maths).
const TOLERANCE: f64 = 0.5;

/// Boxes outside the canvas (shrunk by `margin` on every side; `off_canvas`: text layers only, every
/// layer, or none) and, per `overlap`, pairs of boxes that cross: text layers only, or text and shape
/// layers (`All`), or none.
pub(crate) fn analyze(boxes: &[LayerBox], width: f64, height: f64, margin: f64, off_canvas: Scope, overlap: Scope) -> Vec<Warning> {
    let mut out = vec![];
    for l in boxes.iter().filter(|l| match off_canvas {
        Scope::None => false,
        Scope::Text => l.kind == "text",
        Scope::All => true,
    }) {
        let edges = [("left", margin - l.x0), ("right", l.x1 - (width - margin)), ("top", margin - l.y0), ("bottom", l.y1 - (height - margin))];
        for (edge, px) in edges {
            if px > TOLERANCE {
                out.push(Warning::OffCanvas { layer: l.clone(), edge, px });
            }
        }
    }
    let counts = |l: &LayerBox| match overlap {
        Scope::None => false,
        Scope::Text => l.kind == "text",
        Scope::All => l.kind == "text" || l.kind == "shape",
    };
    let cand: Vec<&LayerBox> = boxes.iter().filter(|l| counts(l)).collect();
    for (i, a) in cand.iter().enumerate() {
        for b in &cand[i + 1..] {
            let (w, h) = (a.x1.min(b.x1) - a.x0.max(b.x0), a.y1.min(b.y1) - a.y0.max(b.y0));
            if w > TOLERANCE && h > TOLERANCE {
                out.push(Warning::Overlap { a: (*a).clone(), b: (*b).clone() });
            }
        }
    }
    out
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn label(l: &LayerBox) -> String {
    format!("#{} \"{}\"", l.index, l.name)
}

fn box_json(l: &LayerBox) -> Value {
    json!({"index": l.index, "name": l.name, "type": l.kind, "x": round1(l.x0), "y": round1(l.y0), "width": round1(l.x1 - l.x0), "height": round1(l.y1 - l.y0)})
}

impl Warning {
    pub(crate) fn text(&self, comp: &str, time: f64) -> String {
        self.text_when(comp, &format!("{time:.3}s"))
    }
    /// The message with `when` as the time: `1.000s`, or a range `109.000-115.000s`.
    pub(crate) fn text_when(&self, comp: &str, when: &str) -> String {
        match self {
            Warning::OffCanvas { layer, edge, px } => {
                format!("off-canvas {edge}: {comp} @ {when} layer {} runs {px:.1} px past the {edge} edge", label(layer))
            }
            Warning::Overlap { a, b } => format!("overlap: {comp} @ {when} layers {} and {} overlap", label(a), label(b)),
        }
    }
    /// What makes two warnings "the same one" at different times.
    fn key(&self) -> String {
        match self {
            Warning::OffCanvas { layer, edge, .. } => format!("off-canvas|{edge}|{}|{}", layer.index, layer.name),
            Warning::Overlap { a, b } => format!("overlap|{}|{}|{}|{}", a.index, a.name, b.index, b.name),
        }
    }
    pub(crate) fn json(&self, comp: &str, time: f64) -> Value {
        match self {
            Warning::OffCanvas { layer, edge, px } => {
                json!({"kind": "off-canvas", "edge": edge, "px": round1(*px), "comp": comp, "time": time, "layer": box_json(layer), "message": self.text(comp, time)})
            }
            Warning::Overlap { a, b } => {
                json!({"kind": "overlap", "comp": comp, "time": time, "layers": [box_json(a), box_json(b)], "message": self.text(comp, time)})
            }
        }
    }
}

/// A warning found at one sampled time of a comp.
pub(crate) struct Found {
    pub comp: String,
    /// Which sample of the comp this is (0, 1, 2 …): consecutive samples are consecutive numbers.
    pub ord: usize,
    pub time: f64,
    pub warning: Warning,
}

/// One warning that held over consecutive samples.
pub(crate) struct Group {
    pub comp: String,
    pub first: f64,
    pub last: f64,
    pub count: usize,
    pub warning: Warning,
}

impl Group {
    pub(crate) fn text(&self) -> String {
        if self.count == 1 {
            self.warning.text(&self.comp, self.first)
        } else {
            self.warning.text_when(&self.comp, &format!("{:.3}-{:.3}s", self.first, self.last))
        }
    }
    pub(crate) fn json(&self) -> Value {
        let mut v = self.warning.json(&self.comp, self.first);
        v["firstTime"] = json!(self.first);
        v["lastTime"] = json!(self.last);
        v["count"] = json!(self.count);
        v["message"] = json!(self.text());
        if let Some(o) = v.as_object_mut() {
            o.remove("time");
        }
        v
    }
}

/// The same warning (kind, edge, layer) at consecutive samples of a comp becomes one group with its
/// first and last time. `found` is in sampling order.
pub(crate) fn group(found: &[Found]) -> Vec<Group> {
    let mut out: Vec<(String, usize, Group)> = vec![];
    for f in found {
        let key = format!("{}|{}", f.comp, f.warning.key());
        match out.iter_mut().rev().find(|(k, _, _)| *k == key) {
            Some((_, ord, g)) if f.ord == *ord + 1 || f.ord == *ord => {
                *ord = f.ord;
                g.last = f.time;
                g.count += 1;
            }
            _ => out.push((key, f.ord, Group { comp: f.comp.clone(), first: f.time, last: f.time, count: 1, warning: f.warning.clone() })),
        }
    }
    out.into_iter().map(|(_, _, g)| g).collect()
}

/// `--off-canvas` / `--overlap` as a [`Scope`].
pub(crate) fn scope(args: &Args, opt: &str, default: &str) -> Result<Scope, Failure> {
    match args.opt(opt).unwrap_or(default) {
        "text" => Ok(Scope::Text),
        "all" => Ok(Scope::All),
        "none" => Ok(Scope::None),
        other => usage_err(&format!("{opt}: text, all or none, not `{other}`")),
    }
}

/// The script that reads the boxes: for each `{id, times}` of `spec`, the visible layers at each
/// time as JSON text. Cameras, lights, nulls and adjustment layers have no pixels of their own and
/// are left out, as are layers that are off, outside their in and out points, fully transparent
/// or empty.
fn box_script(spec: &Value) -> String {
    format!(
        r#"(function (spec) {{
  var res = [];
  function find(id) {{
    var it = app.project.items;
    for (var i = 1; i <= it.length; i++) {{ if (it[i].id === id) return it[i]; }}
    return null;
  }}
  for (var s = 0; s < spec.length; s++) {{
    var comp = find(spec[s].id);
    if (!comp) continue;
    for (var k = 0; k < spec[s].times.length; k++) {{
      var t = spec[s].times[k];
      comp.time = t;
      var layers = [];
      for (var i = 1; i <= comp.numLayers; i++) {{
        var L = comp.layer(i);
        if (L instanceof CameraLayer || L instanceof LightLayer || L.nullLayer || L.adjustmentLayer) continue;
        if (!L.enabled || t < L.inPoint || t >= L.outPoint) continue;
        var op = 100;
        try {{ op = L.transform.opacity.valueAtTime(t, false); }} catch (e) {{}}
        if (!(op > 0)) continue;
        var r = L.sourceRectAtTime(t, false);
        if (!(r.width > 0 && r.height > 0)) continue;
        var pts = [[r.left, r.top], [r.left + r.width, r.top], [r.left, r.top + r.height], [r.left + r.width, r.top + r.height]];
        var x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
        for (var j = 0; j < 4; j++) {{
          var q = L.sourcePointToComp(pts[j]);
          x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]);
          y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]);
        }}
        var kind = (L instanceof TextLayer) ? "text" : ((L instanceof ShapeLayer) ? "shape" : "av");
        layers.push({{index: i, name: L.name, kind: kind, x0: x0, y0: y0, x1: x1, y1: y1}});
      }}
      res.push({{comp: spec[s].id, time: t, layers: layers}});
    }}
  }}
  return JSON.stringify(res);
}})({spec})"#
    )
}

/// One comp at one time, as the script read it.
pub(crate) struct Snapshot {
    /// Index into the comps given to [`read_boxes`].
    pub comp: usize,
    pub time: f64,
    pub boxes: Vec<LayerBox>,
}

/// Read the layer boxes of `spec` (`[{id, times}]`) through the script engine.
pub(crate) fn read_boxes(b: &mut effectcraft_automation::Backend, comps: &[(u64, CompInfo)], spec: &Value) -> Result<Vec<Snapshot>, Failure> {
    let r = b.exec("script.run", json!({"code": box_script(spec), "name": "inspect-layout"}))?;
    if let Some(e) = r.get("error").filter(|e| !e.is_null()) {
        return Err(Failure::Error(format!("reading the layers: {}", e["message"].as_str().unwrap_or("script error"))));
    }
    parse_boxes(&r["result"], comps)
}

fn parse_boxes(result: &Value, comps: &[(u64, CompInfo)]) -> Result<Vec<Snapshot>, Failure> {
    let text;
    let list = match result {
        Value::String(s) => {
            text = serde_json::from_str::<Value>(s).map_err(|e| Failure::Error(format!("the layout script returned bad JSON: {e}")))?;
            &text
        }
        other => other,
    };
    let bad = || Failure::Error("the layout script returned an unexpected result".to_string());
    let mut out = vec![];
    for entry in list.as_array().ok_or_else(bad)? {
        let id = entry["comp"].as_u64().ok_or_else(bad)?;
        let comp = comps.iter().position(|(c, _)| *c == id).ok_or_else(bad)?;
        let boxes = entry["layers"]
            .as_array()
            .ok_or_else(bad)?
            .iter()
            .filter_map(|l| {
                Some(LayerBox {
                    index: l["index"].as_u64()?,
                    name: l["name"].as_str()?.to_string(),
                    kind: l["kind"].as_str()?.to_string(),
                    x0: l["x0"].as_f64()?,
                    y0: l["y0"].as_f64()?,
                    x1: l["x1"].as_f64()?,
                    y1: l["y1"].as_f64()?,
                })
            })
            .collect();
        out.push(Snapshot { comp, time: entry["time"].as_f64().ok_or_else(bad)?, boxes });
    }
    Ok(out)
}

/// `--margin`: pixels the boxes must stay inside the canvas by (default 0).
pub(crate) fn margin(args: &Args) -> Result<f64, Failure> {
    let m = args.num("--margin").map_err(Failure::Usage)?.unwrap_or(0.0);
    if m.is_finite() && m >= 0.0 { Ok(m) } else { usage_err("--margin is a number of pixels, 0 or more") }
}

/// Flush stdout and leave with `code` (the output must not be lost to the exit).
pub(crate) fn exit_with(code: i32) -> ! {
    let _ = std::io::stdout().flush();
    std::process::exit(code)
}

pub(crate) fn run(args: &Args, json_out: bool) -> Result<(), Failure> {
    let overlap = scope(args, "--overlap", "text")?;
    let off_canvas = scope(args, "--off-canvas", "text")?;
    let margin = margin(args)?;
    let mut b = backend(args, true)?;
    let all = args.flag("--all-comps");
    if all && args.opt("--comp").is_some() {
        return usage_err("give --comp C or --all-comps, not both");
    }
    // The comps to read, each with the times that fall inside it.
    let mut comps: Vec<(u64, CompInfo)> = vec![];
    if all {
        let ids: Vec<u64> = b.session().map(|s| s.project.comps().map(|(id, _)| id.0).collect()).unwrap_or_default();
        for id in ids {
            comps.push((id, CompInfo::read(&mut b, Some(&json!(id)))?));
        }
        if comps.is_empty() {
            return Err(Failure::Error("the project has no comps".into()));
        }
    } else {
        let r = args.opt("--comp").and_then(reference);
        let info = CompInfo::read(&mut b, r.as_ref())?;
        let id = crate::tool(&mut b, "get_comp", json!({"comp": r}))?["id"].as_u64().unwrap_or(0);
        comps.push((id, info));
    }
    let mut spec = vec![];
    for (id, info) in &comps {
        let times = match time_list(args, info) {
            Ok(t) => t,
            // With every comp, a time past one comp's end only skips that comp; the others are still read.
            Err(Failure::Error(_)) if all => vec![],
            Err(e) => return Err(e),
        };
        let times: Vec<f64> = if all { times.into_iter().filter(|t| *t < info.duration).collect() } else { times };
        if !times.is_empty() {
            spec.push(json!({"id": id, "times": times}));
        }
    }
    if spec.is_empty() {
        return Err(Failure::Error("no comp has any of the times asked for".into()));
    }
    let snaps = read_boxes(&mut b, &comps, &json!(spec))?;
    let mut warnings: Vec<Found> = vec![];
    let mut entries = vec![];
    let mut ords = std::collections::HashMap::new();
    for snap in &snaps {
        let Some((_, info)) = comps.get(snap.comp) else {
            return Err(Failure::Error("the layout script returned an unexpected comp".into()));
        };
        let found = analyze(&snap.boxes, info.width as f64, info.height as f64, margin, off_canvas, overlap);
        let ord = ords.entry(snap.comp).or_insert(0);
        entries.push(json!({"comp": info.name, "time": snap.time, "width": info.width, "height": info.height, "layers": snap.boxes.iter().map(box_json).collect::<Vec<_>>()}));
        warnings.extend(found.into_iter().map(|warning| Found { comp: info.name.clone(), ord: *ord, time: snap.time, warning }));
        *ord += 1;
    }
    let groups = group(&warnings);
    if json_out {
        let list: Vec<Value> = warnings.iter().map(|f| f.warning.json(&f.comp, f.time)).collect();
        let grouped: Vec<Value> = groups.iter().map(Group::json).collect();
        emit(&json!({"snapshots": entries, "warnings": list, "warningCount": list.len(), "grouped": grouped, "groupedCount": grouped.len()}), true);
    } else {
        for snap in &snaps {
            let Some((_, info)) = comps.get(snap.comp) else {
                continue;
            };
            say!("{} {}x{} @ {:.3}s", info.name, info.width, info.height, snap.time);
            for l in &snap.boxes {
                say!("  {:<28} {:<5} x {:>8.1}..{:<8.1} y {:>8.1}..{:<8.1}", label(l), l.kind, l.x0, l.x1, l.y0, l.y1);
            }
        }
        for g in &groups {
            say!("WARN {}", g.text());
        }
        say!("{} warning{}", groups.len(), if groups.len() == 1 { "" } else { "s" });
    }
    if !warnings.is_empty() {
        exit_with(3);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lb(index: u64, kind: &str, x0: f64, y0: f64, x1: f64, y1: f64) -> LayerBox {
        LayerBox { index, name: format!("L{index}"), kind: kind.into(), x0, y0, x1, y1 }
    }

    #[test]
    fn a_box_past_an_edge_names_the_edge_and_the_distance() {
        let w = analyze(&[lb(1, "text", 100.0, 100.0, 2000.0, 200.0)], 1920.0, 1080.0, 0.0, Scope::Text, Scope::Text);
        assert_eq!(w.len(), 1);
        assert!(matches!(w.first(), Some(Warning::OffCanvas { edge: "right", px, .. }) if (*px - 80.0).abs() < 1e-9));
    }

    #[test]
    fn the_margin_shrinks_the_canvas() {
        let boxes = [lb(1, "av", 20.0, 20.0, 1900.0, 1060.0)];
        assert!(analyze(&boxes, 1920.0, 1080.0, 0.0, Scope::All, Scope::None).is_empty());
        let w = analyze(&boxes, 1920.0, 1080.0, 40.0, Scope::All, Scope::None);
        assert_eq!(w.len(), 4, "all four edges are inside the 40 px margin: {w:?}");
    }

    #[test]
    fn overlap_is_for_text_unless_all_and_touching_is_not_overlap() {
        let boxes = [
            lb(1, "text", 0.0, 0.0, 100.0, 50.0),
            lb(2, "text", 90.0, 40.0, 200.0, 90.0),
            lb(3, "shape", 0.0, 0.0, 100.0, 50.0),
            lb(4, "text", 200.0, 0.0, 300.0, 50.0),
        ];
        let text = analyze(&boxes, 1920.0, 1080.0, 0.0, Scope::Text, Scope::Text);
        assert_eq!(text.len(), 1, "{text:?}");
        assert_eq!(analyze(&boxes, 1920.0, 1080.0, 0.0, Scope::Text, Scope::All).len(), 3, "the shape crosses texts 1 and 2");
        assert!(analyze(&boxes, 1920.0, 1080.0, 0.0, Scope::Text, Scope::None).is_empty());
    }

    #[test]
    fn off_canvas_scope_picks_the_layers() {
        let boxes = [lb(1, "text", 0.0, 0.0, 2000.0, 50.0), lb(2, "shape", 0.0, 0.0, 2000.0, 50.0), lb(3, "av", 0.0, 0.0, 2000.0, 50.0)];
        let n = |s| analyze(&boxes, 1920.0, 1080.0, 0.0, s, Scope::None).len();
        assert_eq!((n(Scope::Text), n(Scope::All), n(Scope::None)), (1, 3, 0));
    }

    #[test]
    fn consecutive_samples_group_and_a_gap_splits() {
        let w = Warning::OffCanvas { layer: lb(1, "text", 0.0, 0.0, 2000.0, 50.0), edge: "right", px: 80.0 };
        let f = |ord: usize| Found { comp: "C".into(), ord, time: ord as f64, warning: w.clone() };
        let g = group(&[f(0), f(1), f(2), f(5), f(6)]);
        assert_eq!(g.len(), 2);
        assert_eq!(g.first().map(|x| (x.first, x.last, x.count)), Some((0.0, 2.0, 3)));
        assert_eq!(g.get(1).map(|x| (x.first, x.last)), Some((5.0, 6.0)));
    }
}
