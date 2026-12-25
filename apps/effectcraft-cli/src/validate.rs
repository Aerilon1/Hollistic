//! `validate` — check a project before a long render.
//!
//! ```text
//! effectcraft-cli validate --project P.ecproj [--bounds] [--margin PX] [--off-canvas text|all|none] [--json]
//! ```
//!
//! Errors (exit 4): footage whose file is missing, layers whose source item is gone (or is not
//! what the layer needs, e.g. a precomp layer pointing at a footage item), expressions that fail
//! to compile or evaluate at the start of their comp. Warnings (exit 3): with `--bounds`, layers
//! past the comp's edge (or `--margin` from it) at each comp's start, middle and end. Exit 0 when
//! clean, 1 when the check itself could not run.

use effectcraft_engine::project::{ItemKind, LayerSource};
use serde_json::{Value, json};

use crate::frames::CompInfo;
use crate::layout::{self, Found, Scope};
use crate::{Args, Failure, backend, emit, usage_err, write_line};

/// A problem that makes a render fail or come out wrong.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Problem {
    pub kind: &'static str,
    pub message: String,
    pub detail: Value,
}

impl Problem {
    fn json(&self) -> Value {
        json!({"kind": self.kind, "message": self.message, "detail": self.detail})
    }
}

/// Footage the files of which are gone.
fn missing_footage(b: &mut effectcraft_automation::Backend) -> Result<Vec<Problem>, Failure> {
    let r = b.exec("footage.missing", json!({}))?;
    Ok(r["missing"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|m| Problem {
            kind: "missing-footage",
            message: format!("missing footage \"{}\": {}", m["name"].as_str().unwrap_or(""), m["path"].as_str().unwrap_or("")),
            detail: m.clone(),
        })
        .collect())
}

/// Layers whose source item does not exist or is of the wrong kind.
fn broken_sources(s: &effectcraft_engine::Session) -> Vec<Problem> {
    let mut out = vec![];
    for (cid, comp) in s.project.comps() {
        let comp_name = s.project.item(*cid).map(|i| i.name.clone()).unwrap_or_default();
        for (i, l) in comp.layers.iter().enumerate() {
            let Some(item) = l.source.item() else { continue };
            let found = s.project.item(item).map(|it| &it.kind);
            let ok = match (&l.source, found) {
                (_, None) => false,
                (LayerSource::Comp { .. }, Some(k)) => matches!(k, ItemKind::Comp(_)),
                (LayerSource::Solid { .. }, Some(k)) => matches!(k, ItemKind::Solid(_)),
                (_, Some(k)) => matches!(k, ItemKind::Footage(_)),
            };
            if !ok {
                let why = if found.is_none() { "an item that is not in the project" } else { "an item of the wrong kind" };
                out.push(Problem {
                    kind: "broken-reference",
                    message: format!("comp \"{comp_name}\" layer {} \"{}\" ({}) points at {why} (item {})", i + 1, l.name, l.source.type_name(), item.0),
                    detail: json!({"comp": cid.0, "compName": comp_name, "layer": l.id.0, "index": i + 1, "item": item.0}),
                });
            }
        }
    }
    out
}

/// Expressions that fail at comp time 0, as the expression error bar lists them.
fn expression_errors(b: &mut effectcraft_automation::Backend, comps: &[(u64, String)]) -> Result<Vec<Problem>, Failure> {
    let mut out = vec![];
    for (id, name) in comps {
        let r = b.exec("expr.errors", json!({"comp": id, "time": 0.0}))?;
        for e in r["errors"].as_array().into_iter().flatten() {
            let what = if e["disabled"].as_bool() == Some(true) { "does not compile" } else { "fails" };
            out.push(Problem {
                kind: "expression",
                message: format!(
                    "expression {what}: comp \"{name}\" layer {} \"{}\" {}: {}",
                    e["layerIndex"],
                    e["layerName"].as_str().unwrap_or(""),
                    e["name"].as_str().unwrap_or(""),
                    e["message"].as_str().unwrap_or("")
                ),
                detail: e.clone(),
            });
        }
    }
    Ok(out)
}

/// Off-canvas boxes at each comp's start, middle and last frame.
fn bounds(b: &mut effectcraft_automation::Backend, comps: &[(u64, CompInfo)], margin: f64, off_canvas: Scope) -> Result<Vec<Found>, Failure> {
    let spec: Vec<Value> = comps
        .iter()
        .filter(|(_, c)| c.duration > 0.0)
        .map(|(id, c)| {
            let last = (c.duration - 1.0 / c.fps).max(0.0);
            json!({"id": id, "times": [0.0, c.duration / 2.0, last]})
        })
        .collect();
    if spec.is_empty() {
        return Ok(vec![]);
    }
    let mut out = vec![];
    let mut ords = std::collections::HashMap::new();
    for snap in layout::read_boxes(b, comps, &json!(spec))? {
        let Some((_, info)) = comps.get(snap.comp) else {
            return Err(Failure::Error("the layout script returned an unexpected comp".into()));
        };
        let ord = ords.entry(snap.comp).or_insert(0usize);
        for warning in layout::analyze(&snap.boxes, info.width as f64, info.height as f64, margin, off_canvas, Scope::None) {
            out.push(Found { comp: info.name.clone(), ord: *ord, time: snap.time, warning });
        }
        *ord += 1;
    }
    Ok(out)
}

pub(crate) fn run(args: &Args, json_out: bool) -> Result<(), Failure> {
    if args.project.is_none() {
        return usage_err("validate needs --project F.ecproj");
    }
    let margin = layout::margin(args)?;
    let off_canvas = layout::scope(args, "--off-canvas", "text")?;
    let mut b = backend(args, false)?;
    let comps: Vec<(u64, String)> = b
        .session()
        .map(|s| s.project.comps().map(|(id, _)| (id.0, s.project.item(*id).map(|i| i.name.clone()).unwrap_or_default())).collect())
        .unwrap_or_default();
    let mut errors = missing_footage(&mut b)?;
    if let Some(s) = b.session() {
        errors.extend(broken_sources(s));
    }
    errors.extend(expression_errors(&mut b, &comps)?);
    let mut warnings = vec![];
    if args.flag("--bounds") {
        let mut infos = vec![];
        for (id, _) in &comps {
            infos.push((*id, CompInfo::read(&mut b, Some(&json!(id)))?));
        }
        warnings = bounds(&mut b, &infos, margin, off_canvas)?;
    }
    let groups = layout::group(&warnings);
    if json_out {
        let w: Vec<Value> = warnings.iter().map(|f| f.warning.json(&f.comp, f.time)).collect();
        let grouped: Vec<Value> = groups.iter().map(layout::Group::json).collect();
        let e: Vec<Value> = errors.iter().map(Problem::json).collect();
        emit(
            &json!({"ok": errors.is_empty() && w.is_empty(), "errors": e, "warnings": w, "grouped": grouped, "errorCount": e.len(), "warningCount": w.len()}),
            true,
        );
    } else {
        for e in &errors {
            say!("ERROR {}", e.message);
        }
        for g in &groups {
            say!("WARN {}", g.text());
        }
        say!("{} error{}, {} warning{}", errors.len(), if errors.len() == 1 { "" } else { "s" }, groups.len(), if groups.len() == 1 { "" } else { "s" });
    }
    if !errors.is_empty() {
        layout::exit_with(4);
    }
    if !warnings.is_empty() {
        layout::exit_with(3);
    }
    Ok(())
}
