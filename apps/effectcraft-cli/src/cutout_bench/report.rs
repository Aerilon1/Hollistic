//! The bench's Markdown table and JSON report, and the plan's acceptance rule:
//! on every clip Remove Background beats Roto Brush 2.0 / 3.0 on J&F at equal clicks (the curve's area
//! over 1-20 actions) and on time to finish (seconds to J&F ≥ 0.95; finishing beats not
//! finishing), and it beats Object Matte on J&F at equal clicks on at least three of four clips.

use serde_json::{Value, json};

use super::metrics::{self, TARGET};
use super::policy::Run;

/// Report format version.
pub const REPORT_VERSION: u32 = 1;

/// The table's header (stable: scripts read it).
pub const HEADER: &str = "| clip | kind | method | J&F@1 | J&F@3 | J&F@5 | J&F@20 | J&F (area) | actions to 0.95 | seconds | seconds to 0.95 |\n|---|---|---|---|---|---|---|---|---|---|---|";

/// One row: a method's run on a clip.
#[derive(Clone, Debug)]
pub struct Row {
    pub clip: String,
    pub kind: String,
    pub method: &'static str,
    pub run: Run,
}

fn f3(v: f64) -> String {
    format!("{v:.3}")
}

/// The Markdown table.
pub fn table(rows: &[Row]) -> String {
    let mut s = String::from(HEADER);
    for r in rows {
        let c = &r.run.curve;
        let to = metrics::actions_to(c, TARGET).map_or("—".into(), |k| k.to_string());
        let secs_to = r.run.seconds_to(TARGET).map_or("—".into(), |v| format!("{v:.1}"));
        s.push_str(&format!(
            "\n| {} | {} | {} | {} | {} | {} | {} | {} | {to} | {:.1} | {secs_to} |",
            r.clip,
            r.kind,
            r.method,
            f3(metrics::jf_at(c, 1)),
            f3(metrics::jf_at(c, 3)),
            f3(metrics::jf_at(c, 5)),
            f3(metrics::jf_at(c, metrics::MAX_ACTIONS)),
            f3(metrics::area(c)),
            r.run.total_seconds()
        ));
    }
    s
}

/// Whether run `a` finishes faster than `b` (finishing beats not finishing; neither: no).
fn faster(a: &Run, b: &Run) -> bool {
    match (a.seconds_to(TARGET), b.seconds_to(TARGET)) {
        (Some(x), Some(y)) => x < y,
        (Some(_), None) => true,
        _ => false,
    }
}

/// The acceptance lines (see the module docs); `None` when a method the rule needs wasn't run or
/// failed on a clip (a baseline that crashed is no baseline Remove Background beat).
pub fn acceptance(rows: &[Row]) -> Option<(bool, Vec<String>)> {
    let mut clips: Vec<&str> = rows.iter().map(|r| r.clip.as_str()).collect();
    clips.dedup();
    let get = |clip: &str, m: &str| rows.iter().find(|r| r.clip == clip && r.method == m).map(|r| &r.run).filter(|r| !r.failed);
    let mut lines = vec![];
    let (mut ok, mut beats_om) = (true, 0usize);
    for clip in &clips {
        let a = get(clip, "autocutout")?;
        for roto in ["roto2", "roto3"] {
            let r = get(clip, roto)?;
            let (q, t) = (metrics::area(&a.curve) > metrics::area(&r.curve), faster(a, r));
            ok &= q && t;
            lines.push(format!(
                "{clip}: autocutout vs {roto}: J&F at equal clicks {}, time to finish {}",
                if q { "better" } else { "NOT better" },
                if t { "faster" } else { "NOT faster" }
            ));
        }
        let o = get(clip, "objectmatte")?;
        let q = metrics::area(&a.curve) > metrics::area(&o.curve);
        beats_om += usize::from(q);
        lines.push(format!("{clip}: autocutout vs objectmatte: J&F at equal clicks {}", if q { "better" } else { "NOT better" }));
    }
    let need = clips.len().min(3);
    ok &= beats_om >= need;
    lines.push(format!("objectmatte beaten on {beats_om} of {} clips (needs {need})", clips.len()));
    Some((ok, lines))
}

/// The JSON report.
pub fn json(rows: &[Row], data: &str) -> Value {
    json!({
        "version": REPORT_VERSION,
        "data": data,
        "target": TARGET,
        "rows": rows.iter().map(|r| json!({
            "clip": r.clip, "kind": r.kind, "method": r.method,
            "curve": r.run.curve, "j": r.run.j, "f": r.run.f,
            "seconds": r.run.seconds, "secondsTo": r.run.seconds_to(TARGET),
            "actionsTo": metrics::actions_to(&r.run.curve, TARGET), "area": metrics::area(&r.run.curve),
            "stopped": r.run.stopped,
        })).collect::<Vec<_>>(),
        "acceptance": acceptance(rows).map(|(ok, lines)| json!({"passed": ok, "lines": lines})),
    })
}

/// The Markdown report: the table, then the acceptance lines.
pub fn markdown(rows: &[Row]) -> String {
    let mut s = table(rows);
    s.push_str("\n\n");
    match acceptance(rows) {
        Some((ok, lines)) => {
            s.push_str(if ok { "**Acceptance: passed**\n" } else { "**Acceptance: not met**\n" });
            for l in lines {
                s.push_str(&format!("\n- {l}"));
            }
        }
        None => s.push_str("Acceptance: not judged (run autocutout, roto2, roto3 and objectmatte on every clip, without a failure)"),
    }
    s.push('\n');
    s
}
