//! `retime-bench sweep --grid GRID.json [--set synthetic] [--split train]
//! [--objective OBJ] [--max N] [--out DIR]`: the bench's `*-tuned` rows run once per
//! trial, each trial a set of `effectcraft_flow::Tuning` fields over the app's defaults, scored by
//! a weighted sum of the metrics' changes against the defaults; every trial and the best go in
//! the report.
//!
//! The grid file:
//!
//! ```json
//! {"methods": ["cel-synth-tuned"],
//!  "params": {"holdRule": ["confidence", "disagreement"], "holdBelow": [0, 0.1, 0.2, 0.35]},
//!  "random": {"trials": 6, "seed": 1}}
//! ```
//!
//! - `params`: each `Tuning` field (camelCase) and its values; the trials are every combination
//!   (the last field varies fastest), or with `random` that many distinct combinations drawn
//!   with the fixed seed (SplitMix64; in grid order). Trial 0 is always the defaults (`{}`).
//! - The objective `metric=weight,…` (default [`DEFAULT_OBJECTIVE`]): a metric is a report key
//!   (`psnr`, `lineGhosts`, `palette`, `epe`, `occF1Pooled`, …) of the first method that has it,
//!   or `method.metric`. A trial scores `Σ weight · (mean − base) / range` (`base`: trial 0's
//!   mean, `range`: the metric's max − min over the sweep's trials, a metric that never moves
//!   counts 0), so the defaults score 0, each term is at most its weight and a higher score is
//!   better. Trials whose tuning equals one before them (the defaults among them) are skipped.

use serde_json::{Map, Value, json};

use super::methods::{self, Ctx, Method};
use super::sets::Set;
use super::{Plan, SplitSel, bench};

/// The objective when `--objective` is absent: PSNR up, ghost pixels and palette error down.
pub const DEFAULT_OBJECTIVE: &str = "psnr=1,lineGhosts=-1,palette=-1";

/// A grid file, parsed.
#[derive(Clone, Debug)]
pub struct Grid {
    pub methods: Vec<&'static Method>,
    pub params: Vec<(String, Vec<Value>)>,
    /// `(trials, seed)` of a random search.
    pub random: Option<(usize, u64)>,
}

/// Parse a grid file (module docs).
pub fn parse_grid(text: &str) -> Result<Grid, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("grid: {e}"))?;
    let names: Vec<&str> = match v.get("methods") {
        Some(Value::Array(a)) => a.iter().map(|m| m.as_str().ok_or("grid: methods are names")).collect::<Result<_, _>>()?,
        None => vec!["cel-synth-tuned"],
        Some(_) => return Err("grid: methods is a list of names".into()),
    };
    let methods = names.into_iter().map(|n| methods::find(n).ok_or_else(|| format!("grid: unknown method {n}"))).collect::<Result<Vec<_>, _>>()?;
    let mut params = vec![];
    if let Some(p) = v.get("params") {
        let p = p.as_object().ok_or("grid: params is an object of value lists")?;
        for (k, vals) in p {
            let vals = vals.as_array().filter(|a| !a.is_empty()).ok_or_else(|| format!("grid: {k} needs a non-empty list of values"))?;
            params.push((k.clone(), vals.clone()));
        }
    }
    let random = match v.get("random") {
        None | Some(Value::Null) => None,
        Some(r) => {
            let trials = r.get("trials").and_then(Value::as_u64).filter(|n| *n > 0).ok_or("grid: random.trials is a positive number")?;
            Some((usize::try_from(trials).unwrap_or(usize::MAX), r.get("seed").and_then(Value::as_u64).unwrap_or(0)))
        }
    };
    // Every value must make a valid Tuning on its own (the error names the field).
    for (k, vals) in &params {
        for x in vals {
            let mut one = Map::new();
            one.insert(k.clone(), x.clone());
            effectcraft_flow::Tuning::DEFAULT.with(&Value::Object(one))?;
        }
    }
    Ok(Grid { methods, params, random })
}

/// SplitMix64.
fn next(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The trials' patches after the defaults' `{}`: every combination, or a seeded sample of them.
pub fn trials(grid: &Grid) -> Vec<Map<String, Value>> {
    let total = grid.params.iter().map(|(_, v)| v.len()).try_fold(1usize, usize::checked_mul).unwrap_or(usize::MAX);
    let combo = |mut i: usize| {
        let mut m = Map::new();
        for (k, vals) in grid.params.iter().rev() {
            let n = vals.len().max(1);
            if let Some(x) = vals.get(i % n) {
                m.insert(k.clone(), x.clone());
            }
            i /= n;
        }
        // Field order as the grid names them.
        let mut ordered = Map::new();
        for (k, _) in &grid.params {
            if let Some(x) = m.remove(k) {
                ordered.insert(k.clone(), x);
            }
        }
        ordered
    };
    let picks: Vec<usize> = match grid.random {
        Some((n, seed)) if n < total => {
            let mut s = seed;
            let mut chosen = std::collections::BTreeSet::new();
            // Distinct draws (a bounded number of tries; the grid is small in practice).
            let mut tries = 0usize;
            while chosen.len() < n && tries < n.saturating_mul(64).max(1024) {
                chosen.insert((next(&mut s) % total as u64) as usize);
                tries += 1;
            }
            chosen.into_iter().collect()
        }
        _ if grid.params.is_empty() => vec![],
        _ => (0..total.min(100_000)).collect(),
    };
    picks.into_iter().map(combo).collect()
}

/// An objective: `(method or None, metric, weight)` terms.
#[derive(Clone, Debug, PartialEq)]
pub struct Objective(pub Vec<(Option<String>, String, f64)>);

/// Parse `metric=weight,…` (`method.metric` names one method's metric).
pub fn parse_objective(s: &str) -> Result<Objective, String> {
    let terms = s
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| {
            let (name, w) = t.split_once('=').ok_or_else(|| format!("--objective: {t} is not metric=weight"))?;
            let w: f64 = w.trim().parse().map_err(|_| format!("--objective: weight of {name} is not a number"))?;
            if !w.is_finite() {
                return Err(format!("--objective: weight of {name} is not a number"));
            }
            let name = name.trim();
            Ok(match name.rsplit_once('.') {
                Some((m, k)) if methods::find(m).is_some() => (Some(m.to_string()), k.to_string(), w),
                _ => (None, name.to_string(), w),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    if terms.is_empty() {
        return Err("--objective: no terms".into());
    }
    Ok(Objective(terms))
}

/// The mean of `metric` in a report's method summaries (`method`: that one, else the first
/// that has it), over the run's items.
fn mean_of(r: &Value, method: Option<&str>, metric: &str) -> Option<f64> {
    r["methods"].as_array()?.iter().filter(|m| method.is_none_or(|n| m["name"] == n)).find_map(|m| m["splits"]["all"][metric]["mean"].as_f64())
}

/// The objective's metric means of a report, in its term order (an error names a missing one).
fn terms(obj: &Objective, r: &Value) -> Result<Vec<f64>, String> {
    obj.0
        .iter()
        .map(|(m, k, _)| {
            mean_of(r, m.as_deref(), k).ok_or_else(|| {
                format!("objective: no {} in a trial (a skipped row, or another kind of row)", m.as_ref().map_or(k.clone(), |m| format!("{m}.{k}")))
            })
        })
        .collect()
}

/// The scores of trials whose objective metrics are `rows` (`rows[0]`: the defaults).
pub fn scores(obj: &Objective, rows: &[Vec<f64>]) -> Vec<f64> {
    let Some(base) = rows.first() else { return vec![] };
    let range: Vec<f64> = (0..obj.0.len())
        .map(|k| {
            let (lo, hi) = rows.iter().filter_map(|r| r.get(k)).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| (lo.min(*x), hi.max(*x)));
            hi - lo
        })
        .collect();
    rows.iter()
        .map(|r| {
            obj.0
                .iter()
                .enumerate()
                .map(|(k, (_, _, w))| match (r.get(k), base.get(k), range.get(k)) {
                    (Some(x), Some(b), Some(d)) if *d > 0.0 && d.is_finite() => w * (x - b) / d,
                    _ => 0.0,
                })
                .sum()
        })
        .collect()
}

/// Every metric mean of a report's methods: `{method: {metric: mean}}`.
fn means(r: &Value) -> Value {
    let mut out = Map::new();
    for m in r["methods"].as_array().into_iter().flatten() {
        let mut row = Map::new();
        if let Some(o) = m["splits"]["all"].as_object() {
            for (k, v) in o {
                if let Some(x) = v["mean"].as_f64() {
                    row.insert(k.clone(), json!(x));
                }
            }
        }
        if let Some(s) = m["skip"].as_str() {
            row.insert("skip".into(), json!(s));
        }
        out.insert(m["name"].as_str().unwrap_or("?").to_string(), Value::Object(row));
    }
    Value::Object(out)
}

/// Run the sweep: the report as JSON (without date and machine).
pub fn sweep(set: &Set, grid: &Grid, obj: &Objective, split: SplitSel, max: Option<usize>, ctx: &Ctx, mut progress: impl FnMut(&str)) -> Result<Value, String> {
    // The defaults first, then each trial whose tuning is new.
    let mut patches: Vec<(Map<String, Value>, effectcraft_flow::Tuning)> = vec![(Map::new(), effectcraft_flow::Tuning::DEFAULT)];
    for p in trials(grid) {
        let t = effectcraft_flow::Tuning::DEFAULT.with(&Value::Object(p.clone()))?;
        if !patches.iter().any(|(_, u)| *u == t) {
            patches.push((p, t));
        }
    }
    let ctx = Ctx { cache_fields: true, ..ctx.clone() };
    methods::clear_tuned_fields();
    let mut rows = vec![];
    let mut metric_rows = vec![];
    for (i, (p, tuning)) in patches.iter().enumerate() {
        let tuning = *tuning;
        progress(&format!("trial {i}/{}: {}", patches.len() - 1, Value::Object(p.clone())));
        let plan = Plan { set, methods: grid.methods.clone(), split, max, sizes: vec![], ctx: Ctx { tuning, ..ctx.clone() } };
        let r = bench(&plan, |_| {});
        let r = match r {
            Ok(r) => r,
            Err(e) => {
                methods::clear_tuned_fields();
                return Err(e);
            }
        };
        match terms(obj, &r) {
            Ok(t) => metric_rows.push(t),
            Err(e) => {
                methods::clear_tuned_fields();
                return Err(e);
            }
        }
        rows.push(json!({"trial": i, "params": p, "tuning": tuning, "means": means(&r), "items": r["items"].as_array().map_or(0, Vec::len)}));
    }
    methods::clear_tuned_fields();
    for (row, s) in rows.iter_mut().zip(scores(obj, &metric_rows)) {
        row["score"] = json!(s);
    }
    // The best: the highest score, the earlier trial on a tie.
    let best = rows.iter().fold(None::<&Value>, |b, r| match b {
        Some(x) if x["score"].as_f64().unwrap_or(f64::NEG_INFINITY) >= r["score"].as_f64().unwrap_or(f64::NEG_INFINITY) => Some(x),
        _ => Some(r),
    });
    Ok(json!({
        "tool": "effectcraft-cli retime-bench sweep",
        "set": set.name,
        "split": match split { SplitSel::One(s) => s.name(), SplitSel::All => "all" },
        "objective": obj.0.iter().map(|(m, k, w)| json!({"method": m, "metric": k, "weight": w})).collect::<Vec<_>>(),
        "methods": grid.methods.iter().map(|m| m.name).collect::<Vec<_>>(),
        "params": grid.params.iter().map(|(k, v)| json!([k, v])).collect::<Vec<_>>(),
        "random": grid.random.map(|(n, s)| json!({"trials": n, "seed": s})),
        "trials": rows,
        "best": best.cloned(),
    }))
}

/// The Markdown table of a sweep: one row per trial (its patch, the objective's metrics, the
/// score), the best marked.
pub fn markdown(r: &Value) -> String {
    let terms: Vec<(Option<String>, String)> = r["objective"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| (t["method"].as_str().map(str::to_string), t["metric"].as_str().unwrap_or("?").to_string()))
        .collect();
    let best = r["best"]["trial"].as_u64();
    let mut s = format!(
        "# retime-bench sweep: {} ({} split; {})\n\n| trial | params |",
        r["set"].as_str().unwrap_or("?"),
        r["split"].as_str().unwrap_or("?"),
        r["methods"].as_array().into_iter().flatten().filter_map(Value::as_str).collect::<Vec<_>>().join(", ")
    );
    for (m, k) in &terms {
        s.push_str(&format!(" {} |", m.as_ref().map_or(k.clone(), |m| format!("{m}.{k}"))));
    }
    s.push_str(" score |\n|---:|---|");
    for _ in 0..=terms.len() {
        s.push_str("---:|");
    }
    s.push('\n');
    for t in r["trials"].as_array().into_iter().flatten() {
        let p = t["params"]
            .as_object()
            .filter(|p| !p.is_empty())
            .map_or("defaults".to_string(), |p| p.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
        let mark = if t["trial"].as_u64() == best { " **best**" } else { "" };
        s.push_str(&format!("| {}{mark} | {p} |", t["trial"]));
        for (m, k) in &terms {
            let v = t["means"]
                .as_object()
                .into_iter()
                .flat_map(|o| o.iter())
                .filter(|(n, _)| m.as_ref().is_none_or(|m| *n == m))
                .find_map(|(_, row)| row[k.as_str()].as_f64());
            s.push_str(&v.map_or(" – |".to_string(), |x| format!(" {x:.4} |")));
        }
        s.push_str(&format!(" {:+.5} |\n", t["score"].as_f64().unwrap_or(f64::NAN)));
    }
    s
}
