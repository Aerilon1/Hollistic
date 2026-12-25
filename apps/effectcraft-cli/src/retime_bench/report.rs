//! The bench report: JSON (every metric per item and method; mean and median per
//! split; the metric versions; the machine), a Markdown table, and `--compare` deltas.
//!
//! Timing fields all start with `ms` (`ms`, `msMedian`, `msAt`): [`strip_timing`] removes them
//! (and the date and machine), and what is left is identical between two runs on the same input.

use serde_json::{Map, Value, json};

use super::methods::Kind;

/// Metrics of interp rows and flow rows, in table order: (JSON key, column title, decimals).
pub const INTERP_COLUMNS: &[(&str, &str, usize)] = &[
    ("psnr", "PSNR dB", 2),
    ("ssim", "SSIM", 4),
    ("flicker", "flicker", 3),
    ("palette", "palette %", 2),
    ("lineChamfer", "line Chamfer px", 3),
    ("lineGhosts", "ghost px", 0),
    // Rows that measure the warp score of their field.
    ("warp", "warp", 3),
];
pub const FLOW_COLUMNS: &[(&str, &str, usize)] = &[
    ("epe", "EPE px", 3),
    ("bad3", "> 3 px %", 2),
    ("occF1", "occ F1", 3),
    // The F1 of the counts summed over the items (one value per split).
    ("occF1Pooled", "occ F1 pooled", 3),
    // The F1's precision and recall.
    ("occP", "occ P", 3),
    ("occR", "occ R", 3),
    // Rows with segment matching.
    ("matchAcc", "match %", 2),
    ("matchRecall", "match recall %", 2),
];

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// Mean and median of every metric of `method` over `items` (JSON item rows), per split and
/// over all of them; `msMedian` is the median time per item.
pub fn summarize(method: &str, kind: Kind, items: &[Value]) -> Value {
    let cols = if kind == Kind::Interp { INTERP_COLUMNS } else { FLOW_COLUMNS };
    let mut splits = Map::new();
    let mut names: Vec<String> = items.iter().filter_map(|i| i["split"].as_str().map(str::to_string)).collect();
    names.sort();
    names.dedup();
    names.push("all".into());
    let mut ms = vec![];
    let (mut ran, mut skipped, mut skip) = (0usize, 0usize, None::<String>);
    for it in items {
        let r = &it["results"][method];
        if let Some(s) = r.get("skip").and_then(Value::as_str) {
            skipped += 1;
            skip.get_or_insert_with(|| s.to_string());
        } else if r.is_object() {
            ran += 1;
            if let Some(m) = r["ms"].as_f64() {
                ms.push(m);
            }
        }
    }
    for split in &names {
        let mut row = Map::new();
        for (key, _, _) in cols {
            let mut v: Vec<f64> =
                items.iter().filter(|i| split == "all" || i["split"].as_str() == Some(split)).filter_map(|i| i["results"][method][*key].as_f64()).collect();
            if v.is_empty() {
                continue;
            }
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            row.insert((*key).into(), json!({"mean": mean, "median": median(&mut v), "n": v.len()}));
        }
        // The pooled occlusion F1 (`metrics::pooled_f1`): the items' counts summed.
        let counts: Vec<(u64, u64, u64)> = items
            .iter()
            .filter(|i| split == "all" || i["split"].as_str() == Some(split))
            .filter_map(|i| {
                let c = i["results"][method]["occCounts"].as_array()?;
                Some((c.first()?.as_u64()?, c.get(1)?.as_u64()?, c.get(2)?.as_u64()?))
            })
            .collect();
        if !counts.is_empty() {
            let f1 = super::metrics::pooled_f1(&counts);
            row.insert("occF1Pooled".into(), json!({"mean": f1, "median": f1, "n": counts.len()}));
        }
        splits.insert(split.clone(), Value::Object(row));
    }
    let mut out = json!({"name": method, "kind": kind.name(), "items": ran, "skipped": skipped, "splits": splits, "msMedian": median(&mut ms)});
    if let Some(s) = skip {
        out["skip"] = json!(s);
    }
    out
}

/// `v` without the timing fields, the date and the machine.
pub fn strip_timing(v: &Value) -> Value {
    match v {
        Value::Object(m) => Value::Object(
            m.iter().filter(|(k, _)| !k.starts_with("ms") && *k != "date" && *k != "machine").map(|(k, v)| (k.clone(), strip_timing(v))).collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(strip_timing).collect()),
        _ => v.clone(),
    }
}

fn cell(v: Option<f64>, decimals: usize, percent: bool) -> String {
    match v {
        Some(x) => format!("{:.*}", decimals, if percent { x * 100.0 } else { x }),
        None => "–".into(),
    }
}

/// The Markdown table of a report (means over every item in the run).
pub fn markdown(r: &Value) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "# retime-bench: {} ({} split, {} items)\n\n",
        r["set"].as_str().unwrap_or("?"),
        r["split"].as_str().unwrap_or("all"),
        r["items"].as_array().map_or(0, Vec::len)
    ));
    if let Some(d) = r["date"].as_str() {
        s.push_str(&format!("Date {d}; machine: {}.\n\n", r["machine"]["gpu"].as_str().unwrap_or("GPU unknown")));
    }
    let sizes: Vec<String> = r["methods"].as_array().into_iter().flatten().filter_map(|m| m["msAt"].as_object()).flat_map(|o| o.keys().cloned()).collect();
    let mut sizes = sizes;
    sizes.sort();
    sizes.dedup();
    for (kind, cols) in [(Kind::Interp, INTERP_COLUMNS), (Kind::Flow, FLOW_COLUMNS)] {
        let rows: Vec<&Value> = r["methods"].as_array().into_iter().flatten().filter(|m| m["kind"].as_str() == Some(kind.name())).collect();
        if rows.is_empty() {
            continue;
        }
        s.push_str(&format!("## {} rows\n\n| method |", kind.name()));
        for (_, title, _) in cols {
            s.push_str(&format!(" {title} |"));
        }
        s.push_str(" ms / item |");
        for z in &sizes {
            s.push_str(&format!(" ms @{z}p |"));
        }
        s.push_str("\n|---|");
        for _ in 0..cols.len() + 1 + sizes.len() {
            s.push_str("---:|");
        }
        s.push('\n');
        for m in rows {
            s.push_str(&format!("| {} |", m["name"].as_str().unwrap_or("?")));
            if m["items"].as_u64() == Some(0) {
                let why = m["skip"].as_str().unwrap_or("no items");
                s.push_str(&format!(" SKIP: {why} |"));
                for _ in 1..cols.len() + 1 + sizes.len() {
                    s.push_str(" |");
                }
                s.push('\n');
                continue;
            }
            for (key, title, dec) in cols {
                s.push_str(&format!(" {} |", cell(m["splits"]["all"][*key]["mean"].as_f64(), *dec, title.ends_with('%'))));
            }
            s.push_str(&format!(" {} |", cell(m["msMedian"].as_f64(), 1, false)));
            for z in &sizes {
                s.push_str(&format!(" {} |", cell(m["msAt"][z].as_f64(), 1, false)));
            }
            s.push('\n');
        }
        s.push('\n');
    }
    s.push_str(&stage_table(r));
    s.push_str("Metric versions:\n\n");
    for (k, v) in r["metricVersions"].as_object().into_iter().flatten() {
        s.push_str(&format!("- `{k}`: {}\n", v.as_str().unwrap_or("")));
    }
    s
}

/// The stage group of a stage name: the seed (structure images and global motion),
/// the levels' DIS and refinement, else the name.
fn stage_group(name: &str) -> &str {
    if name == "structure" || name.starts_with("seed") {
        "seed"
    } else if name.ends_with(" dis") {
        "dis"
    } else if name.ends_with(" refine") {
        "refine"
    } else {
        name
    }
}

/// The per-stage table (`msStages`: one profiled run per row and size; each stage
/// is submitted and waited for, so `total` is a little over the unprofiled time; `other` is what
/// no stage covers). Empty without
/// stages.
fn stage_table(r: &Value) -> String {
    let mut rows: Vec<(String, String, Vec<(String, f64)>, f64)> = vec![];
    let mut groups: Vec<String> = vec![];
    for m in r["methods"].as_array().into_iter().flatten() {
        for (size, st) in m["msStages"].as_object().into_iter().flatten() {
            let mut by: Vec<(String, f64)> = vec![];
            for e in st["stages"].as_array().into_iter().flatten() {
                let (Some(n), Some(ms)) = (e[0].as_str(), e[1].as_f64()) else { continue };
                let g = stage_group(n).to_string();
                if !groups.contains(&g) {
                    groups.push(g.clone());
                }
                match by.iter_mut().find(|(x, _)| *x == g) {
                    Some(x) => x.1 += ms,
                    None => by.push((g, ms)),
                }
            }
            rows.push((m["name"].as_str().unwrap_or("?").to_string(), size.clone(), by, st["total"].as_f64().unwrap_or(0.0)));
        }
    }
    if rows.is_empty() {
        return String::new();
    }
    let mut s = String::from("## stages (ms, one profiled run)\n\n| method | size |");
    for g in &groups {
        s.push_str(&format!(" {g} |"));
    }
    s.push_str(" sum | other | total |\n|---|---|");
    for _ in 0..groups.len() + 3 {
        s.push_str("---:|");
    }
    s.push('\n');
    for (name, size, by, total) in rows {
        s.push_str(&format!("| {name} | {size}p |"));
        for g in &groups {
            s.push_str(&format!(" {} |", cell(by.iter().find(|(x, _)| x == g).map(|(_, v)| *v), 1, false)));
        }
        let sum: f64 = by.iter().map(|(_, v)| v).sum();
        s.push_str(&format!(" {sum:.1} | {:.1} | {total:.1} |\n", total - sum));
    }
    s.push('\n');
    s
}

/// `--compare OLD.json`: one line per method and metric both reports have (means over all
/// items), with the delta.
pub fn compare(old: &Value, new: &Value) -> Vec<String> {
    let mut out = vec![];
    for m in new["methods"].as_array().into_iter().flatten() {
        let name = m["name"].as_str().unwrap_or("?");
        let Some(o) = old["methods"].as_array().into_iter().flatten().find(|o| o["name"].as_str() == Some(name)) else {
            out.push(format!("{name}: new (not in the old report)"));
            continue;
        };
        let cols = if m["kind"].as_str() == Some("flow") { FLOW_COLUMNS } else { INTERP_COLUMNS };
        for (key, title, dec) in cols {
            let (Some(a), Some(b)) = (o["splits"]["all"][*key]["mean"].as_f64(), m["splits"]["all"][*key]["mean"].as_f64()) else { continue };
            let p = title.ends_with('%');
            let k = if p { 100.0 } else { 1.0 };
            out.push(format!("{name} {title}: {} -> {} ({:+.*})", cell(Some(a), *dec, p), cell(Some(b), *dec, p), (*dec).max(1), (b - a) * k));
        }
        if let (Some(a), Some(b)) = (o["msMedian"].as_f64(), m["msMedian"].as_f64()) {
            out.push(format!("{name} ms / item: {a:.1} -> {b:.1} ({:+.1})", b - a));
        }
    }
    out
}

/// Today's date (UTC) as `YYYY-MM-DD`.
pub fn today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    civil(secs / 86_400)
}

/// Days since 1970-01-01 → `YYYY-MM-DD` (Hinnant's civil-from-days).
pub fn civil(days: u64) -> String {
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(psnr: f64, epe: f64) -> Value {
        let items = vec![
            json!({"name": "a", "split": "test", "results": {"blend": {"psnr": psnr, "ssim": 0.9, "ms": 3.0}, "block": {"epe": epe, "bad3": 0.1, "ms": 5.0}}}),
            json!({"name": "b", "split": "train", "results": {"blend": {"psnr": psnr + 2.0, "ssim": 0.8, "ms": 4.0}, "block": {"skip": "why"}}}),
        ];
        json!({"set": "s", "split": "all", "date": "2026-10-16", "items": items.clone(), "methods": [summarize("blend", Kind::Interp, &items), summarize("block", Kind::Flow, &items)], "metricVersions": {"psnr": "v"}})
    }

    #[test]
    fn compare_prints_deltas() {
        let lines = compare(&report(30.0, 2.0), &report(31.5, 1.5));
        assert!(lines.iter().any(|l| l.starts_with("blend PSNR dB: 31.00 -> 32.50 (+1.50)")), "{lines:#?}");
        assert!(lines.iter().any(|l| l.starts_with("block EPE px: 2.000 -> 1.500 (-0.500)")), "{lines:#?}");
        let mut old = report(30.0, 2.0);
        old["methods"] = json!([]);
        assert!(compare(&old, &report(30.0, 2.0)).iter().any(|l| l.contains("new (not in the old report)")));
    }

    #[test]
    fn summary_has_splits_medians_and_skips() {
        let r = report(30.0, 2.0);
        let blend = &r["methods"][0];
        assert_eq!(blend["splits"]["all"]["psnr"]["mean"], 31.0);
        assert_eq!(blend["splits"]["test"]["psnr"]["median"], 30.0);
        assert_eq!(blend["msMedian"], 3.5);
        let block = &r["methods"][1];
        assert_eq!((block["items"].as_u64(), block["skipped"].as_u64(), block["skip"].as_str()), (Some(1), Some(1), Some("why")));
        let md = markdown(&r);
        assert!(md.contains("| blend | 31.00 | 0.8500 |") && md.contains("| block | 2.000 | 10.00 |"), "{md}");
        assert!(strip_timing(&r)["methods"][0].get("msMedian").is_none());
    }

    #[test]
    fn civil_dates() {
        assert_eq!(civil(0), "1970-01-01");
        assert_eq!(civil(20_742), "2026-10-16");
        assert_eq!(civil(11_016), "2000-02-29");
    }
}
