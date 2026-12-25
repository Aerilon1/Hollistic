//! The clippy step: lint only the lines this fork changed.
//!
//! Upstream code has lints from the newer toolchain (`chunks_exact_to_as_chunks` in
//! `crates/effects/src/ocio.rs`), and `-D warnings` stops at the first crate that has one. So the
//! gate runs clippy without it (`--cap-lints warn`, so a deny-by-default lint doesn't stop the
//! crates above it either), and a diagnostic fails the step only when its primary span touches a
//! line added or changed on `custom`: `git diff -U0 <merge base of main and HEAD>`, which compares
//! with the working tree (the files clippy reads, uncommitted edits included), plus every untracked
//! file. The rest is only counted.

use std::collections::{BTreeMap, HashMap};

use serde_json::Value;

/// Inclusive 1-based line ranges that are added or changed, per file (`/`-separated, relative to
/// the workspace root).
pub type Hunks = HashMap<String, Vec<(u32, u32)>>;

/// Parse `git diff -U0` output into the added / changed line ranges of each file. A deleted-only
/// hunk (`@@ -a,b +c,0 @@`) adds no lines.
pub fn parse_hunks(diff: &str) -> Hunks {
    let mut out: Hunks = HashMap::new();
    let mut file: Option<String> = None;
    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("+++ ") {
            let rest = rest.trim().trim_matches('"');
            file = if rest == "/dev/null" { None } else { Some(rest.strip_prefix("b/").unwrap_or(rest).to_string()) };
        } else if line.starts_with("@@") {
            let (Some(f), Some((start, count))) = (&file, new_range(line)) else { continue };
            if count > 0 {
                out.entry(f.clone()).or_default().push((start, start + count - 1));
            }
        }
    }
    out
}

/// Count every line of each untracked file (`git ls-files --others --exclude-standard -z` output,
/// NUL-separated) as changed: a new file that isn't committed yet is all ours.
pub fn add_untracked(hunks: &mut Hunks, ls_files_z: &str) {
    for f in ls_files_z.split('\0').map(str::trim).filter(|f| !f.is_empty()) {
        hunks.insert(f.replace('\\', "/"), vec![(1, u32::MAX)]);
    }
}

/// The `+c[,d]` part of a `@@ -a[,b] +c[,d] @@` header: (start, count), count defaulting to 1.
fn new_range(header: &str) -> Option<(u32, u32)> {
    let plus = header.split_whitespace().find(|t| t.starts_with('+'))?;
    let body = plus.trim_start_matches('+');
    match body.split_once(',') {
        Some((s, c)) => Some((s.parse().ok()?, c.parse().ok()?)),
        None => Some((body.parse().ok()?, 1)),
    }
}

/// One clippy / rustc diagnostic with a primary span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diag {
    pub level: String,
    /// The lint or error code (`clippy::needless_borrow`, `E0432`); `None` for plain errors.
    pub code: Option<String>,
    pub message: String,
    /// `/`-separated path of the primary span's file ("" when the message has no span).
    pub file: String,
    pub line_start: u32,
    pub line_end: u32,
    /// The text rustc would print.
    pub rendered: String,
}

impl Diag {
    /// A compile error rather than a lint: always fails the step, wherever it is.
    pub fn is_compile_error(&self) -> bool {
        self.level == "error" && self.code.as_deref().is_none_or(is_error_code)
    }
}

/// `E0432`-style rustc error codes (lints are named like `clippy::foo` or `dead_code`).
fn is_error_code(code: &str) -> bool {
    code.strip_prefix('E').is_some_and(|d| !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()))
}

/// Parse one line of `--message-format=json` output; `Some` for a `compiler-message` with level
/// `warning` or `error` (summary messages such as "N warnings emitted" are skipped).
pub fn parse_diag(line: &str) -> Option<Diag> {
    if !line.starts_with('{') {
        return None;
    }
    let v: Value = serde_json::from_str(line).ok()?;
    if v["reason"] != "compiler-message" {
        return None;
    }
    let m = &v["message"];
    let level = m["level"].as_str()?;
    if level != "warning" && level != "error" {
        return None;
    }
    let message = m["message"].as_str().unwrap_or_default().to_string();
    let primary = m["spans"].as_array().and_then(|s| s.iter().find(|s| s["is_primary"] == true));
    let (file, line_start, line_end) = match primary {
        Some(s) => (
            s["file_name"].as_str().unwrap_or_default().replace('\\', "/"),
            s["line_start"].as_u64().unwrap_or(0) as u32,
            s["line_end"].as_u64().unwrap_or(0) as u32,
        ),
        // No span: "N warnings emitted" / "aborting due to …" summaries carry nothing to blame.
        None if level == "warning" || message.starts_with("aborting due to") => return None,
        None => (String::new(), 0, 0),
    };
    Some(Diag {
        level: level.to_string(),
        code: m["code"]["code"].as_str().map(str::to_string),
        message,
        file,
        line_start,
        line_end,
        rendered: m["rendered"].as_str().unwrap_or_default().to_string(),
    })
}

/// Whether `d` is on a line this fork changed.
pub fn is_ours(d: &Diag, hunks: &Hunks) -> bool {
    let Some(ranges) = hunks.get(d.file.trim_start_matches("./")) else { return false };
    let (lo, hi) = (d.line_start.min(d.line_end), d.line_start.max(d.line_end));
    ranges.iter().any(|&(a, b)| lo <= b && a <= hi)
}

/// The outcome of classifying every diagnostic of a run.
#[derive(Debug, Default)]
pub struct Report {
    /// Lints on lines we changed (fail).
    pub ours: Vec<Diag>,
    /// Compile errors (fail).
    pub compile_errors: Vec<Diag>,
    /// Everyone else's lints, counted per file.
    pub others: BTreeMap<String, usize>,
}

impl Report {
    pub fn failed(&self) -> bool {
        !self.ours.is_empty() || !self.compile_errors.is_empty()
    }
    pub fn others_total(&self) -> usize {
        self.others.values().sum()
    }
}

pub fn classify(diags: impl IntoIterator<Item = Diag>, hunks: &Hunks) -> Report {
    let mut r = Report::default();
    for d in diags {
        if d.is_compile_error() {
            r.compile_errors.push(d);
        } else if is_ours(&d, hunks) {
            r.ours.push(d);
        } else {
            *r.others.entry(d.file.clone()).or_default() += 1;
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(level: &str, code: Option<&str>, file: &str, a: u32, b: u32) -> String {
        let code = code.map(|c| serde_json::json!({ "code": c, "explanation": null })).unwrap_or(Value::Null);
        serde_json::json!({
            "reason": "compiler-message",
            "package_id": "path+file:///x#effectcraft-engine@0.7.0",
            "message": {
                "message": "this expression creates a reference which is immediately dereferenced",
                "code": code,
                "level": level,
                "spans": [
                    { "file_name": file, "line_start": a, "line_end": b, "is_primary": true },
                    { "file_name": "other.rs", "line_start": 1, "line_end": 1, "is_primary": false }
                ],
                "rendered": format!("{level}: x\n --> {file}:{a}\n")
            }
        })
        .to_string()
    }

    const DIFF: &str = "diff --git a/crates/engine/src/a.rs b/crates/engine/src/a.rs\n\
index 1..2 100644\n--- a/crates/engine/src/a.rs\n+++ b/crates/engine/src/a.rs\n\
@@ -10,0 +11,3 @@ fn x\n+a\n+b\n+c\n\
@@ -40,2 +43 @@\n-x\n-y\n+z\n\
@@ -60,4 +62,0 @@\n-gone\n\
diff --git a/old.rs b/old.rs\ndeleted file mode 100644\n--- a/old.rs\n+++ /dev/null\n@@ -1,3 +0,0 @@\n-a\n\
diff --git a/new.rs b/new.rs\nnew file mode 100644\n--- /dev/null\n+++ b/new.rs\n@@ -0,0 +1,2 @@\n+a\n+b\n";

    #[test]
    fn hunk_parser_handles_added_changed_and_deleted_only_hunks() {
        let h = parse_hunks(DIFF);
        assert_eq!(h["crates/engine/src/a.rs"], vec![(11, 13), (43, 43)], "deleted-only hunk `+62,0` adds no lines");
        assert_eq!(h["new.rs"], vec![(1, 2)]);
        assert!(!h.contains_key("old.rs"), "a deleted file has no changed lines");
    }

    #[test]
    fn untracked_files_are_ours_on_every_line() {
        let mut h = parse_hunks(DIFF);
        add_untracked(&mut h, "crates/regress/src/new.rs\0crates\\x\\y.rs\0");
        let d = parse_diag(&json("warning", Some("clippy::needless_borrow"), "crates\\regress\\src\\new.rs", 400, 400)).unwrap();
        assert!(is_ours(&d, &h));
        let d = parse_diag(&json("warning", None, "crates/x/y.rs", 1, 1)).unwrap();
        assert!(is_ours(&d, &h));
        assert_eq!(h["crates/engine/src/a.rs"], vec![(11, 13), (43, 43)], "tracked files keep their hunks");
    }

    #[test]
    fn diagnostic_on_a_changed_line_is_ours() {
        let h = parse_hunks(DIFF);
        let d = parse_diag(&json("warning", Some("clippy::needless_borrow"), "crates/engine/src/a.rs", 12, 12)).unwrap();
        assert!(is_ours(&d, &h));
        let r = classify([d], &h);
        assert!(r.failed());
        assert_eq!(r.ours.len(), 1);
    }

    #[test]
    fn same_file_unchanged_line_is_only_counted() {
        let h = parse_hunks(DIFF);
        let d = parse_diag(&json("warning", Some("clippy::needless_borrow"), "crates/engine/src/a.rs", 20, 20)).unwrap();
        let r = classify([d], &h);
        assert!(!r.failed());
        assert_eq!(r.others["crates/engine/src/a.rs"], 1);
        assert_eq!(r.others_total(), 1);
    }

    #[test]
    fn multi_line_span_touching_a_changed_line_is_ours_and_windows_paths_normalise() {
        let h = parse_hunks(DIFF);
        let d = parse_diag(&json("warning", None, "crates\\engine\\src\\a.rs", 40, 44)).unwrap();
        assert_eq!(d.file, "crates/engine/src/a.rs");
        assert!(is_ours(&d, &h), "lines 40..=44 include the changed line 43");
        let d = parse_diag(&json("warning", None, "crates/engine/src/a.rs", 50, 55)).unwrap();
        assert!(!is_ours(&d, &h));
    }

    #[test]
    fn compile_errors_always_fail_even_off_our_lines() {
        let h = parse_hunks(DIFF);
        let d = parse_diag(&json("error", Some("E0432"), "elsewhere.rs", 5, 5)).unwrap();
        assert!(d.is_compile_error());
        let r = classify([d], &h);
        assert!(r.failed());
        assert_eq!(r.compile_errors.len(), 1);
        // A deny-level lint is not a compile error: it's classified by line like a warning.
        let d = parse_diag(&json("error", Some("clippy::approx_constant"), "elsewhere.rs", 5, 5)).unwrap();
        assert!(!d.is_compile_error());
        assert!(!classify([d], &h).failed());
    }

    #[test]
    fn summaries_and_other_reasons_are_skipped() {
        assert!(parse_diag("not json").is_none());
        assert!(parse_diag(r#"{"reason":"compiler-artifact"}"#).is_none());
        let summary = r#"{"reason":"compiler-message","message":{"message":"3 warnings emitted","code":null,"level":"warning","spans":[],"rendered":"warning: 3 warnings emitted"}}"#;
        assert!(parse_diag(summary).is_none());
        let abort =
            r#"{"reason":"compiler-message","message":{"message":"aborting due to 1 previous error","code":null,"level":"error","spans":[],"rendered":""}}"#;
        assert!(parse_diag(abort).is_none());
        let note = r#"{"reason":"compiler-message","message":{"message":"x","code":null,"level":"note","spans":[],"rendered":""}}"#;
        assert!(parse_diag(note).is_none());
    }
}
