//! `known-failures.json`: the reviewed list of tests that fail on this machine, and the rules the
//! gate applies to a run against it.
//!
//! - a failure that is not listed: FAIL;
//! - `fails`: a known failure, unchanged (not a failure of the gate);
//! - `flaky`: rerun that test alone up to twice; FAIL only if every rerun fails;
//! - `needs-gpu`: rerun once alone (the gate asks for Hollistic to be closed first); FAIL if it
//!   fails again;
//! - a `fails` entry that passes: a "remove from the list" notice, not a failure;
//! - a target that aborted: covered by a `(target aborted)` / `*` row, or by `fails` rows naming
//!   tests of that target when the target passes when rerun without them (prefer naming the test:
//!   a broad row hides every other test of the binary).

use serde_json::Value;

use crate::testrun::{Parsed, TestId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Fails,
    Flaky,
    NeedsGpu,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub package: String,
    pub target: String,
    /// The test name; `*` means every test of the target (and a target that aborted).
    pub test: String,
    pub kind: Kind,
    pub reason: String,
    pub since: String,
    pub remove_when: String,
}

impl Entry {
    pub fn matches(&self, id: &TestId) -> bool {
        self.package == id.package && self.target == id.target && (self.test == "*" || self.test == id.test)
    }
}

/// Parse `known-failures.json`: `{ "entries": [ {package, target, test, kind, reason, since,
/// remove_when} ] }`. Every field is required; a typo is an error rather than a silently ignored
/// row.
pub fn load(text: &str) -> Result<Vec<Entry>, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("known-failures.json: {e}"))?;
    let rows = v["entries"].as_array().ok_or("known-failures.json: no `entries` array")?;
    let mut out = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        let field = |k: &str| -> Result<String, String> {
            r[k].as_str()
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string)
                .ok_or_else(|| format!("known-failures.json: entry {i}: `{k}` is missing or empty"))
        };
        let kind = match field("kind")?.as_str() {
            "fails" => Kind::Fails,
            "flaky" => Kind::Flaky,
            "needs-gpu" => Kind::NeedsGpu,
            other => return Err(format!("known-failures.json: entry {i}: unknown kind `{other}` (fails | flaky | needs-gpu)")),
        };
        out.push(Entry {
            package: field("package")?,
            target: field("target")?,
            test: field("test")?,
            kind,
            reason: field("reason")?,
            since: field("since")?,
            remove_when: field("remove_when")?,
        });
    }
    Ok(out)
}

/// What the rules made of one run.
#[derive(Debug, Default)]
pub struct Verdict {
    /// Failures not on the list (or flaky / needs-gpu ones that kept failing): the gate fails.
    pub new_failures: Vec<TestId>,
    /// Listed `fails` failures that failed again.
    pub unchanged: Vec<TestId>,
    /// Listed `flaky` / `needs-gpu` failures that passed when rerun alone.
    pub recovered: Vec<TestId>,
    /// Listed `fails` entries whose test passed this time: remove them from the list.
    pub now_passing: Vec<Entry>,
}

impl Verdict {
    pub fn failed(&self) -> bool {
        !self.new_failures.is_empty()
    }
}

/// Apply the rules to `parsed`. `rerun` runs one test alone and says whether it passed; it is
/// called at most twice for a flaky test and once for a needs-gpu test.
pub fn evaluate(parsed: &Parsed, entries: &[Entry], rerun: &mut dyn FnMut(&TestId) -> bool) -> Verdict {
    evaluate_with(parsed, entries, rerun, &mut |_, _| false)
}

/// [`evaluate`], plus the rule for a target that aborted (a test crashed the binary): when `fails`
/// entries name tests of that target, `rerun_without` runs the target again without them, and the
/// abort counts as those known failures only if that run passes. Every other test of the target
/// must still pass, rather than a `(target aborted)` row hiding the whole binary.
pub fn evaluate_with(
    parsed: &Parsed,
    entries: &[Entry],
    rerun: &mut dyn FnMut(&TestId) -> bool,
    rerun_without: &mut dyn FnMut(&TestId, &[String]) -> bool,
) -> Verdict {
    let mut v = Verdict::default();
    for id in &parsed.failed {
        let Some(e) = entries.iter().find(|e| e.matches(id)) else {
            let named: Vec<String> = if id.test == crate::testrun::ABORTED {
                entries
                    .iter()
                    .filter(|e| e.kind == Kind::Fails && e.package == id.package && e.target == id.target && e.test != "*" && e.test != crate::testrun::ABORTED)
                    .map(|e| e.test.clone())
                    .collect()
            } else {
                Vec::new()
            };
            if !named.is_empty() && rerun_without(id, &named) {
                v.unchanged.push(id.clone());
            } else {
                v.new_failures.push(id.clone());
            }
            continue;
        };
        match e.kind {
            Kind::Fails => v.unchanged.push(id.clone()),
            Kind::Flaky | Kind::NeedsGpu => {
                let tries = if e.kind == Kind::Flaky { 2 } else { 1 };
                // A target that aborted has no single test to run alone.
                let passed = id.test != crate::testrun::ABORTED && (0..tries).any(|_| rerun(id));
                if passed {
                    v.recovered.push(id.clone());
                } else {
                    v.new_failures.push(id.clone());
                }
            }
        }
    }
    for e in entries.iter().filter(|e| e.kind == Kind::Fails) {
        let same_target = |id: &TestId| id.package == e.package && id.target == e.target;
        let ran_ok = if e.test == "*" || e.test == crate::testrun::ABORTED {
            // Every test of the target passed: it ran, nothing failed (or aborted), something passed.
            parsed.passed.iter().any(same_target) && !parsed.failed.iter().any(same_target)
        } else {
            parsed.passed.iter().any(|p| e.matches(p))
        };
        if ran_ok {
            v.now_passing.push(e.clone());
        }
    }
    v
}

/// The rows of libtest targets that matched nothing in `parsed` (the package and
/// target never ran, or no test has that name), one notice each. Workflow rows (`package:
/// regress`, `target: workflow:…`) are judged by the cpu step instead. A row for a target that
/// aborted counts as matched: the named test never printed a result. rows of
/// every kind (`flaky` and `needs-gpu` too), not only `fails`.
pub fn unused_rows(parsed: &Parsed, entries: &[Entry]) -> Vec<String> {
    let mut out = vec![];
    for e in entries.iter().filter(|e| !e.target.starts_with("workflow:")) {
        let matched = parsed.passed.iter().chain(parsed.failed.iter()).any(|id| e.matches(id))
            || parsed.aborted.iter().any(|t| t.package == e.package && t.target == e.target);
        if !matched {
            out.push(format!("unused row (remove or fix): {} {} {}", e.package, e.target, e.test));
        }
    }
    out
}

/// [`unused_rows`] in changed mode: only the rows of the selected packages (short
/// names) count; a row of a crate the run didn't select matched nothing because it never ran.
pub fn unused_rows_selected(parsed: &Parsed, entries: &[Entry], selected: &std::collections::BTreeSet<String>) -> Vec<String> {
    let rows: Vec<Entry> = entries.iter().filter(|e| selected.contains(&e.package)).cloned().collect();
    unused_rows(parsed, &rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testrun::ABORTED;

    fn id(p: &str, t: &str, n: &str) -> TestId {
        TestId { package: p.into(), target: t.into(), test: n.into() }
    }

    fn entry(p: &str, t: &str, n: &str, kind: Kind) -> Entry {
        Entry { package: p.into(), target: t.into(), test: n.into(), kind, reason: "r".into(), since: "2026-10-14".into(), remove_when: "w".into() }
    }

    fn run(failed: &[TestId], passed: &[TestId]) -> Parsed {
        Parsed { failed: failed.iter().cloned().collect(), passed: passed.iter().cloned().collect(), ..Parsed::default() }
    }

    #[test]
    fn an_unlisted_failure_fails_the_gate() {
        let p = run(&[id("a", "lib", "t")], &[]);
        let v = evaluate(&p, &[entry("a", "lib", "other", Kind::Fails)], &mut |_| panic!("no rerun"));
        assert!(v.failed());
        assert_eq!(v.new_failures, vec![id("a", "lib", "t")]);
    }

    #[test]
    fn a_listed_fails_entry_is_unchanged_and_not_a_failure() {
        let p = run(&[id("a", "lib", "t")], &[]);
        let v = evaluate(&p, &[entry("a", "lib", "t", Kind::Fails)], &mut |_| panic!("no rerun"));
        assert!(!v.failed());
        assert_eq!(v.unchanged.len(), 1);
    }

    #[test]
    fn flaky_is_rerun_up_to_twice_and_fails_only_if_every_rerun_fails() {
        let p = run(&[id("a", "lib", "t")], &[]);
        let e = [entry("a", "lib", "t", Kind::Flaky)];
        let mut calls = 0;
        let v = evaluate(&p, &e, &mut |_| {
            calls += 1;
            calls == 2
        });
        assert!(!v.failed(), "passed on the second rerun");
        assert_eq!((calls, v.recovered.len()), (2, 1));
        let mut calls = 0;
        let v = evaluate(&p, &e, &mut |_| {
            calls += 1;
            false
        });
        assert!(v.failed(), "both reruns failed");
        assert_eq!(calls, 2);
        let mut calls = 0;
        evaluate(&p, &e, &mut |_| {
            calls += 1;
            true
        });
        assert_eq!(calls, 1, "stops at the first pass");
    }

    #[test]
    fn needs_gpu_is_rerun_once() {
        let p = run(&[id("ui-egui", "test:ui_gpu", "viewer")], &[]);
        let e = [entry("ui-egui", "test:ui_gpu", "*", Kind::NeedsGpu)];
        let mut calls = 0;
        let v = evaluate(&p, &e, &mut |_| {
            calls += 1;
            true
        });
        assert!(!v.failed());
        assert_eq!(calls, 1);
        let mut calls = 0;
        let v = evaluate(&p, &e, &mut |_| {
            calls += 1;
            false
        });
        assert!(v.failed());
        assert_eq!(calls, 1);
    }

    #[test]
    fn an_aborted_target_is_matched_by_a_wildcard_but_never_rerun() {
        let p = run(&[id("ui-egui", "test:ui_gpu", ABORTED)], &[]);
        let v = evaluate(&p, &[entry("ui-egui", "test:ui_gpu", "*", Kind::NeedsGpu)], &mut |_| panic!("no rerun"));
        assert!(v.failed());
        let v = evaluate(&p, &[entry("ui-egui", "test:ui_gpu", "*", Kind::Fails)], &mut |_| panic!("no rerun"));
        assert!(!v.failed());
    }

    #[test]
    fn an_abort_is_covered_by_a_named_entry_only_if_the_rest_of_the_target_passes() {
        let p = run(&[id("aep", "lib", ABORTED)], &[id("aep", "lib", "ok_test")]);
        let e = [entry("aep", "lib", "tests::deep", Kind::Fails), entry("aep", "test:fixtures", "other", Kind::Fails)];
        let mut skipped = Vec::new();
        let v = evaluate_with(&p, &e, &mut |_| panic!("no single rerun"), &mut |t, skip| {
            assert_eq!((t.package.as_str(), t.target.as_str()), ("aep", "lib"));
            skipped = skip.to_vec();
            true
        });
        assert!(!v.failed(), "the rest of the target passed without the known crasher");
        assert_eq!(skipped, ["tests::deep"], "only the target's own named rows are skipped");
        assert_eq!(v.unchanged, vec![id("aep", "lib", ABORTED)]);
        assert!(v.now_passing.is_empty(), "the named test didn't pass");
        let v = evaluate_with(&p, &e, &mut |_| panic!("no single rerun"), &mut |_, _| false);
        assert!(v.failed(), "something else in the target fails or crashes too");
        // Without a named row for the target, an abort is new and nothing is rerun.
        let v = evaluate_with(&p, &[], &mut |_| panic!("no single rerun"), &mut |_, _| panic!("no rerun"));
        assert!(v.failed());
    }

    #[test]
    fn a_listed_fails_entry_that_passes_is_a_notice_not_a_failure() {
        let p = run(&[], &[id("a", "lib", "t"), id("b", "lib", "u")]);
        let v = evaluate(&p, &[entry("a", "lib", "t", Kind::Fails), entry("c", "lib", "x", Kind::Fails), entry("b", "lib", "u", Kind::Flaky)], &mut |_| {
            panic!("no rerun")
        });
        assert!(!v.failed());
        assert_eq!(v.now_passing.len(), 1, "only the `fails` entry whose test passed; `c` didn't run; a flaky pass is normal");
        assert_eq!(v.now_passing[0].test, "t");
    }

    #[test]
    fn a_wildcard_fails_entry_is_now_passing_only_when_the_target_ran_clean() {
        let e = [entry("a", "test:t", "*", Kind::Fails)];
        assert_eq!(evaluate(&run(&[], &[id("a", "test:t", "x")]), &e, &mut |_| false).now_passing.len(), 1);
        assert!(evaluate(&run(&[id("a", "test:t", "y")], &[id("a", "test:t", "x")]), &e, &mut |_| false).now_passing.is_empty());
        assert!(evaluate(&run(&[], &[]), &e, &mut |_| false).now_passing.is_empty(), "target didn't run");
    }

    #[test]
    fn load_checks_every_field_and_the_shipped_file_parses() {
        assert!(load(r#"{"entries":[{"package":"a","target":"lib","test":"t","kind":"fails","reason":"r","since":"s","remove_when":"w"}]}"#).is_ok());
        assert!(load(r#"{"entries":[{"package":"a","target":"lib","test":"t","kind":"sometimes","reason":"r","since":"s","remove_when":"w"}]}"#).is_err());
        assert!(load(r#"{"entries":[{"package":"a","target":"lib","test":"t","kind":"fails","reason":"","since":"s","remove_when":"w"}]}"#).is_err());
        assert!(load("{}").is_err());
        let shipped = load(include_str!("../known-failures.json")).unwrap();
        assert!(!shipped.is_empty());
    }

    /// A `test:<bin>` row names a test binary of its crate that exists, and
    /// a `<module>::<name>` row of a binary folder a module of it: rows match exactly, so a row
    /// naming `test:it` for a `ui_custom` module excused nothing.
    #[test]
    fn every_shipped_test_row_names_a_binary_and_module_that_exist() {
        let root = crate::proc::root();
        for e in load(include_str!("../known-failures.json")).unwrap() {
            let Some(bin) = e.target.strip_prefix("test:") else { continue };
            let krate = [root.join("crates").join(&e.package), root.join("apps").join(format!("effectcraft-{}", e.package))].into_iter().find(|d| d.is_dir());
            let Some(tests) = krate.map(|k| k.join("tests")) else { panic!("{} {}: no crate folder", e.package, e.target) };
            if tests.join(format!("{bin}.rs")).is_file() {
                continue; // a one-file binary: its modules are inline
            }
            assert!(tests.join(bin).is_dir(), "{} {} {}: no tests\\{bin}", e.package, e.target, e.test);
            if let Some((module, _)) = e.test.split_once("::") {
                let m = tests.join(bin);
                assert!(
                    m.join(format!("{module}.rs")).is_file() || m.join(module).is_dir(),
                    "{} {} {}: no module {module} in tests\\{bin}",
                    e.package,
                    e.target,
                    e.test
                );
            }
        }
    }

    #[test]
    fn an_aborted_target_entry_is_now_passing_when_the_target_finishes() {
        let e = [entry("aep", "lib", ABORTED, Kind::Fails)];
        let aborted = run(&[id("aep", "lib", ABORTED)], &[id("aep", "lib", "ok_test")]);
        let v = evaluate(&aborted, &e, &mut |_| false);
        assert!(!v.failed(), "the abort is the known failure");
        assert!(v.now_passing.is_empty());
        let fine = run(&[], &[id("aep", "lib", "ok_test")]);
        assert_eq!(evaluate(&fine, &e, &mut |_| false).now_passing.len(), 1);
    }

    /// A `fails` row that matches no test of the run is listed; a row whose test ran, a
    /// wildcard row of a target that ran and a row of a target that aborted are not.
    #[test]
    fn unused_rows_list_the_fails_rows_that_matched_nothing() {
        let mut p = run(&[id("a", "lib", "bad")], &[id("a", "lib", "ok"), id("b", "test:t", "x")]);
        p.aborted.push(crate::testrun::Target { package: "aep".into(), full: "effectcraft-aep".into(), target: "lib".into() });
        let mut rows = vec![
            entry("a", "lib", "bad", Kind::Fails),
            entry("a", "lib", "ok", Kind::Fails),
            entry("a", "lib", "typo", Kind::Fails),
            entry("b", "test:t", "*", Kind::Fails),
            entry("c", "lib", "*", Kind::Fails),
            entry("aep", "lib", "tests::deep", Kind::Fails),
        ];
        rows.push(Entry { target: "workflow:wf".into(), ..entry("regress", "", "cp check", Kind::Fails) });
        assert_eq!(
            unused_rows(&p, &rows),
            ["unused row (remove or fix): a lib typo", "unused row (remove or fix): c lib *"],
            "workflow rows are not judged here"
        );
    }

    /// `flaky` and `needs-gpu` rows get the notice too: a row for a target that never ran
    /// and a row whose test never appeared each give one; a flaky row whose test passed first
    /// time and a row of a test that never reported before a watchdog kill give none.
    #[test]
    fn unused_rows_cover_every_kind() {
        let mut p = run(&[id("ui-egui", "test:it", "ui_viewer::drag")], &[id("ui-egui", "test:it", "ui_ram_preview::prefetch"), id("gpu", "lib", "x")]);
        p.no_result.insert(id("ui-egui", "test:it", "ui_viewer::drag"));
        let rows = [
            entry("ui-egui", "test:ui_gpu", "*", Kind::Flaky),
            entry("gpu", "lib", "renamed_test", Kind::NeedsGpu),
            entry("ui-egui", "test:it", "ui_ram_preview::prefetch", Kind::Flaky),
            entry("ui-egui", "test:it", "ui_viewer::drag", Kind::NeedsGpu),
            entry("gpu", "lib", "*", Kind::NeedsGpu),
        ];
        assert_eq!(
            unused_rows(&p, &rows),
            ["unused row (remove or fix): ui-egui test:ui_gpu *", "unused row (remove or fix): gpu lib renamed_test"],
            "the missing target and the missing test, whatever their kind"
        );
    }

    /// In changed mode a row of a crate that wasn't selected is not "unused"; a selected
    /// crate's row that matched nothing still is.
    #[test]
    fn unused_rows_in_changed_mode_count_only_the_selected_crates() {
        let p = run(&[], &[id("time", "lib", "ok")]);
        let rows = [entry("time", "lib", "typo", Kind::Fails), entry("ui-egui", "test:it", "*", Kind::Flaky), entry("gpu", "lib", "x", Kind::NeedsGpu)];
        let selected = std::collections::BTreeSet::from(["time".to_string()]);
        assert_eq!(unused_rows_selected(&p, &rows, &selected), ["unused row (remove or fix): time lib typo"]);
        assert_eq!(unused_rows(&p, &rows).len(), 3, "a full gate judges every row");
    }
}
