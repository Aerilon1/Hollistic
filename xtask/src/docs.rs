//! `cargo xtask docs`: the agent guides name only files that exist.
//!
//! AI agents navigate this repository from `AGENTS.md`, `docs/map.md`, `docs/recipes.md`,
//! `docs/README.md` and the `AGENTS.md` beside a crate. A guide that names a moved or deleted file
//! sends them looking for code that is not there, so this check fails when one does.
//!
//! What is checked, in each guide:
//! - every Markdown link target that is not a URL or an anchor, relative to the guide's folder;
//! - every `` `code span` `` that looks like a path: no spaces or glob/placeholder characters, at
//!   least one `/`, and a first segment that exists in the repository root or the guide's folder
//!   (so property paths such as `transform/position` are not mistaken for files).
//!
//! A `:12` or `:12-30` suffix on a code span, and a `#anchor` on a link, is ignored.

use std::path::{Path, PathBuf};

/// The guides, relative to the repository root. Every `AGENTS.md` under `crates/` and `apps/` is
/// added to these.
const GUIDES: &[&str] = &["AGENTS.md", "docs/map.md", "docs/recipes.md", "docs/README.md"];

pub fn run(root: &Path) -> Result<(), String> {
    let mut guides: Vec<PathBuf> = GUIDES.iter().map(|g| root.join(g)).collect();
    for dir in ["crates", "apps"] {
        let Ok(entries) = std::fs::read_dir(root.join(dir)) else { continue };
        for e in entries.flatten() {
            let p = e.path().join("AGENTS.md");
            if p.is_file() {
                guides.push(p);
            }
        }
    }
    let mut errors = Vec::new();
    let mut checked = 0usize;
    for guide in &guides {
        let rel = guide.strip_prefix(root).unwrap_or(guide).display().to_string().replace('\\', "/");
        let text = match std::fs::read_to_string(guide) {
            Ok(t) => t,
            Err(e) => {
                errors.push(format!("{rel}: cannot read ({e})"));
                continue;
            }
        };
        let dir = guide.parent().unwrap_or(root);
        for (line_no, line) in text.lines().enumerate() {
            for target in link_targets(line) {
                checked += 1;
                if !dir.join(&target).exists() {
                    errors.push(format!("{rel}:{}: link to missing file `{target}`", line_no + 1));
                }
            }
            for span in code_spans(line) {
                let Some(path) = path_like(&span) else { continue };
                let first = path.split('/').next().unwrap_or_default();
                let base = if root.join(first).exists() {
                    root
                } else if dir.join(first).exists() {
                    dir
                } else {
                    continue;
                };
                checked += 1;
                if !base.join(&path).exists() && !dir.join(&path).exists() {
                    errors.push(format!("{rel}:{}: names missing path `{path}`", line_no + 1));
                }
            }
        }
    }
    if errors.is_empty() {
        eprintln!("docs: {checked} paths in {} guides exist", guides.len());
        Ok(())
    } else {
        Err(format!("docs: {} stale path(s) in the agent guides:\n  {}", errors.len(), errors.join("\n  ")))
    }
}

/// The text inside single-backtick code spans on one line.
fn code_spans(line: &str) -> Vec<String> {
    line.split('`').skip(1).step_by(2).map(str::to_owned).collect()
}

/// Local Markdown link targets on one line (`[text](target)`), without suffixes.
fn link_targets(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(i) = rest.find("](") {
        rest = rest.get(i + 2..).unwrap_or_default();
        let Some(end) = rest.find(')') else { break };
        let target = rest.get(..end).unwrap_or_default().trim();
        rest = rest.get(end..).unwrap_or_default();
        if target.is_empty() || target.starts_with('#') || target.contains("://") || target.starts_with("mailto:") || target.contains(' ') {
            continue;
        }
        out.push(strip_suffix(target));
    }
    out
}

/// `span` as a repository path, or `None` when it does not look like one.
fn path_like(span: &str) -> Option<String> {
    let span = span.trim().trim_start_matches("./");
    if span.is_empty() || !span.contains('/') || span.contains("://") || span.starts_with('/') || span.starts_with('@') {
        return None;
    }
    let ok = span.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '-' | '_' | ':'));
    if !ok {
        return None;
    }
    let path = strip_suffix(span);
    if path.is_empty() || path.contains("//") { None } else { Some(path.trim_end_matches('/').to_owned()) }
}

/// Drops a `#anchor`, `:line` or `:line-line` suffix.
fn strip_suffix(target: &str) -> String {
    let target = target.split('#').next().unwrap_or_default();
    match target.split_once(':') {
        Some((path, suffix)) if suffix.chars().all(|c| c.is_ascii_digit() || c == '-') => path.to_owned(),
        _ => target.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_paths_and_links() {
        let line = "See `crates/engine/src/cmd.rs:166` and [map](docs/map.md#crates), not `transform/position` or `a b/c`.";
        assert_eq!(code_spans(line), ["crates/engine/src/cmd.rs:166", "transform/position", "a b/c"]);
        assert_eq!(path_like("crates/engine/src/cmd.rs:166").as_deref(), Some("crates/engine/src/cmd.rs"));
        assert_eq!(path_like("a b/c"), None);
        assert_eq!(path_like("docs/user/*.md"), None);
        assert_eq!(path_like("effects/#1/blurriness"), None);
        assert_eq!(link_targets(line), ["docs/map.md"]);
        assert!(link_targets("[x](https://example.com) [y](#top)").is_empty());
    }
}
