//! Hollistic's user guide (Help ▸ Hollistic Help, F1).
//!
//! The pages are the Markdown files in `docs/user/` (rules in `docs/user/AGENTS.md`), built into
//! the program with `include_str!`, so the guide can't go missing from a portable folder or a bare
//! program file. `help.docs` writes them as HTML pages into [`folder`] (in the system's temporary
//! files) every time it opens one, and the frontend opens the page in the web browser. Links
//! between pages are relative, so they work offline. The effect list ([`EFFECTS`]) is made from
//! the effect registry.
//!
//! The Markdown is a small subset ([`to_html`]): `#`/`##`/`###` headings, paragraphs, `- ` and
//! `1. ` lists, `> ` notes, `|` tables, `**bold**`, `*italic*`, `` `code` `` and `[text](page.md)`
//! links. HTML comments (`<!-- TODO(integrator): … -->` marks) are left out.

use std::path::{Path, PathBuf};

/// One page of the guide: its file name without `.md` (also the HTML file's name) and its text.
pub struct Page {
    pub slug: &'static str,
    pub markdown: &'static str,
}

macro_rules! page {
    ($slug:literal) => {
        Page { slug: $slug, markdown: include_str!(concat!("../../../../docs/user/", $slug, ".md")) }
    };
}

/// The guide's pages, in the order of the contents list. `index` is the first page.
pub const PAGES: &[Page] = &[
    page!("index"),
    page!("getting-started"),
    page!("importing"),
    page!("editing-basics"),
    page!("my-assets"), // Hollistic: My Assets
    page!("exporting"),
    page!("captions"),
    page!("transcript"), // Hollistic: Window ▸ Transcript
    page!("audio"),
    page!("voice-over"), // Hollistic: Record Voice-Over and Clean Up Voice
    page!("recording"),  // Hollistic: File ▸ Record ▸ Screen / Webcam
    page!("vertical-video"),
    page!("face-blur"),
    page!("upscaling"),
    page!("layers-and-effects"),
    page!("filmora"),
    page!("ai-add-ons"),
    page!("shortcuts"),
    page!("preferences"),
    page!("troubleshooting"),
];

/// The generated effect list page (`effects.html`; guide pages link to it as `effects.md`).
pub const EFFECTS: &str = "effects";
const EFFECTS_TITLE: &str = "The effect list";

/// The folder `help.docs` writes the pages into.
pub fn folder() -> PathBuf {
    std::env::temp_dir().join("Hollistic Help")
}

/// Whether `slug` names a page of the guide (a Markdown page or the effect list).
pub fn exists(slug: &str) -> bool {
    slug == EFFECTS || PAGES.iter().any(|p| p.slug == slug)
}

/// The page's title: its first `# ` heading.
pub fn title(markdown: &str) -> &str {
    markdown.lines().find_map(|l| l.strip_prefix("# ")).map_or("Hollistic Help", str::trim)
}

/// Writes every page, the effect list and the style sheet into `dir`.
pub fn write_all(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    write_file(dir, "style.css", STYLE)?;
    for p in PAGES {
        write_file(dir, &format!("{}.html", p.slug), &page_html(p.slug, title(p.markdown), &to_html(p.markdown)))?;
    }
    write_file(dir, &format!("{EFFECTS}.html"), &page_html(EFFECTS, EFFECTS_TITLE, &effects_body()))
}

/// Writes `text` to `dir/name` unless the file already holds it. The text goes to a temporary file
/// that then replaces the page, so a browser (or a second Hollistic) reading it never sees half a page.
fn write_file(dir: &Path, name: &str, text: &str) -> std::io::Result<()> {
    let path = dir.join(name);
    if std::fs::read(&path).is_ok_and(|old| old == text.as_bytes()) {
        return Ok(());
    }
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dir.join(format!(".{name}.{}-{n}.part", std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, &path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// A whole HTML page: the contents list on the left, `body` on the right.
fn page_html(slug: &str, heading: &str, body: &str) -> String {
    let mut nav = String::new();
    let entries = PAGES.iter().map(|p| (p.slug, title(p.markdown))).chain(std::iter::once((EFFECTS, EFFECTS_TITLE)));
    for (s, t) in entries {
        let current = if s == slug { " class=\"current\"" } else { "" };
        nav.push_str(&format!("<li><a href=\"{s}.html\"{current}>{}</a></li>\n", escape(t)));
    }
    format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>{} · Hollistic Help</title>\n<link rel=\"stylesheet\" href=\"style.css\">\n</head>\n<body>\n\
         <nav><p class=\"brand\"><a href=\"index.html\">Hollistic Help</a></p>\n<ul>\n{nav}</ul></nav>\n<main>\n{body}</main>\n</body>\n</html>\n",
        escape(heading)
    )
}

/// The effect list: every effect by category, as the Effects & Presets panel groups them.
fn effects_body() -> String {
    let reg = effectcraft_effects::registry();
    let mut s = String::from("<h1>The effect list</h1>\n");
    s.push_str(&format!(
        "<p>Hollistic has {} effects. Find them in <strong>Window ▸ Effects</strong> by typing a name in its search box, \
         and see <a href=\"layers-and-effects.html\">Layers and effects</a> for how to use them. \
         Effects marked <em>GPU</em> are drawn by the graphics card, which is faster.</p>\n",
        reg.len()
    ));
    for cat in effectcraft_effects::CATEGORIES {
        let mut names: Vec<(&str, bool)> = reg.iter().filter(|e| e.category == *cat).map(|e| (e.name, e.gpu)).collect();
        if names.is_empty() {
            continue;
        }
        names.sort_by_key(|(n, _)| n.to_lowercase());
        s.push_str(&format!("<h2>{}</h2>\n<ul class=\"effects\">\n", escape(cat)));
        for (n, gpu) in names {
            let badge = if gpu { " <span class=\"badge\">GPU</span>" } else { "" };
            s.push_str(&format!("<li>{}{badge}</li>\n", escape(n)));
        }
        s.push_str("</ul>\n");
    }
    s
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// `text` without `<!-- … -->` comments (an unclosed one runs to the end).
fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<!--") {
        out.push_str(rest.get(..start).unwrap_or_default());
        let after = rest.get(start + 4..).unwrap_or_default();
        rest = match after.find("-->") {
            Some(end) => after.get(end + 3..).unwrap_or_default(),
            None => "",
        };
    }
    out.push_str(rest);
    out
}

/// A link target: another page's `.md` becomes its `.html`.
fn href(target: &str) -> String {
    let (path, anchor) = target.split_once('#').map_or((target, None), |(p, a)| (p, Some(a)));
    let path = match path.strip_suffix(".md") {
        Some(stem) => format!("{stem}.html"),
        None => path.to_string(),
    };
    match anchor {
        Some(a) => format!("{path}#{a}"),
        None => path,
    }
}

/// Inline Markdown: `` `code` ``, `**bold**`, `*italic*` and `[text](target)`, the rest escaped.
fn inline(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        let next = rest.find(['`', '*', '[']);
        let Some(i) = next else {
            out.push_str(&escape(rest));
            break;
        };
        out.push_str(&escape(rest.get(..i).unwrap_or_default()));
        let tail = rest.get(i..).unwrap_or_default();
        if let Some(body) = tail.strip_prefix('`')
            && let Some(end) = body.find('`')
        {
            out.push_str(&format!("<code>{}</code>", escape(body.get(..end).unwrap_or_default())));
            rest = body.get(end + 1..).unwrap_or_default();
        } else if let Some(body) = tail.strip_prefix("**")
            && let Some(end) = body.find("**")
        {
            out.push_str(&format!("<strong>{}</strong>", inline(body.get(..end).unwrap_or_default())));
            rest = body.get(end + 2..).unwrap_or_default();
        } else if let Some(body) = tail.strip_prefix('*')
            && !body.starts_with(' ')
            && let Some(end) = body.find('*')
        {
            out.push_str(&format!("<em>{}</em>", inline(body.get(..end).unwrap_or_default())));
            rest = body.get(end + 1..).unwrap_or_default();
        } else if let Some(body) = tail.strip_prefix('[')
            && let Some(close) = body.find("](")
            && let Some(end) = body.get(close + 2..).and_then(|t| t.find(')'))
        {
            let label = body.get(..close).unwrap_or_default();
            let target = body.get(close + 2..close + 2 + end).unwrap_or_default();
            out.push_str(&format!("<a href=\"{}\">{}</a>", escape(&href(target)), inline(label)));
            rest = body.get(close + 2 + end + 1..).unwrap_or_default();
        } else {
            // A lone marker character: keep it and go on after it.
            let ch = tail.chars().next().unwrap_or('*');
            out.push_str(&escape(&ch.to_string()));
            rest = tail.get(ch.len_utf8()..).unwrap_or_default();
        }
    }
    out
}

#[derive(PartialEq)]
enum Block {
    None,
    Para,
    List,
    Ordered,
    Quote,
    Table,
}

/// The ordered-list item text of `line` (`12. text`), if it is one.
fn ordered_item(line: &str) -> Option<&str> {
    let digits = line.find(|c: char| !c.is_ascii_digit())?;
    if digits == 0 {
        return None;
    }
    line.get(digits..)?.strip_prefix(". ")
}

/// The cells of a `| a | b |` table row.
fn cells(line: &str) -> Vec<&str> {
    let inner = line.trim().trim_start_matches('|').trim_end_matches('|');
    inner.split('|').map(str::trim).collect()
}

/// The guide's Markdown subset as HTML (see the module comment).
pub fn to_html(markdown: &str) -> String {
    let text = strip_comments(&markdown.replace("\r\n", "\n"));
    let mut out = String::new();
    let mut block = Block::None;
    let mut para: Vec<&str> = Vec::new();
    let mut table_rows = 0usize;
    let close = |block: &mut Block, out: &mut String, para: &mut Vec<&str>| {
        match block {
            Block::Para => out.push_str(&format!("<p>{}</p>\n", inline(&para.join(" ")))),
            Block::Quote => out.push_str(&format!("<div class=\"note\"><p>{}</p></div>\n", inline(&para.join(" ")))),
            Block::List => out.push_str("</ul>\n"),
            Block::Ordered => out.push_str("</ol>\n"),
            Block::Table => out.push_str("</tbody></table>\n"),
            Block::None => {}
        }
        para.clear();
        *block = Block::None;
    };
    // A list item's text, which continues on indented lines. An indented `- ` line (a nested
    // list item) starts a new line inside the item, marked with NESTED until it is HTML.
    const NESTED: char = '\u{1}';
    let mut item: Vec<String> = Vec::new();
    let flush_item = |item: &mut Vec<String>, out: &mut String| {
        if !item.is_empty() {
            let html = inline(&item.join(" ")).replace(&format!(" {NESTED}"), "<br>&bull;&nbsp;").replace(NESTED, "");
            out.push_str(&format!("<li>{html}</li>\n"));
            item.clear();
        }
    };
    for raw in text.lines() {
        let line = raw.trim_end();
        let trimmed = line.trim_start();
        let in_list = matches!(block, Block::List | Block::Ordered);
        if trimmed.is_empty() {
            flush_item(&mut item, &mut out);
            close(&mut block, &mut out, &mut para);
            continue;
        }
        // An indented line inside a list item continues it (nested lists are not supported:
        // their items join the item above).
        if in_list && line.starts_with(' ') && !item.is_empty() {
            item.push(match trimmed.strip_prefix("- ") {
                Some(t) => format!("{NESTED}{t}"),
                None => trimmed.to_string(),
            });
            continue;
        }
        let heading = [("### ", "h3"), ("## ", "h2"), ("# ", "h1")].into_iter().find_map(|(m, tag)| line.strip_prefix(m).map(|t| (t, tag)));
        if let Some((t, tag)) = heading {
            flush_item(&mut item, &mut out);
            close(&mut block, &mut out, &mut para);
            out.push_str(&format!("<{tag}>{}</{tag}>\n", inline(t.trim())));
        } else if let Some(t) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
            flush_item(&mut item, &mut out);
            if block != Block::List {
                close(&mut block, &mut out, &mut para);
                out.push_str("<ul>\n");
                block = Block::List;
            }
            item.push(t.to_string());
        } else if let Some(t) = ordered_item(line) {
            flush_item(&mut item, &mut out);
            if block != Block::Ordered {
                close(&mut block, &mut out, &mut para);
                out.push_str("<ol>\n");
                block = Block::Ordered;
            }
            item.push(t.to_string());
        } else if let Some(t) = line.strip_prefix('>') {
            flush_item(&mut item, &mut out);
            if block != Block::Quote {
                close(&mut block, &mut out, &mut para);
                block = Block::Quote;
            }
            para.push(t.trim());
        } else if line.starts_with('|') {
            flush_item(&mut item, &mut out);
            if block != Block::Table {
                close(&mut block, &mut out, &mut para);
                out.push_str("<table>\n");
                block = Block::Table;
                table_rows = 0;
            }
            let row = cells(line);
            // The `|---|---|` line under the header.
            if row.iter().all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':'))) {
                continue;
            }
            let tag = if table_rows == 0 { "th" } else { "td" };
            let mut tr = String::from("<tr>");
            for c in row {
                tr.push_str(&format!("<{tag}>{}</{tag}>", inline(c)));
            }
            tr.push_str("</tr>\n");
            if table_rows == 0 {
                out.push_str(&format!("<thead>{tr}</thead><tbody>\n"));
            } else {
                out.push_str(&tr);
            }
            table_rows += 1;
        } else if in_list && !item.is_empty() {
            // A lazy continuation line of a list item.
            item.push(trimmed.to_string());
        } else {
            if !matches!(block, Block::Para | Block::Quote) {
                close(&mut block, &mut out, &mut para);
                block = Block::Para;
            }
            para.push(trimmed);
        }
    }
    flush_item(&mut item, &mut out);
    close(&mut block, &mut out, &mut para);
    out
}

/// The pages' style: readable on any screen, light or dark.
const STYLE: &str = r#":root { --bg: #ffffff; --text: #1f2330; --dim: #5b6172; --line: #dde1ea; --accent: #4b5ee6; --note: #eef1fd; --code: #f1f3f7; }
@media (prefers-color-scheme: dark) { :root { --bg: #16181f; --text: #e6e8ef; --dim: #a3a9b8; --line: #2c303b; --accent: #8c9bff; --note: #222842; --code: #232631; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text); font: 16px/1.6 "Segoe UI", system-ui, sans-serif; display: flex; min-height: 100vh; }
nav { width: 260px; flex: none; border-right: 1px solid var(--line); padding: 20px 16px; }
nav ul { list-style: none; margin: 0; padding: 0; }
nav li a { display: block; padding: 4px 8px; border-radius: 6px; color: var(--text); text-decoration: none; font-size: 15px; }
nav li a:hover { background: var(--note); }
nav li a.current { background: var(--note); color: var(--accent); font-weight: 600; }
.brand { margin: 0 0 12px 8px; font-weight: 700; font-size: 18px; }
.brand a { color: var(--text); text-decoration: none; }
main { flex: 1; max-width: 780px; padding: 24px 40px 64px; }
h1 { font-size: 30px; margin-top: 0; }
h2 { font-size: 22px; margin-top: 32px; border-bottom: 1px solid var(--line); padding-bottom: 4px; }
h3 { font-size: 18px; margin-top: 24px; }
a { color: var(--accent); }
code { background: var(--code); padding: 1px 5px; border-radius: 4px; font-size: 14px; }
.note { background: var(--note); border-left: 4px solid var(--accent); border-radius: 6px; padding: 2px 16px; margin: 16px 0; }
table { border-collapse: collapse; margin: 12px 0; }
th, td { text-align: left; padding: 6px 12px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--dim); font-weight: 600; }
ul.effects { columns: 2; }
.badge { font-size: 11px; color: var(--dim); border: 1px solid var(--line); border-radius: 4px; padding: 0 4px; }
@media (max-width: 720px) { body { display: block; } nav { width: auto; border-right: none; border-bottom: 1px solid var(--line); } main { padding: 16px; } ul.effects { columns: 1; } }
"#;

#[cfg(test)]
mod tests;
