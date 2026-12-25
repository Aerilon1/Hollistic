use super::*;

fn docs_user() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/user")
}

/// Every Markdown page in `docs/user` is shipped (listed in `PAGES`), and every listed page is there.
#[test]
fn guide_every_page_is_listed() {
    let mut on_disk: Vec<String> = std::fs::read_dir(docs_user())
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().to_str()?.strip_suffix(".md").map(str::to_string))
        .filter(|n| n != "AGENTS" && n != "CLAUDE")
        .collect();
    on_disk.sort();
    let mut listed: Vec<String> = PAGES.iter().map(|p| p.slug.to_string()).collect();
    listed.sort();
    assert_eq!(on_disk, listed);
    assert_eq!(PAGES.first().map(|p| p.slug), Some("index"));
    assert!(!exists(EFFECTS) || !PAGES.iter().any(|p| p.slug == EFFECTS), "effects is generated, not a file");
}

/// The `[text](target)` targets of a page.
fn link_targets(md: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = md;
    while let Some(i) = rest.find("](") {
        let after = &rest[i + 2..];
        let end = after.find(')').unwrap();
        out.push(after[..end].to_string());
        rest = &after[end..];
    }
    out
}

/// Links between pages go to pages that exist; nothing links to the web.
#[test]
fn guide_links_between_pages_resolve() {
    for p in PAGES {
        for target in link_targets(p.markdown) {
            let page = target.split('#').next().unwrap();
            let slug = page.strip_suffix(".md").unwrap_or_else(|| panic!("{}: `{target}` is not a link to a guide page", p.slug));
            assert!(exists(slug), "{}: `{target}` names no page", p.slug);
        }
    }
    // Every page is reachable from the contents page.
    let index = link_targets(PAGES[0].markdown);
    for p in PAGES.iter().skip(1) {
        assert!(index.iter().any(|t| t == &format!("{}.md", p.slug)), "index.md doesn't link {}", p.slug);
    }
}

/// No page names upstream's product (outside the credit line), its websites, chat server,
/// installer or launcher, or a feature Hollistic removed.
#[test]
fn guide_pages_contain_no_upstream_branding_or_removed_features() {
    let banned = [
        "discord",
        "getartcraft",
        "github",
        "artcraft launcher",
        ".msi",
        "storyteller",
        "http://",
        "https://",
        "depth map",
        "speech studio",
        "lip flap",
        "vapor trail",
        "jolt",
        "flow retime",
        "generative fill",
        "check for updates",
    ];
    for p in PAGES {
        for (n, line) in p.markdown.lines().enumerate() {
            let lower = line.to_lowercase();
            for b in banned {
                assert!(!lower.contains(b), "{}.md:{}: `{b}` in {line}", p.slug, n + 1);
            }
            let credit = line.contains("Hollistic is based on EffectCraft by the ArtCraft team");
            if lower.contains("effectcraft") || lower.contains("artcraft") {
                assert!(credit && p.slug == "index", "{}.md:{}: upstream's name outside the credit line: {line}", p.slug, n + 1);
            }
        }
    }
    assert!(PAGES[0].markdown.contains("Hollistic is based on EffectCraft by the ArtCraft team"), "the credit stays");
}

/// The integrator's marks are comments: they never show in the pages people read.
#[test]
fn guide_todo_marks_are_hidden() {
    // (The marks go as their sections are written: a synthetic one stands in for them.)
    let html = to_html("# Page\n\nText.\n\n<!-- TODO(integrator): a section to come. -->\n\nMore text.\n");
    assert!(!html.contains("TODO") && !html.contains("<!--") && html.contains("More text."), "{html}");
    for p in PAGES {
        let html = to_html(p.markdown);
        assert!(!html.contains("TODO") && !html.contains("<!--"), "{}", p.slug);
        // Every section the marks stood for is written now.
        assert!(!p.markdown.contains("TODO(integrator)"), "{}: an unwritten section is left", p.slug);
    }
}

#[test]
fn guide_markdown_subset_to_html() {
    let md = "# Title\n\nSome **bold** and *soft* text\nover two lines with `code`.\n\n\
              ## Steps\n\n1. First [page](other.md#part).\n2. Second:\n   - one\n   - two\n\n\
              - A <b> & item\n  continued\n\n> A note.\n\n| Key | Does |\n|---|---|\n| [ | Trim |\n\n<!-- TODO(integrator): x -->\nEnd *";
    let html = to_html(md);
    for want in [
        "<h1>Title</h1>",
        "<p>Some <strong>bold</strong> and <em>soft</em> text over two lines with <code>code</code>.</p>",
        "<h2>Steps</h2>",
        "<ol>\n<li>First <a href=\"other.html#part\">page</a>.</li>",
        "<li>Second:<br>&bull;&nbsp;one<br>&bull;&nbsp;two</li>",
        "<li>A &lt;b&gt; &amp; item continued</li>",
        "<div class=\"note\"><p>A note.</p></div>",
        "<thead><tr><th>Key</th><th>Does</th></tr>\n</thead><tbody>",
        "<tr><td>[</td><td>Trim</td></tr>",
        "<p>End *</p>",
    ] {
        assert!(html.contains(want), "missing {want:?} in\n{html}");
    }
    assert!(!html.contains("TODO"));
    // Hostile input doesn't panic.
    for odd in ["[", "](", "**", "`", "<!--", "1.", "| |", "> ", "-", "[a](b", "é*ü`ß", "\u{1}"] {
        let _ = to_html(odd);
    }
}

/// The written guide: every page, the effect list and the style sheet, and every link in them
/// leads to a file that was written.
#[test]
fn guide_writes_pages_whose_links_work_offline() {
    let dir = std::env::temp_dir().join(format!("hollistic-guide-test-{}", std::process::id()));
    write_all(&dir).unwrap();
    // A second write over the first is fine (and changes nothing).
    write_all(&dir).unwrap();
    for p in PAGES.iter().map(|p| p.slug).chain([EFFECTS]) {
        let html = std::fs::read_to_string(dir.join(format!("{p}.html"))).unwrap();
        assert!(html.contains("<link rel=\"stylesheet\" href=\"style.css\">"), "{p}");
        let mut rest = html.as_str();
        while let Some(i) = rest.find("href=\"") {
            let after = &rest[i + 6..];
            let end = after.find('"').unwrap();
            let target = after[..end].split('#').next().unwrap();
            assert!(dir.join(target).is_file(), "{p}.html links {target}, which wasn't written");
            rest = &after[end..];
        }
    }
    let effects = std::fs::read_to_string(dir.join("effects.html")).unwrap();
    assert!(effects.contains(&format!("Hollistic has {} effects", effectcraft_effects::registry().len())));
    assert!(effects.contains("<h2>Blur &amp; Sharpen</h2>"));
    assert!(std::fs::read_dir(&dir).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().ends_with(".part")));
    let _ = std::fs::remove_dir_all(dir);
}

/// The keys the shortcuts page lists are the app's defaults.
#[test]
fn guide_shortcuts_page_matches_the_default_keys() {
    let page = PAGES.iter().find(|p| p.slug == "shortcuts").unwrap().markdown;
    let key = |id: &str| crate::commands::find(id).and_then(|c| c.shortcut).map(|k| k.replace("Cmd", "Ctrl"));
    for (id, row) in [
        ("edit.undo", "| Ctrl+Z | Undo |"),
        ("file.save", "| Ctrl+S | Save |"),
        ("file.open", "| Ctrl+O | Open a project |"),
        ("file.import", "| Ctrl+I | Import a file |"),
        ("help.docs", "| F1 | Open this guide |"),
        ("sequence.toggleRipple", "| Alt+L | Ripple on (Track) / off |"),
        ("captions.generate", "| Alt+C | Auto Captions |"),
        ("view.res.half", "| Ctrl+Shift+J | Preview at half resolution"),
        ("audio.recordVoiceOver", "| Alt+Shift+V | Record Voice-Over |"),
    ] {
        let k = key(id).unwrap_or_else(|| panic!("{id} has no key"));
        assert!(row.starts_with(&format!("| {k} |")), "{id} is {k}, the page says {row}");
        assert!(page.contains(row), "{row}");
    }
    let edit = |id: &str, params: &str| {
        crate::shortcuts_edit::ROWS.iter().find(|r| r.command == id && r.params == params).map(|r| r.defaults.to_vec()).unwrap_or_default()
    };
    assert!(edit("clip.split", "").contains(&"S") && page.contains("| S | Split the clip at the playhead |"));
    assert!(edit("clip.rippleDelete", "").contains(&"Shift+Delete") && page.contains("| Shift+Delete | Ripple delete"));
    assert!(edit("timeline.editTool", r#"{"tool":"razor"}"#).contains(&"C") && page.contains("| C | Razor tool"));
}

/// Every menu path the guide names in bold (`**Edit ▸ Captions ▸ Auto Captions...**`) is a row
/// or a submenu of the app's menus, spelled as the menu spells it.
#[test]
fn guide_menu_paths_are_real() {
    let menus = crate::menus::entries();
    let tops: Vec<String> = menus.iter().filter_map(|(p, _)| p.first().cloned()).collect();
    let mut checked = 0;
    for p in PAGES {
        let mut rest = p.markdown;
        while let Some(i) = rest.find("**") {
            let after = &rest[i + 2..];
            let Some(end) = after.find("**") else { break };
            let bold = after[..end].replace('\n', " ");
            rest = &after[end + 2..];
            let parts: Vec<&str> = bold.split(" ▸ ").map(str::trim).collect();
            if parts.len() < 2 || !tops.iter().any(|t| t == parts[0]) {
                continue;
            }
            checked += 1;
            let (last, path) = parts.split_last().unwrap();
            let row = menus.iter().any(|(mp, e)| mp.iter().map(String::as_str).eq(path.iter().copied()) && e.label == *last);
            let submenu = menus.iter().any(|(mp, _)| mp.len() >= parts.len() && mp.iter().map(String::as_str).zip(parts.iter().copied()).all(|(a, b)| a == b));
            assert!(row || submenu, "{}.md names **{bold}**, which isn't in the menus", p.slug);
        }
    }
    assert!(checked > 30, "{checked}");
}
