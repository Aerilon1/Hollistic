//! Help ▸ Edit View Help...: `docs/editing.md` in an in-app window.
//!
//! Help ▸ Hollistic Help opens upstream's repository on GitHub, where a fork-only page doesn't
//! exist, so the page is embedded (`include_str!`) and drawn here: headings, paragraphs and bullets
//! in a scrollable window. The window's own strings go through `tr()`; the page stays English.

use egui::{RichText, ScrollArea, vec2};

use crate::EffectcraftApp;

/// The page.
const DOC: &str = include_str!("../../../../docs/editing.md");

/// One block of the page.
#[derive(Clone, Debug, PartialEq)]
pub enum Block {
    /// A heading of level 1 or 2 (deeper ones count as 2).
    Heading(u8, String),
    Para(String),
    Bullet(String),
}

/// Strip the inline markup the page uses: `**bold**`, `` `code` `` and `[text](link)` (the text stays).
fn plain(s: &str) -> String {
    let s = s.replace("**", "").replace('`', "");
    let mut out = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(open) = rest.find('[') {
        let (head, tail) = rest.split_at(open);
        out.push_str(head);
        match tail.find("](").and_then(|mid| tail[mid..].find(')').map(|end| (mid, mid + end))) {
            Some((mid, end)) => {
                out.push_str(&tail[1..mid]);
                rest = &tail[end + 1..];
            }
            None => {
                out.push('[');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// The blocks of a Markdown page: `#` / `##` headings, `- ` bullets (a following indented line
/// continues one) and paragraphs (consecutive lines, split by blank lines).
pub fn blocks(md: &str) -> Vec<Block> {
    let mut out: Vec<Block> = vec![];
    let mut para = String::new();
    let flush = |para: &mut String, out: &mut Vec<Block>| {
        if !para.is_empty() {
            out.push(Block::Para(plain(para)));
            para.clear();
        }
    };
    for line in md.lines() {
        let line = line.trim_end();
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            flush(&mut para, &mut out);
        } else if let Some(h) = trimmed.strip_prefix('#') {
            flush(&mut para, &mut out);
            let extra = h.chars().take_while(|c| *c == '#').count();
            out.push(Block::Heading(if extra == 0 { 1 } else { 2 }, plain(h.trim_start_matches('#').trim())));
        } else if let Some(b) = trimmed.strip_prefix("- ").filter(|_| line.len() == trimmed.len()) {
            flush(&mut para, &mut out);
            out.push(Block::Bullet(plain(b)));
        } else if line.len() > trimmed.len() && matches!(out.last(), Some(Block::Bullet(_))) && para.is_empty() {
            if let Some(Block::Bullet(b)) = out.last_mut() {
                b.push(' ');
                b.push_str(&plain(trimmed));
            }
        } else {
            if !para.is_empty() {
                para.push(' ');
            }
            para.push_str(trimmed);
        }
    }
    flush(&mut para, &mut out);
    out
}

fn open_id() -> egui::Id {
    egui::Id::unique("edit-help-open")
}

/// Open the window (`help.editView`).
pub fn open(ctx: &egui::Context) {
    ctx.data_mut(|d| d.insert_temp(open_id(), true));
    ctx.request_repaint();
}

/// Whether the window is open (tests).
pub fn is_open(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(open_id())).unwrap_or(false)
}

/// Every frame: draw the window while it is open.
pub fn frame(app: &mut EffectcraftApp, ctx: &egui::Context) {
    if !is_open(ctx) {
        return;
    }
    let mut open = true;
    let r = egui::Window::new(crate::i18n::tr("Edit View Help"))
        .id(egui::Id::unique("edit-help-window"))
        .open(&mut open)
        .default_size(vec2(640.0, 520.0))
        .collapsible(false)
        .show(ctx, |ui| {
            ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                for b in blocks(DOC) {
                    match b {
                        Block::Heading(1, t) => {
                            ui.heading(t);
                        }
                        Block::Heading(_, t) => {
                            ui.add_space(6.0);
                            ui.label(RichText::new(t).strong().size(15.0));
                        }
                        Block::Para(t) => {
                            ui.label(t);
                        }
                        Block::Bullet(t) => {
                            ui.horizontal_top(|ui| {
                                ui.label("\u{2022}");
                                ui.add(egui::Label::new(t).wrap());
                            });
                        }
                    }
                }
            });
        });
    if let Some(r) = r {
        app.auto.add("help.editView.window", r.response.rect, "Edit View Help");
    }
    // Hollistic: Escape closes it, like the other help and dialog windows (a dialog over it or an
    // open menu takes the key first).
    if app.dialog.is_none() && !crate::widgets::any_menu_open(ctx) && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        open = false;
    }
    if !open {
        ctx.data_mut(|d| d.insert_temp(open_id(), false));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hollistic: Escape closes the window.
    #[test]
    fn escape_closes_the_window() {
        let ctx = egui::Context::default();
        let mut app = EffectcraftApp::new(effectcraft_engine::Session::default());
        open(&ctx);
        let run = |app: &mut EffectcraftApp, escape: bool| {
            let mut raw = egui::RawInput::default();
            if escape {
                raw.events.push(egui::Event::Key {
                    key: egui::Key::Escape,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                });
            }
            ctx.run_ui(raw, |ui| frame(app, ui.ctx())).textures_delta.clear();
        };
        run(&mut app, false);
        assert!(is_open(&ctx));
        run(&mut app, true);
        assert!(!is_open(&ctx), "Escape closed it");
    }

    #[test]
    fn markup_is_stripped_and_blocks_are_found() {
        let md = "# Title\n\nSome **bold** `code` and [a link](x.md#y).\nSecond line.\n\n## Part\n\n- one\n  more of one\n- two\n";
        assert_eq!(
            blocks(md),
            vec![
                Block::Heading(1, "Title".into()),
                Block::Para("Some bold code and a link. Second line.".into()),
                Block::Heading(2, "Part".into()),
                Block::Bullet("one more of one".into()),
                Block::Bullet("two".into()),
            ]
        );
    }

    #[test]
    fn the_embedded_page_has_its_sections() {
        let b = blocks(DOC);
        let headings: Vec<&str> = b.iter().filter_map(|x| if let Block::Heading(_, t) = x { Some(t.as_str()) } else { None }).collect();
        assert_eq!(headings.first(), Some(&"Edit view"));
        for h in ["Tracks and clips", "Keys and gestures", "Ripple", "Fades, transitions and speed", "Captions", "Expressions and track order"] {
            assert!(headings.contains(&h), "{h} is missing: {headings:?}");
        }
        assert!(b.iter().all(|x| !matches!(x, Block::Para(t) | Block::Bullet(t) if t.contains("**") || t.contains('`'))), "markup is gone");
    }
}
