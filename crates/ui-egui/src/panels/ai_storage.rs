//! AI Add-ons ▸ Details for experts ▸ Disk caches (it was AI Engine ▸ Storage): what every regenerable cache holds, the one total and the
//! per-kind floors, Purge and Open Folder per kind, and Purge All.
//!
//! Everything shown is the cache manager's latest snapshot (`cache_budget::status`, read once a
//! frame, no folder is scanned here) and every action is a command through the panel's action
//! queue (`cache.purge`, `cache.setLimits`, `cache.openFolder`), run as their menu entries run.
//! Depth bakes and Content-Aware Fill output are project files, never listed
//! here and never purged.
//!
//! Automation ids: `aiFrames.storage.{off, total, limit, lowSpace, warning, purgeAll}` and, per
//! kind id (`depth`, `conformedAudio`, …), `aiFrames.storage.<id>.{size, entries, indexing,
//! floor, oldest, inUse, purge, open}` (and `aiFrames.storage.render.trimming`).

use std::time::{Duration, SystemTime};

use effectcraft_engine::cache_budget::{self, KindStatus};
use egui::{RichText, TextEdit};
use serde_json::json;

use super::{Cx, heading, hint, small};
use crate::EffectcraftApp;

const KB: u64 = 1 << 10;
const MB: u64 = 1 << 20;
const GB: u64 = 1 << 30;

/// `12.3 GB`, `450 MB`, `8 KB`, `0 B` (sizes are binary, as everywhere in the cache settings).
fn size(bytes: u64) -> String {
    if bytes >= GB {
        let s = format!("{:.1}", bytes as f64 / GB as f64);
        format!("{} GB", s.strip_suffix(".0").unwrap_or(&s))
    } else if bytes >= MB {
        format!("{} MB", bytes / MB)
    } else if bytes >= KB {
        format!("{} KB", bytes / KB)
    } else {
        format!("{bytes} B")
    }
}

/// A GB value as the fields show it: up to two decimals, no trailing zeros.
fn gb_text(gb: f64) -> String {
    let s = format!("{gb:.2}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// "3 days ago" for a last use `age` ago.
fn ago(age: Duration) -> String {
    let secs = age.as_secs();
    match secs {
        0..=59 => "just now".to_string(),
        60..=3599 => format!("{} min ago", secs / 60),
        3600..=86_399 => format!("{} h ago", secs / 3600),
        _ => match secs / 86_400 {
            1 => "1 day ago".to_string(),
            d => format!("{d} days ago"),
        },
    }
}

/// "62 of 100 GB · C: 640 GB free".
fn total_line(used: u64, limit: u64, volumes: &[(String, u64)]) -> String {
    let used = if used < GB { size(used) } else { size(used).trim_end_matches(" GB").to_string() };
    let mut line = format!("{used} of {}", size(limit));
    for (volume, free) in volumes {
        line.push_str(&format!(" · {volume} {} free", size(*free)));
    }
    line
}

/// The row label (the render cache also holds the Roto Brush / Object Matte mattes).
fn kind_label(k: &KindStatus) -> &'static str {
    match k.kind.id() {
        "render" => "Render cache (frames, layers, roto mattes)",
        _ => k.label,
    }
}

/// A GB text field. It shows `current` until it is focused, then what is typed; Enter, or leaving
/// the field, commits a number that differs from `current` (`Some(gb)`); Escape cancels.
fn gb_field(app: &mut EffectcraftApp, ui: &mut egui::Ui, auto: &str, label: &str, current: f64) -> Option<f64> {
    let id = egui::Id::unique(("ai-storage-gb", auto));
    let focused = ui.memory(|m| m.has_focus(id));
    let mut text = if focused { ui.data(|d| d.get_temp::<String>(id)).unwrap_or_else(|| gb_text(current)) } else { gb_text(current) };
    let r = ui.add(TextEdit::singleline(&mut text).id(id).desired_width(54.0).align(egui::Align2::RIGHT_TOP));
    app.auto.add_response(auto, &r, label);
    if r.changed() || r.has_focus() {
        ui.data_mut(|d| d.insert_temp(id, text.clone()));
    }
    if !r.lost_focus() {
        return None;
    }
    ui.data_mut(|d| d.remove::<String>(id));
    let cancelled = ui.input(|i| i.key_pressed(egui::Key::Escape));
    match text.trim().parse::<f64>() {
        Ok(v) if !cancelled && v.is_finite() && v >= 0.0 && (v - current).abs() > 1e-9 => Some(v),
        _ => None,
    }
}

pub(super) fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &mut Cx) {
    let t = app.tokens;
    let Some(st) = cache_budget::status(&app.session) else {
        let r = ui.label(RichText::new("Disk caches are off").strong());
        app.auto.add("aiFrames.storage.off", r.rect, "Disk caches are off");
        hint(ui, &t, "They need a settings folder or a Disk Cache folder (Settings ▸ Disk), and Disk Cache enabled.", false);
        return;
    };

    heading(ui, "Disk budget");
    let volumes: Vec<(String, u64)> = st.volumes.iter().map(|v| (v.volume.clone(), v.free)).collect();
    let line = total_line(st.used, st.limit, &volumes);
    let r = ui.label(RichText::new(&line).strong());
    app.auto.add("aiFrames.storage.total", r.rect, &line);
    hint(ui, &t, "Includes the AI and audio caches. The oldest entries go first once it is full, down to each cache's floor.", false);
    let limit = st.limit as f64 / GB as f64;
    let committed = ui
        .horizontal(|ui| {
            ui.label("Limit");
            let c = gb_field(app, ui, "aiFrames.storage.limit", "Disk cache limit (GB)", limit);
            ui.label("GB");
            c
        })
        .inner;
    if let Some(gb) = committed {
        cx.actions.push(("cache.setLimits".into(), json!({"totalGb": gb})));
    }
    hint(ui, &t, "The same as Settings ▸ Disk ▸ Maximum Disk Cache Size.", false);
    if let Some(v) = st.volumes.iter().find(|v| v.blocked) {
        let text = format!("⚠ Disk space is low on {} ({} free): the AI and audio caches have stopped writing.", v.volume, size(v.free));
        let r = ui.label(RichText::new(&text).size(11.5).color(t.warning));
        app.auto.add("aiFrames.storage.lowSpace", r.rect, &text);
    }
    if let Some(w) = &st.warning {
        let r = ui.label(RichText::new(format!("⚠ {w}")).size(11.5).color(t.warning));
        app.auto.add("aiFrames.storage.warning", r.rect, w);
    }

    heading(ui, "Caches");
    let now = SystemTime::now();
    for k in &st.kinds {
        row(app, ui, cx, k, now);
    }

    ui.add_space(10.0);
    let r = ui.button("Purge All");
    app.auto.add("aiFrames.storage.purgeAll", r.rect, "Purge all caches");
    if r.clicked() {
        cx.actions.push(("cache.purge".into(), json!({"kind": "all"})));
    }
    ui.add_space(2.0);
    ui.label(small(&t, "Depth bakes and fill footage are project files and are never purged."));
    ui.label(small(&t, "Everything purged here is rebuilt when needed."));
}

/// One cache: its size, entries and floor, and Purge / Open Folder.
fn row(app: &mut EffectcraftApp, ui: &mut egui::Ui, cx: &mut Cx, k: &KindStatus, now: SystemTime) {
    let t = app.tokens;
    let id = k.kind.id();
    let auto = |what: &str| format!("aiFrames.storage.{id}.{what}");
    ui.add_space(6.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(kind_label(k)).strong());
        let text = size(k.bytes);
        let r = ui.label(&text);
        app.auto.add(&auto("size"), r.rect, &text);
        let text = format!("{} {}", k.entries, if k.entries == 1 { "entry" } else { "entries" });
        let r = ui.label(small(&t, &text));
        app.auto.add(&auto("entries"), r.rect, &text);
        if k.indexing {
            let r = ui.label(small(&t, "Indexing…"));
            app.auto.add(&auto("indexing"), r.rect, "Indexing…");
        }
        // The render cache deleting its least recently used entries, paced.
        if k.trimming {
            let r = ui.label(small(&t, "Trimming…"));
            app.auto.add(&auto("trimming"), r.rect, "Trimming…");
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(small(&t, "Floor"));
        if let Some(gb) = gb_field(app, ui, &auto("floor"), &format!("{} floor (GB)", k.label), k.floor_bytes as f64 / GB as f64) {
            cx.actions.push(("cache.setLimits".into(), json!({"floors": {id: gb}})));
        }
        ui.label(small(&t, "GB"));
        let oldest = match k.oldest_use {
            Some(o) => format!("Oldest use {}", ago(now.duration_since(o).unwrap_or_default())),
            None => "Nothing to evict".to_string(),
        };
        let r = ui.label(small(&t, &oldest));
        app.auto.add(&auto("oldest"), r.rect, &oldest);
        let purgeable = k.bytes > k.in_use || k.indexing;
        let r = ui.add_enabled(purgeable, egui::Button::new("Purge"));
        let r = if purgeable { r } else { r.on_disabled_hover_text("Nothing here can be purged right now") };
        app.auto.add(&auto("purge"), r.rect, &format!("Purge {}", k.label));
        if r.clicked() {
            cx.actions.push(("cache.purge".into(), json!({"kind": id})));
        }
        let r = ui.add_enabled(k.folder.is_some(), egui::Button::new("Open Folder"));
        app.auto.add(&auto("open"), r.rect, &format!("Open the {} folder", k.label));
        if r.clicked() {
            cx.actions.push(("cache.openFolder".into(), json!({"kind": id})));
        }
    });
    if k.in_use > 0 {
        let who = if id == "jobs" { "running jobs" } else { "this project" };
        let text = format!("of which {} in use by {who}", size(k.in_use));
        let r = ui.label(small(&t, &text));
        app.auto.add(&auto("inUse"), r.rect, &text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_read_like_the_settings() {
        assert_eq!(size(0), "0 B");
        assert_eq!(size(900), "900 B");
        assert_eq!(size(8 * KB + 5), "8 KB");
        assert_eq!(size(450 * MB), "450 MB");
        assert_eq!(size(GB), "1 GB");
        assert_eq!(size(GB * 123 / 10), "12.3 GB");
        assert_eq!(size(100 * GB), "100 GB");
    }

    #[test]
    fn gb_fields_trim_their_zeros() {
        assert_eq!(gb_text(0.0), "0");
        assert_eq!(gb_text(2.0), "2");
        assert_eq!(gb_text(3.5), "3.5");
        assert_eq!(gb_text(0.25), "0.25");
        assert_eq!(gb_text(100.0), "100");
        assert_eq!(gb_text(0.004), "0");
    }

    #[test]
    fn last_use_in_words() {
        let s = |n: u64| ago(Duration::from_secs(n));
        assert_eq!(s(5), "just now");
        assert_eq!(s(120), "2 min ago");
        assert_eq!(s(3 * 3600), "3 h ago");
        assert_eq!(s(86_400), "1 day ago");
        assert_eq!(s(3 * 86_400 + 5), "3 days ago");
    }

    #[test]
    fn the_total_line_names_each_volume() {
        assert_eq!(total_line(62 * GB, 100 * GB, &[("C:".into(), 640 * GB)]), "62 of 100 GB · C: 640 GB free");
        assert_eq!(total_line(300 * MB, 100 * GB, &[]), "300 MB of 100 GB");
        assert_eq!(total_line(GB * 5 / 2, 10 * GB, &[("C:".into(), GB), ("D:".into(), 20 * GB)]), "2.5 of 10 GB · C: 1 GB free · D: 20 GB free");
    }
}
