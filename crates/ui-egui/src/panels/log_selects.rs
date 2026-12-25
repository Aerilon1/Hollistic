//! Small tools around logging an interview and building
//! its selects: the Marker dialog's Time and Duration as timecode (the Edit page's notation)
//! that a click or a double-click selects whole, so typing replaces the value.

use effectcraft_engine::Session;
use effectcraft_engine::project::{Comp, TimeDisplayStyle};
use effectcraft_engine::time::{self as tc, Tick};

/// A marker time (`length`: a duration) in the project's Time Display Style, as the Edit page
/// and the Markers panel show it.
pub fn time_text(s: &Session, comp: &Comp, secs: f64, length: bool) -> String {
    let t = comp.frame_rate.snap_nearest(Tick::from_seconds_f64(secs.max(0.0)));
    if length { super::duration(s, comp, t) } else { super::timecode(s, comp, t) }
}

/// A typed marker time (`length`: a duration) in seconds: the project's Time Display Style
/// (`0:00:25:00`, bare digits as `HHMMSSFF`, `+n` / `-n` frames from `secs`), or seconds with an
/// `s` (`25s`, `10.5 s`, the dialog's old notation). `None`: not a time.
pub fn parse_time(s: &Session, comp: &Comp, text: &str, secs: f64, length: bool) -> Option<f64> {
    let text = text.trim();
    if let Some(n) = text.strip_suffix('s').map(str::trim)
        && let Ok(v) = n.parse::<f64>()
    {
        return Some(v.max(0.0));
    }
    let fr = comp.frame_rate;
    let current = fr.frame_at(Tick::from_seconds_f64(secs.max(0.0)));
    let frames = if !length {
        effectcraft_engine::commands::time::parse_display_time(s, comp, text, current).ok()?
    } else {
        let st = &s.project.settings;
        match st.time_display.frames_per_foot() {
            Some(pf) => tc::parse_feet_frames(text, pf, current).ok()?,
            None if st.time_display == TimeDisplayStyle::Frames && text.chars().all(|c| c.is_ascii_digit()) => text.parse::<i64>().ok()?,
            None => tc::parse_timecode(text, fr, fr.supports_drop_frame() && text.contains(';'), current).ok()?,
        }
    };
    Some(fr.tick_of(frames.max(0)).seconds())
}

/// The Marker dialog's Time (`length` false) or Duration field: timecode in the project's Time
/// Display Style, a drag steps whole frames, and a click or a double-click selects the whole
/// value (a double-click selected one word of `0.00 s`, so typing `25` gave 0.25 s).
pub fn marker_time_field(ui: &mut egui::Ui, s: &Session, secs: &mut f64, length: bool) -> egui::Response {
    let Some(comp) = s.active_comp_arc() else {
        return ui.add(crate::widgets::drag_value(egui::DragValue::new(secs).speed(0.01).range(0.0..=1e6).suffix(" s").max_decimals(3)));
    };
    let fd = comp.frame_rate.frame_duration().seconds();
    // review: `+n` / `-n` count from the value shown (they counted from 0:00).
    let shown = *secs;
    let r = ui.add(crate::widgets::drag_value(
        egui::DragValue::new(secs)
            .speed(fd)
            .range(0.0..=1e6)
            .custom_formatter(|v, _| time_text(s, &comp, v, length))
            .custom_parser(|text| parse_time(s, &comp, text, shown, length))
            // Parsed once, on commit: parsed every frame while typing, `+30` added 30 frames per frame.
            .update_while_editing(false),
    ));
    if r.double_clicked() || r.triple_clicked() {
        crate::widgets::select_all(ui.ctx(), r.id, &time_text(s, &comp, *secs, length));
    }
    r
}

/// Make Subclip's name prompt for the footage `p` names (else the
/// Footage panel's, else the selected item): the name offered is a marker comment logged inside
/// the In / Out, else `name [in–out]`. `None` (no marks): the command runs and says why.
pub(crate) fn subclip_form(s: &Session, p: &serde_json::Value) -> Option<(String, Vec<super::forms::Field>)> {
    use effectcraft_engine::project::ItemId;
    let item = match p.get("item") {
        Some(serde_json::Value::Number(n)) => ItemId(n.as_u64()?),
        Some(serde_json::Value::String(name)) => s.project.find_by_name(name)?.id,
        _ => s.state.footage_panel.as_ref().map(|v| v.item).or_else(|| s.state.project_selection.first().copied())?,
    };
    let name = effectcraft_engine::commands::footage_marks::subclip_name(&s.project, item)?;
    Some(("Make Subclip".into(), vec![super::forms::Field::text("name", "Name", &name)]))
}

/// The Edit Timeline scope's own key for a menu row's command (Go to Next Edit Point is ↓ there),
/// for a row whose command has no key of its own.
pub(crate) fn edit_scope_key<'a>(table: &'a effectcraft_engine::shortcuts::ShortcutTable, command: &str, params: &serde_json::Value) -> Option<&'a str> {
    effectcraft_engine::shortcuts_edit::shortcut_in(table, effectcraft_engine::shortcuts_edit::EDIT_SCOPE, command, params)
}

/// A status / toast message in words: an engine error names the
/// command by its label, never by its id ("command `view.3d.last` is not available right now: …"
/// → "Switch to Last 3D View isn't available right now: …").
pub fn plain_message(m: &str) -> String {
    let name = |id: &str| effectcraft_engine::commands::find(id).map_or("This command", |c| c.label.trim_end_matches("...").trim_end_matches('…'));
    // Hollistic (12e): the AI helper's and its set-up's failures ("the ML worker has no ONNX
    // Runtime … (--ort-dir / EFFECTCRAFT_ORT_DIR)") say what to do; the toast's tooltip keeps the
    // original text.
    if let Some(plain) = plain_ai_message(m) {
        return plain;
    }
    if let Some((id, why)) = m.strip_prefix("command `").and_then(|r| r.split_once("` is not available right now: ")) {
        return format!("{} isn't available right now: {why}", name(id));
    }
    if let Some((id, why)) = m.strip_prefix("invalid parameters for `").and_then(|r| r.split_once("`: ")) {
        return format!("{}: {why}", name(id));
    }
    m.to_string()
}

/// Hollistic (12e): `m` in plain words when it is an AI helper or set-up failure
/// ([`effectcraft_engine::jobs::plain_ai_failure`]): named after the command, or after the feature
/// the message starts with ("Remove Background: the ML worker …"); "AI processing stopped: …"
/// keeps its first part as a sentence of its own.
fn plain_ai_message(m: &str) -> Option<String> {
    use effectcraft_engine::jobs::plain_ai_failure;
    plain_ai_failure(None, m)?;
    let command = m
        .strip_prefix("command `")
        .and_then(|r| r.split_once("` is not available right now: "))
        .or_else(|| m.strip_prefix("invalid parameters for `").and_then(|r| r.split_once("`: ")))
        .map(|(id, _)| id.to_string());
    if let Some(id) = command {
        let label = effectcraft_engine::commands::find(&id).map(|c| c.label.trim_end_matches("...").trim_end_matches('…').to_string());
        return plain_ai_failure(Some(label.as_deref().unwrap_or("This command")), m);
    }
    let head = m.split_once(": ").map(|(h, _)| h.trim()).filter(|h| {
        h.len() <= 40
            && h.split_whitespace().count() <= 4
            && !h.contains(" need")
            && h.chars().next().is_some_and(char::is_uppercase)
            && plain_ai_failure(None, h).is_none()
            && !h.contains('`')
    });
    match head {
        Some(h) if h.ends_with(" stopped") || h.ends_with(" failed") => Some(format!("{h}. {}", plain_ai_failure(None, m)?)),
        Some(h) => plain_ai_failure(Some(h), m),
        None => plain_ai_failure(None, m),
    }
}

#[cfg(test)]
mod tests {
    use effectcraft_engine::Session;

    use crate::EffectcraftApp;

    /// Composition ▸ Sequence ▸ Go to Next / Previous Edit Point show the Edit Timeline's
    /// keys (Down / Up), which their commands don't have in the global table.
    #[test]
    fn the_edit_point_menu_rows_show_the_edit_timeline_keys() {
        let app = EffectcraftApp::new(Session::default());
        let key = |command: &str| {
            let (_, e) = effectcraft_engine::menus::entries().into_iter().find(|(_, e)| e.command == command).expect("a menu row");
            crate::menus::entry_shortcut(&app, e)
        };
        assert_eq!(key("time.nextEdit").as_deref(), Some("ArrowDown"));
        assert_eq!(key("time.previousEdit").as_deref(), Some("ArrowUp"));
        // A row with a key of its own keeps it.
        assert_eq!(key("file.save").as_deref(), app.session.shortcuts().shortcut_of("file.save", &serde_json::Value::Null));
    }

    /// Hollistic (12e): a missing AI add-on reaches people as what to do, named after the
    /// feature, not as the AI helper's own words; other messages are left alone.
    #[test]
    fn ai_setup_failures_say_what_to_do() {
        let raw = "Remove Background: the ML worker has no ONNX Runtime: ort unavailable: no ONNX Runtime folder is set (--ort-dir / EFFECTCRAFT_ORT_DIR)";
        assert_eq!(super::plain_message(raw), "Remove Background needs the AI add-on. Open AI ▸ AI Add-ons… to set it up.");
        let bare = "the ML worker has no ONNX Runtime: ort unavailable (--ort-dir / EFFECTCRAFT_ORT_DIR)";
        assert_eq!(super::plain_message(bare), "This needs the AI add-on. Open AI ▸ AI Add-ons… to set it up.");
        let stopped = super::plain_message("AI processing stopped: the ML worker has no ONNX Runtime: ort unavailable");
        assert_eq!(stopped, "AI processing stopped. This needs the AI add-on. Open AI ▸ AI Add-ons… to set it up.");
        for m in [raw, bare] {
            for jargon in ["worker", "ONNX", "--", "EFFECTCRAFT"] {
                assert!(!super::plain_message(m).contains(jargon), "{m}");
            }
        }
        assert_eq!(super::plain_message("the clip is too short"), "the clip is too short");
    }
}
