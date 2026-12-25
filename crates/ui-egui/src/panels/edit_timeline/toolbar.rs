//! The Edit toolbar (split out of `panels/edit_timeline.rs`; a pure move).

use super::*;
use effectcraft_engine::previews::title_styles::{STYLES, StyleGroup};

/// What a toolbar entry does when it is clicked (in the bar or in the "…" menu).
#[derive(Clone, Debug)]
pub(super) enum TbDo {
    Cmd(&'static str, Value),
    Fit,
    Captions,
    /// The Title button's drop-down (its rows are [`TITLE_MENU`]).
    TitleMenu,
    /// The Version button's drop-down (its rows are [`VERSION_MENU`]).
    VersionMenu,
}

/// One toolbar entry.
#[derive(Clone, Debug)]
pub(super) struct TbItem {
    /// The automation id's end (`edit.toolbar.<id>`).
    pub(super) id: &'static str,
    /// The English label: the automation label, translated where it is shown.
    pub(super) label: &'static str,
    pub(super) tip: String,
    pub(super) on: bool,
    /// An icon button.
    pub(super) icon: Option<Icon>,
    /// Starts a group: a separator before it.
    pub(super) group: bool,
    /// A caption shared by consecutive entries ("Ripple" before Track / All in the "…" menu).
    pub(super) prefix: Option<&'static str>,
    pub(super) run: TbDo,
    /// Hollistic: always in the "…" menu, never on the bar (+ Video, + Audio, the other ripple
    /// modes, Rolling Edit).
    pub(super) more: bool,
}

impl TbItem {
    pub(super) fn starts_prefix(&self, before: Option<&TbItem>) -> bool {
        self.prefix.is_some() && before.is_none_or(|b| b.prefix != self.prefix)
    }

    /// The room before the entry: its group's separator and its caption.
    pub(super) fn lead_room(&self, before: Option<&TbItem>) -> f32 {
        (if self.group && before.is_some() { 12.0 } else { 0.0 }) + if self.starts_prefix(before) { 44.0 } else { 0.0 }
    }

    pub(super) fn width(&self) -> f32 {
        match self.icon {
            Some(_) => TB_ICON_W,
            // A wide (CJK) character takes more room than a Latin one.
            None => 12.0 + crate::i18n::tr(self.label).chars().map(|c| if c.is_ascii() { 7.0 } else { 12.0 }).sum::<f32>(),
        }
    }
}

/// The Edit toolbar's entries in order: Edit | Layers, Ripple | Snap, Split | Title |
/// Marker, Remove Silence | Captions | Fit | … | Make vertical | the tools. Export and
/// the gear stay at the right end. Hollistic: one Ripple toggle; Auto Crossfade
/// is in Sequence Settings, Opacity Lines in the clip menu; Zoom to Selection is gone (Fit); the
/// entries marked `more` (+ Video, + Audio, the ripple modes, Rolling Edit) are only in the "…" menu.
pub(super) fn toolbar_items(edit: &edit_sequence::EditLayout, snapping: bool, fit_on: bool, tool: Tool, keys: ToolKeys, title_s: f64) -> Vec<TbItem> {
    let item = |id: &'static str, label: &'static str, tip: &str, on: bool, run: TbDo| TbItem {
        id,
        label,
        tip: tip.to_string(),
        on,
        icon: None,
        group: false,
        prefix: None,
        run,
        more: false,
    };
    // No Edit | Layers switch any more; the layer timeline is gone.
    let mut v = vec![];
    // Hollistic: one Ripple toggle (Off ↔ Track); Track and All are also in the "…" menu.
    let rippling = edit.ripple != RippleMode::Off;
    let mut ripple = item(
        "ripple",
        "Ripple",
        "Ripple: deleting or trimming a clip closes the gap (the \"…\" menu picks this track or all tracks) (Alt+L)",
        rippling,
        TbDo::Cmd("sequence.settings", json!({"ripple": if rippling { "off" } else { "track" }})),
    );
    ripple.group = true;
    v.push(ripple);
    v.push(item(
        "snap",
        "Snap",
        "Snap to clip edges, the playhead and markers (hold Shift to suspend)",
        snapping,
        TbDo::Cmd("view.snapping", json!({"value": !snapping})),
    ));
    let mut split = item(
        "split",
        "Split",
        &format!("Split the selected clips (or every clip) at the playhead{}", paren(&keys.split)),
        false,
        TbDo::Cmd("clip.split", json!({})),
    );
    split.group = true;
    v.push(split);
    // The length follows Settings > Editing's still length (`title_s`).
    let title_tip = if title_s == 5.0 {
        "Add a 5 s title at the playhead, on the track above the clip there".to_string()
    } else {
        format!("Add a {title_s} s title at the playhead, on the track above the clip there")
    };
    let mut title = item("title", "Title", &title_tip, false, TbDo::TitleMenu);
    title.icon = Some(Icon::TextLayer);
    v.push(title);
    let mut marker = item(
        "marker",
        "Marker",
        &format!("Add a marker at the playhead{}. Drag markers on the ruler; right-click one to rename or delete it", paren(&keys.marker)),
        false,
        TbDo::Cmd("comp.addMarker", json!({})),
    );
    marker.icon = Some(Icon::MarkerBin);
    v.push(marker);
    let mut silence = item(
        "removeSilence",
        "Remove Silence",
        "Cut the quiet stretches of the selected clips (or every clip with sound), with a live preview",
        false,
        TbDo::Cmd("edit.removeSilenceDialog", json!({})),
    );
    silence.group = true;
    v.push(silence);
    v.push(item(
        "captions",
        "Captions",
        "Auto Captions: write captions from the speech of the selected clips (or the whole sequence) (Alt+C)",
        false,
        TbDo::Captions,
    ));
    v.push(item("fit", "Fit", "Show the whole sequence", fit_on, TbDo::Fit));
    v.push(item(
        "recordVoice",
        "Record",
        "Record Voice-Over: record your voice from a microphone onto the timeline at the playhead (Alt+Shift+V)",
        false,
        TbDo::Cmd("audio.recordVoiceOver", json!({})),
    )); // Hollistic
    v.push(item(
        "recordScreen",
        "Rec Screen",
        "Record Screen: record your screen, one window or your webcam, with your microphone, onto the timeline at the playhead",
        false,
        TbDo::Cmd("record.screen", json!({})),
    )); // Hollistic
    v.push(item(
        "cleanUpVoice",
        "Clean Up Voice",
        "Clean Up Voice: YouTube loudness, less background noise, shorter pauses and a clearer voice for the selected clips (or every clip with sound)",
        false,
        TbDo::Cmd("audio.cleanUpVoiceDialog", json!({})),
    )); // Hollistic
    v.push(item(
        "splitScenes",
        "Split Scenes",
        "Split Scenes: cut the selected clips (or every clip) wherever the scene changes, in one undo step",
        false,
        TbDo::Cmd("edit.splitScenes", json!({})),
    )); // Hollistic
    // A 9:16 / 1:1 / 4:5 copy of the sequence. Review: an icon after Fit (as a text
    // button after Title it pushed Captions and Fit into the "…" menu at 1600 px).
    // Hollistic: labelled "Make vertical".
    let version = item(
        "version",
        "Make vertical",
        "Make a vertical (9:16), square (1:1) or portrait (4:5) copy of this sequence: clips reframed, captions in the safe zone, new clips fill the frame",
        false,
        TbDo::VersionMenu,
    );
    v.push(version);
    // Go to Previous / Next Edit Point (menu-only before; ↑ / ↓ with the timeline focused):
    // before the tools, so a narrow panel moves them into the "…" menu before Fit or Captions.
    for (id, label, tip, key, icon, cmd) in [
        ("prevEdit", "Previous Edit", "Go to the previous edit point", &keys.prev_edit, Icon::StepBack, "time.previousEdit"),
        ("nextEdit", "Next Edit", "Go to the next edit point", &keys.next_edit, Icon::StepFwd, "time.nextEdit"),
    ] {
        let mut it = item(id, label, &format!("{tip}{}", paren(key)), false, TbDo::Cmd(cmd, json!({})));
        it.icon = Some(icon);
        v.push(it);
    }
    // Adjustment clips — effects on it change every track below, for its length. Near the
    // end, so a narrow panel moves it into the "…" menu early (the Title menu has it too).
    let mut adjustment = item(
        "adjustment",
        "Adjustment layer",
        "Add an adjustment layer at the playhead (or over the selected clips), on a free track above them: effects you put on it change every track below it",
        false,
        TbDo::Cmd("clip.addAdjustment", json!({})),
    );
    adjustment.icon = Some(Icon::Adjustment);
    v.push(adjustment);
    // The Select | Razor tools (ids `edit.tool.select` / `edit.tool.razor` as well as
    // `edit.toolbar.tool.*`). They come last: a narrow panel moves them into the "…" menu first.
    let mut select = item(
        "tool.select",
        "Select",
        // With the Edit | Layers switch gone, the editing keys (the Edit
        // button's tip) are listed here.
        &format!(
            "Select tool{}: click and drag clips

{}",
            paren(&keys.select),
            keys.tip
        ),
        tool == Tool::Select,
        TbDo::Cmd("timeline.editTool", json!({"tool": "select"})),
    );
    select.icon = Some(Icon::Selection);
    select.group = true;
    v.push(select);
    let mut blade = item(
        "tool.razor",
        "Razor",
        &format!("Razor tool{}: click a clip to split it where you click (Shift: every track at that time)", paren(&keys.razor)),
        tool == Tool::Razor,
        TbDo::Cmd("timeline.editTool", json!({"tool": "razor"})),
    );
    blade.icon = Some(Icon::Razor);
    v.push(blade);
    // The Rolling Edit tool (an edge drag rolls the cut: both sides move).
    let mut roll = item(
        "tool.roll",
        "Rolling Edit",
        &format!("Rolling Edit tool{}: drag the cut between two touching clips to roll it (a plain drag only trims that side)", paren(&keys.roll)),
        tool == Tool::Roll,
        TbDo::Cmd("timeline.editTool", json!({"tool": "roll"})),
    );
    roll.icon = Some(Icon::Roll);
    roll.more = true;
    roll.group = true;
    v.push(roll);
    // Track Select Forward.
    let mut forward = item(
        "tool.trackForward",
        "Track Select Forward",
        &format!(
            "Track Select Forward tool{}: click or drag a clip to take it and every clip after it (Shift: only its own track)",
            paren(&keys.track_forward)
        ),
        tool == Tool::TrackForward,
        TbDo::Cmd("timeline.editTool", json!({"tool": "trackForward"})),
    );
    forward.icon = Some(Icon::TrackForward);
    forward.more = true;
    v.push(forward);
    // Hollistic: in the "…" menu only: the tracks and the ripple modes.
    for (id, label, tip, audio) in
        [("addVideo", "+ Video", "Add a video track on top", false), ("addAudio", "+ Audio", "Add an audio track at the bottom", true)]
    {
        let mut it = item(id, label, tip, false, TbDo::Cmd("tracks.add", if audio { json!({"audio": true}) } else { json!({}) }));
        it.more = true;
        it.group = !audio;
        v.push(it);
    }
    for (mode, label, id, tip) in [
        (RippleMode::Track, "This track", "ripple.track", "Ripple the track: later clips on the same tracks close up (Alt+L)"),
        (RippleMode::All, "All tracks", "ripple.all", "Ripple everything: later clips on every track and the markers follow"),
    ] {
        let mut it = item(id, label, tip, edit.ripple == mode, TbDo::Cmd("sequence.settings", json!({"ripple": id.trim_start_matches("ripple.")})));
        it.prefix = Some("Ripple");
        it.more = true;
        it.group = mode == RippleMode::Track;
        v.push(it);
    }
    v
}

/// How many toolbar entries fit between `x0` and `end`. `entries` are (the room
/// before an entry, its width); each is followed by a 4 px gap. When they do not all fit the "…"
/// button ([`OVERFLOW_W`]) takes the end, so fewer do; the rest go into its menu.
pub(super) fn toolbar_fit(entries: &[(f32, f32)], x0: f32, end: f32) -> usize {
    let used = |n: usize| x0 + entries.iter().take(n).map(|(lead, w)| lead + w + 4.0).sum::<f32>();
    if used(entries.len()) - 4.0 <= end {
        return entries.len();
    }
    (0..entries.len()).rev().find(|n| used(*n) <= end - OVERFLOW_W).unwrap_or(0)
}

/// Hollistic: [`toolbar_fit`] when the "…" button always shows (entries that live only in its
/// menu): the entries that fit before it.
pub(super) fn toolbar_fit_with_menu(entries: &[(f32, f32)], x0: f32, end: f32) -> usize {
    let used = |n: usize| x0 + entries.iter().take(n).map(|(lead, w)| lead + w + 4.0).sum::<f32>();
    (0..=entries.len()).rev().find(|n| used(*n) <= end - OVERFLOW_W).unwrap_or(0)
}

/// Draw one toolbar entry at `x` and move `x` past it; the rect when it was clicked.
pub(super) fn tb_button(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    p: &egui::Painter,
    t: &Tokens,
    bar: Rect,
    x: &mut f32,
    it: &TbItem,
    actions: &mut Vec<(String, Value)>,
) -> Option<Rect> {
    let tip = crate::i18n::tr(&it.tip);
    let w = it.width();
    let r = Rect::from_min_size(pos2(*x, bar.min.y + 5.0), vec2(w, TOOLBAR_H - 10.0));
    *x += w + 4.0;
    app.auto.add(&format!("edit.toolbar.{}", it.id), r, it.label);
    // The tools are also `edit.tool.<name>`.
    if let Some(tool) = it.id.strip_prefix("tool.") {
        app.auto.add(&format!("edit.tool.{tool}"), r, it.label);
    }
    let id = egui::Id::unique(("edit-tb", it.id));
    let (clicked, resp) = match it.icon {
        Some(icon) => {
            let resp = widgets::icon_button(ui, r, icon, it.on, t, id).on_hover_text(tip);
            (resp.clicked(), resp)
        }
        None => {
            let resp = ui.interact(r, id, Sense::click()).on_hover_text(tip);
            let bg = if it.on {
                t.accent
            } else if resp.hovered() {
                t.hover
            } else {
                t.field_bg
            };
            p.rect_filled(r, 4.0, bg);
            p.text(r.center(), Align2::CENTER_CENTER, crate::i18n::tr(it.label), Tokens::ui(11.5), if it.on { Color32::WHITE } else { t.text });
            (resp.clicked(), resp)
        }
    };
    // A button with its name for assistive technology.
    crate::a11y::button(&resp, if it.label.is_empty() { tip } else { crate::i18n::tr(it.label) }, true);
    // The Title button opens its drop-down; a row runs its command.
    if matches!(it.run, TbDo::TitleMenu) {
        if let Some((cmd, params)) = title_menu(app, &resp) {
            actions.push((cmd, params));
        }
        return None;
    }
    // The Version button opens its drop-down too.
    if matches!(it.run, TbDo::VersionMenu) {
        if let Some((cmd, params)) = version_menu(app, &resp) {
            actions.push((cmd, params));
        }
        return None;
    }
    clicked.then_some(r)
}

/// The Title drop-down's rows: the label, the command and its parameters.
/// Hollistic: Title, Lower Third, Credits, Adjustment Layer.
pub(super) const TITLE_MENU: [(&str, &str, &str); 4] = [
    ("Title", "clip.addTitle", "{}"),
    ("Lower Third", "clip.addTitle", r#"{"preset":"lowerThird"}"#),
    ("Credits", "clip.addCredits", r#"{"mode":"roll"}"#),
    ("Adjustment Layer", "clip.addAdjustment", "{}"), // Adjustment clips
];

/// The Title button's menu; the row clicked, when one was.
fn title_menu(app: &mut EffectcraftApp, resp: &egui::Response) -> Option<(String, Value)> {
    let mut pick = None;
    egui::Popup::menu(resp).style(widgets::menu_style).show(|ui| {
        ui.set_min_width(170.0);
        for (i, (label, cmd, params)) in TITLE_MENU.iter().enumerate() {
            if i == 3 {
                ui.separator();
            }
            let row = ui.button(crate::i18n::tr(label));
            app.auto.add(&format!("edit.toolbar.title.{i}"), row.rect, label);
            if row.clicked() {
                pick = Some(((*cmd).to_string(), serde_json::from_str(params).unwrap_or(Value::Null)));
                ui.close();
            }
        }
        // The ready-made styles (`titles.styles`), the titles and the lower thirds apart.
        ui.separator();
        for (name, group) in [("Title Styles", StyleGroup::Title), ("Lower Third Styles", StyleGroup::LowerThird)] {
            ui.menu_button(name, |ui| {
                for st in STYLES.iter().filter(|s| s.group == group) {
                    let row = ui.button(st.name);
                    app.auto.add(&format!("edit.toolbar.title.style.{}", st.id), row.rect, st.name);
                    if row.clicked() {
                        pick = Some(("clip.addTitle".to_string(), json!({"style": st.id})));
                        ui.close();
                    }
                }
            });
        }
    });
    pick
}

/// The Version drop-down's rows: the label and the aspect `sequence.makeVersion` gets.
pub(super) const VERSION_MENU: [(&str, &str); 3] = [("9:16 (Vertical)", "9:16"), ("1:1 (Square)", "1:1"), ("4:5 (Portrait)", "4:5")];

/// The Version button's menu; the row clicked, when one was.
fn version_menu(app: &mut EffectcraftApp, resp: &egui::Response) -> Option<(String, Value)> {
    let mut pick = None;
    egui::Popup::menu(resp).style(widgets::menu_style).show(|ui| {
        ui.set_min_width(150.0);
        for (i, (label, aspect)) in VERSION_MENU.iter().enumerate() {
            let row = ui.button(crate::i18n::tr(label));
            app.auto.add(&format!("edit.toolbar.version.{i}"), row.rect, label);
            if row.clicked() {
                pick = Some(("sequence.makeVersion".to_string(), json!({"aspect": aspect})));
                ui.close();
            }
        }
    });
    pick
}

/// What clicking toolbar entry `it` does; `anchor` is where the Captions popover opens.
pub(super) fn tb_run(
    app: &mut EffectcraftApp,
    ctx: &egui::Context,
    it: &TbItem,
    anchor: Rect,
    captions: &super::captions::Target,
    actions: &mut Vec<(String, Value)>,
) {
    match &it.run {
        TbDo::Cmd(id, params) => actions.push(((*id).to_string(), params.clone())),
        TbDo::Fit => {
            app.ui.timeline.pps = None;
            app.ui.timeline.start = 0.0;
        }
        TbDo::Captions => super::captions::popover::open(ctx, Some(anchor), captions.clone()),
        TbDo::VersionMenu => actions.push(("sequence.makeVersion".to_string(), json!({"aspect": "9:16"}))), // The "…" menu row makes the vertical one
        TbDo::TitleMenu => actions.push(("clip.addTitle".to_string(), json!({}))),                          // The "…" menu row adds a plain title
    }
}

/// The keys the Edit toolbar's tips name, read from the Edit Timeline scope (what the
/// user bound there), as prose: "S", "Alt+Left". Empty when the row has no key.
#[derive(Clone, Debug, Default)]
pub(super) struct ToolKeys {
    pub(super) tip: String,
    pub(super) split: String,
    pub(super) marker: String,
    pub(super) razor: String,
    pub(super) select: String,
    pub(super) roll: String,
    pub(super) track_forward: String,
    pub(super) prev_edit: String,
    pub(super) next_edit: String,
}

impl ToolKeys {
    pub(super) fn of(app: &EffectcraftApp) -> Self {
        let k = |command: &str, params: Value| key_hint_with(app, command, &params).map(key_words).unwrap_or_default();
        ToolKeys {
            tip: edit_keys_tip(app),
            split: k("clip.split", Value::Null),
            marker: k("comp.addMarker", Value::Null),
            razor: k("timeline.editTool", json!({"tool": "razor"})),
            select: k("timeline.editTool", json!({"tool": "select"})),
            roll: k("timeline.editTool", json!({"tool": "roll"})),
            track_forward: k("timeline.editTool", json!({"tool": "trackForward"})),
            prev_edit: k("time.previousEdit", Value::Null),
            next_edit: k("time.nextEdit", Value::Null),
        }
    }
}

/// " (S)" for a key, nothing for none.
fn paren(key: &str) -> String {
    if key.is_empty() { String::new() } else { format!(" ({key})") }
}

/// The Select tool's tooltip (the Edit button's in earlier versions): what the editing keys and gestures do. The
/// keys are the Edit Timeline scope's (not translated); the gestures' text is fixed.
pub(super) fn edit_keys_tip(app: &EffectcraftApp) -> String {
    use crate::i18n::tr;
    let k = |command: &str, params: Value| key_hint_with(app, command, &params).map(key_words).unwrap_or_else(|| "-".into());
    let shuttle = |d: &str| k("playback.shuttle", json!({ "direction": d }));
    let pair = |a: String, b: String| format!("{a} / {b}");
    [
        tr("Edit view: tracks and clips").to_string(),
        format!("{}: {}", [shuttle("reverse"), shuttle("stop"), shuttle("forward")].join(" / "), tr("play backward, stop, forward (L again: faster)")),
        format!("{}: {}", k("clip.split", Value::Null), tr("split at the playhead")),
        format!(
            "{}: {}",
            pair(k("clip.trimToTime", json!({"edge": "in"})), k("clip.trimToTime", json!({"edge": "out"}))),
            tr("trim the start / end of the selected clips to the playhead")
        ),
        format!("{}: {}", pair(k("clip.rippleTrimIn", Value::Null), k("clip.rippleTrimOut", Value::Null)), tr("the same, closing the gap")),
        format!("{}: {}", pair(k("time.previousEdit", Value::Null), k("time.nextEdit", Value::Null)), tr("jump to the previous / next edit")),
        format!(
            "{}: {}",
            pair(k("clip.nudge", json!({"frames": -1})), k("clip.nudge", json!({"frames": 1}))),
            tr("nudge the selected clips 1 frame (Shift: 10)")
        ),
        format!("Ctrl+drag: {}", tr("an edge stretches the clip's speed; the body moves it ignoring its links; empty space box-selects")),
        format!("Alt+drag: {}", tr("slip the clip's contents (with Ctrl: slide the clip between its neighbours)")),
    ]
    .join(
        "
",
    )
}

/// The hint over the lanes of a sequence with no clips: what to do, with the two ways in.
pub(super) fn empty_hint(app: &mut EffectcraftApp, ui: &mut egui::Ui, t: &Tokens, lanes: Rect, actions: &mut Vec<(String, Value)>) {
    let c = lanes.center();
    let hint = Rect::from_center_size(c, vec2(300.0, 76.0));
    let p = ui.painter().with_clip_rect(lanes);
    p.rect_filled(hint, 8.0, t.panel_bg.gamma_multiply(0.92));
    p.text(pos2(c.x, hint.min.y + 20.0), Align2::CENTER_CENTER, crate::i18n::tr("Drag media here, or"), Tokens::ui(12.0), t.text_dim);
    app.auto.add("edit.emptyHint", hint, "Drag media here, or");
    let import = Rect::from_center_size(pos2(c.x - 64.0, hint.max.y - 24.0), vec2(112.0, 28.0));
    if widgets::text_button(ui, import, crate::i18n::tr("Import..."), true, t, egui::Id::unique("edit-empty-import")).clicked() {
        actions.push(("file.import".into(), json!({})));
    }
    app.auto.add("edit.emptyHint.import", import, "Import");
    let title = Rect::from_center_size(pos2(c.x + 64.0, hint.max.y - 24.0), vec2(112.0, 28.0));
    if widgets::text_button(ui, title, crate::i18n::tr("New Title"), false, t, egui::Id::unique("edit-empty-title")).clicked() {
        actions.push(("clip.addTitle".into(), json!({})));
    }
    app.auto.add("edit.emptyHint.title", title, "New Title");
}
