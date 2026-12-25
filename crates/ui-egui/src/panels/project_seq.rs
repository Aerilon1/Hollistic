//! The Project panel tells sequences from compositions and offers the sequence
//! actions. `project.rs` calls in here at the Type cell, the icon, the name text, the item
//! menu, the empty-area menu and the footer, one line each, so upstream's panel stays close to
//! its original. the name sort's natural order lives here too, for the same reason.

use effectcraft_engine::project::{Item, ItemKind, Project};
use egui::{Color32, FontId, Painter, Rect, pos2, vec2};
use serde_json::{Value, json};

use crate::theme::Tokens;

/// The Project folder an import goes into: the selected folder, or the folder of the
/// selected item (as After Effects); `None` = the root.
pub fn import_folder(app: &crate::EffectcraftApp) -> Option<u64> {
    let selected = app.session.state.project_selection.first().copied();
    super::project::drop_folder(&app.session.project, selected).map(|f| f.0)
}

/// The Project folder files dropped from outside at `pos` go into: the folder row
/// under the pointer, else the [`import_folder`] when the pointer is over the Project panel; `None`
/// elsewhere (the import keeps its own destination).
pub fn drop_import_folder(app: &crate::EffectcraftApp, pos: Option<egui::Pos2>) -> Option<u64> {
    let pos = pos?;
    let hit = |e: &crate::automation::Element| Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])).contains(pos);
    if !app.auto.elements.iter().any(|e| e.id == "panel.Project" && hit(e)) {
        return None;
    }
    let row = app.auto.elements.iter().filter(|e| hit(e)).find_map(|e| e.id.strip_prefix("project.item.")?.parse::<u64>().ok());
    row.filter(|id| app.session.project.item(effectcraft_engine::project::ItemId(*id)).is_some_and(|i| i.is_folder())).or_else(|| import_folder(app))
}

/// Files dropped from outside while the pointer position was unknown.
#[derive(Clone)]
struct WaitingDrop {
    params: Value,
    /// `ctx.input().time` of the drop.
    since: f64,
}

fn waiting_drop_id() -> egui::Id {
    egui::Id::unique("project-drop-import-waiting")
}

/// How long a drop waits for a pointer position before it imports without one (seconds; as the
/// Edit timeline's drop).
const DROP_WAIT: f64 = 0.3;

/// The `file.import` params of a window drop, with its Project folder
/// ([`drop_import_folder`] at the pointer). An OLE drag from Explorer can leave no pointer position
/// at the drop (egui clears it when the pointer leaves the window), so the folder row it
/// landed on isn't known: such a drop returns `None` and waits for the first position after it
/// ([`waiting_drop_import`]). A drop that adds layers goes now.
pub fn drop_import(app: &crate::EffectcraftApp, ctx: &egui::Context, mut params: Value) -> Option<Value> {
    let pos = ctx.input(|i| i.pointer.hover_pos());
    if pos.is_none() && params.get("addToComp") != Some(&Value::Bool(true)) {
        let since = ctx.input(|i| i.time);
        let waiting = match ctx.data(|d| d.get_temp::<WaitingDrop>(waiting_drop_id())) {
            // A second drop while one waits joins it.
            Some(mut w) => {
                let more = params.get("paths").and_then(Value::as_array).cloned().unwrap_or_default();
                if let Some(paths) = w.params.get_mut("paths").and_then(Value::as_array_mut) {
                    paths.extend(more);
                }
                w
            }
            None => WaitingDrop { params, since },
        };
        ctx.data_mut(|d| d.insert_temp(waiting_drop_id(), waiting));
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
        return None;
    }
    if let Some(folder) = drop_import_folder(app, pos) {
        params["folder"] = json!(folder);
    }
    Some(params)
}

/// Every frame: the waiting drop's `file.import` params once a pointer
/// position is known (its Project folder from there), or after [`DROP_WAIT`] without one.
pub fn waiting_drop_import(app: &crate::EffectcraftApp, ctx: &egui::Context) -> Option<Value> {
    let w = ctx.data(|d| d.get_temp::<WaitingDrop>(waiting_drop_id()))?;
    let pos = ctx.input(|i| i.pointer.hover_pos());
    if pos.is_none() && ctx.input(|i| i.time) - w.since < DROP_WAIT {
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
        return None;
    }
    ctx.data_mut(|d| d.remove::<WaitingDrop>(waiting_drop_id()));
    let mut params = w.params;
    if let Some(folder) = drop_import_folder(app, pos) {
        params["folder"] = json!(folder);
    }
    Some(params)
}

/// The item is a composition with Edit-mode tracks.
pub fn is_sequence(it: &Item) -> bool {
    matches!(&it.kind, ItemKind::Comp(c) if c.edit.is_some())
}

/// The right-click row that opens the item's settings: a sequence says so.
pub fn settings_label(it: &Item) -> &'static str {
    if is_sequence(it) { "Sequence Settings…" } else { "Timeline Settings…" }
}

/// The item is the project's master sequence (Project Setup's, Export's default).
pub fn is_master(project: &Project, it: &Item) -> bool {
    is_sequence(it) && project.settings.master == Some(it.id)
}

/// The Type column's text: "Sequence" for a sequence, the item's own type otherwise.
pub fn type_name(it: &Item) -> String {
    if is_sequence(it) { crate::i18n::tr("Sequence").to_string() } else { type_key(it).to_string() }
}

/// The item was made by Make Subclip.
pub fn is_subclip(it: &Item) -> bool {
    matches!(&it.kind, ItemKind::Footage(f) if effectcraft_engine::commands::footage_marks::is_subclip(f))
}

/// What the Type column sorts by: sequences sort together, apart from compositions.
pub fn type_key(it: &Item) -> &'static str {
    if is_sequence(it) {
        "Sequence"
    } else if is_subclip(it) {
        "Subclip"
    } else {
        it.type_name()
    }
}

/// The name's font: the master sequence's is semibold.
pub fn name_font(project: &Project, it: &Item) -> FontId {
    if is_master(project, it) { Tokens::semibold(12.0) } else { Tokens::ui(12.0) }
}

/// A small badge of track bars over a composition icon (or the New Composition button), which
/// marks it as a sequence.
pub fn badge(p: &Painter, icon: Rect, t: &Tokens) {
    let w = (icon.width() * 0.62).max(6.0);
    let h = 7.0;
    let area = Rect::from_min_size(pos2(icon.max.x - w + 1.0, icon.max.y - h + 1.0), vec2(w, h));
    p.rect_filled(area, 1.0, t.panel_bg);
    for (k, len) in [0.9f32, 0.55, 0.75].into_iter().enumerate() {
        let y = area.min.y + 1.0 + k as f32 * 2.0;
        let bar = Rect::from_min_size(pos2(area.min.x + 1.0, y), vec2((w - 2.0) * len, 1.2));
        p.rect_filled(bar, 0.0, if k == 1 { t.accent } else { Color32::from_gray(0xd0) });
    }
}

/// The badge over an item's icon in the Project panel: a sequence's
/// track bars, a subclip's In / Out brackets.
pub fn item_badge(p: &Painter, icon: Rect, it: &Item, t: &Tokens) {
    if is_sequence(it) {
        badge(p, icon, t);
    } else if is_subclip(it) {
        let area = Rect::from_min_size(pos2(icon.max.x - 7.0, icon.max.y - 6.0), vec2(8.0, 7.0));
        p.rect_filled(area, 1.0, t.panel_bg);
        let s = egui::Stroke::new(1.2, t.accent);
        let (x0, x1, y0, y1) = (area.min.x + 1.0, area.max.x - 1.0, area.min.y + 1.0, area.max.y - 1.0);
        p.line(vec![pos2(x0 + 2.0, y0), pos2(x0, y0), pos2(x0, y1), pos2(x0 + 2.0, y1)], s);
        p.line(vec![pos2(x1 - 2.0, y0), pos2(x1, y0), pos2(x1, y1), pos2(x1 - 2.0, y1)], s);
    }
}

/// The item menu's sequence rows for a composition: open it in a view, make it the master, convert
/// it. `actions` are the commands the panel runs after the frame.
pub fn item_rows(ui: &mut egui::Ui, project: &Project, it: &Item, actions: &mut Vec<(String, Value)>) {
    if !matches!(it.kind, ItemKind::Comp(_)) {
        return;
    }
    let comp = it.id.0;
    let sequence = is_sequence(it);
    let mut row = |ui: &mut egui::Ui, label: &str, commands: Vec<(&str, Value)>| {
        let b = ui.button(crate::i18n::tr(label));
        if b.clicked() {
            actions.extend(commands.into_iter().map(|(c, p)| (c.to_string(), p)));
            ui.close();
        }
    };
    if sequence {
        // No Open in Edit / Layer View (Open Composition opens it on its
        // tracks) and no Convert to Composition (nothing could edit it as one now).
        if !is_master(project, it) {
            row(ui, "Set as Master Sequence", vec![("sequence.setMaster", json!({"comp": comp}))]);
        }
    } else {
        // Converting opens it.
        row(ui, "Convert to Sequence", vec![("sequence.convert", json!({"comp": comp, "on": true})), ("comp.open", json!({"comp": comp}))]);
    }
}

/// The empty-area menu's New Sequence…
pub fn empty_rows(ui: &mut egui::Ui, actions: &mut Vec<(String, Value)>) {
    let label = crate::i18n::tr("New Sequence…");
    let b = ui.button(label);
    if b.clicked() {
        actions.push(("sequence.new".into(), json!({})));
        ui.close();
    }
}

/// The ids of the project's sequences (for the Editing workspace switch).
pub fn sequence_ids(project: &Project) -> Vec<u64> {
    project.comps().filter(|(_, c)| c.edit.is_some()).map(|(id, _)| id.0).collect()
}

/// case-insensitive name order where digit runs compare as numbers (bars2 < bars10).
/// Names equal that way (bars02 / bars2, Clip / clip) fall back to their plain order, so the sort
/// never depends on the order the items were added in.
pub fn natural_name_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    natural_cmp(a, b).then_with(|| a.to_lowercase().cmp(&b.to_lowercase())).then_with(|| a.cmp(b))
}

fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let (mut a, mut b) = (a.chars().flat_map(char::to_lowercase).peekable(), b.chars().flat_map(char::to_lowercase).peekable());
    loop {
        match (a.peek().copied(), b.peek().copied()) {
            (None, None) => return std::cmp::Ordering::Equal,
            (None, _) => return std::cmp::Ordering::Less,
            (_, None) => return std::cmp::Ordering::Greater,
            (Some(x), Some(y)) if x.is_ascii_digit() && y.is_ascii_digit() => {
                let run = |it: &mut std::iter::Peekable<_>| {
                    let mut digits = String::new();
                    while let Some(d) = std::iter::Peekable::next_if(it, |c: &char| c.is_ascii_digit()) {
                        digits.push(d);
                    }
                    digits.trim_start_matches('0').to_owned()
                };
                let (da, db) = (run(&mut a), run(&mut b));
                let o = da.len().cmp(&db.len()).then_with(|| da.cmp(&db));
                if o != std::cmp::Ordering::Equal {
                    return o;
                }
            }
            (Some(x), Some(y)) => {
                if x != y {
                    return x.cmp(&y);
                }
                a.next();
                b.next();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::Session;
    use effectcraft_engine::project::ItemId;

    fn sequence_project() -> (Session, ItemId, ItemId) {
        let mut s = Session::default();
        s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
        let master = s.active_comp_id().unwrap();
        let comp = ItemId(s.execute("comp.new", json!({"name": "Plain", "width": 64, "height": 36, "duration": 2})).unwrap()["comp"].as_u64().unwrap());
        s.execute("sequence.convert", json!({"comp": comp.0, "on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
        (s, master, comp)
    }

    /// The Project panel settings row says "Sequence Settings…" for a sequence.
    #[test]
    fn the_settings_row_names_a_sequence() {
        let (s, master, comp) = sequence_project();
        let label = |id| settings_label(s.project.item(id).unwrap());
        assert_eq!(label(master), "Sequence Settings…");
        assert_eq!(label(comp), "Timeline Settings…");
    }

    /// An import goes into the selected folder (or the selected item's folder); files
    /// dropped from outside go into the folder row under the pointer, else the selected folder when
    /// the pointer is over the Project panel, else nowhere in particular.
    #[test]
    fn imports_go_into_the_selected_or_dropped_on_project_folder() {
        let mut app = crate::EffectcraftApp::new(Session::default());
        let folder = |app: &mut crate::EffectcraftApp, name: &str| {
            ItemId(app.session.execute("project.newFolder", json!({"name": name})).unwrap()["item"].as_u64().unwrap())
        };
        let (a, b) = (folder(&mut app, "A"), folder(&mut app, "B"));
        let comp = ItemId(app.session.execute("comp.new", json!({"name": "C", "width": 64, "height": 36, "duration": 2})).unwrap()["comp"].as_u64().unwrap());
        app.session.execute("project.move", json!({"items": [comp.0], "folder": a.0})).unwrap();
        app.session.state.project_selection = vec![];
        assert_eq!(import_folder(&app), None, "nothing selected: the root");
        app.session.state.project_selection = vec![b];
        assert_eq!(import_folder(&app), Some(b.0));
        app.session.state.project_selection = vec![comp];
        assert_eq!(import_folder(&app), Some(a.0), "a selected item: its folder");
        app.auto.add("panel.Project", Rect::from_min_size(pos2(0.0, 0.0), vec2(200.0, 300.0)), "Project");
        app.auto.add(&format!("project.item.{}", b.0), Rect::from_min_size(pos2(0.0, 40.0), vec2(200.0, 20.0)), "B");
        app.auto.add(&format!("project.item.{}.name", a.0), Rect::from_min_size(pos2(0.0, 80.0), vec2(200.0, 20.0)), "A");
        let at = |x: f32, y: f32| Some(pos2(x, y));
        assert_eq!(drop_import_folder(&app, at(10.0, 45.0)), Some(b.0), "on a folder row");
        assert_eq!(drop_import_folder(&app, at(10.0, 200.0)), Some(a.0), "elsewhere on the panel: the selected folder");
        assert_eq!(drop_import_folder(&app, at(500.0, 45.0)), None, "outside the panel");
        assert_eq!(drop_import_folder(&app, None), None);
    }

    /// A drop without a pointer position (an OLE drag from Explorer) waits for
    /// the first position after it to find its folder row (it went to the root), and imports
    /// without a folder after the wait.
    #[test]
    fn a_drop_without_a_pointer_position_waits_for_one() {
        let mut app = crate::EffectcraftApp::new(Session::default());
        let [a, b] = ["A", "B"].map(|n| ItemId(app.session.execute("project.newFolder", json!({"name": n})).unwrap()["item"].as_u64().unwrap()));
        app.session.state.project_selection = vec![];
        app.auto.add("panel.Project", Rect::from_min_size(pos2(0.0, 0.0), vec2(200.0, 300.0)), "Project");
        app.auto.add(&format!("project.item.{}", a.0), Rect::from_min_size(pos2(0.0, 40.0), vec2(200.0, 20.0)), "A");
        app.auto.add(&format!("project.item.{}", b.0), Rect::from_min_size(pos2(0.0, 80.0), vec2(200.0, 20.0)), "B");
        let ctx = egui::Context::default();
        let frame = |ctx: &egui::Context, time: f64, events: Vec<egui::Event>, f: &mut dyn FnMut(&egui::Context)| {
            ctx.run_ui(egui::RawInput { time: Some(time), events, ..Default::default() }, |ui| f(ui.ctx())).textures_delta.clear();
        };
        let drop = json!({"paths": ["C:/x/a.wav"], "drag": true, "addToComp": false});
        // The pointer leaves the window (over folder A), then the files are dropped.
        frame(&ctx, 0.0, vec![egui::Event::PointerMoved(pos2(10.0, 45.0)), egui::Event::PointerGone], &mut |_| {});
        let mut now = Some(json!(null));
        frame(&ctx, 0.1, vec![], &mut |ctx| now = drop_import(&app, ctx, drop.clone()));
        assert_eq!(now, None, "it waits");
        // A second drop joins it; the first position is over folder B.
        frame(&ctx, 0.15, vec![], &mut |ctx| now = drop_import(&app, ctx, json!({"paths": ["C:/x/b.wav"]})));
        assert_eq!(now, None);
        let mut got = None;
        frame(&ctx, 0.2, vec![egui::Event::PointerMoved(pos2(10.0, 85.0))], &mut |ctx| got = waiting_drop_import(&app, ctx));
        let got = got.expect("imports at the first position");
        assert_eq!(got["folder"], json!(b.0), "{got}");
        assert_eq!(got["paths"], json!(["C:/x/a.wav", "C:/x/b.wav"]));
        // Without a position for 0.3 s, it imports where it would have (no folder).
        frame(&ctx, 1.0, vec![egui::Event::PointerGone], &mut |ctx| now = drop_import(&app, ctx, drop.clone()));
        assert_eq!(now, None);
        let mut got = None;
        frame(&ctx, 1.1, vec![], &mut |ctx| got = waiting_drop_import(&app, ctx));
        assert_eq!(got, None, "still waiting");
        frame(&ctx, 1.5, vec![], &mut |ctx| got = waiting_drop_import(&app, ctx));
        assert_eq!(got, Some(drop.clone()));
        // With a position the folder is decided at once.
        frame(&ctx, 2.0, vec![egui::Event::PointerMoved(pos2(10.0, 45.0))], &mut |ctx| now = drop_import(&app, ctx, drop.clone()));
        assert_eq!(now.map(|p| p["folder"].clone()), Some(json!(a.0)));
    }

    /// The Type cell reads "Sequence" for a sequence (and sorts with the sequences), the item's own
    /// type for anything else.
    #[test]
    fn a_sequences_type_reads_sequence_and_sorts_with_sequences() {
        let (s, master, comp) = sequence_project();
        let (m, c) = (s.project.item(master).unwrap(), s.project.item(comp).unwrap());
        assert!(is_sequence(m) && !is_sequence(c));
        assert_eq!((type_name(m), type_name(c)), ("Sequence".to_string(), "Composition".to_string()));
        assert_eq!((type_key(m), type_key(c)), ("Sequence", "Composition"));
        let mut items = vec![m, c];
        crate::panels::project::sort_items(&mut items, "type", false);
        assert_eq!(items[0].id, comp, "Composition sorts before Sequence");
    }

    /// The Project panel's name sort is natural (bars2 before bars10), ignores case,
    /// and names equal that way (bars02 / bars2) sort the same whatever order they were added in.
    #[test]
    fn name_sort_is_natural() {
        use effectcraft_color::Label;
        let order = |names: &[&str], desc: bool| {
            let mut project = Project::default();
            for n in names {
                project.add_item(n, Label::Aqua, None, ItemKind::Folder);
            }
            let mut rows = project.children(None);
            crate::panels::project::sort_items(&mut rows, "name", desc);
            rows.iter().map(|i| i.name.clone()).collect::<Vec<_>>()
        };
        assert_eq!(order(&["bars10", "Bars2", "bars1", "bars02b", "clip"], false), ["bars1", "Bars2", "bars02b", "bars10", "clip"]);
        assert_eq!(order(&["bars10", "Bars2", "bars1", "bars02b", "clip"], true), ["clip", "bars10", "bars02b", "Bars2", "bars1"]);
        let tied = ["bars2", "bars02", "Clip", "clip", "été 3", "Été 10", "x99999999999999999999999", "x2"];
        let want = ["bars02", "bars2", "Clip", "clip", "x2", "x99999999999999999999999", "été 3", "Été 10"];
        assert_eq!(order(&tied, false), want);
        let mut back = tied;
        back.reverse();
        assert_eq!(order(&back, false), want, "the same order whatever order they were added in");
    }

    /// Only the master sequence is drawn semibold.
    #[test]
    fn the_master_sequences_name_is_bold() {
        let (mut s, master, comp) = sequence_project();
        let second = ItemId(s.execute("sequence.new", json!({"name": "Second", "open": false})).unwrap()["comp"].as_u64().unwrap());
        let font = |s: &Session, id: ItemId| name_font(&s.project, s.project.item(id).unwrap());
        assert_eq!(font(&s, master), Tokens::semibold(12.0));
        assert_eq!(font(&s, second), Tokens::ui(12.0), "a sequence that isn't the master");
        assert_eq!(font(&s, comp), Tokens::ui(12.0), "a composition");
        s.execute("sequence.setMaster", json!({"comp": second.0})).unwrap();
        assert_eq!(font(&s, second), Tokens::semibold(12.0));
        assert_eq!(font(&s, master), Tokens::ui(12.0));
        assert_eq!(sequence_ids(&s.project), vec![master.0, second.0]);
    }
}
