//! A greyed menu row says why, and a panel's right-click rows that come from the
//! menu bar line up with the panel's own rows (no check-mark gutter).

use super::{EffectcraftApp, MenuEntry};

/// Why `e` is greyed, as the tooltip shows it: the `Err` text of its command's `enabled` check as
/// a sentence ("Select a layer first."), `None` when the row is enabled or the UI's own override
/// (Project-panel edit rows, render queue) greyed it with no command reason.
pub(crate) fn entry_disabled_reason(app: &EffectcraftApp, e: &MenuEntry) -> Option<String> {
    if super::entry_enabled(app, e) {
        return None;
    }
    let spec = effectcraft_engine::commands::find(&e.command)?;
    (spec.enabled)(&app.session).err().filter(|m| !m.trim().is_empty()).map(|m| sentence(crate::i18n::tr(m.trim())))
}

/// [`entry_disabled_reason`] by command id (the menu bar's first entry of that command), for tests
/// and the control client.
pub fn menu_disabled_reason(app: &EffectcraftApp, command: &str) -> Option<String> {
    let (_, e) = effectcraft_engine::menus::entries().into_iter().find(|(_, e)| e.command == command)?;
    entry_disabled_reason(app, e)
}

/// "select a layer first" → "Select a layer first." (the fork's other greyed-control tooltips).
pub(super) fn sentence(s: &str) -> String {
    let mut c = s.chars();
    let mut out: String = c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default();
    if !out.ends_with(['.', '!', '?']) {
        out.push('.');
    }
    out
}

fn plain_id() -> egui::Id {
    egui::Id::unique("custom-2560-plain-rows")
}

/// While set, the rows [`super::bar`] draws skip the check-mark gutter (a panel's context menu).
pub(crate) fn set_plain_rows(ctx: &egui::Context, on: bool) {
    ctx.data_mut(|d| d.insert_temp(plain_id(), on));
}

pub(crate) fn plain_rows(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(plain_id())).unwrap_or(false)
}

/// `add` drawn as a panel's context-menu rows (see [`set_plain_rows`]).
pub(crate) fn plain_rows_in<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    set_plain_rows(ui.ctx(), true);
    let r = add(ui);
    set_plain_rows(ui.ctx(), false);
    r
}

/// A menu-bar-derived row's atoms: upstream's check-mark column (`gutter`) first, but none in a
/// panel's context menu (an empty atom would still cost its gap).
pub(crate) fn row_atoms<'a>(ctx: &egui::Context, gutter: egui::Atom<'a>, rest: impl egui::IntoAtoms<'a>) -> egui::Atoms<'a> {
    let mut atoms = egui::Atoms::new(rest);
    if !plain_rows(ctx) {
        atoms.push_left(gutter);
    }
    atoms
}

/// `r` (a menu row for `e`) with its disabled reason as hover text when it is greyed. The reason is
/// looked up only while the pointer is over the greyed row (egui's own condition for a disabled
/// tooltip), not for every row of an open menu every frame.
pub(crate) fn with_reason(app: &EffectcraftApp, e: &MenuEntry, r: egui::Response) -> egui::Response {
    if r.enabled() || !r.ctx.rect_contains_pointer(r.layer_id, r.rect) {
        return r;
    }
    match entry_disabled_reason(app, e) {
        Some(why) => r.on_disabled_hover_text(why),
        None => r,
    }
}
