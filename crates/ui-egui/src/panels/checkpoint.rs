//! The project and undo history as a dialog found them, for a Cancel that rolls its live edits
//! back (the Gradient Editor, live previews). moved here from the Layer Style dialog,
//! which is gone.

use effectcraft_engine::commands::text_edit::active_editor_snapshot;

use crate::EffectcraftApp;

/// The project and undo history as a dialog found them, for a Cancel that rolls its live edits back.
#[derive(Clone)]
pub(crate) struct Checkpoint {
    pub(crate) project: std::sync::Arc<effectcraft_engine::project::Project>,
    pub(crate) history: effectcraft_engine::history::History,
}

impl std::fmt::Debug for Checkpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Checkpoint").field("undo_steps", &self.history.undo.len()).finish_non_exhaustive()
    }
}

pub(crate) fn checkpoint(app: &mut EffectcraftApp) -> Checkpoint {
    app.session.history.merge_key = None;
    Checkpoint { project: app.session.project.clone(), history: app.session.history.clone() }
}

/// Put the project and undo history back as `checkpoint` has them (nothing happens when nothing
/// changed since).
pub(crate) fn restore(app: &mut EffectcraftApp, checkpoint: Checkpoint) {
    let changed = !std::sync::Arc::ptr_eq(&app.session.project, &checkpoint.project);
    if changed {
        // Snapshot only when Cancel has something to restore: opening and cancelling without
        // edits must not copy the whole TextDoc.
        let edited = active_editor_snapshot(&app.session);
        app.session.project = checkpoint.project;
        app.session.history = checkpoint.history;
        app.session.sanitize_after_replacement(edited.as_ref());
        app.session.bump();
    } else {
        // No edit was committed, so nothing can have become invalid. In particular, do not
        // call sanitize_state here: its text-edit cleanup clones the whole TextDoc.
        app.session.history = checkpoint.history;
    }
    app.session.history.merge_key = None;
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::Session;
    use effectcraft_engine::commands::text_edit::layer_doc;
    use effectcraft_engine::project::LayerId;
    use serde_json::json;

    fn editing_app() -> (EffectcraftApp, u64) {
        let mut s = Session::default();
        s.execute("comp.new", json!({"name": "Styles", "width": 320, "height": 180, "duration": 1})).unwrap();
        let lid = s.execute("layer.newText", json!({"text": "abcdef"})).unwrap()["layer"].as_u64().unwrap();
        s.execute("text.edit", json!({"layer": lid, "caret": 3})).unwrap();
        (EffectcraftApp::new(s), lid)
    }

    fn editor_state(app: &EffectcraftApp) -> Option<(LayerId, u64, usize, usize)> {
        app.session.state.text_edit.as_ref().map(|e| (e.layer, e.session, e.anchor, e.caret))
    }

    #[test]
    fn restore_keeps_an_open_text_editor_when_the_edits_did_not_change_its_text() {
        let (mut app, lid) = editing_app();
        let cp = checkpoint(&mut app);
        // A live preview edit changes the project but not the edited Source Text.
        app.session.execute("prop.set", json!({"layer": lid, "path": "transform/opacity", "value": 40})).unwrap();
        let before = editor_state(&app);
        assert!(before.is_some());

        restore(&mut app, cp);
        assert_eq!(editor_state(&app), before, "Cancel keeps an editor whose document it did not replace");
    }

    #[test]
    fn restore_without_an_edit_keeps_the_open_editor_and_its_document_untouched() {
        let (mut app, _) = editing_app();
        let cp = checkpoint(&mut app);
        let before = editor_state(&app);
        let project = app.session.project.clone();
        let undo = app.session.history.undo.len();
        assert!(before.is_some());

        restore(&mut app, cp);
        assert!(std::sync::Arc::ptr_eq(&app.session.project, &project), "a no-op Cancel restores the same project");
        assert_eq!(app.session.history.undo.len(), undo, "and the same undo history");
        assert_eq!(editor_state(&app), before, "and leaves the open editor untouched");
    }

    #[test]
    fn restore_replaces_an_open_text_editor_when_the_preview_changed_its_text() {
        let (mut app, lid) = editing_app();
        let cp = checkpoint(&mut app);
        app.session.execute("layer.setText", json!({"layer": lid, "text": "ab"})).unwrap();
        let preview = editor_state(&app).expect("still editing");
        assert_eq!(layer_doc(&app.session, LayerId(lid)).unwrap().text, "ab");

        restore(&mut app, cp);
        let restored = editor_state(&app).expect("the editor survives the rollback");
        assert_eq!(layer_doc(&app.session, LayerId(lid)).unwrap().text, "abcdef", "Cancel restores the pre-dialog text");
        assert_ne!(restored.1, preview.1, "the restored editor starts a new epoch");
        assert_eq!((restored.2, restored.3), (2, 2), "the caret stays in the restored document");
    }
}
