//! A command built from several commands is one undo step at any undo-levels limit.
//!
//! `Session::collapse_undo` (upstream) folds the steps recorded since a snapshot, but each
//! sub-step trims the user's oldest steps at the limit, and with a limit no bigger than the number
//! of sub-steps the snapshot's step is gone and nothing folds. This helper takes the history before
//! the sub-steps (`history.clone()`: a few `Arc`s) and, at the end, puts it back and records one
//! step, as `cmd::app_more::grouped` and `edit.rangeToSequence` do.

use std::sync::Arc;

use effectcraft_project::Project;

use crate::{History, Session};

impl Session {
    /// Fold everything a command did since `snap` (the project) and `history` (a clone of the
    /// history, both taken before its first sub-step) into one undo step named `name`: the history
    /// goes back to `history` and, when the project changed, one step to `snap` is recorded on it.
    /// A command that changed nothing leaves the history as it was.
    pub fn fold_undo(&mut self, name: &str, snap: &Arc<Project>, history: History) {
        let changed = !Arc::ptr_eq(&self.project, snap);
        self.history = history;
        self.history.merge_key = None;
        if changed {
            let levels = self.prefs.general.undo_levels.max(1) as usize;
            self.history.record(name, snap.clone(), levels);
        }
    }

    /// The failure side of [`Session::fold_undo`]: everything a command did
    /// since `snap` and `history` is taken back, the project as an Undo would (selections, the
    /// on-canvas editor) and the history exactly as it was. Folding and then undoing cost the user
    /// their oldest step at the undo-levels limit and turned their Redo into a History-panel branch.
    pub fn rollback_undo(&mut self, name: &str, snap: &Arc<Project>, history: History) {
        self.history = history;
        if Arc::ptr_eq(&self.project, snap) {
            return;
        }
        // A step back to `snap` pushed as it is (no `record`: that would trim and branch), undone.
        self.history.undo.push((name.to_string(), snap.clone()));
        if self.undo() {
            self.history.redo.pop();
        }
    }
}
