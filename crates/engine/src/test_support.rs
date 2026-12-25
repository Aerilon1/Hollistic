//! What the fork's integration tests (`tests/it`) need from this crate that is not part of
//! its public API: `pub` doors to `pub(crate)` items, and the small helpers that lived in the
//! library's own `#[cfg(test)]` modules (`tests_stubs`, `tests_roto`), which an integration test
//! binary does not get. Not for production code. Hidden from the docs.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// The estimator slot, the process-wide depth caches and the flow caches are shared: tests that use
/// them take turns on this lock, and so does Edit ▸ Purge (`edit.purge`, `cache.purge` with the flow
/// kind), which drops what those tests read back. Nothing else takes it, so outside tests it is
/// always free.
pub static DEPTH_TURN: Mutex<()> = Mutex::new(());

/// Takes [`DEPTH_TURN`]; a poisoned lock (a test that panicked while holding it) is still usable.
pub fn depth_turn() -> MutexGuard<'static, ()> {
    DEPTH_TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An output path that is absolute on every platform. `/tmp/...` has no drive letter on Windows,
/// where it means "the current drive" to the OS but resolves against the home folder's drive in
/// the render queue, so a test cannot know which drive to expect. (A copy of `tests_stubs::tmp_out`.)
pub fn tmp_out(rel: &str) -> String {
    let base = std::env::temp_dir().join("effectcraft-rq-tests");
    rel.split('/').fold(base, |p, part| p.join(part)).to_string_lossy().into_owned()
}

/// Failed AI steps are counted per process (`render::ai::failures`), and an export stops when the
/// count moves while it runs (`AiFailWatch`). A test that makes an AI step fail on purpose holds
/// this lock, and so does a test whose export must finish `Done`, so the one never stops the other
/// when they run in parallel. (A copy of `tests_stubs::ai_failure_lock`.)
pub fn ai_failure_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Keeps cache/model mutation tests from clearing segmentations under another fixture. The test
/// runner gives each test its own thread; the guard lives until that thread exits. (A copy of
/// `tests_roto::hold_roto_cache_test_lock`.)
pub fn hold_roto_cache_test_lock() {
    use std::cell::RefCell;
    static LOCK: Mutex<()> = Mutex::new(());
    thread_local! {
        static HELD: RefCell<Option<MutexGuard<'static, ()>>> = const { RefCell::new(None) };
    }
    HELD.with(|h| {
        if h.borrow().is_none() {
            *h.borrow_mut() = Some(LOCK.lock().unwrap_or_else(PoisonError::into_inner));
        }
    });
}

/// [`commands::layer_mut`](crate::commands) (the mutable layer `lid` of comp `cid`, or the usual error).
pub fn layer_mut(
    p: &mut effectcraft_project::Project,
    cid: effectcraft_project::ItemId,
    lid: effectcraft_project::LayerId,
) -> crate::Result<&mut effectcraft_project::Layer> {
    crate::commands::layer_mut(p, cid, lid)
}

/// `commands::app_more::grouped`: run `f` as one undo step named `label`; on error the project is restored.
pub fn grouped<T>(s: &mut crate::Session, label: &str, f: impl FnOnce(&mut crate::Session) -> crate::Result<T>) -> crate::Result<T> {
    crate::commands::app_more::grouped(s, label, f)
}

/// `commands::comp_more::encode_png`: straight 8-bit RGBA as PNG.
pub fn encode_png(rgba: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    crate::commands::comp_more::encode_png(rgba, w, h)
}

/// The parsed built-in animation preset library (`anim.builtinPresets`), parsed once per process.
pub fn builtin_preset_library() -> &'static [serde_json::Value] {
    crate::commands::builtin_preset_library()
}

/// `Session::drop_tasks`.
pub fn drop_tasks(s: &mut crate::Session) {
    s.drop_tasks();
}

/// Background tasks of dropped sessions whose work hasn't ended (an earlier test's:
/// the UI tests' turn waits for them).
pub fn orphan_tasks() -> usize {
    crate::jobs::orphan_tasks()
}

/// The Warp Stabilizer / 3D Camera Tracker key an upstream build saves
/// (`analysis::frames_key::analysis_key`), as a project made there carries it.
pub fn upstream_analysis_key(
    p: &effectcraft_project::Project,
    comp: effectcraft_project::ItemId,
    layer: &effectcraft_project::Layer,
    uid: effectcraft_project::Uid,
) -> String {
    crate::analysis::frames_key::analysis_key(p, comp, layer, uid)
}

/// The Roto Brush / Object Matte Input Key an upstream build saves
/// (`analysis::frames_key::input_key`).
pub fn upstream_input_key(
    p: &effectcraft_project::Project,
    comp: effectcraft_project::ItemId,
    layer: &effectcraft_project::Layer,
    uid: effectcraft_project::Uid,
) -> String {
    crate::analysis::frames_key::input_key(p, comp, layer, uid)
}
