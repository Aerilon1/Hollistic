//! A second running copy of the app logs to its own file
//! (`logging::attach_named_session_log`) and leaves the first copy's session logs alone.
//!
//! The session log is process-wide: this module keeps to one test that attaches it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use effectcraft_engine::logging;

#[test]
fn a_named_session_log_leaves_the_rotated_logs_untouched() {
    let dir = tempfile::tempdir().unwrap();
    let logs = dir.path().join("Logs");
    std::fs::create_dir_all(&logs).unwrap();
    // The first copy's live log and the run before it.
    std::fs::write(logs.join(logging::SESSION_LOG), "first copy, live\n").unwrap();
    std::fs::write(logs.join("effectcraft.1.log"), "the run before\n").unwrap();
    // A held lock, as the first copy holds `instance.lock` (the app's check, not the engine's).
    let lock = std::fs::File::create(logs.join("instance.lock")).unwrap();
    lock.try_lock().unwrap();

    assert!(logging::attach_named_session_log(&logs, "../escape.log").is_err());
    assert!(logging::attach_named_session_log(&logs, "").is_err());
    logging::install();
    let path = logging::attach_named_session_log(&logs, "effectcraft-4242.log").unwrap();
    log::warn!("tests_session_log: second copy's line");

    assert_eq!(path, logs.join("effectcraft-4242.log"));
    assert_eq!(logging::session_file(), Some(path.clone()));
    assert_eq!(std::fs::read_to_string(logs.join(logging::SESSION_LOG)).unwrap(), "first copy, live\n");
    assert_eq!(std::fs::read_to_string(logs.join("effectcraft.1.log")).unwrap(), "the run before\n");
    assert!(!logs.join("effectcraft.2.log").exists(), "nothing rotated");
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("tests_session_log: second copy's line"), "{text}");
    // The rest of this binary's tests log nowhere again.
    log::set_max_level(log::LevelFilter::Off);
}
