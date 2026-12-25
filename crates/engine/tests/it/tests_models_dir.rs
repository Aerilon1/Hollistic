//! Roto Brush / Face Tracking models installed before the desktop host pointed
//! `models_dir` at the user's models folder (runtime.json) are still found next to the settings.

use effectcraft_engine::Session;
use std::sync::Arc;

#[test]
fn a_model_installed_next_to_the_settings_is_still_found_after_models_dir_moves() {
    let root = std::env::temp_dir().join(format!("ec_models_dir_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let config = root.join("config");
    let models = root.join("models").join("roto");
    std::fs::create_dir_all(config.join("models")).unwrap();
    let mut s = Session { config: Some(Arc::new(effectcraft_engine::config::DirConfig::new(&config))), models_dir: Some(models.clone()), ..Default::default() };
    let m = effectcraft_segment::info("mediapipe-face").unwrap();
    assert_eq!(s.models_dir(), Some(models.clone()), "installs go to the host's folder");
    assert!(s.model_path(m).is_none(), "nothing installed yet");
    // installed before the move: in <config>/models
    let old = config.join("models").join(m.file_name);
    std::fs::write(&old, vec![0u8; m.size as usize]).unwrap();
    assert_eq!(s.model_path(m), Some(old.clone()));
    // a copy in the new folder wins
    std::fs::create_dir_all(&models).unwrap();
    let new = models.join(m.file_name);
    std::fs::write(&new, vec![0u8; m.size as usize]).unwrap();
    assert_eq!(s.model_path(m), Some(new));
    // without a host folder, <config>/models is the only place (upstream's rule)
    s.models_dir = None;
    assert_eq!(s.model_path(m), Some(old));
    let _ = std::fs::remove_dir_all(&root);
}
