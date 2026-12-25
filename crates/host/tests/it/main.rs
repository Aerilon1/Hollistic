//! The crate's integration tests, one binary (each module is a former `tests/<name>.rs`).

mod background_presets;
mod cutout_all_on_export;
mod determinism;
mod exr_layers;
mod footage_reload;
mod gif_animates;
mod pick_whip;
mod relink;
mod render_settings_hook;
mod segment_audio;
mod tga_import;
mod vector_import;
mod wav_markers;
mod webm_metadata;

mod repros;
