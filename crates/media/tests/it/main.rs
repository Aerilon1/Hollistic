//! The crate's integration tests, one binary (each module is a former `tests/<name>.rs`).

mod aac_layout;
mod downmix;
mod exif_orientation;
mod exr_golden;
mod file_timecode;
mod footage;
mod open_in_place;
mod sequence_repeats;
mod tga;
// The fork's own tests (`nvdec` stays a separate binary: its hardware-decode switch and session count are process-wide).
mod audio_tracks; // Audio Track
mod compact; // Compact frame-cache entries
mod index_handover;
mod nv_caps;
mod nvdec_recover; // its work runs in a child process: the CUDA fault is process-wide
mod probe_once;
mod truncated_movie; // Hollistic
mod vfr; // Hollistic: variable frame rate
