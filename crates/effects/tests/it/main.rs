//! The crate's integration tests, one binary (each module is a former `tests/<name>.rs`).

mod audio_feat;
mod fast_paths;
mod gen_golden;
mod lens_gamma; // aep3-fx
mod particle_golden;
mod peak_glow; // aep3-fx
mod pinfield;
mod sim_golden;
mod timewarp_golden;
// Auto Duck's DSP.
mod audio_side;
// The spectral dereverb.
mod audio_dereverb;
mod audio_voice_dereverb;
// Voice Isolation Restore.
mod audio_voice_restore;
// Flow Retime's defaults are flow::Tuning's.
mod flow_tuning;
// Restoration and Pitch Shift regressions.
mod audio_restore_review;
// The limiter and the meter under hard signals.
mod loudness_review;
// Edited LUT / OCIO files load again.
mod file_stamp;
// A stretched layer reads other layers at the right comp time.
mod stretched_layers;
// The flow library gate never relocks on the same thread.
mod flow_gate;
// audio-driven effects follow what is heard.
mod audio_follows;
// Degraded roto segmentations are reused, never kept.
mod roto_unkept;
// Remove Background's overrides and Follow subject.
mod autocutout_overrides;
// Remove Background's Edge Mode.
mod autocutout_edges;
// Animation Assist and Roto Brush 4.0.
mod autocutout_animation;
// Two replaces of one mask key.
mod roto_replace;
mod search_audio_synonyms;
mod search_synonyms;
// A migrated Input Key seeds as the older key.
mod roto_seed;
// Ten RIFE versions are deleted; old Flow Retime saves open on the same models.
mod flow_models;
// AI Restore / AI Upscale's retired models are hidden; old saves open on the default.
mod ai_models;
mod beat_grid; // Detect Beats on synthetic beat beds.
// Match Colour: a known grade is undone within ΔE 2, shots meet in the mean.
mod color_match;
mod emit_3d; // CC Particle World emitted from a 3D layer.
mod flow_live_action;
mod on_beat; // Flicker / Jolt on the beat: Phase From, Sequence Markers.
// other-time reads, the fork popups' pins, the frozen plane cap.
mod registry_sweep;
mod upscale_classic; // Classic (no-AI) upscaling and AI Upscale ▸ Classic. // Flow Retime's classic flow for live action.
mod upscale_seq; // AI Upscale's temporal upscalers: a frame's chunk.
