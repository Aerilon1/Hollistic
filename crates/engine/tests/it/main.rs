//! The crate's integration tests, one binary (each module is a former `tests/<name>.rs`).

mod comp_ai_tests;
mod key_time_post_snap_bounds;
mod key_time_reply_contract;
mod parenting_3d_position;
mod tests_adjustment_clips; // Adjustment clips
mod tests_ai_export_ticket;
mod tests_ai_hidden; // Hidden AI effects, the AI Engine panel gone
mod tests_ai_jobs_gpu;
mod tests_ai_process;
mod tests_ai_retime;
mod tests_anim_presets;
mod tests_audio_bus;
mod tests_audio_cache;
mod tests_audio_pitch;
mod tests_audio_restore;
mod tests_audio_tracks;
mod tests_audio_visualiser;
mod tests_audio_voice;
mod tests_auto_clip;
mod tests_beats;
mod tests_caption_anim;
mod tests_caption_parity;
mod tests_caption_retype;
mod tests_caption_script;
mod tests_caption_speakers;
mod tests_caption_themes;
mod tests_caption_translate;
mod tests_captions;
mod tests_captions_format;
mod tests_chapters;
mod tests_clip_actions; // Hollistic: the clip menu's one-click actions
mod tests_clip_fit;
mod tests_clip_sound_lane;
mod tests_color_match;
mod tests_colour_emoji;
mod tests_commands_more;
mod tests_comp_scale;
mod tests_comp_time;
mod tests_comp_versions;
mod tests_content_fill;
mod tests_curves;
mod tests_custom_disk_key;
mod tests_custom_effects;
mod tests_custom_more;
mod tests_cutout;
mod tests_cutout_animation;
mod tests_cutout_fix;
mod tests_cutout_out;
mod tests_cutout_prep;
mod tests_cutout_prop;
mod tests_cuts;
mod tests_detach_audio; // Hollistic: Detach Audio makes independent clips
mod tests_detect;
mod tests_drives_browser;
mod tests_dub; // Dub to English
mod tests_edit_aliases;
mod tests_edit_info;
mod tests_edit_tracks;
mod tests_edit_transitions;
mod tests_editing_prefs;
mod tests_emulate;
mod tests_eq_preset;
mod tests_essential_dup;
mod tests_faceblur; // Blur Faces
mod tests_first_reading;
mod tests_footage_marks;
mod tests_footage_paths;
mod tests_footage_trim;
mod tests_frame_budget;
mod tests_gpu_codecs;
mod tests_hardware_card;
mod tests_hardware_cpu;
mod tests_hardware_flow_kept;
mod tests_hollistic_edit_limits; // Hollistic
mod tests_import_folders;
mod tests_import_new_comp;
mod tests_import_speed;
mod tests_inout_anims; // Hollistic (In / Out animations)
mod tests_jobs_panic;
mod tests_jobs_post;
mod tests_keys_offset_paste;
mod tests_library;
mod tests_locked_groups;
mod tests_looks;
mod tests_looks_sig;
mod tests_loudness_cmds;
mod tests_loudness_export;
mod tests_models_dir;
mod tests_object_matte_baseline;
mod tests_on_beat;
mod tests_pinfield;
mod tests_project_rename;
mod tests_quote_captions;
mod tests_react; // React to removed; its old expressions still evaluate
mod tests_reframe;
mod tests_remove_bg; // Hollistic: Remove Background
mod tests_removed_effects; // Lip Flap removed
mod tests_removed_effects_more; // Depth, Vapor Trail, Jolt, Flow Retime removed
mod tests_render_many;
mod tests_render_notes;
mod tests_render_stage;
mod tests_retime;
mod tests_rq_locked_height;
mod tests_rq_segment_size;
mod tests_seq_consistency;
mod tests_sequence_end;
mod tests_session_log;
mod tests_shortcuts_edit;
mod tests_speaker_cut;
mod tests_speed_curve;
mod tests_string_out;
mod tests_title_styles; // Hollistic
mod tests_track_screen;
mod tests_transcript_cuts;
mod tests_transition_handles;
mod tests_upstream_fixes;
mod tests_voice_cleanup; // Hollistic: Clean Up Voice
mod tests_voice_record; // Hollistic: Record Voice-Over
// Vapor Trail from Selection, its menu row and the wind arrow's undo step.
mod prop_set_type_mismatch;
mod tests_command_fixes;
mod tests_comp_migration;
mod tests_edit_linked;
mod tests_footage_log;
mod tests_golden_renders; // Golden renders
mod tests_nle_checklist; // NLE-only checklist C1-C8
mod tests_retime_and_trim;
mod tests_session_fixes;
mod tests_still_timelines;
mod tests_subclips;
mod tests_text_and_nudge;
mod tests_title_presets;
mod tests_title_tracks;
mod tests_undo_groups;
mod tests_vertical_version;
mod tests_visualiser_mix;
mod tests_warp_keep; // 2580 // Hollistic: old projects holding a removed effect id // every comp is a sequence, old projects migrate on open
mod tests_warp_reuse; // Hollistic (warp reuse)
