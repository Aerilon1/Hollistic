//! The command registry. Ids follow After Effects' menu structure; every menu item, panel button,
//! shortcut and viewer/timeline gesture maps to one of these.

mod align;
mod align_data;
mod anim;
mod anim_presets;
pub mod anim_tools;
mod animation;
pub(crate) mod app_more;
mod autotrace;
mod batch;
mod camera_cmds;
// Auto Captions.
pub mod captions;
mod comp;
pub(crate) mod comp_more;
pub mod content_fill;
// The 16-bit RGBA PNG writer of Content-Aware Fill.
mod create;
pub(crate) mod png16;
// Metallic / Roughness on every 3D layer, material presets.
// Layer ▸ Detect Objects, markers per class.
pub mod detect;
// The Curve Editor's commands (curves.*).
pub mod curves;
// The cut engine and Remove Silence (Edit ▸ Clean Up).
pub mod cuts;
mod edit;
mod effect;
pub mod setup_components;
pub mod transcript_cuts; // edit.cutWords, captions.findHighlights, edit.rangeToSequence; Hollistic: transcript.words // setup.* (AI component downloads, the first-run guide's state)

pub mod essential;
pub mod expr_tools;
mod file;
pub(crate) mod file_more;
mod focus;
pub mod footage_panel;
mod looks; // effect.applyLook, looks.*
pub mod my_assets; // Hollistic: My Assets (myAssets.*)
// Saved footage In / Out marks, Make Subclip.
pub mod footage_marks;
mod footage_paths; // footage.paths
// The Footage panel as a trim window (step / go / close, Import and Trim).
mod filmora; // File ▸ Import ▸ Filmora Project
pub mod footage_trim;
pub(crate) mod frame_export;
mod frontend;
mod help;
mod import_project;
mod journal;
mod key_labels;
mod key_transform;
mod keys_more;
mod layer;
mod layer_menu;
mod layer_time;
pub(crate) mod link;
// Layer ▸ Auto Reframe.
pub mod faceblur;
pub mod reframe; // Layer ▸ Blur Faces.
// Remove Background's editing commands.
pub mod cutout;
pub(crate) mod footage_proxy; // Hollistic: footage proxies (media.makeProxy, media.useProxies)
pub mod markers;
mod mask;
pub mod mask_interp;
pub(crate) mod model3d;
mod nav_more;
pub mod paint;
pub mod panels_cmds;
pub(crate) mod paths;
mod project_items;
pub(crate) mod prop;
mod prop_groups;
mod proxy;
mod query;
mod quick_offset;
mod relink;
pub(crate) mod relink_moved;
mod render_queue;
pub(crate) mod rig3d;
pub mod roto_cmds;
mod scene_detect;
pub mod scripts;
mod settings;
pub mod shape_stroke;
pub mod shape_tool;
mod stubs;
mod styles;
mod text_anim;
pub mod text_edit;
mod three_d;
pub mod time;
mod track;
mod track_screen;
// AI retime (Remove Dead Frames, Ease Preset, AI Slow Motion).
pub mod ai_retime;
// Stretch to Playhead, Add Speed Point, Reset Time (Time Remap retiming).
mod retime;
// Interpret Footage ▸ AI Processing.
pub mod ai_process;
// ai.queue, ai.cancelJob, ai.freeGpuMemory.
pub mod ai_queue;
// comp.scaleLayers (upstream owns comp.scale) and Composition ▸ Upscale Composition to 4K.
pub mod comp_scale;
// comp.aiOptions (Composition Settings ▸ AI).
pub mod comp_ai;
// Edit mode (the track timeline over sequences).
pub mod edit_tracks;
// Edit-mode clip commands (trim / paste / nudge at the playhead, gaps, work area).
pub mod edit_clips;
// `clip.*` aliases of the layer commands the Edit view's clip menu uses (clip wording).
pub mod edit_aliases;
pub mod edit_info;
// Layer-view edits of a sequence follow the clip rules (Pre-compose, trims, moves).
mod seq_layer_view;
// Edit ▸ Clean Up ▸ Auto Clip.
pub mod auto_clip;
pub mod clip_actions; // Hollistic: the clip menu's one-click actions
// Analyze Loudness, the preview meter's snapshot, Reset.
pub mod audio;
// color.match (Match Colour to…).
pub mod color_match;
// comp.makeVersions (linked aspect-ratio versions).
mod comp_versions;
mod visualiser; // effect.fitToFrame (Fit to Frame Width)
// audio.bus.* (track and master audio buses).
pub mod audio_bus;
// audio.noiseProfile, audio.detectHum (the restoration helpers).
pub mod audio_restore;
pub mod screen_record;
pub mod voice_cleanup; // Hollistic: audio.cleanUpVoice (Clean Up Voice)
pub mod voice_record; // Hollistic: audio.record.* (Record Voice-Over) // Hollistic: record.* (File > Record > Screen / Webcam)
// layer.setPreservePitch.
pub mod audio_pitch;
// audio.detectBeats (Layer ▸ Audio ▸ Detect Beats).
pub mod beats;
// cache.status, cache.purge, cache.setLimits, cache.openFolder.
mod cache_cmds;
mod view;
pub mod viewer_cmds;
mod warp_cmds;
pub(crate) mod watch_folder;
#[cfg(test)]
pub(crate) use app_more::report_text as report_text_for_tests;
pub(crate) use app_more::view_command;
#[cfg(test)]
pub(crate) use file::open as open_for_tests;
#[cfg(test)]
pub(crate) use keys_more::amplitudes as amplitudes_for_tests;
#[cfg(test)]
pub(crate) use mask::split_segment as split_segment_for_tests;

use std::sync::OnceLock;

use effectcraft_project::{Comp, ItemId, Layer, LayerId};
use effectcraft_time::Tick;
use serde_json::Value;

use crate::{EngineError, Result, Session};

pub type Run = fn(&mut Session, &Value) -> Result<Value>;
pub type Enabled = fn(&Session) -> std::result::Result<(), String>;

/// Metadata + implementation for one command.
pub struct CommandSpec {
    pub id: &'static str,
    pub label: &'static str,
    /// Menu placement, e.g. `["Layer", "New"]`. Empty = not in menus.
    pub menu: &'static [&'static str],
    /// Default shortcut (egui-style names, `Cmd` = ⌘ on macOS / Ctrl elsewhere).
    pub shortcut: Option<&'static str>,
    /// Further default shortcuts (the menus and tooltips show `shortcut`).
    pub alt_shortcuts: &'static [&'static str],
    /// Parameter description for agents and the MCP schema.
    pub params: &'static str,
    pub enabled: Enabled,
    pub run: Run,
    /// Record in the journal (false for pure queries).
    pub journal: bool,
}

#[macro_export]
macro_rules! cmd {
    // Several default shortcuts: `["PageDown", "Cmd+ArrowRight"]`.
    ($id:literal, $label:literal, [$($m:literal),*], [$sc:literal, $($alt:literal),+], $params:literal, $en:expr, $run:expr) => {
        $crate::commands::CommandSpec { alt_shortcuts: &[$($alt),+], ..$crate::cmd!($id, $label, [$($m),*], Some($sc), $params, $en, $run) }
    };
    ($id:literal, $label:literal, [$($m:literal),*], $sc:expr, $params:literal, $en:expr, $run:expr) => {
        $crate::commands::CommandSpec {
            id: $id,
            label: $label,
            menu: &[$($m),*],
            shortcut: $sc,
            alt_shortcuts: &[],
            params: $params,
            enabled: $en,
            run: $run,
            journal: true,
        }
    };
}
#[macro_export]
macro_rules! query {
    ($id:literal, $label:literal, $params:literal, $run:expr) => {
        $crate::commands::CommandSpec {
            id: $id,
            label: $label,
            menu: &[],
            shortcut: None,
            alt_shortcuts: &[],
            params: $params,
            enabled: $crate::commands::always,
            run: $run,
            journal: false,
        }
    };
}

mod enabled;
pub(crate) mod param_limits; // Hollistic: times, lengths, track moves and references every editing command reads
mod params;
mod schema;

use super::commands;
pub use enabled::always;
pub(crate) use enabled::{has_comp, has_keys, has_layers, has_project_selection, not_yet, not_yet_run};
pub use params::match_path_of;
pub(crate) use params::{
    b_p, bad, comp_id, f_p, frontend, layer_mut, layer_p, layers_or, layers_p, merge_p, popup_options, resolve_effect_path, resolve_layer, selectable,
    selected_leaf_props, str_p, time_p, unlocked, visible_p,
};
pub use schema::{accepted_params, check_params, params_schema};

pub fn command_specs() -> &'static [CommandSpec] {
    static SPECS: OnceLock<Vec<CommandSpec>> = OnceLock::new();
    SPECS.get_or_init(|| {
        let mut v = Vec::new();
        v.extend(file::specs());
        v.extend(crate::models::specs());
        v.extend(edit::specs());
        v.extend(comp::specs());
        v.extend(layer::specs());
        v.extend(styles::specs());
        v.extend(three_d::specs());
        v.extend(model3d::specs());
        v.extend(rig3d::specs());
        v.extend(text_anim::specs());
        v.extend(text_edit::specs());
        v.extend(layer_time::specs());
        v.extend(prop::specs());
        v.extend(prop_groups::specs());
        v.extend(project_items::specs());
        v.extend(anim::specs());
        v.extend(anim_tools::specs());
        v.extend(link::specs());
        v.extend(markers::specs());
        v.extend(mask::specs());
        v.extend(paths::specs());
        v.extend(effect::specs());
        v.extend(time::specs());
        v.extend(nav_more::specs());
        v.extend(render_queue::specs());
        v.extend(help::specs());
        v.extend(journal::specs());
        v.extend(query::specs());
        v.extend(batch::specs());
        v.extend(layer_menu::specs());
        v.extend(create::specs());
        v.extend(animation::specs());
        v.extend(anim_presets::specs());
        v.extend(view::specs());
        v.extend(viewer_cmds::specs());
        v.extend(shape_stroke::specs());
        v.extend(shape_tool::specs());
        v.extend(focus::specs());
        v.extend(key_labels::specs());
        v.extend(key_transform::specs());
        v.extend(quick_offset::specs());
        v.extend(file_more::specs());
        v.extend(relink::specs());
        v.extend(relink_moved::specs());
        v.extend(import_project::specs());
        v.extend(filmora::specs());
        v.extend(comp_more::specs());
        v.extend(frame_export::specs());
        v.extend(watch_folder::specs());
        v.extend(frontend::specs());
        v.extend(track::specs());
        v.extend(track_screen::specs());
        v.extend(mask_interp::specs());
        v.extend(warp_cmds::specs());
        v.extend(camera_cmds::specs());
        v.extend(roto_cmds::specs());
        v.extend(cutout::specs());
        v.extend(paint::specs());
        v.extend(settings::specs());
        v.extend(app_more::specs());
        v.extend(keys_more::specs());
        v.extend(ai_retime::specs());
        v.extend(retime::specs());
        v.extend(edit_tracks::specs());
        v.extend(edit_tracks::title_specs());
        v.extend(edit_tracks::library_specs());
        v.extend(edit_tracks::adjustment_specs()); // Adjustment clips
        v.extend(edit_tracks::inout::specs()); // Hollistic (In / Out animations)
        v.extend(edit_clips::specs());
        v.extend(edit_aliases::specs());
        v.extend(cuts::specs());
        v.extend(transcript_cuts::specs());
        v.extend(captions::specs());
        v.extend(reframe::specs());
        v.extend(faceblur::specs()); // Blur Faces
        v.extend(essential::specs());
        v.extend(expr_tools::specs());
        v.extend(proxy::specs());
        v.extend(scripts::specs());
        v.extend(panels_cmds::specs());
        v.extend(footage_panel::specs());
        v.extend(footage_marks::specs());
        v.extend(footage_trim::specs());
        v.extend(footage_paths::specs());
        v.extend(autotrace::specs());
        v.extend(scene_detect::specs());
        v.extend(align_data::specs());
        v.extend(align::specs());
        v.extend(content_fill::specs());
        v.extend(stubs::specs());
        v.extend(crate::storage::specs());
        v.extend(crate::learn::specs());
        v.extend(crate::templates::specs());
        v.extend(crate::preview::specs());
        v.extend(curves::specs());
        v.extend(ai_process::specs());
        v.extend(ai_queue::specs());
        v.extend(comp_scale::specs());
        v.extend(comp_ai::specs());
        v.extend(auto_clip::specs());
        v.extend(clip_actions::specs()); // Hollistic
        // Object detection.
        v.extend(detect::specs());
        // loudness.
        v.extend(audio::specs());
        v.extend(audio_bus::specs());
        v.extend(audio_restore::specs());
        v.extend(voice_cleanup::specs()); // Hollistic: Clean Up Voice
        v.extend(voice_record::specs()); // Hollistic: Record Voice-Over
        v.extend(screen_record::specs()); // Hollistic: Record Screen / Webcam
        v.extend(audio_pitch::specs());
        v.extend(beats::specs());
        v.extend(crate::audio_cache::specs());
        // Disk cache commands.
        v.extend(cache_cmds::specs());
        v.extend(looks::specs());
        v.extend(visualiser::specs());
        v.extend(color_match::specs());
        v.extend(comp_versions::specs());
        v.extend(setup_components::specs());
        v.extend(my_assets::specs()); // Hollistic: My Assets
        v.extend(footage_proxy::specs()); // Hollistic
        v
    })
}

/// Set `footage` as the proxy of `item` (File ▸ Create Proxy's post-render action).
pub(crate) fn proxy_set(s: &mut Session, item: ItemId, footage: effectcraft_project::Footage) -> Result<()> {
    proxy::set_proxy_footage(s, &[item], footage)
}

/// (id, name) of the text animation presets.
pub fn text_preset_list() -> Vec<(String, String)> {
    text_anim::preset_names()
}

/// (id, name, category) of the built-in animation presets (Transitions…).
pub fn builtin_preset_list() -> Vec<(String, String, String)> {
    anim_presets::preset_names()
}

/// A built-in animation preset's one-line description (the row's hover text).
pub fn builtin_preset_description(id: &str) -> Option<String> {
    anim_presets::description(id)
}

// The parsed built-in preset library, for `test_support` (parsed once, not per listing).
pub(crate) fn builtin_preset_library() -> &'static [Value] {
    anim_presets::presets()
}

pub fn find(id: &str) -> Option<&'static CommandSpec> {
    // Every command execution looks its spec up: index the ~2,000 ids once.
    static INDEX: OnceLock<std::collections::HashMap<&'static str, usize>> = OnceLock::new();
    let index = INDEX.get_or_init(|| {
        let mut m = std::collections::HashMap::new();
        for (i, c) in command_specs().iter().enumerate() {
            m.entry(c.id).or_insert(i);
        }
        m
    });
    index.get(id).map(|&i| &command_specs()[i])
}

/// Font families available to text layers (bundled + scanned system fonts).
/// Text animation presets: (id, name), for menus.
pub fn text_presets() -> Vec<(String, String)> {
    commands::text_preset_list()
}

/// Built-in animation presets (Effects & Presets ▸ * Animation Presets): (id, name, category).
pub fn animation_presets() -> Vec<(String, String, String)> {
    commands::builtin_preset_list()
}
