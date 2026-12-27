//! Edit mode — the commands behind the Vegas/Filmora-style track timeline.
//!
//! A sequence is an ordinary comp with track metadata ([`effectcraft_project::edit_sequence`]). These
//! commands edit its layers as clips: add, move, trim, split, delete (with ripple), fades,
//! transitions, detached audio, groups, and the tracks themselves. Every one persists the lanes
//! the Edit timeline shows (layers made in Layer view only have virtual lanes until then) and
//! re-derives the layer stack from the lanes ([`edit_sequence::normalise`]); `Session::edit`'s sync
//! then applies track switches and bakes fades.

use std::collections::{HashMap, HashSet};

use effectcraft_color::Label;
use effectcraft_keyframe::{Interp, Keyframe, Value as KV};
use effectcraft_project::audio_mix::AudioBus;
use effectcraft_project::edit_sequence::{self, BarKind, ClipMeta, EditLayout, Fade, FadeCurve, RippleMode, Transition, TransitionKind};
use effectcraft_project::{Comp, FootageKind, ItemId, ItemKind, Layer, LayerId, LayerSource, Node, ParamUi, Project, build};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{CommandSpec, always, b_p, bad, comp_id, f_p, has_comp, layers_p, str_p};
use crate::{EngineError, Result, Session, cmd, query};

// The moved code names these as `super::x` (it sat one level up).
use super::{app_more, comp, edit, footage_marks, merge_p};

pub mod adjustment; // Adjustment clips
mod clip_links;
mod clip_shape;
mod clips;
mod gap_fill;
mod helpers;
pub mod inout; // Hollistic (In / Out animations)
mod library;
mod locked_groups;
mod sequences;
mod speaker_cut;
mod string_out;
mod titles;
mod tracks;
pub(crate) mod vertical_version; // its aspects are reused elsewhere

pub use adjustment::specs as adjustment_specs; // Adjustment clips
pub(crate) use clip_links::*;
pub use clip_shape::*;
pub use clips::*;
pub(in crate::cmd) use helpers::*;
pub(crate) use library::free_lane; // Hollistic: My Assets places clips the same way
pub use library::specs as library_specs;
pub(in crate::cmd) use locked_groups::*;
pub(in crate::cmd) use sequences::*;
pub use titles::{credits_text, specs as title_specs};
use tracks::*;
// The Project panel expands bins with its own sort.
pub use effectcraft_sequence_edit::string_out::{by_name as items_by_name, expand as expand_folders, natural_name_cmp};
pub use string_out::beat_marker_times;

/// A new instance of effect `id` for the sequence bake (Linear Wipe, Fill:
/// `edit_sequence::FxMaker`).
pub fn transition_effect(id: &str, ids: &mut build::Ids, size: [f64; 2]) -> Option<effectcraft_project::PropGroup> {
    let spec = effectcraft_effects::lookup(id)?;
    Some(effectcraft_effects::instantiate(spec, ids, spec.name, size))
}

// ---------------------------------------------------------------- state and enablement

/// The active comp is a sequence (shown on tracks in the Timeline). there is no
/// Layer view any more, so this is every sequence; a plain composition (only `sequence.convert
/// {on: false}` makes one) is not.
pub fn edit_view(s: &Session) -> bool {
    s.state.active_comp.is_some_and(|c| s.project.comp(c).is_some_and(|c| c.edit.is_some()))
}

pub(super) fn in_edit_view(s: &Session) -> std::result::Result<(), String> {
    has_comp(s)?;
    if edit_view(s) { Ok(()) } else { Err("works in a sequence (on its timeline, choose Show it on tracks)".into()) }
}

fn has_sequence(s: &Session) -> std::result::Result<(), String> {
    has_comp(s)?;
    if s.active_comp().is_some_and(|c| c.edit.is_some()) { Ok(()) } else { Err("the active composition is not a sequence".into()) }
}

pub(super) fn has_clips(s: &Session) -> std::result::Result<(), String> {
    in_edit_view(s)?;
    if s.state.selected_layers.is_empty() { Err("select a clip first".into()) } else { Ok(()) }
}

/// `comp` (default active) that is a sequence.
pub(super) fn seq_id(s: &Session, p: &Value, cmd: &str) -> Result<ItemId> {
    let cid = comp_id(s, p)?;
    match s.project.comp(cid) {
        Some(c) if c.edit.is_some() => Ok(cid),
        Some(_) => Err(bad(cmd, "the composition is not a sequence (on its timeline, choose Show it on tracks)")),
        None => Err(EngineError::NoComp),
    }
}

pub(super) fn secs(t: Tick) -> f64 {
    t.seconds()
}

pub(super) fn tick_p(p: &Value, k: &str) -> Option<Tick> {
    f_p(p, k).filter(|v| v.is_finite()).map(Tick::from_seconds_f64)
}

pub(super) fn audio_p(p: &Value) -> bool {
    b_p(p, "audio").unwrap_or(false) || str_p(p, "kind").is_some_and(|k| k.eq_ignore_ascii_case("audio"))
}

/// Check marks of the Sequence submenu (`menus::checked`): Auto Crossfade, and the
/// Ripple Off / Track / All Tracks rows as radio items. `None` = not a toggle (or no sequence).
pub fn menu_checked(s: &Session, command: &str, params: &Value) -> Option<bool> {
    let e = s.active_comp()?.edit.as_ref()?;
    match command {
        "sequence.toggleAutoCrossfade" => Some(e.auto_crossfade),
        "sequence.settings" => {
            let want = match str_p(params, "ripple")? {
                "off" => RippleMode::Off,
                "track" => RippleMode::Track,
                "all" => RippleMode::All,
                _ => return None,
            };
            Some(e.ripple == want)
        }
        _ => None,
    }
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "project.setup",
            "New Project (Project Setup)...",
            [],
            None,
            "{name?, width?, height?, frameRate?, duration? (s), background? ([r,g,b] 0–1 | hex), sampleRate?, kind?: sequence|comp, videoTracks?, audioTracks?, ripple?: off|track|all, autoCrossfade?, defaultTransition? (s), defaultCurve? (all default to Settings ▸ Editing)}",
            always,
            project_setup
        ),
        cmd!(
            "sequence.new",
            "New Sequence...",
            [],
            None,
            "{name?, width?, height?, frameRate?, duration? (s), background?, open?, videoTracks?, audioTracks?, ripple?: off|track|all, autoCrossfade?, defaultTransition? (s), defaultCurve? (the tracks and editing options default to Settings ▸ Editing), matchFirstClip? (the frame size and rate become the first clip's)}",
            always,
            new_sequence
        ),
        cmd!(
            "sequence.fromFootage",
            "New Timeline from Media",
            [],
            None,
            "{item?, items? (ids: one sequence, the clips end to end; a bin gives its clips)}",
            always,
            sequence_from_footage
        ),
        cmd!("app.projectSetup", "Project Setup...", [], None, "{}", always, |s, p| super::frontend(s, "app.projectSetup", p)),
        cmd!("sequence.convert", "Convert to Sequence", [], None, "{comp?, on?}", has_comp, convert),
        cmd!("sequence.setMaster", "Set as Master Sequence", [], None, "{comp?}", has_sequence, set_master),
        cmd!(
            "sequence.settings",
            "Sequence Settings",
            [],
            None,
            "{comp?, ripple?: off|track|all, autoCrossfade?, defaultTransition? (s), defaultCurve?}",
            has_sequence,
            seq_settings
        ),
        cmd!("sequence.toggleRipple", "Toggle Ripple", [], Some("Alt+L"), "{comp?}", has_sequence, toggle_ripple),
        cmd!("sequence.toggleAutoCrossfade", "Toggle Auto Crossfade", [], None, "{comp?}", has_sequence, toggle_auto_crossfade),
        cmd!("sequence.tidy", "Tidy Tracks", [], None, "{comp?}", has_sequence, tidy),
        cmd!("sequence.trimToContent", "Trim Sequence to Content", [], None, "{comp?}", has_sequence, trim_to_content),
        cmd!(
            "sequence.makeVersion",
            "Make Vertical Version",
            [],
            None,
            "{comp?, aspect: 9:16|1:1|4:5, safeZone? (default tiktok for 9:16): none|tiktok|reels|shorts, subject?, tracking?, analyze?, wait?}",
            has_sequence,
            vertical_version::make_version
        ),
        // Composition ▸ Sequence ▸ Zoom to Selection (the Timeline zooms its time axis to the
        // selected clips; the whole sequence with none), and the Edit timeline's Select / Razor tool.
        cmd!("timeline.zoomToSelection", "Zoom to Selection", [], None, "{}", has_comp, |s, p| super::frontend(s, "timeline.zoomToSelection", p)),
        cmd!("timeline.editTool", "Edit Timeline Tool", [], None, "{tool: select|razor|roll|trackForward}", in_edit_view, |s, p| {
            match str_p(p, "tool") {
                Some("select" | "razor" | "roll" | "trackForward") => super::frontend(s, "timeline.editTool", p),
                _ => Err(bad("timeline.editTool", "tool: select | razor | roll | trackForward")),
            }
        }),
        query!("sequence.info", "Sequence Info", "{comp?}", info),
        cmd!(
            "tracks.set",
            "Track Settings",
            [],
            None,
            "{comp?, audio?, index, name?, off?, solo?, locked?, height?: small|normal|large, gain? (dB, audio tracks), pan? (-100 left … 100 right, audio tracks; a balance), merge?}",
            has_sequence,
            track_set
        ),
        cmd!("tracks.add", "Add Track", [], None, "{comp?, audio?, at?}", has_sequence, track_add),
        cmd!("tracks.delete", "Delete Track", [], None, "{comp?, audio?, index, clips?}", has_sequence, track_delete),
        cmd!("tracks.selectAll", "Select All on Track", [], None, "{comp?, audio?, lane}", has_sequence, select_track),
        cmd!(
            "clip.add",
            "Add Clip",
            [],
            None,
            "{comp?, item, lane?, audioLane?, time? (s), mode?: insert|overwrite, in? (source s), out? (source s; default the item's In / Out marks; a still or solid: its length, default Settings ▸ Editing's still duration), analyze? (false: a clip added to a reframed version, sequence.makeVersion, gets its Auto Reframe without the analysis starting), replaceSound? (true: an overwrite may replace another clip's sound on audioLane; by default the sound goes to the next free audio track)} - the clip ends where in..out ends from `time`, on the sequence's frames; reply: layer, audioLane (the track the sound is on), and when an overwrite took other clips on the track (titles and drawings too): removed / trimmed [{layer, name, in, out}]; in a reframed version the clip gets Auto Reframe for the sequence's aspect in the same undo step (reply: autoReframe {layer, effect})",
            has_sequence,
            clip_add
        ),
        cmd!(
            "clip.addItems",
            "Add Items to Sequence",
            [],
            None,
            "{comp?, items? (ids or names; default the Project selection), bin? (a folder: its clips, subfolders in order), at?: playhead|end (playhead), mode?: insert|overwrite (insert)} - the clips one after the other, the playhead moving past each, one undo step",
            has_sequence,
            string_out::add_items
        ),
        cmd!(
            "edit.toMusic",
            "Edit to Music",
            [],
            None,
            "{comp?, items? | bin?, music? (the song's clip: the cuts end where it does; default the last marker), every?: 1|2|4|\"markers\" (1 beat marker per cut), order?: selection|name|random, seed?, part?: start|middle|random (the part of a long source each cut shows), from?: playhead|seconds} - clips cut to the beat markers (Detect Beats), one undo step",
            has_sequence,
            string_out::to_music
        ),
        // Cut to Active Speaker (the dialog is the frontend's).
        cmd!(
            "edit.cutToSpeaker",
            "Cut to Active Speaker",
            [],
            None,
            "{comp?, pictures: [{clip | pictureLane (a camera's whole video track) | item, voiceLane? (0 = A1) | voice? (clip ids) | speaker? (id or name; a clip with none: its own sound)}, …], wide? {clip | pictureLane | item} (crosstalk, long silences), lane? (the picture track, 0 = V1; default the first picture clip's), minShot? (1.5 s), holdShort? (1 s: shorter replies keep the picture), wideSilence? (3 s), threshold? (-40 dB), margin? (6 dB), captionTrack?, preview?, wait?} - the picture track cut at each speech turn, one undo step",
            has_sequence,
            speaker_cut::cut_to_speaker
        ),
        cmd!("edit.cutToSpeakerDialog", "Cut to Active Speaker...", [], None, "{}", has_sequence, |s, p| super::frontend(s, "edit.cutToSpeakerDialog", p)),
        cmd!("clip.move", "Move Clip", [], None, "{comp?, layers?, delta? (s), lanes?, audioLanes?, resolve?, unlinked?, merge?}", has_sequence, clip_move),
        cmd!("clip.trim", "Trim Clip", [], None, "{comp?, layers?, edge: in|out, delta (s), ripple?, unlinked?, resolve?, merge?}", has_sequence, clip_trim),
        cmd!(
            "clip.stretch",
            "Rate Stretch",
            [],
            None,
            "{comp?, layers?, edge: in|out, delta (s) | speed? (%, the out edge moves to give it), unlinked?, resolve?, merge?}",
            has_sequence,
            clip_stretch
        ),
        cmd!("clip.roll", "Roll Edit", [], None, "{comp?, layers? (the clip before the cut), delta (s), resolve?, merge?}", has_sequence, clip_roll),
        cmd!(
            "clip.slip",
            "Slip Clip",
            [],
            None,
            "{comp?, layers?, delta (s: the footage moves later under the clip, so a positive delta shows an earlier part of it, a negative one a later part), unlinked?, merge?} - reply: delta (what the footage's ends allowed)",
            has_sequence,
            clip_slip
        ),
        cmd!(
            "clip.addTitle",
            "Add Title",
            [],
            None,
            "{comp?, text?, time? (s), duration? (s), lane?, preset?: lowerThird|centred|captionSafe, style? (a ready-made style of text and shape clips, linked: titles.styles lists them; text: its lines replace the text parts' words in order (a lower third: name, then role)), justify?: left|center|right (center), box? ([x, y, w, h] comp px), position? ([x, y] comp px: the baseline's middle; with justify left its left end, with right its right end, so text starts or ends at a fixed edge), size?, fill?}",
            has_sequence,
            add_title
        ),
        cmd!(
            "clip.addLayer",
            "Add Layer Clip",
            [],
            None,
            "{comp?, kind: solid|shape|adjustment|null|camera|light, time? (s), duration? (s), whole? (span the clips), lane?, name?, color? (solid colour, shape fill), shape?: rect|rounded|ellipse|star|polygon|none, light?: Parallel|Spot|Point|Ambient (light kind)}",
            has_sequence,
            add_layer
        ),
        cmd!(
            "clip.holdLastFrame",
            "Hold Last Frame",
            [],
            None,
            "{comp?, layers?, length? (s; default the gap to the next clip, 2 at the end of the track)}",
            has_sequence,
            hold_last_frame
        ),
        cmd!("clip.split", "Split Clip at Playhead", [], None, "{comp?, layers?, time? (s)}", in_edit_view, clip_split),
        cmd!("clip.delete", "Delete Clip", [], None, "{comp?, layers?, ripple?, unlinked?}", has_clips, clip_delete),
        // No default key of its own since v0.10.0: Shift+Delete is upstream's
        // `project.deleteWithoutConfirmation`, which the Edit view's Timeline reroutes here
        // (`ui-egui` `edit_timeline::reroute`).
        cmd!("clip.rippleDelete", "Ripple Delete", [], None, "{comp?, layers?}", has_clips, ripple_delete),
        cmd!("clip.closeGap", "Close Gap", [], None, "{comp?, lane?, audio?, time? (s)}", has_sequence, close_gap),
        cmd!("clip.fillGap", "Fill Gap", [], None, "{comp?, lane?, time? (s), with?: solid|freeze}", has_sequence, gap_fill::fill_gap),
        cmd!(
            "clip.extendPrecomp",
            "Extend Precomp Duration",
            [],
            None,
            "{comp?, layer?, seconds? (default: to the end of the sequence)}",
            has_sequence,
            gap_fill::extend_precomp
        ),
        cmd!(
            "clip.fade",
            "Fade",
            [],
            None,
            "{comp?, layers?, edge: in|out, length? (s; 0 removes), curve?: linear|smooth|fast|slow|sharp, video?, audio?, unlinked?, merge?}",
            has_sequence,
            clip_fade
        ),
        cmd!(
            "clip.transition",
            "Transition",
            [],
            None,
            "{comp?, layer?, kind?: dissolve|dip|wipe|push|zoomIn|zoomOut|spin|blurDissolve|slide|whipPan|glitch|flash|irisIn|irisOut|splitHorizontal|splitVertical|cube|crossZoom|ripple, curve?, length? (s, or \"2 beats\" at the beat markers), direction?: left|right|up|down (wipe, push, slide, whipPan, cube), colour?: [r,g,b]|\"black\"|\"white\"|\"background\", edge?: out, align?: centre|start|end (Ripple off: where the overlap sits on the cut), ripple? (true: move the later clips; false: use the handles; default the sequence's Ripple), fit?: hold|shorten (Ripple off and too few spare frames: hold the clips' first / last frame, or the longest transition that fits), remove?, merge?}",
            has_sequence,
            clip_transition
        ),
        cmd!("clip.detachAudio", "Detach Audio", [], None, "{comp?, layers?, keepLink?}", has_sequence, detach_audio),
        cmd!("clip.relink", "Re-link Audio", [], None, "{comp?, layers?}", has_sequence, relink),
        // U in the Edit timeline: join / separate picture and sound (one undo step).
        cmd!("clip.toggleLink", "Link / Unlink Audio and Video", [], None, "{comp?, layers?}", has_sequence, toggle_link),
        cmd!("clip.group", "Group Clips", [], None, "{comp?, layers?}", has_sequence, group),
        cmd!("clip.ungroup", "Ungroup Clips", [], None, "{comp?, layers?}", has_sequence, ungroup),
        cmd!("clip.gain", "Clip Volume", [], None, "{comp?, layers?, db? | delta?, unlinked?, merge?}", has_sequence, clip_gain),
        cmd!("clip.enable", "Mute Audio / Hide Video", [], None, "{comp?, layers?, audio?, on?, unlinked?}", has_sequence, clip_switch),
    ]
}
