//! Audio ▸ Audio Track (personal fork): which of a movie's audio tracks a footage layer plays.
//!
//! A footage layer whose file has two or more audio tracks ([`Footage::audio_tracks`]) gets an
//! "Audio Track" popup in its Audio group (not keyframable). [`sync`] adds, refreshes or removes
//! it so layers follow their footage: new layers, Replace Footage, and older projects once their
//! footage is probed for tracks. Track 0, the file's first audio track, is the default and what
//! layers without the popup play.

use std::collections::HashMap;

use effectcraft_keyframe::Value;

use crate::props::{Node, ParamUi, Property};
use crate::{Footage, ItemId, ItemKind, Layer, LayerSource, Project};

/// The popup's path below the layer's property root.
pub const PATH: &str = "audio/track";
const MATCH: &str = "track";
const NAME: &str = "Audio Track";

/// The audio track `l` plays (0 = the file's first).
pub fn layer_track(l: &Layer) -> u32 {
    match l.props.prop(PATH).map(|p| &p.value) {
        Some(Value::Enum(i)) => *i,
        _ => 0,
    }
}

/// The popup's choices on `l` ("2: AAC Stereo [en] English", ...); empty when the layer has no
/// Audio Track popup.
pub fn layer_options(l: &Layer) -> &[String] {
    match l.props.prop(PATH).map(|p| &p.ui) {
        Some(ParamUi::Popup { options }) => options,
        _ => &[],
    }
}

/// Make `l` play audio track `track` (0 = the file's first). Errors with the reason when the
/// layer has no choice of tracks or the file doesn't have that one; `Ok(false)` when it already
/// plays it.
pub fn set_track(l: &mut Layer, track: u32) -> Result<bool, String> {
    let n = layer_options(l).len();
    if n == 0 {
        return Err(format!("“{}” has no choice of audio track (its file has one track)", l.name));
    }
    if track as usize >= n {
        return Err(format!("“{}”: track {track} doesn't exist (its file has {n}: 0 to {})", l.name, n - 1));
    }
    match l.props.prop_mut(PATH) {
        Some(p) if p.value != Value::Enum(track) => {
            p.value = Value::Enum(track);
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// What [`sync`] does to one layer.
enum Fix {
    /// Add the popup with these options.
    Add(Vec<String>),
    /// Replace the popup's options (the footage was probed again).
    Options(Vec<String>),
    /// The footage has a single audio track (or none) now.
    Remove,
}

/// Whether `path` is a container whose audio tracks are listed (MP4 / MOV, Matroska / WebM):
/// an empty list there means "not probed for tracks yet". Any other file has one track.
fn lists_tracks(path: &str) -> bool {
    let ext = std::path::Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    ["mp4", "m4v", "m4a", "mov", "qt", "3gp", "3g2", "mkv", "mka", "mk3d", "webm"].contains(&ext.as_str())
}

/// The fix `l` needs given its footage's track labels (`None`: not footage with audio) and
/// whether its file lists tracks at all ([`lists_tracks`]).
fn fix_for(l: &Layer, tracks: Option<&[String]>, listed: bool) -> Option<Fix> {
    let audio = l.props.group("audio")?;
    let cur = audio.get(MATCH);
    match (tracks, cur) {
        (Some(t), None) if t.len() >= 2 => Some(Fix::Add(t.to_vec())),
        (Some(t), Some(p)) if t.len() >= 2 => match &p.ui {
            ParamUi::Popup { options } if options.as_slice() == t => None,
            _ => Some(Fix::Options(t.to_vec())),
        },
        // Unknown (not probed for tracks yet): keep the layer's choice. P8a: only for files
        // that list tracks; footage replaced by a WAV or an MP3 kept a track it doesn't have.
        (Some([]), Some(_)) if listed => None,
        (_, Some(_)) => Some(Fix::Remove),
        _ => None,
    }
}

/// Make every footage layer's Audio Track popup match its footage's audio tracks. Comps that
/// need nothing are left untouched (no copy-on-write). Returns whether anything changed.
pub fn sync(p: &mut Project) -> bool {
    let tracks: HashMap<ItemId, &Footage> = p
        .items
        .iter()
        .filter_map(|(id, i)| match &i.kind {
            ItemKind::Footage(f) => Some((*id, f)),
            _ => None,
        })
        .collect();
    // The track every layer of a footage item that has the popup plays
    // (`None`: they disagree): a new layer of that item starts on it.
    let mut agreed: HashMap<ItemId, Option<u32>> = HashMap::new();
    for (_, comp) in p.comps() {
        for l in &comp.layers {
            if let LayerSource::Footage { item } = &l.source
                && l.props.prop(PATH).is_some()
            {
                let t = layer_track(l);
                agreed.entry(*item).and_modify(|a| *a = a.filter(|x| *x == t)).or_insert(Some(t));
            }
        }
    }
    let mut fixes: Vec<(ItemId, usize, Fix, u32)> = Vec::new();
    for (cid, comp) in p.comps() {
        for (li, l) in comp.layers.iter().enumerate() {
            let f = match &l.source {
                LayerSource::Footage { item } => tracks.get(item).filter(|f| f.has_audio),
                _ => None,
            };
            if let Some(fix) = fix_for(l, f.map(|f| f.audio_tracks.as_slice()), f.is_some_and(|f| lists_tracks(&f.path))) {
                let start = match (&fix, &l.source) {
                    (Fix::Add(_), LayerSource::Footage { item }) => agreed.get(item).copied().flatten().unwrap_or(0),
                    _ => 0,
                };
                fixes.push((*cid, li, fix, start));
            }
        }
    }
    let changed = !fixes.is_empty();
    for (cid, li, fix, start) in fixes {
        let uid = if matches!(fix, Fix::Add(_)) { p.alloc() } else { 0 };
        let Some(audio) = p.comp_mut(cid).and_then(|c| c.layers.get_mut(li)).and_then(|l| l.props.group_mut("audio")) else { continue };
        match fix {
            Fix::Add(options) => {
                let start = start.min(options.len().saturating_sub(1) as u32);
                let mut prop = Property::new(uid, MATCH, NAME, Value::Enum(start)).with_ui(ParamUi::Popup { options });
                prop.static_only = true;
                audio.children.push(prop.into());
            }
            Fix::Options(options) => {
                if let Some(prop) = audio.get_mut(MATCH) {
                    let last = options.len().saturating_sub(1) as u32;
                    if let Value::Enum(i) = &mut prop.value {
                        *i = (*i).min(last);
                    }
                    prop.ui = ParamUi::Popup { options };
                }
            }
            Fix::Remove => audio.children.retain(|n| !matches!(n, Node::Prop(q) if q.match_id == MATCH)),
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Comp, Label, build};

    fn project(tracks: &[&str]) -> (Project, ItemId, ItemId) {
        let mut p = Project::default();
        let f = Footage {
            path: "/m/a.mkv".into(),
            kind: crate::FootageKind::Video,
            width: 16,
            height: 16,
            has_video: true,
            has_audio: true,
            audio_tracks: tracks.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        };
        let item = p.add_item("a.mkv", Label::None, None, ItemKind::Footage(f));
        let comp = Comp::new(16, 16, effectcraft_time::FrameRate::FPS_30, effectcraft_time::Tick::from_seconds_f64(1.0));
        let l = build::layer(&mut p, &comp, "a", LayerSource::Footage { item }, (16, 16), None);
        let mut comp = comp;
        comp.layers.push(l);
        let cid = p.add_item("C", Label::None, None, ItemKind::Comp(std::sync::Arc::new(comp)));
        (p, item, cid)
    }

    fn layer(p: &Project, cid: ItemId) -> &Layer {
        &p.comps().find(|(id, _)| **id == cid).map(|(_, c)| c).expect("comp").layers[0]
    }

    fn set_tracks(p: &mut Project, item: ItemId, tracks: &[&str]) {
        if let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|i| &mut i.kind) {
            f.audio_tracks = tracks.iter().map(|s| s.to_string()).collect();
        }
    }

    #[test]
    fn multi_track_footage_layers_get_a_popup_that_follows_the_footage() {
        let (mut p, item, cid) = project(&["1: AAC Stereo", "2: AC-3 5.1 [jpn]"]);
        assert!(sync(&mut p));
        let prop = layer(&p, cid).props.prop(PATH).expect("popup");
        assert!(prop.static_only);
        assert!(matches!(&prop.ui, ParamUi::Popup { options } if options.len() == 2));
        assert_eq!(layer_track(layer(&p, cid)), 0);
        assert!(!sync(&mut p), "nothing to do the second time");

        // The user picks track 3 of three; the file is replaced by one with two tracks.
        set_tracks(&mut p, item, &["1", "2", "3"]);
        assert!(sync(&mut p));
        if let Some(c) = p.comp_mut(cid) {
            c.layers[0].props.prop_mut(PATH).expect("popup").value = Value::Enum(2);
        }
        assert_eq!(layer_track(layer(&p, cid)), 2);
        set_tracks(&mut p, item, &["1", "2"]);
        assert!(sync(&mut p));
        assert_eq!(layer_track(layer(&p, cid)), 1, "clamped to the last track");

        // Not probed for tracks (older project): the choice stays.
        set_tracks(&mut p, item, &[]);
        assert!(!sync(&mut p));
        assert_eq!(layer_track(layer(&p, cid)), 1);

        // A single-track file: no popup, the first track plays.
        set_tracks(&mut p, item, &["1"]);
        assert!(sync(&mut p));
        assert!(layer(&p, cid).props.prop(PATH).is_none());
        assert_eq!(layer_track(layer(&p, cid)), 0);
    }

    /// Footage replaced by a file whose tracks aren't listed (a WAV, an MP3) plays
    /// its one track; the popup used to stay with a track the new file doesn't have (silence).
    #[test]
    fn footage_replaced_by_a_single_track_format_drops_the_popup() {
        let (mut p, item, cid) = project(&["1: AAC Stereo", "2: AC-3 5.1 [jpn]"]);
        sync(&mut p);
        if let Some(c) = p.comp_mut(cid) {
            c.layers[0].props.prop_mut(PATH).expect("popup").value = Value::Enum(1);
        }
        if let Some(ItemKind::Footage(f)) = p.item_mut(item).map(|i| &mut i.kind) {
            f.path = "/m/voice.WAV".into();
            f.audio_tracks.clear();
        }
        assert!(sync(&mut p));
        assert!(layer(&p, cid).props.prop(PATH).is_none());
        assert_eq!(layer_track(layer(&p, cid)), 0);
    }

    /// A new layer of footage whose layers all play one track starts on it
    /// (a new comp played track 1 whatever its sequence clips were set to);
    /// layers that disagree give the first track.
    #[test]
    fn a_new_layer_starts_on_the_track_the_footages_other_layers_agree_on() {
        let (mut p, item, cid) = project(&["1: AAC Stereo [ja]", "2: AAC Stereo [en]"]);
        sync(&mut p);
        if let Some(c) = p.comp_mut(cid) {
            c.layers[0].props.prop_mut(PATH).expect("popup").value = Value::Enum(1);
        }
        let add_comp = |p: &mut Project| {
            let comp = Comp::new(16, 16, effectcraft_time::FrameRate::FPS_30, effectcraft_time::Tick::from_seconds_f64(1.0));
            let l = build::layer(p, &comp, "b", LayerSource::Footage { item }, (16, 16), None);
            let mut comp = comp;
            comp.layers.push(l);
            p.add_item("C2", Label::None, None, ItemKind::Comp(std::sync::Arc::new(comp)))
        };
        let second = add_comp(&mut p);
        assert!(sync(&mut p));
        assert_eq!(layer_track(layer(&p, second)), 1, "the agreed track");
        assert_eq!(layer_track(layer(&p, cid)), 1, "the existing layer keeps its choice");

        // The two layers now disagree: a third layer starts on the first track.
        if let Some(c) = p.comp_mut(second) {
            c.layers[0].props.prop_mut(PATH).expect("popup").value = Value::Enum(0);
        }
        let third = add_comp(&mut p);
        assert!(sync(&mut p));
        assert_eq!(layer_track(layer(&p, third)), 0);
    }

    #[test]
    fn set_track_picks_a_track_the_file_has() {
        let (mut p, _, cid) = project(&["1: AAC Stereo", "2: AC-3 5.1 [jpn]"]);
        sync(&mut p);
        let c = p.comp_mut(cid).expect("comp");
        assert_eq!(layer_options(&c.layers[0]).len(), 2);
        assert_eq!(set_track(&mut c.layers[0], 1), Ok(true));
        assert_eq!(layer_track(&c.layers[0]), 1);
        assert_eq!(set_track(&mut c.layers[0], 1), Ok(false));
        assert!(set_track(&mut c.layers[0], 2).is_err());
        assert_eq!(layer_track(&c.layers[0]), 1);
    }

    #[test]
    fn set_track_refuses_a_single_track_layer() {
        let (mut p, _, cid) = project(&["1: AAC Stereo"]);
        sync(&mut p);
        let c = p.comp_mut(cid).expect("comp");
        assert!(layer_options(&c.layers[0]).is_empty());
        assert!(set_track(&mut c.layers[0], 0).is_err());
    }

    #[test]
    fn single_track_footage_gets_no_popup() {
        let (mut p, _, cid) = project(&["1: AAC Stereo"]);
        assert!(!sync(&mut p));
        assert!(layer(&p, cid).props.prop(PATH).is_none());
    }
}
