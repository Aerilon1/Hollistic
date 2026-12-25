//! The layer drop-down of a parameter that reads a layer's sound (an Audio Layer,
//! as in Jolt's Audio Onsets trigger): only layers with sound are listed, the music (sound with no
//! picture) first, one line per entry. The entries keep the layer's number in the comp.

use effectcraft_engine::project::edit_sequence::{source_has_audio, source_has_video};
use effectcraft_engine::project::{Layers, Project};
use egui::{Rect, Ui};

use crate::Tokens;
use crate::widgets;

/// Whether the layer parameter `match_id` reads a layer's sound.
pub(super) fn wants_sound(match_id: &str) -> bool {
    match_id.rsplit('/').next() == Some("audioLayer")
}

/// The indexes (in `layers`) of the layers to list: those with sound, sound-only ones first, each
/// group in layer order; the layer set now (`current`) stays listed (last) even without sound, so
/// the list shows what is set.
pub(super) fn with_sound(project: &Project, layers: &Layers, current: Option<usize>) -> Vec<usize> {
    let mut sound: Vec<usize> = (0..layers.len()).filter(|&i| layers.get(i).is_some_and(|l| source_has_audio(project, l))).collect();
    sound.sort_by_key(|&i| layers.get(i).is_some_and(|l| source_has_video(project, l)));
    if let Some(c) = current.filter(|c| *c < layers.len() && !sound.contains(c)) {
        sound.push(c);
    }
    sound
}

/// "N. name", the name cut to one line.
fn entry(layers: &Layers, i: usize) -> Option<String> {
    let name: String = layers.get(i)?.name.chars().collect();
    let name = if name.chars().count() > 30 { format!("{}…", name.chars().take(29).collect::<String>()) } else { name };
    Some(format!("{}. {name}", i + 1))
}

/// [`widgets::layer_picker`] over the layers with sound. Returns the pick as it does.
pub(super) fn picker(ui: &mut Ui, rect: Rect, project: &Project, layers: &Layers, current: Option<u64>, t: &Tokens, id: egui::Id) -> Option<Option<u64>> {
    let at = current.and_then(|c| layers.iter().position(|l| l.id.0 == c));
    let label = at.and_then(|i| entry(layers, i)).unwrap_or_else(|| crate::i18n::tr("None").to_string());
    let pop = id.with("pop");
    if widgets::dropdown(ui, rect, &label, t, id).clicked() {
        widgets::open_popup(ui, pop);
    }
    if !widgets::popup_is_open(ui, pop) {
        return None;
    }
    let shown = with_sound(project, layers, at);
    let mut options = vec![crate::i18n::tr("None").to_string()];
    options.extend(shown.iter().filter_map(|&i| entry(layers, i)));
    let highlighted = at.and_then(|a| shown.iter().position(|&i| i == a)).map_or(0, |p| p + 1);
    match widgets::popup_menu(ui, pop, rect.left_bottom(), &options, Some(highlighted)) {
        Some(0) => Some(None),
        Some(picked) => shown.get(picked - 1).and_then(|&i| layers.get(i)).map(|l| Some(l.id.0)),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::project::{Footage, ItemKind};

    #[test]
    fn only_layers_with_sound_are_listed_music_first() {
        let mut s = effectcraft_engine::Session::default();
        s.execute("project.setup", serde_json::json!({"name": "M", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
        let mut ids = vec![];
        for (name, video, audio) in [("clip.mp4", true, true), ("still.png", true, false), ("music.wav", false, true), ("bed.wav", false, true)] {
            let f = Footage { path: name.into(), has_video: video, has_audio: audio, ..Default::default() };
            ids.push(std::sync::Arc::make_mut(&mut s.project).add_item(name, Default::default(), None, ItemKind::Footage(f)));
        }
        for id in ids.iter() {
            s.execute("layer.addItem", serde_json::json!({"item": id.0, "time": 0, "duration": 5})).unwrap();
        }
        // A solid (the usual visualiser layer) has no sound: never offered.
        s.execute("layer.newSolid", serde_json::json!({"name": "Backdrop"})).unwrap();
        let comp = s.active_comp().unwrap();
        let names = |v: Vec<usize>| v.into_iter().filter_map(|i| comp.layers.get(i).map(|l| l.name.clone())).collect::<Vec<_>>();
        let listed = names(with_sound(&s.project, &comp.layers, None));
        assert_eq!(listed.len(), 3, "{listed:?}");
        assert!(!listed.iter().any(|n| n.contains("still") || n.contains("Backdrop")), "{listed:?}");
        assert!(listed[0].contains("wav") && listed[1].contains("wav") && listed[2].contains("clip"), "music first: {listed:?}");
        // A layer without sound that is set now stays listed (last), so the
        // list shows what is set; a layer with sound is not listed twice.
        let still = comp.layers.iter().position(|l| l.name.contains("still"));
        let set = names(with_sound(&s.project, &comp.layers, still));
        assert_eq!(set.len(), 4, "{set:?}");
        assert!(set[3].contains("still"), "{set:?}");
        let music = comp.layers.iter().position(|l| l.name.contains("music"));
        assert_eq!(with_sound(&s.project, &comp.layers, music).len(), 3);
        assert_eq!(with_sound(&s.project, &comp.layers, Some(99)).len(), 3, "a stale index adds nothing");
        assert!(wants_sound("trigger/audioLayer") && wants_sound("audioLayer") && !wants_sound("source"));
        let long = comp.layers.get(0).unwrap().name.clone();
        assert!(entry(&comp.layers, 0).unwrap().ends_with(&long));
    }
}
