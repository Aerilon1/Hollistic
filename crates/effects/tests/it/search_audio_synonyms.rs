//! Effects & Presets search synonyms for the audio visualisers.

use effectcraft_effects::{find, name_matches};

fn found(id: &str, q: &str) -> bool {
    name_matches(find(id).expect("effect"), q)
}

#[test]
fn audiogram_words_find_the_audio_visualisers() {
    for id in ["ec.generate.audiowaveform", "ec.generate.audiospectrum", "ec.generate.smoothspectrum"] {
        for q in ["audiogram", "visualizer", "visualiser", "sound wave", "vu"] {
            assert!(found(id, q), "{id} {q}");
        }
    }
    assert!(!found("ec.generate.lensflare", "audiogram"));
    assert!(!found("ec.generate.lensflare", "sound wave"));
}
