//! Effects & Presets search synonyms.

use effectcraft_effects::{find, name_matches};

fn found(id: &str, q: &str) -> bool {
    name_matches(find(id).expect("effect"), q)
}

#[test]
fn look_words_find_lumetri_color() {
    for q in ["look", "teal", "cinematic", "grade", "grading"] {
        assert!(found("ec.color.lumetri", q), "{q}");
    }
    assert!(!found("ec.color.lumetri", "flash"));
}

#[test]
fn flash_and_muzzle_find_the_flares() {
    for id in ["ec.generate.lensflare", "ec.generate.cclightburst"] {
        for q in ["flash", "muzzle"] {
            assert!(found(id, q), "{id} {q}");
        }
    }
    assert!(!found("ec.generate.lensflare", "teal"));
}
