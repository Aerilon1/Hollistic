//! A Roto Brush / Object Matte Input Key the engine migrated
//! (`<older key>~<frames>`) seeds the chain keys as the older key did, so frozen mattes, saved
//! tracking and kept segmentations made under it still apply; another key seeds others.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use effectcraft_effects::Params;
use effectcraft_effects::object_matte;
use effectcraft_effects::roto::{self, INPUT_KEY};
use effectcraft_keyframe::Value;

fn keyed(key: &str) -> Params {
    let mut p = Params::default();
    p.values.insert(INPUT_KEY.into(), Value::Str(key.into()));
    p
}

#[test]
fn a_migrated_input_key_seeds_as_the_older_key() {
    let (size, fps) = ([160.0, 120.0], 25.0);
    let older = keyed("0123456789abcdef");
    let migrated = keyed("0123456789abcdef~fedcba9876543210");
    let other = keyed("0123456789abcdee");
    assert_eq!(roto::seed(&migrated, size, fps), roto::seed(&older, size, fps));
    assert_ne!(roto::seed(&other, size, fps), roto::seed(&older, size, fps));
    let om = |p: &Params| object_matte::seed(p, size, fps, None, false);
    assert_eq!(om(&migrated), om(&older));
    assert_ne!(om(&other), om(&older));
}
