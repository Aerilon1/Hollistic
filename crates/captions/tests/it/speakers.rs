//! Find Speakers' clustering of short speakers.

use effectcraft_captions::speakers::{Voice, cluster};

/// A 1 s noise cluster looked at (and kept: no cluster had enough speech yet) before two short
/// turns of one voice joined into 4 s of speech still joins that voice afterwards.
#[test]
fn a_kept_short_cluster_joins_a_voice_made_long_enough_later() {
    let s: f32 = 0.35;
    let a = [1.0, 0.0, 0.0];
    let b = [s, (1.0 - s * s).sqrt(), 0.0];
    let noise = [0.0, 0.0, 1.0];
    let voices = [Voice { embedding: &a, seconds: 2.0 }, Voice { embedding: &b, seconds: 2.0 }, Voice { embedding: &noise, seconds: 1.0 }];
    assert_eq!(cluster(&voices, 8), [0, 0, 0]);
    // Two short voices nothing alike still stay two.
    let voices = [Voice { embedding: &a, seconds: 2.0 }, Voice { embedding: &noise, seconds: 2.0 }];
    assert_eq!(cluster(&voices, 8), [0, 1]);
}
