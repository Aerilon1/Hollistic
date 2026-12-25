//! Flow Retime's defaults for new instances are `flow::Tuning::DEFAULT`'s; a saved
//! instance without the parameters (older than them) reads the same, except Tracking Prep (None,
//! as it rendered before it existed).

use effectcraft_effects::Params;
use effectcraft_effects::flow_retime::{self, ID, settings};
use effectcraft_flow::Tuning;

#[test]
fn flow_retime_defaults_are_the_tuning() {
    let Some(s) = effectcraft_effects::find(ID) else { panic!("Flow Retime is registered") };
    let new = Params { values: s.params.iter().map(|p| (p.id.to_string(), p.default.clone())).collect() };
    let t = Tuning::DEFAULT;
    for pr in [new.clone(), Params::default()] {
        let st = settings(&pr);
        assert_eq!((st.hold_below, st.line_layer, st.palette_snap), (t.hold_below, t.line_layer, t.palette_snap));
    }
    assert_eq!(settings(&new).prep.base(), t.tracking_prep);
    assert_eq!(settings(&Params::default()).prep.base(), effectcraft_flow::Prep::None);
    assert_eq!(effectcraft_effects::migrate::legacy_default(ID, "trackingPrep"), Some(effectcraft_keyframe::Value::Enum(0)));
    assert_eq!(flow_retime::HOLD_BELOW as f32, t.hold_below);
    assert_eq!(flow_retime::PALETTE_SNAP as f32, t.palette_snap);
}
