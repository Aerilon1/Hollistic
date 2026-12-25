//! The host's exporter gives the Render Queue's processed-audio prepare the
//! export's own Render Settings overrides (`Exporter::apply_render_settings` →
//! `effectcraft_export::apply_render_settings`): without it the prepare reads the saved project
//! and an Effects ▸ All On export misses the chunks of a layer whose Effects switch is off.

use effectcraft_project::render_queue::{CurrentOrOff, EffectsMode, RenderSettings};
use serde_json::json;

#[test]
fn the_session_exporter_applies_the_exports_overrides() {
    let mut s = effectcraft_host::session();
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 36, "frameRate": 25, "duration": 2})).unwrap();
    let cid = s.active_comp_id().unwrap();
    s.execute("layer.newSolid", json!({"name": "S", "color": "#000000"})).unwrap();
    let mut p = (*s.project).clone();
    let l = &mut p.comp_mut(cid).unwrap().layers[0];
    (l.switches.effects, l.switches.solo) = (false, true);
    let settings = RenderSettings { effects: EffectsMode::AllOn, solo: CurrentOrOff::AllOff, ..RenderSettings::default() };
    s.exporter.as_ref().expect("the host session exports").apply_render_settings(&mut p, &settings);
    let l = &p.comp(cid).unwrap().layers[0];
    assert!(l.switches.effects && !l.switches.solo, "Effects All On and Solo Switches All Off applied");
}
