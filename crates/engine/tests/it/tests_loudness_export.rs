//! Output Module ▸ Loudness over the command API (`renderQueue.add` /
//! `renderQueue.setOutputModule` params `loudness`, `truePeak`, `loudnessMaxGain`).

use effectcraft_project::audio_mix::{LoudnessMode, LoudnessNorm};
use serde_json::json;

use effectcraft_engine::Session;

fn session() -> Session {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 64, "height": 36, "frameRate": 24, "duration": 2})).unwrap();
    s
}

#[test]
fn loudness_streaming_is_set_saved_and_undone() {
    let mut s = session();
    let id = s.execute("renderQueue.add", json!({"comp": "C", "format": "wav"})).unwrap()["item"].clone();
    assert!(s.project.render_queue[0].output.loudness.is_off(), "off by default (D-N1)");
    s.execute("renderQueue.setOutputModule", json!({"item": id, "loudness": "streaming"})).unwrap();
    let l = s.project.render_queue[0].output.loudness;
    assert_eq!(l, LoudnessNorm { mode: LoudnessMode::Target(-14.0), true_peak: -1.0, max_gain_db: 20.0 });
    // Save / load keeps it.
    let p = effectcraft_project::Project::from_json(&s.project.to_json()).unwrap();
    assert_eq!(p.render_queue[0].output.loudness, l);
    // One undo step restores Off.
    assert!(s.undo());
    assert!(s.project.render_queue[0].output.loudness.is_off());
}

#[test]
fn loudness_numbers_are_clamped_and_bad_values_refused() {
    let mut s = session();
    let id =
        s.execute("renderQueue.add", json!({"comp": "C", "format": "wav", "loudness": "podcast", "truePeak": -2.0, "loudnessMaxGain": 12})).unwrap()["item"]
            .clone();
    let l = s.project.render_queue[0].output.loudness;
    assert_eq!((l.mode, l.true_peak, l.max_gain_db), (LoudnessMode::Target(-16.0), -2.0, 12.0));
    s.execute("renderQueue.setOutputModule", json!({"item": id, "loudness": -60})).unwrap();
    assert_eq!(s.project.render_queue[0].output.loudness.mode, LoudnessMode::Target(-40.0));
    s.execute("renderQueue.setOutputModule", json!({"item": id, "loudness": "-18.5", "truePeak": 3, "loudnessMaxGain": 99})).unwrap();
    let l = s.project.render_queue[0].output.loudness;
    assert_eq!((l.mode, l.true_peak, l.max_gain_db), (LoudnessMode::Target(-18.5), 0.0, 40.0));
    s.execute("renderQueue.setOutputModule", json!({"item": id, "loudness": "broadcast"})).unwrap();
    assert_eq!(s.project.render_queue[0].output.loudness.target(), Some(-23.0));
    for bad in [json!("loud"), json!(true), json!({"x": 1})] {
        let e = s.execute("renderQueue.setOutputModule", json!({"item": id, "loudness": bad})).unwrap_err().to_string();
        assert!(e.contains("loudness: off|streaming|podcast|broadcast|<LUFS>"), "{e}");
    }
    assert!(s.execute("renderQueue.setOutputModule", json!({"item": id, "truePeak": "high"})).is_err());
    s.execute("renderQueue.setOutputModule", json!({"item": id, "loudness": "off"})).unwrap();
    assert!(s.project.render_queue[0].output.loudness.is_off());
    // The module shows it in its description only when on.
    assert!(!s.project.render_queue[0].output.describe().iter().any(|(k, _)| *k == "Loudness"));
}
