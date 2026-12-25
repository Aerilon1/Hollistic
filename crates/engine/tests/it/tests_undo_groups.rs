//! A command built from several commands is one undo step at any undo-levels limit
//! and costs the user's history one step, not one per sub-step (`Session::fold_undo`).

use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 320,
            height: 180,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(5.0),
            has_video: true,
            ..Default::default()
        })
    }
}

fn sequence() -> Session {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Edit", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let wide = s.execute("file.import", json!({"paths": ["/m/a_wide.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": wide, "lane": 0, "time": 0})).unwrap();
    s
}

fn solid_comp() -> Session {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 160, "height": 90, "frameRate": 25, "duration": 2})).unwrap();
    let lid = s.execute("layer.newSolid", json!({"name": "S", "color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
    s.state.selected_layers = vec![LayerId(lid)];
    s
}

type Cmd = (&'static str, serde_json::Value);

fn cmds() -> Vec<(&'static str, fn() -> Session, Cmd)> {
    vec![
        ("sequence.makeVersion", sequence, ("sequence.makeVersion", json!({"aspect": "9:16", "analyze": false}))),
        ("audio.eqPreset", solid_comp, ("audio.eqPreset", json!({"preset": "voiceLowRolloff"}))),
    ]
}

#[test]
fn one_undo_returns_to_the_start_at_a_limit_of_two() {
    for (name, make, (id, p)) in cmds() {
        let mut s = make();
        s.prefs.general.undo_levels = 2;
        let before = s.project.clone();
        let r = s.execute(id, p);
        assert!(r.is_ok(), "{name}: {r:?}");
        assert!(!s.project.same_content(&before), "{name}: changed nothing");
        assert!(s.undo(), "{name}: nothing to undo");
        assert!(s.project.same_content(&before), "{name}: one Undo must reach the project as it was");
    }
}

#[test]
fn a_command_costs_one_older_step_not_one_per_sub_step() {
    for (name, make, (id, p)) in cmds() {
        let mut s = make();
        s.prefs.general.undo_levels = 10;
        for i in 0..10 {
            s.execute("layer.newSolid", json!({"name": format!("E{i}"), "color": "#808080"})).unwrap();
        }
        assert_eq!(s.history.undo.len(), 10, "{name}");
        let earlier: Vec<_> = s.history.undo.iter().map(|(_, p)| p.clone()).collect();
        let before = s.project.clone();
        s.execute(id, p).unwrap();
        assert_eq!(s.history.undo.len(), 10, "{name}: the stack stays full");
        for (k, (_, st)) in s.history.undo[..9].iter().enumerate() {
            assert!(Arc::ptr_eq(st, &earlier[k + 1]), "{name}: the 9 newest earlier steps are kept (slot {k})");
        }
        assert!(Arc::ptr_eq(&s.history.undo[9].1, &before), "{name}: the command is the last step");
    }
}

/// The working line's steps as (label, state address): what a failed command must leave as it was.
fn line(v: &[(String, Arc<effectcraft_project::Project>)]) -> Vec<(String, usize)> {
    v.iter().map(|(l, p)| (l.clone(), Arc::as_ptr(p) as usize)).collect()
}

/// Review: a command that fails half-way (Make Sequence and Auto Reframe on a sequence with no
/// clip: the resize is made, then the reframe refuses) puts the user's whole history back. Folding
/// then undoing dropped their oldest step at the limit and turned their Redo into a branch.
#[test]
fn a_failed_command_puts_the_history_back_with_its_redo() {
    for levels in [1u32, 2, 10] {
        for with_redo in [false, true] {
            let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
            s.execute("project.setup", json!({"name": "Edit", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
            s.prefs.general.undo_levels = levels;
            for i in 0..=levels {
                s.execute("comp.new", json!({"name": format!("E{i}"), "width": 16, "height": 16, "duration": 1, "open": false})).unwrap();
            }
            if with_redo {
                assert!(s.undo());
            }
            let (undo, redo, branches) = (line(&s.history.undo), line(&s.history.redo), s.history.branches.len());
            let before = s.project.clone();
            let cid = s.active_comp_id().unwrap();
            let r = s.execute("layer.autoReframe", json!({"comp": cid.0, "scope": "all", "makeSequence": "9:16", "analyze": false}));
            let at = format!("limit {levels}, redo {with_redo}");
            assert!(r.is_err(), "{at}: {r:?}");
            assert!(Arc::ptr_eq(&s.project, &before), "{at}: the project is back");
            assert_eq!(line(&s.history.undo), undo, "{at}: every undo step stays");
            assert_eq!(line(&s.history.redo), redo, "{at}: Redo stays");
            assert_eq!(s.history.branches.len(), branches, "{at}: no new branch");
            if with_redo {
                assert!(s.redo(), "{at}: Redo works");
            }
        }
    }
}

/// Review: an EQ preset on a solid and a camera (which takes no effects) failed after the solid
/// got its EQ, and the half-made EQ stayed as a step of its own. Now nothing stays.
#[test]
fn a_failed_eq_preset_leaves_nothing_behind() {
    let mut s = solid_comp();
    s.prefs.general.undo_levels = 2;
    let sol = s.state.selected_layers[0].0;
    let cam = s.execute("layer.newCamera", json!({"name": "Cam"})).unwrap()["layer"].as_u64().unwrap();
    let (undo, before) = (line(&s.history.undo), s.project.clone());
    assert!(s.execute("audio.eqPreset", json!({"preset": "voiceLowRolloff", "layers": [sol, cam]})).is_err());
    assert!(Arc::ptr_eq(&s.project, &before), "no EQ is left on the solid");
    assert_eq!(line(&s.history.undo), undo, "the history is as it was");
}
