//! The Edit timeline's unit tests (split out of `panels/edit_timeline.rs`; a pure move).

use super::*;
use effectcraft_engine::Session;

/// The Export button reads the render's progress in whole percent.
#[test]
fn the_export_button_reads_the_render_progress() {
    assert_eq!(export_label(Some((42, 100))), "Exporting 42 %");
    assert_eq!(export_label(Some((1, 3))), "Exporting 33 %");
    assert_eq!(export_label(Some((5, 4))), "Exporting 100 %", "never past 100");
    assert_eq!(export_label(Some((0, 0))), "Exporting", "no frame count yet");
    assert_eq!(export_label(None), "Exporting");
}

/// The default path comes from the Render Queue's own rule: the sequence's name
/// and the template's extension, in a folder (an unsaved project has no folder of its own).
#[test]
fn the_export_default_path_names_the_sequence_and_follows_the_template() {
    let mut s = Session::default();
    s.execute("project.setup", serde_json::json!({"name": "My Cut", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
    let comp = s.active_comp_id().unwrap().0;
    let default = s.project.render_templates.default_name(
        effectcraft_engine::project::render_templates::TemplateKind::OutputModule,
        effectcraft_engine::project::render_templates::TemplateSlot::Movie,
    );
    let path = export_default_path(&s, comp, &default);
    let name = std::path::Path::new(&path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    assert!(name.starts_with("My Cut"), "{path}");
    assert!(std::path::Path::new(&path).is_absolute(), "{path}");
    let png = s.project.render_templates.output_module_list().into_iter().find(|m| m.format.is_sequence());
    if let Some(png) = png {
        let p = export_default_path(&s, comp, &png.name);
        assert_ne!(p, path, "a sequence template names its files differently: {p}");
    }
}

/// Video tracks V2 / V1 (44 px), the 8 px divider, audio tracks A1 / A2 (44 px),
/// from y = 100.
fn sample_rows() -> Vec<Row> {
    let row = |kind, lane, y0| Row { kind, lane, sub: 0, y0, h: 44.0 };
    vec![row(BarKind::Video, 1, 100.0), row(BarKind::Video, 0, 144.0), row(BarKind::Audio, 0, 196.0), row(BarKind::Audio, 1, 240.0)]
}

/// A drop between the sections or past the last track used to land nowhere.
#[test]
fn drops_between_and_below_tracks_clamp_to_the_nearest_or_make_the_next_one() {
    let rows = sample_rows();
    assert_eq!(drop_lane_at(&rows, 150.0), Some((BarKind::Video, 0)), "on a track");
    // The divider (188..196): the nearer side.
    assert_eq!(drop_lane_at(&rows, 190.0), Some((BarKind::Video, 0)));
    assert_eq!(drop_lane_at(&rows, 194.0), Some((BarKind::Audio, 0)));
    // Just under the last track: still it; well under (past half its height): the next one.
    assert_eq!(drop_lane_at(&rows, 290.0), Some((BarKind::Audio, 1)));
    assert_eq!(drop_lane_at(&rows, 284.0 + 40.0), Some((BarKind::Audio, 2)), "40 px below the last track");
    // Above the first row: that row.
    assert_eq!(drop_lane_at(&rows, 90.0), Some((BarKind::Video, 1)));
    // No audio tracks: below the pictures is where the first audio track goes.
    assert_eq!(drop_lane_at(&rows[..2], 188.0 + 40.0), Some((BarKind::Audio, 0)));
    assert_eq!(drop_lane_at(&[], 10.0), None);
}

/// A drop over a keyframe lane's room (under V2, under V1 above the divider,
/// under the last audio track) lands on the track the lane sits under: it went to the next track
/// down in the lower half of the room, or made a new audio track under the last one.
#[test]
fn a_drop_over_a_keyframe_lane_lands_on_its_track() {
    let edit = edit_sequence::EditLayout::default();
    let lay = Layout { bars: vec![], video_rows: vec![1, 1], audio_rows: vec![1], fx_rows: 0 };
    let last_audio = (lay.audio_rows.len().max(edit.audio_tracks.len()) - 1) as u16;
    let gaps = [(BarKind::Video, 1, 84.0), (BarKind::Video, 0, 84.0), (BarKind::Audio, last_audio, 84.0)];
    let (rows, _, gap_y) = rows_with(&edit, &lay, 0.0, 0.0, &gaps);
    let drop_rows = with_lane_room(&rows, &gaps);
    for ((kind, lane, h), y) in gaps.iter().zip(&gap_y) {
        for f in [0.05, 0.5, 0.95] {
            assert_eq!(drop_lane_at(&drop_rows, y + h * f), Some((*kind, *lane)), "{f} down the room under {kind:?} {lane}");
        }
    }
    // The tracks themselves, the divider and well below the last lane keep their meanings.
    for r in &rows {
        assert_eq!(drop_lane_at(&drop_rows, r.y0 + r.h * 0.5), Some((r.kind, r.lane)));
    }
    let last = drop_rows.last().copied().unwrap();
    assert_eq!(drop_lane_at(&drop_rows, last.y0 + last.h * 2.0), Some((BarKind::Audio, last.lane + 1)), "far below: a new audio track");
}

/// A drop a few pixels from the start lands on frame 0 (a still
/// dropped 2 px right landed on frame 1); further right, scrolled away from 0, or zoomed so far out
/// that 6 px spans seconds, it keeps the pointer's time.
#[test]
fn a_drop_near_the_start_lands_on_frame_zero() {
    let rows = sample_rows();
    let fr = effectcraft_engine::time::FrameRate::new(30, 1);
    let at = |tm: &TMap, x: f32| drop_target_in(&rows, tm, pos2(x, 150.0), fr).map(|d| d.2);
    let close = TMap { x0: 100.0, start: 0.0, pps: 30.0 }; // a frame a pixel
    assert_eq!(at(&close, 102.0), Some(0.0), "2 px right");
    assert_eq!(at(&close, 106.0), Some(0.0), "6 px right");
    assert_eq!(at(&close, 110.0), Some(10.0 / 30.0), "10 px right: its own frame");
    let far = TMap { pps: 1.0, ..close }; // 6 px = 6 s
    assert_eq!(at(&far, 103.0), Some(3.0), "zoomed out: the pointer's time");
    let scrolled = TMap { start: 0.1, ..close }; // 0 is 3 px left of the view
    assert_eq!(at(&scrolled, 102.0), Some(0.0), "0 just off the left edge still snaps");
    let scrolled = TMap { start: 5.0, ..close };
    assert!(at(&scrolled, 102.0).is_some_and(|t| (t - (5.0 + 2.0 / 30.0)).abs() < 1e-9), "0 far off screen: no snap");
}

/// Every gesture has its cursor (the arrow came back once the button went down).
#[test]
fn gestures_keep_their_cursor() {
    let trim = Drag::Trim {
        mode: EdgeMode::Trim,
        out: true,
        anchor_x: 0.0,
        edge: 0.0,
        applied: 0.0,
        layers: vec![],
        skip: vec![],
        unlinked: false,
        key: String::new(),
    };
    assert_eq!(drag_cursor(&trim), Some(egui::CursorIcon::ResizeHorizontal));
    assert_eq!(drag_cursor(&Drag::Gain { layer: 0, key: String::new(), last: None, at: 0.0 }), Some(egui::CursorIcon::ResizeVertical));
    assert_eq!(drag_cursor(&Drag::Slip { anchor_x: 0.0, applied: 0.0, layers: vec![], key: String::new() }), Some(egui::CursorIcon::ResizeHorizontal));
    assert_eq!(drag_cursor(&Drag::Scrub), None);
    assert_eq!(part_cursor(Part::Body), egui::CursorIcon::Grab);
    assert_eq!(part_cursor(Part::OutEdge), egui::CursorIcon::ResizeHorizontal);
}

/// A playhead off screen brings the view back (paged while playing, centred
/// otherwise), never before the start or past the end; one in view leaves it.
#[test]
fn view_follows_an_off_screen_playhead() {
    assert_eq!(follow_start(5.0, 0.0, 10.0, 60.0, 0), None);
    assert_eq!(follow_start(25.0, 0.0, 10.0, 60.0, 0), Some(20.0));
    assert_eq!(follow_start(25.0, 0.0, 10.0, 60.0, 1), Some(24.5));
    assert_eq!(follow_start(1.0, 30.0, 10.0, 60.0, 0), Some(0.0));
    assert_eq!(follow_start(59.0, 0.0, 10.0, 60.0, 1), Some(50.0));
    assert_eq!(follow_start(1.0, 30.0, 0.0, 60.0, 0), None);
    // Backwards, it pages to the playhead a little in from the right.
    assert_eq!(follow_start(25.0, 30.0, 10.0, 60.0, -1), Some(15.5));
}

/// A drag near or past either end of the lanes scrolls time that way, faster the
/// deeper; in the middle it doesn't.
#[test]
fn drags_at_the_lane_ends_scroll_time() {
    assert_eq!(edge_scroll(500.0, 100.0, 900.0, 100.0), 0.0);
    let left = edge_scroll(110.0, 100.0, 900.0, 100.0);
    let past = edge_scroll(0.0, 100.0, 900.0, 100.0);
    assert!(left < 0.0 && past < left, "{left} {past}");
    assert_eq!(past, -12.0);
    assert!(edge_scroll(895.0, 100.0, 900.0, 100.0) > 0.0);
    let mut d = Drag::Trim {
        mode: EdgeMode::Trim,
        out: true,
        anchor_x: 10.0,
        edge: 0.0,
        applied: 0.0,
        layers: vec![],
        skip: vec![],
        unlinked: false,
        key: String::new(),
    };
    shift_anchor(&mut d, -50.0);
    assert!(matches!(d, Drag::Trim { anchor_x, .. } if anchor_x == -40.0));
}

/// Move to Track Above / Below is enabled exactly when `clip.move` moves
/// something: the clips linked to the selection count, and from the picture bar so does the
/// sound that follows it (a grouped clip on V1 below, a joined clip's sound on A1, were
/// enabled rows that did nothing).
#[test]
fn move_track_rows_match_what_the_engine_moves() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 30})).unwrap();
    let item = |s: &mut Session, name: &str| {
        s.execute("comp.new", json!({"name": name, "width": 64, "height": 36, "frameRate": 30, "duration": 4, "open": false})).unwrap()["comp"]
            .as_u64()
            .unwrap()
    };
    let (a, b, c) = (item(&mut s, "A"), item(&mut s, "B"), item(&mut s, "C"));
    let add = |s: &mut Session, item: u64, lane: u64, t: f64| {
        s.execute("clip.add", json!({"item": item, "lane": lane, "time": t})).unwrap()["layer"].as_u64().unwrap()
    };
    let (la, lb) = (add(&mut s, a, 0, 0.0), add(&mut s, b, 1, 0.0));
    s.execute("clip.group", json!({"layers": [la, lb]})).unwrap();
    // A joined clip with its picture on V2 and its sound on A1.
    let lc = add(&mut s, c, 1, 10.0);
    s.edit("lanes", None, |p, _| {
        let cid = p.settings.master.unwrap();
        let m = p.comp_mut(cid).unwrap().layer_mut(LayerId(lc)).unwrap().clip.as_mut().unwrap();
        m.audio = Some(0);
        Ok(())
    })
    .unwrap();
    let moves = |s: &mut Session, sel: &[u64], audio: bool, up: bool| {
        let by = if up { 1 } else { -1 };
        let p = if audio { json!({"layers": sel, "lanes": 0, "audioLanes": -by}) } else { json!({"layers": sel, "lanes": by}) };
        let n = s.history.undo.len();
        s.execute("clip.move", p).unwrap();
        let moved = s.history.undo.len() > n;
        if moved {
            s.execute("edit.undo", json!({})).unwrap();
        }
        moved
    };
    for (sel, audio) in [(vec![lb], false), (vec![la], false), (vec![lc], false), (vec![lc], true)] {
        for up in [true, false] {
            let comp = s.active_comp().unwrap().clone();
            assert_eq!(move_room(&comp, &sel, audio, up), moves(&mut s, &sel, audio, up), "{sel:?} audio {audio} up {up}");
        }
    }
    let comp = s.active_comp().unwrap().clone();
    assert!(!move_room(&comp, &[lb], false, false), "the grouped clip on V1 has no track below");
    assert!(!move_room(&comp, &[lc], false, false), "the sound on A1 has no track above to follow the picture");
    assert!(move_room(&comp, &[lc], true, false), "the sound alone moves down");
}

/// Move to Track Above / Below is disabled, saying why, exactly when
/// `clip.move` refuses for a locked track or a locked clip in the way.
#[test]
fn move_track_rows_are_disabled_by_a_locked_track_or_clip() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 60})).unwrap();
    let item = s.execute("comp.new", json!({"name": "A", "width": 64, "height": 36, "frameRate": 30, "duration": 4, "open": false})).unwrap()["comp"]
        .as_u64()
        .unwrap();
    let add = |s: &mut Session, lane: u64, t: f64| s.execute("clip.add", json!({"item": item, "lane": lane, "time": t})).unwrap()["layer"].as_u64().unwrap();
    let (x, l, y, z) = (add(&mut s, 0, 0.0), add(&mut s, 1, 2.0), add(&mut s, 1, 10.0), add(&mut s, 0, 20.0));
    s.execute("layer.setSwitch", json!({"layers": [l], "switch": "lock", "value": true})).unwrap();
    while s.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len() < 3 {
        s.execute("tracks.add", json!({})).unwrap();
    }
    s.execute("tracks.set", json!({"index": 2, "locked": true})).unwrap();
    for (sel, up, why) in [(x, true, Some("locked clip `")), (y, true, Some("track V3 is locked")), (z, true, None), (y, false, None)] {
        let comp = s.active_comp().unwrap().clone();
        assert!(move_room(&comp, &[sel], false, up));
        let got = move_blocked(&comp, &[sel], false, up);
        assert_eq!(got.as_deref().map(|g| why.is_some_and(|w| g.contains(w))), why.map(|_| true), "{got:?}");
        let r = s.execute("clip.move", json!({"layers": [sel], "lanes": if up { 1 } else { -1 }}));
        assert_eq!(r.is_err(), why.is_some(), "the engine agrees: {r:?}");
        if r.is_ok() {
            s.execute("edit.undo", json!({})).unwrap();
        }
    }
}

#[test]
fn level_mapping_round_trips() {
    for db in [-40.0, -12.0, -6.0, 0.0, 3.0, 12.0] {
        assert!((frac_level(level_frac(db)) - db).abs() < 1e-6, "{db}");
    }
    assert_eq!(frac_level(0.0), edit_sequence::SILENT_DB);
    assert!((level_frac(0.0) - 0.7).abs() < 1e-6);
}

#[test]
fn rows_stack_video_tracks_top_down_then_audio() {
    let edit = edit_sequence::EditLayout::default();
    let lay = Layout { bars: vec![], video_rows: vec![1, 2], audio_rows: vec![1, 1], fx_rows: 1 };
    let (r, divider) = rows(&edit, &lay, 0.0, 0.0);
    let order: Vec<(BarKind, u16, u16)> = r.iter().map(|r| (r.kind, r.lane, r.sub)).collect();
    assert_eq!(
        order,
        vec![(BarKind::Fx, 0, 0), (BarKind::Video, 1, 0), (BarKind::Video, 1, 1), (BarKind::Video, 0, 0), (BarKind::Audio, 0, 0), (BarKind::Audio, 1, 0)]
    );
    assert!(r.iter().filter(|r| r.kind == BarKind::Audio).all(|r| r.y0 > divider));
    assert_eq!(lane_at(&r, BarKind::Video, -100.0), Some(1));
}

#[test]
fn new_project_opens_setup_once() {
    let mut app = EffectcraftApp::new(Session::default());
    let ctx = egui::Context::default();
    crate::theme::install(&ctx, &app.tokens, crate::i18n::language(&app));
    ctx.run_ui(Default::default(), |_| {}).textures_delta.clear();
    let before = project_ptr(&app);
    app.session.execute("file.newProject", json!({})).unwrap();
    assert_ne!(before, project_ptr(&app));
    ctx.run_ui(Default::default(), |_| frame(&mut app, &ctx)).textures_delta.clear();
    assert!(ctx.data(|d| d.get_temp::<SetupDraft>(setup_id())).is_some());
    // Cancel: the blank project stays, and the dialog doesn't come back by itself.
    ctx.data_mut(|d| d.remove::<SetupDraft>(setup_id()));
    ctx.run_ui(Default::default(), |_| frame(&mut app, &ctx)).textures_delta.clear();
    assert!(ctx.data(|d| d.get_temp::<SetupDraft>(setup_id())).is_none());
}

fn setup_open(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<SetupDraft>(setup_id())).is_some()
}

/// A master sequence (30 fps) with two 4 s precomps placed on V1 at 1 s and 10 s:
/// the session and the two clips' layer ids.
fn two_clips() -> (Session, u64, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("comp.new", json!({"name": "A", "width": 64, "height": 36, "frameRate": 30, "duration": 4, "open": false})).unwrap()["comp"]
        .as_u64()
        .unwrap();
    let mut add = |t: f64| s.execute("clip.add", json!({"item": item, "lane": 0, "time": t})).unwrap()["layer"].as_u64().unwrap();
    let (a, b) = (add(1.0), add(10.0));
    (s, a, b)
}

/// The Edit Timeline scope's defaults are the keys the Edit view answers to today: each
/// row's keys are those of the global commands it mirrors, and (Timeline focused, clips selected) the
/// Edit view's `reroute` sends the first mirror to the row's command. The other way round, every
/// command `reroute` can run has a routed row.
#[test]
fn edit_scope_defaults_match_today() {
    use effectcraft_engine::shortcuts::normalize;
    use effectcraft_engine::shortcuts_edit::{EDIT_SCOPE, ROWS};
    let (mut s, a, _) = two_clips();
    s.execute("layer.select", json!({"layers": [a]})).unwrap();
    s.execute("clip.copy", json!({"layers": [a]})).unwrap();
    let mut app = EffectcraftApp::new(s);
    app.ui.focused = crate::dock::PanelKind::Timeline;
    let table = app.session.shortcuts();
    let mut targets = vec![];
    for r in ROWS.iter().filter(|r| r.scope == EDIT_SCOPE) {
        let mut want: Vec<String> = vec![];
        for m in r.mirrors {
            let b = table.find(m).unwrap_or_else(|| panic!("{} mirrors {m}, which is not bindable", r.command));
            for k in table.keys.get(&b.key).into_iter().flatten() {
                if !want.contains(k) {
                    want.push(k.clone());
                }
            }
        }
        if !r.mirrors.is_empty() {
            let have: Vec<String> = r.defaults.iter().filter_map(|d| normalize(d)).collect();
            assert_eq!(have, want, "{} {}: its default keys are those of {:?}", r.command, r.params, r.mirrors);
        }
        if r.routed {
            let got = reroute(&app, r.mirrors[0], &json!({}));
            let want = (r.command.to_string(), r.params_value());
            let same = got.as_ref().is_some_and(|(id, p)| {
                id == &want.0 && effectcraft_engine::shortcuts::binding_key(id, p) == effectcraft_engine::shortcuts::binding_key(&want.0, &want.1)
            });
            assert!(same, "{} should reroute to {} {}: {got:?}", r.mirrors[0], r.command, r.params);
            targets.push(r.command);
        }
    }
    // The other way: the targets in `reroute`'s own source.
    let src = include_str!("mod.rs");
    let body = &src[src.find("pub fn reroute(").unwrap()..src.find("/// The key to show beside a menu row").unwrap()];
    let found: Vec<&str> = body.split("to(\"").skip(1).filter_map(|rest| rest.split('"').next()).collect();
    assert!(found.len() >= 15, "found {} targets", found.len());
    for t in &found {
        assert!(targets.contains(t), "{t} is a target of reroute but no routed Edit Timeline row runs it");
    }
}

/// The Split row shows the Edit Timeline scope's key (S); Delete, Paste and Cut
/// show the menu bar's, which the scope shares.
#[test]
fn the_clip_menu_rows_show_the_menu_bar_keys() {
    let app = EffectcraftApp::new(Session::default());
    let items = crate::menus::menu_items(&app);
    let bar = |id: &str| items.iter().find(|i| i.id == id).and_then(|i| i.shortcut.clone());
    assert_eq!(key_hint(&app, "clip.split").as_deref(), Some("S"));
    for (clip, layer) in [("clip.delete", "edit.clear"), ("clip.paste", "edit.paste"), ("clip.cut", "edit.cut")] {
        let want = bar(layer).map(|k| crate::menus::shortcut_text(&k));
        assert_eq!(key_hint(&app, clip), want, "{clip}");
    }
    assert_eq!(key_hint(&app, "tracks.delete"), None, "a row with no key shows none");
}

/// The toolbar keeps every entry in a wide panel and moves the tail into the "…"
/// menu in a narrow one, leaving room for the button itself. Hollistic: the `more` entries are
/// never on the bar, so the button is always there.
#[test]
fn the_toolbar_moves_what_does_not_fit_into_the_overflow() {
    let edit = edit_sequence::EditLayout::default();
    let (items, more): (Vec<TbItem>, Vec<TbItem>) =
        toolbar_items(&edit, true, false, Tool::Select, ToolKeys::default(), 5.0).into_iter().partition(|i| !i.more);
    let more: Vec<&str> = more.iter().map(|i| i.id).collect();
    assert_eq!(more, ["tool.roll", "tool.trackForward", "addVideo", "addAudio", "ripple.track", "ripple.all"], "only in the menu");
    let entries: Vec<(f32, f32)> = items.iter().enumerate().map(|(i, it)| (it.lead_room(i.checked_sub(1).and_then(|j| items.get(j))), it.width())).collect();
    // The right end of a panel `w` wide: Export (76 + 8) and the gear (22 + 6) and a gap.
    let end = |w: f32| w - 84.0 - 28.0 - 8.0;
    let used = |n: usize| HEADER_W + entries[..n].iter().map(|(l, w)| l + w + 4.0).sum::<f32>();
    let widest = used(items.len()) + OVERFLOW_W + 84.0 + 28.0 + 8.0;
    assert_eq!(toolbar_fit_with_menu(&entries, HEADER_W, end(widest.ceil())), items.len(), "everything fits at {widest} px");
    assert!(toolbar_fit_with_menu(&entries, HEADER_W, end(widest - 1.0)) < items.len());
    assert!(widest < 1600.0, "the bar fits a 1600 px panel: {widest}");
    let mut last = items.len();
    for w in [1100.0, 900.0, 700.0, 600.0] {
        let n = toolbar_fit_with_menu(&entries, HEADER_W, end(w));
        assert!(n < items.len() && n <= last, "{w}: {n}");
        last = n;
        assert!(used(n) + OVERFLOW_W <= end(w) + 1e-3, "the button after {n} entries ends inside the bar at {w}");
    }
    assert!(last >= 2, "Edit and Layers stay at 600 px");
    assert_eq!(toolbar_fit_with_menu(&entries, HEADER_W, 0.0), 0);
    assert_eq!(toolbar_fit(&entries, HEADER_W, 0.0), 0);
    // One Ripple toggle on the bar; Auto Crossfade, Zoom to Selection and Opacity Lines are gone.
    assert_eq!(items.iter().filter(|i| i.id.starts_with("ripple")).count(), 1);
    for gone in ["crossfade", "zoomSel", "opacityLines", "ripple.off"] {
        assert!(!items.iter().any(|i| i.id == gone), "{gone}");
    }
    assert!(items.iter().any(|i| i.id == "splitScenes"), "Split Scenes is on the bar");
    assert_eq!(items.iter().find(|i| i.id == "version").map(|i| i.label), Some("Make vertical"));
}

/// Hollistic: the Ripple toggle turns ripple on (this track) from off, and off from any mode.
#[test]
fn the_ripple_toggle_flips_off_and_on() {
    let mut edit = edit_sequence::EditLayout::default();
    for (mode, want, on) in [(RippleMode::Off, "track", false), (RippleMode::Track, "off", true), (RippleMode::All, "off", true)] {
        edit.ripple = mode;
        let items = toolbar_items(&edit, true, false, Tool::Select, ToolKeys::default(), 5.0);
        let r = items.iter().find(|i| i.id == "ripple").unwrap();
        assert_eq!(r.on, on, "{mode:?}");
        assert!(matches!(&r.run, TbDo::Cmd("sequence.settings", p) if p["ripple"] == want), "{mode:?}");
    }
}

/// Hollistic: the Title menu is Title, Lower Third, Credits and Adjustment Layer.
#[test]
fn the_title_menu_is_trimmed() {
    let labels: Vec<&str> = TITLE_MENU.iter().map(|r| r.0).collect();
    assert_eq!(labels, ["Title", "Lower Third", "Credits", "Adjustment Layer"]);
}

/// The selection readout: first in point to last out point and the length between.
#[test]
fn the_selection_readout_spans_the_selected_clips() {
    let (s, a, b) = two_clips();
    let comp = s.active_comp().unwrap();
    assert_eq!(selection_text(&s, comp, &[LayerId(a)]).as_deref(), Some("In 0:00:01:00 · Out 0:00:05:00 · Dur 0:00:04:00"));
    assert_eq!(selection_text(&s, comp, &[LayerId(b), LayerId(a)]).as_deref(), Some("In 0:00:01:00 · Out 0:00:14:00 · Dur 0:00:13:00"));
    assert_eq!(selection_text(&s, comp, &[]), None);
    assert_eq!(selection_text(&s, comp, &[LayerId(9999)]), None, "a layer that is not in the sequence counts for nothing");
}

/// What the pointer readout says for each gesture, in frames at 30 fps.
#[test]
fn the_drag_readout_names_the_clip_span_and_the_frames_moved() {
    let (s, a, _) = two_clips();
    let comp = s.active_comp().unwrap();
    let trim = Drag::Trim {
        mode: EdgeMode::Trim,
        out: true,
        anchor_x: 0.0,
        edge: 5.0,
        applied: -1.5,
        layers: vec![a],
        skip: vec![],
        unlinked: false,
        key: String::new(),
    };
    assert_eq!(drag_readout(&s, comp, &trim).as_deref(), Some("In 0:00:01:00 · Out 0:00:05:00 · Dur 0:00:04:00 (-45 f)"));
    let slip = Drag::Slip { anchor_x: 0.0, applied: 0.4, layers: vec![a], key: String::new() };
    assert_eq!(drag_readout(&s, comp, &slip).as_deref(), Some("Slip +12 f"));
    let fade = Drag::Fade { out: true, layer: a, anchor_x: 0.0, len0: 1.0, video: None, audio: None, key: String::new(), last: Some(0.5) };
    assert_eq!(drag_readout(&s, comp, &fade).as_deref(), Some("Fade Out 15 f (0.50 s)"));
    assert_eq!(drag_readout(&s, comp, &Drag::Scrub), None);
    assert_eq!(drag_readout(&s, comp, &Drag::Gain { layer: a, key: String::new(), last: None, at: 0.0 }), None, "the volume drag has its own tooltip");
}

/// A locked, muted or hidden bar says so in its automation label, with no emoji.
#[test]
fn a_bars_label_says_when_it_is_locked_muted_or_hidden() {
    let (mut s, a, _) = two_clips();
    assert_eq!(bar_label(s.active_comp().unwrap().layer(LayerId(a)).unwrap(), BarKind::Video), "A");
    // Hidden first: a locked clip refuses edits, `clip.enable` too.
    s.execute("clip.enable", json!({"layers": [a], "on": false})).unwrap();
    s.execute("layer.setSwitch", json!({"layers": [a], "switch": "lock", "value": true})).unwrap();
    let l = s.active_comp().unwrap().layer(LayerId(a)).unwrap();
    let label = bar_label(l, BarKind::Video);
    assert!(label.contains("locked") && label.contains("hidden"), "{label}");
    assert!(label.is_ascii(), "no emoji: {label}");
    assert!(!bar_label(l, BarKind::Audio).contains("hidden"));
}

/// The Select tool's tooltip (the Edit button's in earlier versions) lists the editing keys and gestures.
#[test]
fn the_edit_tooltip_lists_the_editing_keys() {
    let tip = edit_keys_tip(&EffectcraftApp::new(Session::default()));
    for key in ["J / K / L", "[ / ]", "Shift+[ / Shift+]", "Up / Down", "Alt+Left / Alt+Right", "Ctrl+drag", "Alt+drag"] {
        assert!(
            tip.contains(key),
            "{key} is missing from the tooltip:
{tip}"
        );
    }
}

/// The editing fields of the Project Setup draft come from the prefs, and only
/// what the dialog changed is written back.
#[test]
fn the_setup_draft_reads_the_prefs_and_writes_back_only_its_changes() {
    use effectcraft_engine::prefs_editing::EditingPrefs;
    let prefs = EditingPrefs { video_tracks: 4, ripple: "all".into(), transition_s: 0.5, ..EditingPrefs::default() };
    let mut draft = SetupDraft::default();
    assert!(!draft.seeded);
    draft.seed(&prefs);
    assert_eq!((draft.video_tracks, draft.audio_tracks, draft.ripple.as_str(), draft.transition_s, draft.seeded), (4, 2, "all", 0.5, true));
    assert!(draft.pref_changes(&prefs).is_empty(), "unchanged: nothing to write");
    draft.audio_tracks = 6;
    draft.ripple = "off".into();
    let changes = draft.pref_changes(&prefs);
    assert_eq!(changes.len(), 2);
    assert_eq!(changes["editing.audioTracks"], json!(6));
    assert_eq!(changes["editing.ripple"], json!("off"));
    // What is remembered of the dialog doesn't carry the prefs-backed fields.
    let saved: SetupDraft = serde_json::from_value(serde_json::to_value(&draft).unwrap()).unwrap();
    assert!(!saved.seeded, "a remembered draft is seeded from the prefs again");
}

/// Project Setup shown over the new empty project closes once the project gets
/// content another way (here a comp made by a command), and stays closed; opened by hand
/// over a project with content, it stays up.
#[test]
fn setup_closes_when_the_new_project_gets_content() {
    let mut app = EffectcraftApp::new(Session::default());
    let ctx = egui::Context::default();
    crate::theme::install(&ctx, &app.tokens, crate::i18n::language(&app));
    ctx.run_ui(Default::default(), |_| {}).textures_delta.clear();
    app.session.execute("file.newProject", json!({})).unwrap();
    ctx.run_ui(Default::default(), |_| frame(&mut app, &ctx)).textures_delta.clear();
    assert!(setup_open(&ctx));
    ctx.run_ui(Default::default(), |_| frame(&mut app, &ctx)).textures_delta.clear();
    assert!(setup_open(&ctx), "still open while the project is empty");
    app.session.execute("comp.new", json!({"name": "Agent", "width": 64, "height": 48, "frameRate": 10, "duration": 1})).unwrap();
    for _ in 0..2 {
        ctx.run_ui(Default::default(), |_| frame(&mut app, &ctx)).textures_delta.clear();
        assert!(!setup_open(&ctx), "closed once the project has a comp");
    }
    assert_eq!(app.session.project.items.len(), 1, "closing it is a Cancel: nothing else is made");
    // Opened by hand over a project with content: it stays.
    open_setup(&ctx);
    for _ in 0..2 {
        ctx.run_ui(Default::default(), |_| frame(&mut app, &ctx)).textures_delta.clear();
        assert!(setup_open(&ctx));
    }
}

/// A new project made over the control channel (`engine.execute`, which opens no
/// dialogs) doesn't open Project Setup; File ▸ New Project through the menu dispatcher
/// (`ui.menu.invoke`, like a click) still does.
#[test]
fn a_new_project_over_the_control_channel_opens_no_setup() {
    let mut app = EffectcraftApp::new(Session::default());
    let ctx = egui::Context::default();
    crate::theme::install(&ctx, &app.tokens, crate::i18n::language(&app));
    ctx.run_ui(Default::default(), |_| {}).textures_delta.clear();
    let (req, _rx) = crate::control::ControlRequest::new("engine.execute", json!({"command": "file.newProject", "params": {}}));
    let crate::control::Outcome::Done(v) = crate::control::handle(&mut app, &ctx, &req, 0.0) else { panic!("no reply") };
    assert_eq!(v["ok"], true, "{v}");
    for _ in 0..2 {
        ctx.run_ui(Default::default(), |_| frame(&mut app, &ctx)).textures_delta.clear();
        assert!(!setup_open(&ctx));
    }
    let (req, _rx) = crate::control::ControlRequest::new("ui.menu.invoke", json!({"id": "file.newProject"}));
    let crate::control::Outcome::Done(v) = crate::control::handle(&mut app, &ctx, &req, 0.0) else { panic!("no reply") };
    assert_eq!(v["ok"], true, "{v}");
    ctx.run_ui(Default::default(), |_| frame(&mut app, &ctx)).textures_delta.clear();
    assert!(setup_open(&ctx), "{v}");
}

/// A track name that does not fit ends in "…" and never overflows its room.
#[test]
fn a_long_track_name_is_cut_with_an_ellipsis() {
    let width = |t: &str| t.chars().count() as f32 * 7.0;
    assert_eq!(truncate_to("Music", 89.0, width), "Music", "it fits");
    let cut = truncate_to("Interview with the director, second camera", 89.0, width);
    assert!(cut.ends_with('…') && width(&cut) <= 89.0 && cut.starts_with("Interview"), "{cut}");
    assert_eq!(truncate_to("Interview", 6.0, width), "…", "not even one letter fits");
    assert_eq!(truncate_to("A B C D E F G H I J K L", 56.0, width), "A B C D…", "no space before the dots");
}

/// The three track heights; a drag lands on the nearest.
#[test]
fn the_nearest_track_height_is_small_normal_or_large() {
    use edit_sequence::TrackHeight::{Large, Normal, Small};
    assert_eq!(nearest_height(26.0), (Small, "small"));
    assert_eq!(nearest_height(34.0), (Small, "small"));
    assert_eq!(nearest_height(36.0), (Normal, "normal"));
    assert_eq!(nearest_height(44.0 + 30.0), (Large, "large"), "30 px taller than Normal");
    assert_eq!(nearest_height(200.0), (Large, "large"));
    assert_eq!(nearest_height(-10.0), (Small, "small"));
}

/// A held pointer scrolls the tracks near either end and not in the middle.
#[test]
fn a_drag_held_near_the_top_or_bottom_scrolls_the_tracks() {
    assert_eq!(v_edge_scroll(200.0, 100.0, 300.0), 0.0, "the middle");
    assert!(v_edge_scroll(290.0, 100.0, 300.0) > 0.0, "10 px from the bottom scrolls down");
    assert!(v_edge_scroll(110.0, 100.0, 300.0) < 0.0, "10 px from the top scrolls up");
    assert!(v_edge_scroll(320.0, 100.0, 300.0) > v_edge_scroll(290.0, 100.0, 300.0), "faster past the edge");
    assert_eq!(v_edge_scroll(1000.0, 100.0, 300.0), 3.0 * V_SCROLL_PPS, "capped");
}

/// Zoom to Selection shows the span with 2 % of margin each side.
#[test]
fn zoom_to_selection_leaves_a_little_margin_each_side() {
    let (pps, start) = zoom_target(10.0, 12.0, 1304.0);
    // 2 s of 1300 usable px: the span covers 1/1.04 of the lanes.
    assert!((2.0 * pps - 1300.0 / 1.04).abs() < 1e-6, "{pps}");
    assert!((start - 9.96).abs() < 1e-9, "{start}");
    let visible = 1300.0 / pps;
    assert!(start < 10.0 && start + visible > 12.0, "both ends in view: {start} + {visible}");
}

/// The length a transition drag asks for: left lengthens, whole frames, one frame
/// at least and no more than the clips allow (and the cut is reported).
#[test]
fn a_transition_drag_lengthens_to_the_left_and_stops_at_the_limit() {
    let (fd, pps) = (1.0 / 30.0, 60.0);
    let (len, cut) = transition_want(1.0, 0.0, pps, fd, 5.0);
    assert!((len - 1.0).abs() < 1e-9 && !cut, "no move, no change: {len}");
    let (len, cut) = transition_want(1.0, -12.0, pps, fd, 5.0);
    assert!((len - (1.0 + 6.0 * fd)).abs() < 1e-9 && !cut, "12 px left at 60 px/s is 0.2 s: 6 frames: {len}");
    let (len, cut) = transition_want(1.0, 12.0, pps, fd, 5.0);
    assert!((len - (1.0 - 6.0 * fd)).abs() < 1e-9 && !cut, "right shortens: {len}");
    assert_eq!(transition_want(1.0, -10_000.0, pps, fd, 5.0), (5.0, true), "stops at the limit");
    let (len, cut) = transition_want(1.0, 10_000.0, pps, fd, 5.0);
    assert!((len - fd).abs() < 1e-9 && !cut, "one frame at least: {len}");
}

/// The overlap, its longest length and its hover text come from the clips.
#[test]
fn a_transition_knows_its_overlap_and_limit() {
    let (mut s, a, b) = two_clips();
    // The clips are 4 s long, at 1 s and 10 s: move B next to A, then make the transition.
    s.execute("clip.move", json!({"layers": [b], "delta": -5.0})).unwrap();
    // The clips have no handles: the transition moves B, as before.
    s.execute("clip.transition", json!({"layer": b, "length": 1.0, "ripple": true})).unwrap();
    let comp = s.active_comp().unwrap();
    let (lb, la) = (comp.layer(LayerId(b)).unwrap(), comp.layer(LayerId(a)).unwrap());
    assert!(transition_span(comp, la, false).is_none(), "the first clip has none");
    let (prev, ov) = transition_span(comp, lb, false).expect("a transition on B's picture");
    assert_eq!((prev.id, ov), (la.id, comp.frame_rate.tick_of(30)));
    assert_eq!(transition_any(comp, lb).map(|(_, o)| o), Some(ov));
    assert!((transition_max(comp, prev, lb) - 2.0).abs() < 1e-9, "half of a 4 s clip");
    let tr = lb.clip.as_ref().and_then(|m| m.transition_in).unwrap();
    assert!(transition_tip(&s, comp, lb, tr, ov).starts_with("Dissolve · 0:00:01:00 · "), "kind, length, curve");
    // The pointer readout of a drag reads the overlap now and how far it went.
    let d = Drag::Transition { layer: b, anchor_x: 0.0, len0: 0.8, max: 2.0, key: String::new(), last: Some(1.0), clamped: true };
    assert_eq!(drag_readout(&s, comp, &d).as_deref(), Some("Transition 30 f (+6 f, the longest)"));
}

/// The toolbar's last bar entries are the Select | Razor pair (Hollistic: Rolling
/// Edit follows in the "…" menu); the active tool is lit, and each carries the `edit.tool.*` name.
#[test]
fn the_toolbar_ends_with_the_tools() {
    let edit = edit_sequence::EditLayout::default();
    for tool in [Tool::Select, Tool::Razor, Tool::Roll, Tool::TrackForward] {
        let items = toolbar_items(&edit, true, false, tool, ToolKeys::default(), 5.0);
        let bar: Vec<&TbItem> = items.iter().filter(|i| !i.more).collect();
        let tail: Vec<(&str, bool)> = bar[bar.len() - 2..].iter().map(|i| (i.id, i.on)).collect();
        assert_eq!(tail, [("tool.select", tool == Tool::Select), ("tool.razor", tool == Tool::Razor)]);
        let razor_item = bar[bar.len() - 1];
        assert!(matches!(&razor_item.run, TbDo::Cmd("timeline.editTool", p) if p["tool"] == "razor"));
        assert_eq!(razor_item.icon, Some(Icon::Razor));
        // The Rolling Edit tool.
        let roll_item = items.iter().find(|i| i.id == "tool.roll").unwrap();
        assert!(roll_item.more && roll_item.on == (tool == Tool::Roll));
        assert!(matches!(&roll_item.run, TbDo::Cmd("timeline.editTool", p) if p["tool"] == "roll"));
        // Track Select Forward.
        let fwd_item = items.iter().find(|i| i.id == "tool.trackForward").unwrap();
        assert!(fwd_item.more && fwd_item.on == (tool == Tool::TrackForward));
        assert!(matches!(&fwd_item.run, TbDo::Cmd("timeline.editTool", p) if p["tool"] == "trackForward"));
        assert_eq!(fwd_item.icon, Some(Icon::TrackForward));
    }
}

/// Zoom to Selection fits the selected clips in the lanes, and the whole sequence
/// with none selected; the Razor tool switches back to Select outside an Edit view.
#[test]
fn zoom_to_selection_zooms_the_timeline_and_the_razor_resets() {
    let (mut s, a, _) = two_clips();
    s.execute("layer.select", json!({"layers": [a]})).unwrap();
    let mut app = EffectcraftApp::new(s);
    let ctx = egui::Context::default();
    // The Edit timeline publishes its lanes (start, width); 1000 px of them.
    ctx.data_mut(|d| d.insert_temp(egui::Id::unique("timeline-graph-area"), (176.0f32, 1000.0f32)));
    zoom_to_selection(&mut app, &ctx);
    let pps = app.ui.timeline.pps.expect("zoomed in");
    assert!((pps * 4.0 - 996.0 / 1.04).abs() < 1e-6, "the 4 s clip fills the lanes: {pps}");
    assert!((app.ui.timeline.start - 0.92).abs() < 1e-9, "{}", app.ui.timeline.start);
    app.session.execute("layer.select", json!({"layers": []})).unwrap();
    zoom_to_selection(&mut app, &ctx);
    assert_eq!(app.ui.timeline.pps, None, "nothing selected: the whole sequence");
    // The tool.
    set_tool(&ctx, true);
    assert_eq!(current_tool(&ctx), Tool::Razor);
    reset_tool_outside_edit(&app, &ctx);
    assert_eq!(current_tool(&ctx), Tool::Razor, "still in the Edit view");
    app.session.execute("sequence.convert", json!({"on": false})).unwrap();
    reset_tool_outside_edit(&app, &ctx);
    assert_eq!(current_tool(&ctx), Tool::Select, "a composition without tracks resets it");
}

/// Two calls in one frame (and the next frame, nothing changed) return the same
/// `Arc`, with the bars sorted by in point; a drag has its own entry, shared the same way.
#[test]
fn cached_layout_is_shared() {
    let (s, a, b) = two_clips();
    let mut app = EffectcraftApp::new(s);
    let ctx = egui::Context::default();
    let comp = app.session.active_comp().unwrap().clone();
    let cid = app.session.active_comp_id().unwrap().0;
    let comp = &comp;
    let c1 = cached_layout(&ctx, &app, cid, comp, &[]);
    let c2 = cached_layout(&ctx, &app, cid, comp, &[]);
    assert!(std::sync::Arc::ptr_eq(&c1, &c2));
    let order: Vec<u64> = c1.sorted.iter().map(|x| x.layer.0).collect();
    assert!(order.iter().position(|l| *l == a) < order.iter().position(|l| *l == b), "{order:?}");
    assert_eq!(c1.sorted.len(), c1.lay.bars.len());
    let d1 = cached_layout(&ctx, &app, cid, comp, &[a]);
    let d2 = cached_layout(&ctx, &app, cid, comp, &[a]);
    assert!(std::sync::Arc::ptr_eq(&d1, &d2));
    assert!(!std::sync::Arc::ptr_eq(&c1, &d1), "the drag layout is its own entry");
    // The project changing (a move) gives a new one.
    app.session.execute("layer.select", json!({"layers": [a]})).unwrap();
    app.session.execute("clip.nudge", json!({"layers": [a], "frames": 3})).unwrap();
    let comp2 = app.session.active_comp().unwrap().clone();
    let e = cached_layout(&ctx, &app, cid, &comp2, &[]);
    assert!(!std::sync::Arc::ptr_eq(&c1, &e));
}

/// A 300-clip sequence: what one frame cost before (the layout cloned and the
/// bars cloned and sorted) against a cached frame. Run with `--ignored --nocapture`.
#[test]
#[ignore = "a timing, not a check"]
fn layout_cost_of_300_clips_per_frame() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 600})).unwrap();
    let item = s.execute("comp.new", json!({"name": "A", "width": 64, "height": 36, "frameRate": 30, "duration": 1, "open": false})).unwrap()["comp"]
        .as_u64()
        .unwrap();
    for i in 0..300 {
        s.execute("clip.add", json!({"item": item, "lane": i % 3, "time": (i / 3) as f64 * 2.0})).unwrap();
    }
    let app = EffectcraftApp::new(s);
    let ctx = egui::Context::default();
    let comp = app.session.active_comp().unwrap();
    let cid = app.session.active_comp_id().unwrap().0;
    let frames = 200;
    let t0 = std::time::Instant::now();
    for _ in 0..frames {
        let lay = edit_sequence::layout(&app.session.project, comp);
        let mut bars = lay.bars.clone();
        bars.sort_by_key(|b| (comp.layer(b.layer).map(|l| l.in_point).unwrap_or(Tick::ZERO), b.layer));
        std::hint::black_box((lay.clone(), bars));
    }
    let before = t0.elapsed() / frames;
    let t1 = std::time::Instant::now();
    for _ in 0..frames {
        std::hint::black_box(cached_layout(&ctx, &app, cid, comp, &[]));
    }
    let after = t1.elapsed() / frames;
    println!("300 clips, per frame: before {before:?} (layout + clone + sort), after {after:?} (cached)");
    assert!(after < before, "{after:?} !< {before:?}");
}

/// The toolbar's Title tip names the length `clip.addTitle` makes (Settings > Editing).
#[test]
fn the_title_tip_follows_the_editing_still_length() {
    let edit = effectcraft_engine::project::edit_sequence::EditLayout::default();
    let tip = |secs: f64| {
        toolbar_items(&edit, true, false, Tool::Select, ToolKeys::default(), secs).into_iter().find(|i| i.id == "title").map(|i| i.tip).unwrap_or_default()
    };
    assert!(tip(5.0).starts_with("Add a 5 s title"), "{}", tip(5.0));
    assert!(tip(3.0).starts_with("Add a 3 s title"), "{}", tip(3.0));
    assert!(tip(2.5).starts_with("Add a 2.5 s title"), "{}", tip(2.5));
}

/// The ruler's Add Marker row, the Split row and the toolbar tips show the Edit
/// Timeline scope's keys, so rebinding Split changes them (Reveal Scale keeps S in the Layer view).
#[test]
fn hints_follow_the_edit_scope() {
    let mut app = EffectcraftApp::new(Session::default());
    assert_eq!(key_hint(&app, "comp.addMarker").as_deref(), Some("M"));
    let k = ToolKeys::of(&app);
    assert_eq!((k.split.as_str(), k.marker.as_str(), k.razor.as_str(), k.select.as_str()), ("S", "M", "C", "V"));
    assert!(k.tip.contains("S: "), "{}", k.tip);
    app.session.execute("shortcuts.set", json!({"command": "Edit Timeline: clip.split", "keys": ["X"]})).unwrap();
    assert_eq!(key_hint(&app, "clip.split").as_deref(), Some("X"));
    let k = ToolKeys::of(&app);
    assert_eq!(k.split, "X");
    assert!(k.tip.contains("X: ") && !k.tip.contains("S: "), "{}", k.tip);
    assert_eq!(app.session.shortcuts().shortcut_of("timeline.reveal.scale", &Value::Null), Some("S"), "Reveal Scale keeps S");
    // A command bound with parameters: Layer ▸ Transform ▸ Center In View.
    assert_eq!(key_hint_with(&app, "layer.transform", &json!({"op": "center"})).as_deref(), Some("Ctrl+Home"));
}

/// A drop without a pointer position waits for one, unless a floating
/// Timeline window handed it over (`resolve_pending_drop` reads the flag before the drop handler
/// takes it): that drop goes the usual way (added to the comp), as in earlier versions.
#[test]
fn a_drop_handed_over_by_a_floating_timeline_does_not_wait() {
    let mut s = Session::default();
    s.execute("project.setup", serde_json::json!({"name": "Cut", "width": 64, "height": 36, "frameRate": 30, "duration": 10})).unwrap();
    let mut app = EffectcraftApp::new(s);
    for (handed, waits) in [(true, false), (false, true)] {
        let ctx = egui::Context::default();
        let lanes = Rect::from_min_size(pos2(0.0, 0.0), vec2(100.0, 100.0));
        ctx.data_mut(|d| d.insert_temp(geometry_id(), Geometry { lanes, tm: (0.0, 0.0, 10.0), rows: vec![] }));
        app.forwarded.dropped_on_timeline = handed;
        let mut got = None;
        ctx.run_ui(egui::RawInput::default(), |ui| {
            resolve_pending_drop(&mut app, ui.ctx());
            got = Some(drop_files(&mut app, ui.ctx(), &["/x/a.mp4".to_string()]));
        })
        .textures_delta
        .clear();
        assert_eq!(got, Some(waits), "handed over: {handed}");
    }
}

/// An unsaved project exports into the last export's folder; a saved one keeps its own.
#[test]
fn the_export_default_follows_the_last_export_folder_until_the_project_is_saved() {
    let d = std::path::Path::new("home").join("My Cut.mp4").to_string_lossy().into_owned();
    let last = std::path::Path::new("D:").join("Exports").to_string_lossy().into_owned();
    let moved = default_in_last_dir(&d, false, Some(&last));
    assert_eq!(std::path::Path::new(&moved), std::path::Path::new(&last).join("My Cut.mp4"));
    assert_eq!(default_in_last_dir(&d, true, Some(&last)), d, "a saved project keeps its folder");
    assert_eq!(default_in_last_dir(&d, false, None), d, "no earlier export");
}
