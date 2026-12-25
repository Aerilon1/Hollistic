//! The sequence commands (new, setup, convert, settings) (split out of `commands/edit_tracks.rs`; a pure move).

use super::*;

use effectcraft_sequence_edit::unique_name;

// ---------------------------------------------------------------- sequences

/// A new sequence comp from `comp.new`-style params (default 1080p 30, 1 minute).
fn sequence_comp(s: &Session, p: &Value, cmd: &str) -> Result<Comp> {
    let rate = super::comp::rate_p(p).unwrap_or(effectcraft_time::FrameRate::FPS_30);
    let mut c = Comp::new(1920, 1080, rate, rate.snap_nearest(Tick::from_seconds_f64(60.0)));
    super::comp::apply_settings(&mut c, p);
    c.edit = Some(new_layout(s, p, cmd)?);
    Ok(c)
}

/// The layout a new sequence starts with: Settings ▸ Editing (tracks, ripple,
/// auto-crossfade, default transition and curve), with `videoTracks` / `audioTracks` and the
/// `sequence.settings` fields (`ripple`, `autoCrossfade`, `defaultTransition`, `defaultCurve`) of
/// `p` winning.
fn new_layout(s: &Session, p: &Value, cmd: &str) -> Result<EditLayout> {
    let mut layout = s.prefs.editing.layout();
    for (key, audio) in [("videoTracks", false), ("audioTracks", true)] {
        if let Some(n) = p.get(key).and_then(Value::as_u64) {
            let n = n.clamp(1, u64::from(crate::prefs_editing::MAX_TRACKS)) as u16;
            layout.tracks_mut(audio).clear();
            layout.ensure(audio, n - 1);
        }
    }
    SeqPatch::parse(p, cmd)?.apply(&mut layout);
    Ok(layout)
}

/// Add `c` to the project as a sequence named `name` (made unique); it becomes the master when
/// there is none. One undo step.
fn add_sequence(s: &mut Session, name: &str, c: Comp) -> Result<ItemId> {
    s.edit("New Sequence", None, |proj, st| {
        let name = unique_name(proj, name);
        let id = proj.add_item(&name, Label::Sandstone, None, ItemKind::Comp(c.into()));
        if proj.settings.master.is_none_or(|m| proj.comp(m).is_none()) {
            proj.settings.master = Some(id);
        }
        st.project_selection = vec![id];
        Ok(id)
    })
}

pub(super) fn new_sequence(s: &mut Session, p: &Value) -> Result<Value> {
    super::comp::check_rate(p, "sequence.new")?;
    let name = str_p(p, "name").unwrap_or("Sequence 1").to_string();
    let mut c = sequence_comp(s, p, "sequence.new")?;
    // `matchFirstClip` (the Project panel's button): the first clip's format.
    if b_p(p, "matchFirstClip") == Some(true)
        && let Some(e) = c.edit.as_mut()
    {
        e.match_first_clip = true;
    }
    let id = add_sequence(s, &name, c)?;
    if b_p(p, "open") != Some(false) {
        s.open_comp(id);
    }
    Ok(json!({"comp": id.0}))
}

/// File ▸ New Project through the Project Setup dialog: a new project whose first comp is the
/// master sequence (or a classic composition with `kind: "comp"`).
pub(super) fn project_setup(s: &mut Session, p: &Value) -> Result<Value> {
    super::comp::check_rate(p, "project.setup")?;
    if s.prefs.project.use_template && !s.prefs.project.template_path.trim().is_empty() {
        return s.execute("file.newProject", json!({}));
    }
    let comp_kind = str_p(p, "kind").is_some_and(|k| k.eq_ignore_ascii_case("comp") || k.eq_ignore_ascii_case("composition"));
    let mut proj = Project::default();
    if let Some(r) = p.get("sampleRate").and_then(Value::as_u64) {
        proj.settings.audio_sample_rate = (r as u32).clamp(8_000, 192_000);
    }
    // A "classic composition" is a sequence too (named Comp 1).
    let c = sequence_comp(s, p, "project.setup")?;
    let name = str_p(p, "name").unwrap_or(if comp_kind { "Comp 1" } else { "Sequence 1" });
    let id = proj.add_item(name, Label::Sandstone, None, ItemKind::Comp(c.into()));
    if !comp_kind {
        proj.settings.master = Some(id);
    }
    s.replace_project(proj, None);
    s.update_sentinel();
    s.open_comp(id);
    crate::commands::my_assets::add_to_new_project(s); // Hollistic: My Assets' "Add to every new project"
    Ok(json!({"comp": id.0, "sequence": true}))
}

pub(super) fn convert(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    let layout = s.prefs.editing.layout(); // Settings > Editing's tracks, ripple and transition length
    let on = b_p(p, "on").unwrap_or(true);
    // Track buses stay, inert, without their tracks; the master keeps working.
    let track_buses = s.project.comp(cid).map_or(0, |c| c.layers.iter().filter(|l| matches!(l.audio_bus, Some(AudioBus::Track(_)))).count());
    s.edit(if on { "Convert to Sequence" } else { "Convert to Composition" }, None, |proj, _| {
        let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        if on && c.edit.is_none() {
            c.edit = Some(layout);
        } else if !on {
            c.edit = None;
            for l in &mut c.layers {
                // A track's hide / mute / lock goes with the track.
                if let Some(m) = l.clip.take() {
                    l.switches.video = m.own_video.unwrap_or(l.switches.video);
                    l.switches.audio = m.own_audio.unwrap_or(l.switches.audio);
                    l.switches.locked = m.own_locked.unwrap_or(l.switches.locked);
                }
            }
        }
        Ok(())
    })?;
    if !on && track_buses > 0 {
        let note = format!("{track_buses} track bus layer(s) kept but inactive: a composition has no audio tracks (the master bus still works)");
        s.events.push(crate::Event::Toast { message: note.clone(), error: false });
        return Ok(json!({"comp": cid.0, "sequence": on, "note": note}));
    }
    Ok(json!({"comp": cid.0, "sequence": on}))
}

/// Project panel ▸ New Sequence from Footage: a sequence sized, rated and as long as the item (a
/// still gets the Import ▸ Still Footage length), with it as a clip on video track 1 (and the
/// audio track below, when it has sound), opened in Edit view. One undo step.
pub(super) fn sequence_from_footage(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "sequence.fromFootage";
    // `items`: several clips, in this order; the first one that can be a clip sizes the
    // sequence and the rest follow end to end (data files and 3D models are left out).
    // A folder (a bin) among them is replaced by its clips, subfolders in order, in name order.
    let roots: Vec<ItemId> = p.get("items").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_u64).map(ItemId).collect();
    let mut listed = effectcraft_sequence_edit::string_out::expand(&s.project, &roots, None, &effectcraft_sequence_edit::string_out::by_name);
    let folder = |i: ItemId| s.project.item(i).is_some_and(|x| x.is_folder());
    let mut bin_root = roots.first().copied().filter(|i| folder(*i)).or_else(|| p.get("item").and_then(Value::as_u64).map(ItemId).filter(|i| folder(*i)));
    if listed.is_empty() {
        let single = match p.get("item") {
            Some(Value::Number(n)) => n.as_u64().map(ItemId).ok_or_else(|| bad(CMD, "item: an item id"))?,
            Some(Value::String(name)) => s.project.find_by_name(name).map(|i| i.id).ok_or_else(|| bad(CMD, format!("no item `{name}`")))?,
            _ => s.state.project_selection.first().copied().ok_or_else(|| bad(CMD, "select footage in the Project panel"))?,
        };
        let it = s.project.item(single).ok_or_else(|| bad(CMD, "no such item"))?;
        if it.is_folder() {
            bin_root = Some(single);
            listed = effectcraft_sequence_edit::string_out::expand(&s.project, &[single], None, &effectcraft_sequence_edit::string_out::by_name);
            if listed.is_empty() {
                return Err(bad(CMD, "the bin holds no clips"));
            }
        } else {
            listed = vec![single];
        }
    }
    let item = listed.first().copied().ok_or_else(|| bad(CMD, "select footage in the Project panel"))?;
    let it = s.project.item(item).ok_or_else(|| bad(CMD, "no such item"))?.clone();
    match &it.kind {
        ItemKind::Folder => return Err(bad(CMD, "folders can't be clips")),
        ItemKind::Footage(f) if matches!(f.kind, FootageKind::Data | FootageKind::Model) => {
            return Err(bad(CMD, "data files and 3D models can't be clips"));
        }
        _ => {}
    }
    let still = Tick::from_seconds_f64(s.prefs.editing.still_seconds(s.prefs.import.still_seconds));
    // A still has a picture whatever its `has_video` says; sound alone has none.
    let (w, h) = match &it.kind {
        ItemKind::Footage(f) if f.kind == FootageKind::Still && f.width > 0 && f.height > 0 => (f.width, f.height),
        // Chunk E review: footage not probed yet (missing, a placeholder) has no size.
        _ => it.dimensions().filter(|(w, h)| *w > 0 && *h > 0).unwrap_or((1920, 1080)),
    };
    let rate = it.frame_rate().unwrap_or(effectcraft_time::FrameRate::FPS_30);
    // Footage with saved marks: as long as the marked range.
    let full = super::footage_marks::marked_duration(&s.project, item).or(it.duration());
    let dur = rate.snap_nearest(full.filter(|d| *d > Tick::ZERO).unwrap_or(still)).max(rate.frame_duration());
    let pixel_aspect = match &it.kind {
        ItemKind::Footage(f) => f.pixel_aspect,
        ItemKind::Solid(so) => so.pixel_aspect,
        ItemKind::Comp(c) => c.pixel_aspect,
        ItemKind::Folder => 1.0,
    };
    let pixel_aspect = Some(pixel_aspect).filter(|a| a.is_finite() && *a > 0.0).unwrap_or(1.0);
    let mut c = Comp { pixel_aspect, ..Comp::new(w.max(1), h.max(1), rate, dur) };
    c.edit = Some(new_layout(s, p, CMD)?);
    // A file's extension goes; a composition's name ("Shot 1.5") stays whole.
    let name = match &it.kind {
        _ if bin_root.is_some() => bin_root.and_then(|b| s.project.item(b)).map_or(it.name.clone(), |b| b.name.clone()), // A bin's sequence is named after it
        ItemKind::Footage(_) => it.name.rsplit_once('.').map(|(a, _)| a.to_string()).filter(|a| !a.is_empty()).unwrap_or(it.name.clone()),
        _ => it.name.clone(),
    };
    super::app_more::grouped(s, "New Timeline from Media", |s| {
        let id = add_sequence(s, &name, c)?;
        s.open_comp(id);
        let clip = s.execute("clip.add", json!({"comp": id.0, "item": item.0, "lane": 0, "time": 0.0, "mode": "overwrite"}))?;
        // The other listed items, each starting where the last one ends.
        let end = |s: &Session, clip: &Value| {
            clip["layer"].as_u64().and_then(|l| s.project.comp(id)?.layer(effectcraft_project::LayerId(l)).map(|l| l.out_point.seconds()))
        };
        let mut at = end(s, &clip).unwrap_or(0.0);
        for more in listed.iter().skip(1) {
            let next = s.execute("clip.add", json!({"comp": id.0, "item": more.0, "lane": 0, "time": at, "mode": "overwrite"}))?;
            at = end(s, &next).unwrap_or(at);
        }
        Ok(json!({"comp": id.0, "layer": clip["layer"]}))
    })
}

pub(super) fn set_master(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "sequence.setMaster")?;
    s.edit("Set Master Sequence", None, |proj, _| {
        proj.settings.master = Some(cid);
        Ok(())
    })?;
    Ok(json!({"master": cid.0}))
}

/// The `sequence.settings` fields, parsed once so `comp.settings {sequence}` applies
/// the same edit inside its own undo step.
#[derive(Default)]
pub(in crate::cmd) struct SeqPatch {
    ripple: Option<RippleMode>,
    curve: Option<FadeCurve>,
    transition: Option<Tick>,
    crossfade: Option<bool>,
}

impl SeqPatch {
    pub(in crate::cmd) fn parse(p: &Value, cmd: &str) -> Result<SeqPatch> {
        let ripple = match str_p(p, "ripple") {
            None => None,
            Some(r) => Some(match r.to_ascii_lowercase().as_str() {
                "off" => RippleMode::Off,
                "track" => RippleMode::Track,
                "all" => RippleMode::All,
                _ => return Err(bad(cmd, "ripple: off | track | all")),
            }),
        };
        let curve = match str_p(p, "defaultCurve") {
            None => None,
            Some(c) => Some(FadeCurve::from_id(c).ok_or_else(|| bad(cmd, "defaultCurve: linear | smooth | fast | slow | sharp"))?),
        };
        Ok(SeqPatch {
            ripple,
            curve,
            transition: tick_p(p, "defaultTransition").map(|t| t.max(Tick::from_seconds_f64(0.04))),
            crossfade: b_p(p, "autoCrossfade"),
        })
    }

    /// The undo step's name: what changed ("Ripple: All Tracks", "Auto Crossfade
    /// On"), or "Sequence Settings" for several fields.
    fn label(&self) -> String {
        match (self.ripple, self.curve, self.transition, self.crossfade) {
            (Some(r), None, None, None) => format!(
                "Ripple: {}",
                match r {
                    RippleMode::Off => "Off",
                    RippleMode::Track => "Track",
                    RippleMode::All => "All Tracks",
                }
            ),
            (None, Some(c), None, None) => format!("Default Fade Curve: {}", c.label()),
            (None, None, Some(_), None) => "Default Transition Length".into(),
            (None, None, None, Some(on)) => format!("Auto Crossfade {}", if on { "On" } else { "Off" }),
            _ => "Sequence Settings".into(),
        }
    }

    pub(in crate::cmd) fn apply(&self, e: &mut edit_sequence::EditLayout) {
        if let Some(r) = self.ripple {
            e.ripple = r;
        }
        if let Some(c) = self.curve {
            e.default_fade_curve = c;
        }
        if let Some(t) = self.transition {
            e.default_transition = t;
        }
        if let Some(x) = self.crossfade {
            e.auto_crossfade = x;
        }
    }
}

pub(super) fn seq_settings(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "sequence.settings")?;
    let patch = SeqPatch::parse(p, "sequence.settings")?;
    s.edit(&patch.label(), None, |proj, _| {
        patch.apply(proj.comp_mut(cid).and_then(|c| c.edit.as_mut()).ok_or(EngineError::NoComp)?);
        Ok(())
    })?;
    let e = s.project.comp(cid).and_then(|c| c.edit.clone()).unwrap_or_default();
    Ok(
        json!({"ripple": format!("{:?}", e.ripple).to_lowercase(), "autoCrossfade": e.auto_crossfade, "defaultTransition": secs(e.default_transition), "defaultCurve": e.default_fade_curve.id()}),
    )
}

/// Alt+L: ripple off ↔ on (per track; All is set from the toolbar or Sequence Settings).
pub(super) fn toggle_ripple(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "sequence.toggleRipple")?;
    let cur = s.project.comp(cid).and_then(|c| c.edit.as_ref()).map(|e| e.ripple).unwrap_or_default();
    seq_settings(s, &json!({"comp": cid.0, "ripple": if cur == RippleMode::Off { "track" } else { "off" }}))
}

/// Composition ▸ Sequence ▸ Auto Crossfade: on ↔ off, one undo step like
/// `sequence.toggleRipple`.
pub(super) fn toggle_auto_crossfade(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "sequence.toggleAutoCrossfade")?;
    let cur = s.project.comp(cid).and_then(|c| c.edit.as_ref()).map(|e| e.auto_crossfade).unwrap_or_default();
    seq_settings(s, &json!({"comp": cid.0, "autoCrossfade": !cur}))
}

pub(super) fn tidy(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "sequence.tidy")?;
    s.edit("Tidy Tracks", None, |proj, _| {
        let snap = proj.clone();
        let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        edit_sequence::tidy(&snap, c);
        edit_sequence::normalise(c);
        Ok(())
    })?;
    Ok(Value::Null)
}

pub(super) fn trim_to_content(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "sequence.trimToContent")?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    // A bus spans the sequence; it isn't content.
    let end = comp.layers.iter().filter(|l| !edit_sequence::is_bus(l)).map(|l| l.out_point).max().unwrap_or(Tick::ZERO).max(comp.frame_duration());
    s.edit("Trim Sequence to Content", None, |proj, _| {
        let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        c.duration = end;
        c.work_area = (c.work_area.0.min(end - c.frame_duration()).max(Tick::ZERO), end);
        // The length follows the content again.
        if let Some(e) = c.edit.as_mut() {
            e.length_by_hand = false;
        }
        Ok(())
    })?;
    Ok(json!({"duration": secs(end)}))
}
