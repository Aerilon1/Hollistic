//! Title presets (`clip.addTitle`'s `preset`), the built-in lower third as a
//! clip (`clip.addTemplate`) and end credits that roll or crawl (`clip.addCredits`,
//! `clip.setCredits`). The geometry lives in `effectcraft_sequence_edit::titles`; this file holds
//! the specs, the parameter parsers and the `Session` code. Each command is one undo step.

use super::*;

use effectcraft_sequence_edit::title_styles;
use effectcraft_sequence_edit::titles::{self, CreditsMode, TitlePreset};

/// A sequence's first video lane `n` lanes wide with no clip over `[t, t + dur)` and no caption
/// track in it, starting at `lane` (default: above the clips under `t`).
fn free_lane(s: &Session, cid: ItemId, t: Tick, dur: Tick, n: u16, lane: Option<u16>) -> Result<u16> {
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let lay = edit_sequence::layout(&s.project, comp);
    let captions = |lane: u16| comp.edit.as_ref().and_then(|e| e.video_tracks.get(lane as usize)).is_some_and(|tr| tr.captions.is_some());
    let busy = |lane: u16| {
        captions(lane)
            || lay
                .bars
                .iter()
                .any(|b| b.kind == BarKind::Video && b.lane == lane && comp.layer(b.layer).is_some_and(|l| l.in_point < t + dur && l.out_point > t))
    };
    let under = lay
        .bars
        .iter()
        .filter(|b| b.kind == BarKind::Video && !captions(b.lane) && comp.layer(b.layer).is_some_and(|l| l.in_point <= t && l.out_point > t))
        .map(|b| b.lane)
        .max();
    let mut lane = lane.map(|v| v.min(64)).unwrap_or(under.map(|v| v.saturating_add(1)).unwrap_or(0));
    while (0..n).any(|i| busy(lane.saturating_add(i))) && lane < 64 {
        lane += 1;
    }
    Ok(lane)
}

/// The preset's parameters for `layer.newText` (its text, size, box and justification), filled
/// into `q` before the caller's own `size`, `justify`, `box`, … are copied over them.
pub(super) fn apply_preset(p: &Value, comp: &Comp, q: &mut Value) -> Result<()> {
    let Some(id) = str_p(p, "preset") else { return Ok(()) };
    let preset = TitlePreset::parse(id).ok_or_else(|| bad("clip.addTitle", "preset: lowerThird | centred | captionSafe"))?;
    let l = titles::title_layout(preset, f64::from(comp.width), f64::from(comp.height));
    q["box"] = json!(l.bx);
    q["justify"] = json!(l.justify);
    q["size"] = json!(l.size);
    if str_p(p, "text").is_none() {
        q["text"] = json!(l.text);
    }
    Ok(())
}

// ---------------------------------------------------------------- title styles (Hollistic)

/// The entrance and fade-out keys of a style part `l` in a clip `dur` long (layer time 0 = the clip's start).
/// Returns where the entrance ends and the fade-out starts (layer time), the
/// marks an In / Out animation replaces them by (`ClipMeta::style_in` / `style_out`); `None`: no keys.
fn style_keys(l: &mut Layer, part: &title_styles::Part, dur: Tick, fr: effectcraft_time::FrameRate) -> Option<(Tick, Tick)> {
    let at = |s: f64| fr.snap_nearest(Tick::from_seconds_f64(s)).min(dur).max(Tick::ZERO);
    let total = dur.seconds();
    // A short clip keeps its parts still: there is no room for the moves.
    if total < title_styles::ENTER_S + title_styles::EXIT_S + 0.5 {
        return None;
    }
    let (t0, t1) = (at(part.delay), at(part.delay + title_styles::ENTER_S));
    let (e0, e1) = (at(total - title_styles::EXIT_S), dur);
    let eased = |t: Tick, v: KV| Keyframe::new(t, v).eased();
    if let Some(p) = l.props.prop_mut("transform/opacity") {
        let full = match p.value {
            KV::Scalar(v) => v,
            _ => 100.0,
        };
        p.keys = match part.enter {
            title_styles::Enter::Grow | title_styles::Enter::GrowX => vec![eased(e0, KV::Scalar(full)), eased(e1, KV::Scalar(0.0))],
            _ => vec![eased(t0, KV::Scalar(0.0)), eased(t1, KV::Scalar(full)), eased(e0, KV::Scalar(full)), eased(e1, KV::Scalar(0.0))],
        };
    }
    match part.enter {
        title_styles::Enter::Slide([dx, dy]) => {
            if let Some(p) = l.props.prop_mut("transform/position") {
                let v = p.value.components();
                let (x, y, z) = (v.first().copied().unwrap_or(0.0), v.get(1).copied().unwrap_or(0.0), v.get(2).copied().unwrap_or(0.0));
                p.keys = vec![eased(t0, KV::Vec3([x + dx, y + dy, z])), eased(t1, KV::Vec3([x, y, z]))];
                for k in &mut p.keys {
                    k.spatial_auto = false;
                }
            }
        }
        title_styles::Enter::Grow | title_styles::Enter::GrowX => {
            if let Some(p) = l.props.prop_mut("transform/scale") {
                let from = if part.enter == title_styles::Enter::Grow { KV::Vec3([0.0, 0.0, 100.0]) } else { KV::Vec3([0.0, 100.0, 100.0]) };
                p.keys = vec![eased(t0, from), eased(t1, KV::Vec3([100.0, 100.0, 100.0]))];
            }
        }
        title_styles::Enter::Fade => {}
    }
    Some((t1, e0))
}

/// `clip.addTitle {style}`: the style's parts as text and shape clips on free tracks at `t`, linked,
/// in one undo step. Returns the result `clip.addTitle` gives (the first text clip is `layer`).
pub(super) fn add_styled_title(s: &mut Session, p: &Value, id: &str) -> Result<Value> {
    const C: &str = "clip.addTitle";
    let cid = seq_id(s, p, C)?;
    let style = title_styles::find(id).ok_or_else(|| {
        let ids: Vec<&str> = title_styles::STYLES.iter().map(|s| s.id).collect();
        bad(C, format!("style: {}", ids.join(" | ")))
    })?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let mut parts = title_styles::parts(style.id, f64::from(comp.width), f64::from(comp.height)).ok_or_else(|| bad(C, "no such style"))?;
    // The caller's `text`: its lines replace the text parts' words in order (a lower third: name,
    // then role). A part with no line is left out: it kept the sample words ("The Beginning").
    let texts = parts.iter().filter(|p| matches!(p.kind, title_styles::PartKind::Text(_))).count();
    let given = str_p(p, "text").map(|t| title_styles::text_lines(t, texts));
    if let Some(lines) = &given {
        let mut n = 0;
        parts.retain(|p| {
            let text = matches!(p.kind, title_styles::PartKind::Text(_));
            n += usize::from(text);
            !text || n <= lines.len()
        });
    }
    if let Some(t) = str_p(p, "text") {
        title_styles::fit_words(style.id, &mut parts, t);
    }
    let mut words = given.unwrap_or_default().into_iter();
    let t = fr.snap_nearest(tick_p(p, "time").unwrap_or_else(|| s.time_of(cid))).max(Tick::ZERO);
    let title_s = Tick::from_seconds_f64(s.prefs.editing.still_seconds(s.prefs.import.still_seconds));
    let dur = fr.snap_nearest(tick_p(p, "duration").unwrap_or(title_s)).max(fr.frame_duration());
    let lane = free_lane(s, cid, t, dur, parts.len() as u16, p.get("lane").and_then(Value::as_u64).map(|v| v as u16))?;
    let tracks0 = comp.edit.as_ref().map_or((0, 0), |e| (e.video_tracks.len(), e.audio_tracks.len()));
    let snap = s.project.clone();
    let history = s.history.clone();
    let mut run = |s: &mut Session| -> Result<Vec<LayerId>> {
        let mut ids = vec![];
        for part in &parts {
            let [x, y, w, h] = part.rect;
            let q = match &part.kind {
                title_styles::PartKind::Text(tp) => {
                    let mut q = json!({
                        "comp": cid.0, "text": words.next().unwrap_or_else(|| tp.text.to_string()), "name": part.name, "box": [x, y, w, h], "size": tp.size,
                        "font": tp.font, "style": tp.style, "justify": tp.justify, "tracking": tp.tracking, "allCaps": tp.caps,
                    });
                    match tp.fill {
                        Some(f) => q["fill"] = json!(f),
                        None => q["applyFill"] = json!(false),
                    }
                    match tp.stroke {
                        Some((c, wd)) => {
                            q["stroke"] = json!(c);
                            q["strokeWidth"] = json!(wd);
                            // Behind the letters: over them it ate into the fill.
                            q["strokeOverFill"] = json!(false);
                        }
                        None => q["strokeWidth"] = json!(0),
                    }
                    ("layer.newText", q)
                }
                title_styles::PartKind::Shape { shape, fill, opacity } => (
                    "layer.newShape",
                    json!({"comp": cid.0, "kind": shape, "name": part.name, "size": [w, h], "fill": fill, "fillOpacity": opacity, "position": [0.0, 0.0]}),
                ),
            };
            let r = s.execute(q.0, q.1)?;
            ids.push(r["layer"].as_u64().map(LayerId).ok_or_else(|| bad(C, "no layer made"))?);
        }
        s.edit("Add Title", None, |proj, st| {
            let link = edit_sequence::new_link(proj);
            // The parts were made at the full length: the sequence keeps its own.
            with_seq_keep_length(proj, cid, true, |_, c, _| {
                for (i, (id, part)) in ids.iter().zip(&parts).enumerate() {
                    let l = c.layer_mut(*id).ok_or_else(|| bad(C, "no title layer"))?;
                    l.start_time = t;
                    l.in_point = t;
                    l.out_point = t + dur;
                    l.clip = Some(ClipMeta { video: Some(lane.saturating_add(i as u16)), link: Some(link), ..ClipMeta::default() });
                    if matches!(part.kind, title_styles::PartKind::Shape { .. })
                        && let Some(pr) = l.props.prop_mut("transform/position")
                    {
                        let [x, y, w, h] = part.rect;
                        pr.value = KV::Vec3([x + w / 2.0, y + h / 2.0, 0.0]);
                    }
                    // Marked, so an In / Out animation replaces the style's own.
                    if let (Some((enter_end, exit_start)), Some(m)) = (style_keys(l, part, dur, fr), l.clip.as_mut()) {
                        m.style_in = Some(enter_end);
                        m.style_out = Some(exit_start);
                    }
                }
                edit_sequence::drop_new_empty_tracks(c, tracks0.0, tracks0.1);
                Ok(())
            })?;
            st.selected_layers = ids.clone();
            Ok(())
        })?;
        Ok(ids)
    };
    let r = run(s);
    let ids = fold(s, "Add Title", &snap, history, r)?;
    let first_text = ids.iter().zip(&parts).find(|(_, p)| matches!(p.kind, title_styles::PartKind::Text(_))).map(|(id, _)| id.0);
    Ok(json!({"layer": first_text, "layers": ids.iter().map(|i| i.0).collect::<Vec<_>>(), "lane": lane, "style": style.id}))
}

/// `titles.styles {}` → `[{id, name, group}]`: the styles `clip.addTitle {style}` takes.
fn list_styles(_s: &mut Session, _p: &Value) -> Result<Value> {
    Ok(json!(title_styles::STYLES.iter().map(|st| json!({"id": st.id, "name": st.name, "group": st.group.id()})).collect::<Vec<_>>()))
}

// ---------------------------------------------------------------- the built-in lower third

/// `clip.addTemplate {id?: "lower-third", time?, duration?, lane?}`: a built-in template as one
/// clip: its composition and Essential Graphics controls join the project (without the preview
/// background some templates carry) and a precomp clip of it lands on a free video track.
pub(super) fn add_template(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "clip.addTemplate";
    let cid = seq_id(s, p, C)?;
    let id = str_p(p, "id").unwrap_or("lower-third").to_string();
    let lower_third = id == "lower-third";
    let mut sub = crate::home::templates::build_builtin(&id)?;
    let tcomp = crate::home::templates::main_comp(&sub).ok_or_else(|| bad(C, "the template has no composition"))?;
    // Drop its "Preview Background" solid: the clip goes over footage.
    if let Some(c) = sub.comp_mut(tcomp) {
        let gone: Vec<LayerId> = c.layers.iter().filter(|l| l.name.starts_with("Preview Background")).map(|l| l.id).collect();
        let items: Vec<ItemId> = c
            .layers
            .iter()
            .filter(|l| gone.contains(&l.id))
            .filter_map(|l| if let LayerSource::Solid { item } = l.source { Some(item) } else { None })
            .collect();
        c.layers.retain(|l| !gone.contains(&l.id));
        let used: Vec<ItemId> = c.layers.iter().filter_map(|l| if let LayerSource::Solid { item } = l.source { Some(item) } else { None }).collect();
        for it in items.into_iter().filter(|i| !used.contains(i)) {
            sub.items.remove(&it);
        }
    }
    let (tw, th, tdur, name) = {
        let c = sub.comp(tcomp).ok_or_else(|| bad(C, "the template has no composition"))?;
        (f64::from(c.width), f64::from(c.height), c.duration, sub.item(tcomp).map(|i| i.name.clone()).unwrap_or_else(|| id.clone()))
    };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let (cw, ch) = (f64::from(comp.width), f64::from(comp.height));
    let t = fr.snap_nearest(tick_p(p, "time").unwrap_or_else(|| s.time_of(cid))).max(Tick::ZERO);
    let dur = fr.snap_nearest(tick_p(p, "duration").unwrap_or(tdur)).max(fr.frame_duration());
    let lane = free_lane(s, cid, t, dur, 1, p.get("lane").and_then(Value::as_u64).map(|v| v as u16))?;
    let base = s.project.next_id;
    // Ids past the counter's range would wrap onto existing items.
    let new_comp =
        ItemId(tcomp.0.checked_add(base).filter(|_| sub.next_id.checked_add(base).is_some()).ok_or_else(|| bad(C, "the template has ids out of range"))?);
    effectcraft_project::essential::offset_ids(&mut sub, base);
    let snap = s.project.clone();
    let history = s.history.clone();
    let tracks0 = comp.edit.as_ref().map_or((0, 0), |e| (e.video_tracks.len(), e.audio_tracks.len()));
    let mut run = |s: &mut Session| -> Result<LayerId> {
        s.edit("Add Template", None, |proj, _| {
            let folder = proj.add_item(&name, Label::Yellow, None, ItemKind::Folder);
            for (iid, mut it) in std::mem::take(&mut sub.items) {
                if it.parent.is_none() {
                    it.parent = Some(folder);
                }
                proj.items.insert(iid, it);
            }
            proj.next_id = proj.next_id.max(sub.next_id);
            proj.fix_next_id();
            Ok(())
        })?;
        let r = s.execute("layer.addItem", json!({"comp": cid.0, "item": new_comp.0, "time": secs(t)}))?;
        let id = r["layer"].as_u64().map(LayerId).ok_or_else(|| bad(C, "no layer made"))?;
        s.edit("Add Template", None, |proj, _| {
            with_seq(proj, cid, true, |_, c, _| {
                let l = c.layer_mut(id).ok_or_else(|| bad(C, "no template layer"))?;
                l.start_time = t;
                l.in_point = t;
                l.out_point = t + dur;
                l.clip = Some(ClipMeta { video: Some(lane), ..ClipMeta::default() });
                // The template is 1920 × 1080: fit it to the sequence. a taller
                // sequence fits its width, the template's title-safe bottom on the sequence's.
                // Only the lower third (a title card or a square post stays centred).
                let (k, at) = titles::template_fit(tw, th, cw, ch);
                let at = at.filter(|_| lower_third);
                if (k - 100.0).abs() > 0.01
                    && let Some(pr) = l.props.prop_mut("transform/scale")
                {
                    pr.value = KV::Vec3([k, k, 100.0]);
                }
                if let Some([x, y]) = at
                    && let Some(pr) = l.props.prop_mut("transform/position")
                {
                    pr.value = KV::Vec3([x, y, 0.0]);
                }
                edit_sequence::drop_new_empty_tracks(c, tracks0.0, tracks0.1);
                Ok(())
            })
        })?;
        Ok(id)
    };
    let r = run(s);
    let id = fold(s, "Add Template", &snap, history, r)?;
    Ok(json!({"layer": id.0, "comp": new_comp.0, "lane": lane}))
}

// ---------------------------------------------------------------- end credits

/// What `clip.addCredits` builds a credits clip from.
struct Credits {
    text: String,
    mode: CreditsMode,
    time: Tick,
    lane: Option<u16>,
    /// The clip's length, when fixed (a rebuild keeps it).
    duration: Option<f64>,
    speed: Option<f64>,
    /// A rebuild's old layers: each new part takes over what the user gave
    /// the old layer of the same part (`titles::carry_credits_layer`).
    old: Vec<Layer>,
}

/// Fold the steps a command made since `snap` into one named undo
/// step; when it failed half-way, take them back, so no half-built (or deleted) clip stays.
pub(super) fn fold<T>(s: &mut Session, name: &str, snap: &std::sync::Arc<effectcraft_project::Project>, history: crate::History, r: Result<T>) -> Result<T> {
    if std::sync::Arc::ptr_eq(&s.project, snap) {
        return r;
    }
    // review: a failure puts the history back as it was, Redo included
    if r.is_err() {
        s.rollback_undo(name, snap, history);
    } else {
        s.fold_undo(name, snap, history);
    }
    r
}

const SAMPLE: &str = "Directed by: Alex Rivera\nProduced by: Sam Lee\n\nCast\nLead: Jordan Park\nSupporting: Riley Chen\n\nMusic by: Casey Moore";

fn mode_p(p: &Value, c: &str) -> Result<CreditsMode> {
    match str_p(p, "mode") {
        None => Ok(CreditsMode::Roll),
        Some(m) => CreditsMode::parse(m).ok_or_else(|| bad(c, "mode: roll | crawl")),
    }
}

/// Make the layers of a credits clip and return them (one undo step per caller: they fold it).
fn build_credits(s: &mut Session, cid: ItemId, c: &Credits) -> Result<Vec<LayerId>> {
    const C: &str = "clip.addCredits";
    let lines = titles::parse_credits(&c.text);
    if lines.is_empty() {
        return Err(bad(C, "text: type roles and names, one \"Role: Name\" per line"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let (w, h) = (f64::from(comp.width), f64::from(comp.height));
    let k = h.max(1.0) / 1080.0;
    let size = (56.0 * k).round().max(8.0);
    let leading = (size * 1.3).round();
    let stroke = (2.0 * k).round().max(1.0);
    let tracks0 = comp.edit.as_ref().map_or((0, 0), |e| (e.video_tracks.len(), e.audio_tracks.len()));
    let base = json!({"comp": cid.0, "size": size, "leading": leading, "fill": "#FFFFFF", "stroke": "#000000", "strokeWidth": stroke, "strokeOverFill": false});
    let with = |extra: Value| {
        let mut q = base.clone();
        if let (Some(o), Some(e)) = (q.as_object_mut(), extra.as_object()) {
            o.extend(e.clone());
        }
        q
    };
    // (part, layer name, parameters)
    let mut parts: Vec<(&str, &str, Value)> = vec![];
    let mut block = 0.0;
    let (frame, pad);
    match c.mode {
        CreditsMode::Roll => {
            let cols = titles::columns(&lines);
            block = leading * cols.lines as f64;
            let (sx, safe_w) = (w * titles::TITLE_SAFE, w * (1.0 - 2.0 * titles::TITLE_SAFE));
            let gap = (0.04 * w).round();
            let half = (safe_w - gap) / 2.0;
            let spec = [
                ("headings", "Credits", cols.headings, [sx, h, safe_w, block], "center"),
                ("roles", "Credits (roles)", cols.roles, [sx, h, half, block], "right"),
                ("names", "Credits (names)", cols.names, [sx + half + gap, h, half, block], "left"),
            ];
            for (part, name, text, bx, justify) in spec {
                if !text.trim().is_empty() {
                    parts.push((part, name, with(json!({"text": text, "box": bx, "justify": justify, "name": name}))));
                }
            }
            frame = h;
            pad = leading * 0.3;
        }
        CreditsMode::Crawl => {
            parts.push((
                "crawl",
                "Credits",
                with(json!({"text": titles::crawl_line(&lines), "justify": "center", "position": [w / 2.0, (0.86 * h).round()], "name": "Credits"})),
            ));
            frame = w;
            pad = size;
        }
    }
    let mut ids = vec![];
    let mut made: Vec<(LayerId, &str)> = vec![];
    for (part, _, q) in &parts {
        let r = s.execute("layer.newText", q.clone())?;
        let id = r["layer"].as_u64().map(LayerId).ok_or_else(|| bad(C, "no text layer made"))?;
        ids.push(id);
        made.push((id, part));
    }
    // A rebuild keeps the user's effects, looks, … (before the crawl is measured).
    if !c.old.is_empty() {
        let members: Vec<LayerId> = c.old.iter().map(|l| l.id).collect();
        s.edit("Edit Credits", None, |proj, _| {
            let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
            for (id, part) in &made {
                let old = c.old.iter().find(|o| titles::parse_credits_tag(&o.comment).is_some_and(|t| t.part == *part));
                if let (Some(old), Some(l)) = (old, comp.layer_mut(*id)) {
                    titles::carry_credits_layer(old, l, &members);
                }
            }
            Ok(())
        })?;
    }
    // A crawl travels its measured width.
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let mut centre_off = 0.0;
    if c.mode == CreditsMode::Crawl {
        let ctx = effectcraft_render::EvalCtx {
            footage: Some(s.footage.as_ref()),
            expr: s.expr.as_deref(),
            ..effectcraft_render::EvalCtx::new(&s.project, cid, comp, Tick::ZERO)
        };
        let b =
            ids.first().and_then(|id| comp.layer(*id)).and_then(|l| effectcraft_render::content_bounds(&ctx, l)).filter(|b| b.iter().all(|v| v.is_finite()));
        let [x0, _, x1, _] = b.ok_or_else(|| bad(C, "the credits line has no ink"))?;
        block = x1 - x0;
        centre_off = (x0 + x1) / 2.0;
    }
    let (start, end, distance) = titles::travel(frame, block, pad);
    let secs_ = titles::credits_seconds(distance, frame, c.duration, c.speed);
    let dur = fr.snap_nearest(Tick::from_seconds_f64(secs_)).max(fr.frame_duration());
    let t = c.time;
    let lane = free_lane(s, cid, t, dur, ids.len() as u16, c.lane)?;
    // A roll's columns keep their box centres; only Y moves.
    let xs: Vec<f64> = parts.iter().map(|p| p.2["box"][0].as_f64().zip(p.2["box"][2].as_f64()).map_or(w / 2.0, |(a, b)| a + b / 2.0)).collect();
    let tag = |link: u64, part: &str| titles::credits_tag(c.mode, link, part, &c.text);
    s.edit("Add Credits", None, |proj, _| {
        let link = edit_sequence::new_link(proj);
        with_seq(proj, cid, true, |_, comp, _| {
            for (i, (id, part)) in made.iter().enumerate() {
                let l = comp.layer_mut(*id).ok_or_else(|| bad(C, "no credits layer"))?;
                l.start_time = t;
                l.in_point = t;
                l.out_point = t + dur;
                l.comment = tag(link, part);
                l.clip = Some(ClipMeta { video: Some(lane + i as u16), link: Some(link), ..ClipMeta::default() });
                if let Some(pr) = l.props.prop_mut("transform/position") {
                    let at = |v: f64| match c.mode {
                        CreditsMode::Roll => KV::Vec3([xs.get(i).copied().unwrap_or(w / 2.0), v, 0.0]),
                        CreditsMode::Crawl => KV::Vec3([v - centre_off, (0.86 * h).round(), 0.0]),
                    };
                    pr.keys = vec![Keyframe::new(Tick::ZERO, at(start)), Keyframe::new(dur, at(end))];
                }
            }
            edit_sequence::drop_new_empty_tracks(comp, tracks0.0, tracks0.1);
            Ok(())
        })
    })?;
    Ok(ids)
}

/// `clip.addCredits {text?, mode?: roll|crawl, time? (s), duration? (s), speed? (px/s), lane?}`.
pub(super) fn add_credits(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "clip.addCredits";
    let cid = seq_id(s, p, C)?;
    let fr = s.project.comp(cid).ok_or(EngineError::NoComp)?.frame_rate;
    let c = Credits {
        text: str_p(p, "text").unwrap_or(SAMPLE).to_string(),
        mode: mode_p(p, C)?,
        time: fr.snap_nearest(tick_p(p, "time").unwrap_or_else(|| s.time_of(cid))).max(Tick::ZERO),
        lane: p.get("lane").and_then(Value::as_u64).map(|v| v as u16),
        duration: f_p(p, "duration"),
        speed: f_p(p, "speed"),
        old: vec![],
    };
    let snap = s.project.clone();
    let history = s.history.clone();
    let r = build_credits(s, cid, &c);
    let ids = fold(s, "Add Credits", &snap, history, r)?;
    Ok(json!({"layers": ids.iter().map(|i| i.0).collect::<Vec<_>>(), "layer": ids.first().map(|i| i.0)}))
}

/// `clip.setCredits {layer?, text}`: replace a credits clip's text; its layers are rebuilt in the
/// same place with the same length and mode, in one undo step.
pub(super) fn set_credits(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "clip.setCredits";
    let cid = seq_id(s, p, C)?;
    let text = str_p(p, "text").ok_or_else(|| bad(C, "missing `text`"))?.to_string();
    // An empty text is refused before the old layers go.
    if titles::parse_credits(&text).is_empty() {
        return Err(bad(C, "text: type roles and names, one \"Role: Name\" per line"));
    }
    let (_, sel) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let (tag, first) = sel
        .iter()
        .filter_map(|id| comp.layer(*id))
        .find_map(|l| titles::parse_credits_tag(&l.comment).map(|t| (t, l)))
        .ok_or_else(|| bad(C, "select a credits clip"))?;
    // The clip's own layers: the tag's link *and* the clip link (a copy of the
    // clip carries the same tag but gets links of its own) and the same start.
    let link = first.clip.as_ref().and_then(|m| m.link);
    let mine = |l: &Layer| {
        l.id == first.id
            || (titles::parse_credits_tag(&l.comment).is_some_and(|t| t.link == tag.link)
                && link.is_some()
                && l.clip.as_ref().and_then(|m| m.link) == link
                && l.in_point == first.in_point)
    };
    let old: Vec<Layer> = comp.layers.iter().filter(|l| mine(l)).cloned().collect();
    let members: Vec<LayerId> = old.iter().map(|l| l.id).collect();
    if old.iter().any(|l| l.switches.locked) {
        return Err(bad(C, "the credits clip is locked"));
    }
    let (t, dur) = (first.in_point, first.out_point - first.in_point);
    let lane = old.iter().filter_map(|l| l.clip.as_ref().and_then(|m| m.video)).min();
    let c = Credits { text, mode: tag.mode, time: t, lane, duration: Some(dur.seconds()), speed: None, old };
    let snap = s.project.clone();
    let history = s.history.clone();
    let run = |s: &mut Session| -> Result<Vec<LayerId>> {
        s.edit("Edit Credits", None, |proj, _| {
            with_seq(proj, cid, true, |_, comp, _| {
                comp.layers.retain(|l| !members.contains(&l.id));
                Ok(())
            })
        })?;
        build_credits(s, cid, &c)
    };
    let r = run(s);
    let ids = fold(s, "Edit Credits", &snap, history, r)?;
    Ok(json!({"layers": ids.iter().map(|i| i.0).collect::<Vec<_>>(), "layer": ids.first().map(|i| i.0)}))
}

/// The credits text of the clip layer `layer` belongs to, when it is one (Properties shows it).
pub fn credits_text(comp: &Comp, layer: LayerId) -> Option<String> {
    titles::parse_credits_tag(&comp.layer(layer)?.comment).map(|t| t.text)
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "clip.addTemplate",
            "Add Template Clip",
            [],
            None,
            "{comp?, id? (a built-in template, default lower-third), time? (s), duration? (s), lane?}",
            has_sequence,
            add_template
        ),
        cmd!(
            "clip.addCredits",
            "Credits",
            [],
            None,
            "{comp?, text? (\"Role: Name\" lines; blank lines separate groups; other lines are headings), mode?: roll|crawl, time? (s), duration? (s), speed? (px/s), lane?}",
            has_sequence,
            add_credits
        ),
        cmd!("clip.setCredits", "Edit Credits", [], None, "{comp?, layers? (a credits clip), text}", has_sequence, set_credits),
        crate::query!("titles.styles", "Title Styles", "{}", list_styles), // Hollistic
    ]
}
