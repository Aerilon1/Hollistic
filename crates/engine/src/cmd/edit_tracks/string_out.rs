//! String-out tools: `clip.addItems` (Insert at Playhead / Append to Sequence End for
//! a selection or a bin) and `edit.toMusic` (Edit to Music: cut the chosen clips to the song's
//! beat markers). Both place ordinary clips with `clip.add` in one undo step; the plans (which
//! items, which cuts, which part of each source) are `effectcraft_sequence_edit::string_out`.

use effectcraft_cuts::beats::is_beat_marker;
use effectcraft_project::edit_sequence::content_end;
use effectcraft_project::{ItemId, LayerId};
use effectcraft_sequence_edit::string_out::{self as plan, Every, Order, Part, Rng};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{bad, seq_id, str_p, tick_p};
use crate::{EngineError, Result, Session};

/// The items named by `items` (ids or names) and `bin` (a folder: its clips), folders expanded in
/// name order, the sequence itself and what cannot be a clip left out.
pub(super) fn items_p(s: &Session, p: &Value, cid: ItemId, cmd: &str) -> Result<Vec<ItemId>> {
    let mut roots: Vec<ItemId> = vec![];
    let mut one = |v: &Value| -> Result<()> {
        match v {
            Value::Number(n) => roots.push(ItemId(n.as_u64().ok_or_else(|| bad(cmd, "items: item ids"))?)),
            Value::String(name) => roots.push(s.project.find_by_name(name).map(|i| i.id).ok_or_else(|| bad(cmd, format!("no item `{name}`")))?),
            _ => return Err(bad(cmd, "items: item ids or names")),
        }
        Ok(())
    };
    match p.get("items") {
        Some(Value::Array(a)) => a.iter().try_for_each(&mut one)?,
        Some(Value::Null) | None => {}
        Some(_) => return Err(bad(cmd, "items: a list of item ids or names")),
    }
    if let Some(b) = p.get("bin").filter(|b| !b.is_null()) {
        one(b)?;
    }
    if roots.is_empty() {
        roots = s.state.project_selection.clone();
    }
    let out = plan::expand(&s.project, &roots, Some(cid), &plan::by_name);
    if out.is_empty() {
        return Err(bad(cmd, "no clips: give `items` or `bin`, or select footage in the Project panel"));
    }
    Ok(out)
}

fn layer_end(s: &Session, cid: ItemId, r: &Value) -> Option<Tick> {
    s.project.comp(cid)?.layer(LayerId(r["layer"].as_u64()?)).map(|l| l.out_point)
}

/// `clip.addItems`: the items one after the other from the playhead (or the end of the clips),
/// each inserted where the last one ended; the playhead ends after the last one.
pub(super) fn add_items(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "clip.addItems";
    let cid = seq_id(s, p, CMD)?;
    let items = items_p(s, p, cid, CMD)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let at_end = match str_p(p, "at") {
        None | Some("playhead") => false,
        Some("end") => true,
        Some(_) => return Err(bad(CMD, "at: playhead | end")),
    };
    let mut t = if at_end { content_end(comp).unwrap_or(Tick::ZERO) } else { s.time_of(cid) };
    t = fr.snap_nearest(t).max(Tick::ZERO);
    let mode = str_p(p, "mode").unwrap_or("insert").to_owned();
    let mut added = vec![];
    let layers = super::super::app_more::grouped(s, "Add Clips", |s| {
        let mut layers = vec![];
        for item in &items {
            // In a reframed version the analyses start after the placement.
            let r = s.execute("clip.add", json!({"comp": cid.0, "item": item.0, "time": t.seconds(), "mode": mode, "analyze": false}))?;
            if let Some(e) = layer_end(s, cid, &r) {
                t = e;
            }
            layers.push(r["layer"].clone());
            added.push(r);
        }
        s.set_time_of(cid, t);
        Ok(layers)
    })?;
    crate::cmd::reframe::analyze_added(s, cid, &added);
    Ok(json!({"layers": layers, "end": t.seconds()}))
}

fn every_p(p: &Value) -> Result<Every> {
    const CMD: &str = "edit.toMusic";
    Ok(match p.get("every") {
        None | Some(Value::Null) => Every::Beats(1),
        Some(Value::String(s)) if s == "markers" => Every::Markers,
        Some(v) => match v.as_u64().or_else(|| v.as_str().and_then(|s| s.parse().ok())) {
            Some(n @ (1 | 2 | 4)) => Every::Beats(n as u32),
            _ => return Err(bad(CMD, format!("every: 1, 2, 4 or \"markers\", not {v}"))),
        },
    })
}

/// `edit.toMusic`: clips cut to the beat markers (or all markers) from `from` to the music's end.
pub(super) fn to_music(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "edit.toMusic";
    let cid = seq_id(s, p, CMD)?;
    let items = items_p(s, p, cid, CMD)?;
    let every = every_p(p)?;
    let order = match str_p(p, "order").unwrap_or("selection") {
        "selection" => Order::Selection,
        "name" => Order::Name,
        "random" => Order::Random,
        _ => return Err(bad(CMD, "order: selection | name | random")),
    };
    let part = match str_p(p, "part").unwrap_or("start") {
        "start" => Part::Start,
        "middle" => Part::Middle,
        "random" => Part::Random,
        _ => return Err(bad(CMD, "part: start | middle | random")),
    };
    let seed = p.get("seed").and_then(Value::as_u64).unwrap_or(1);
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let from = match p.get("from") {
        None | Some(Value::Null) => s.time_of(cid),
        Some(Value::String(x)) if x == "playhead" => s.time_of(cid),
        Some(_) => tick_p(p, "from").ok_or_else(|| bad(CMD, "from: playhead or seconds"))?,
    };
    let music_id = p.get("music").and_then(Value::as_u64).map(LayerId);
    let music = match music_id {
        Some(l) => Some(comp.layer(l).ok_or_else(|| bad(CMD, "music: no such clip"))?.out_point),
        None => None,
    };
    let beats: Vec<Tick> = comp.markers.iter().filter(|m| is_beat_marker(m)).map(|m| m.time).collect();
    let points: Vec<Tick> = if beats.is_empty() || every == Every::Markers { comp.markers.iter().map(|m| m.time).collect() } else { beats };
    if points.is_empty() {
        return Err(bad(CMD, "the sequence has no beat markers: run Detect Beats on the music first"));
    }
    let end = music.or_else(|| points.iter().max().copied()).unwrap_or(Tick::ZERO);
    let bounds = plan::boundaries(&points, from, end, every, fr);
    if bounds.len() < 2 {
        return Err(bad(CMD, "no beat markers between the start point and the end of the music"));
    }
    let items = plan::ordered(&s.project, &items, order, seed);
    let mut rng = Rng::new(seed.wrapping_add(0x5EED));
    let fd = fr.frame_duration();
    let n = bounds.len() - 1;
    // Every cut's sound on one track beside the music; its picture on a
    // track the music doesn't use (a music video on V1 was cut away; `cut_lanes`).
    let (lane, snd) = plan::cut_lanes(comp, from, end, music_id);
    // A source's random parts spread over it (two cuts could show one moment).
    let usable_of = |s: &Session, item: ItemId| {
        let full = s.project.item(item)?.duration()?;
        Some(effectcraft_sequence_edit::footage_marks::footage_marks_range(&s.project, item).unwrap_or((Tick::ZERO, full)))
    };
    let spread = if part == Part::Random {
        let cuts: Vec<(ItemId, Tick)> = bounds.windows(2).enumerate().filter_map(|(k, w)| Some((*items.get(k % items.len().max(1))?, w[1] - w[0]))).collect();
        plan::random_windows(&cuts, |item| usable_of(s, item), &mut rng)
    } else {
        vec![]
    };
    let mut added = vec![];
    let layers = super::super::app_more::grouped(s, "Edit to Music", |s| {
        let mut layers = vec![];
        for (k, w) in bounds.windows(2).enumerate() {
            let Some(item) = items.get(k % items.len().max(1)).copied() else { break };
            let len = w[1] - w[0];
            // A video / sound / sequence source gets a window of the cut's length (a frame more, which
            // the next clip's overwrite trims, so rounding never leaves a gap); a still or solid is
            // trimmed to the cut after it lands (review: it kept its default length).
            let last = k + 1 >= n;
            // `analyze: false`: in a reframed version the analyses start after the placement.
            let mut params =
                json!({"comp": cid.0, "item": item.0, "time": w[0].seconds(), "mode": "overwrite", "lane": lane, "audioLane": snd, "analyze": false});
            let mut timeless = true;
            if let Some(it) = s.project.item(item)
                && let Some(full) = it.duration()
            {
                timeless = false;
                let usable = effectcraft_sequence_edit::footage_marks::footage_marks_range(&s.project, item).unwrap_or((Tick::ZERO, full));
                let (a, b) = match spread.get(k).copied().flatten() {
                    Some(w) => w,
                    None => plan::source_window(usable, len, part, &mut rng),
                };
                let pad = if !last && b + fd <= usable.1 { fd } else { Tick::ZERO };
                params["in"] = json!(a.seconds());
                params["out"] = json!((b + pad).seconds());
            }
            let r = s.execute("clip.add", params)?;
            if timeless && let Some(out) = layer_end(s, cid, &r) {
                let want = w[1] + if last { Tick::ZERO } else { fd };
                if want != out {
                    s.execute(
                        "clip.trim",
                        json!({"comp": cid.0, "layers": [r["layer"].clone()], "edge": "out", "delta": (want - out).seconds(), "ripple": false}),
                    )?;
                }
            }
            layers.push(r["layer"].clone());
            added.push(r);
        }
        Ok(layers)
    })?;
    crate::cmd::reframe::analyze_added(s, cid, &added);
    Ok(json!({"clips": layers.len(), "layers": layers, "cuts": bounds.iter().map(|t| t.seconds()).collect::<Vec<_>>(), "end": end.seconds()}))
}

/// The times of the sequence's beat markers (Detect Beats' own), in marker order.
pub fn beat_marker_times(comp: &effectcraft_project::Comp) -> Vec<Tick> {
    comp.markers.iter().filter(|m| is_beat_marker(m)).map(|m| m.time).collect()
}
