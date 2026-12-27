//! The built-in Library (Window ▸ Library): sound effects and stickers the project
//! makes itself. `library.sounds` lists the sounds, writing their WAVs on first use into the
//! app's `library/sounds` folder; `library.addSound` puts one on a free audio track at the
//! playhead; `library.addSticker` puts an animated vector or emoji sticker on a free video track.
//! The synthesis and the sticker designs live in `effectcraft-library`; this file holds the specs,
//! the parameter parsers and the `Session` code. Each command is one undo step.

use super::titles::fold;
use super::*;

use std::path::PathBuf;

use effectcraft_library::sfx::{self, Sound};
use effectcraft_library::stickers::{self, Shape, Sticker};
use effectcraft_project::build::Ids;

/// Where the sound WAVs are written: `<settings folder>/library/sounds`, else a temp folder (a
/// headless session has no settings folder).
fn sounds_dir(s: &Session) -> PathBuf {
    s.config
        .as_ref()
        .and_then(|c| c.dir())
        .map(|d| d.join("library").join("sounds"))
        .unwrap_or_else(|| std::env::temp_dir().join("effectcraft-library").join("sounds"))
}

/// The WAV of `sound` under `dir`, written when it isn't there (or has the wrong size).
/// review — in a folder named by the bytes' hash (`sounds/<hash>/ding.wav`): a sound re-tuned in a
/// later build was never rewritten (same size), and rewriting it in place would change the audio of
/// the projects that already use it; each version now has its own file, and those keep theirs.
fn ensure_sound(dir: &std::path::Path, sound: &Sound, c: &str) -> Result<PathBuf> {
    write_sound(dir, sound, sfx::wav(sound), c)
}

/// [`ensure_sound`] with the WAV made already (a background sound as long as it is needed).
fn write_sound(dir: &std::path::Path, sound: &Sound, bytes: Vec<u8>, c: &str) -> Result<PathBuf> {
    static TMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = dir.join(format!("{:016x}", sfx::fnv1a(&bytes)));
    let path = dir.join(sfx::file_name(sound));
    let want = bytes.len() as u64;
    if std::fs::metadata(&path).is_ok_and(|m| m.len() == want) {
        return Ok(path);
    }
    std::fs::create_dir_all(&dir).map_err(|e| bad(c, format!("can't make `{}`: {e}", dir.display())))?;
    // Written beside it and renamed, so another session (or thread) reading the folder never sees
    // half a file.
    let n = TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dir.join(format!("{}.{}-{n}.tmp", sfx::file_name(sound), std::process::id()));
    std::fs::write(&tmp, &bytes).map_err(|e| bad(c, format!("can't write `{}`: {e}", tmp.display())))?;
    if let Err(e) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        // Another session won the race with the same bytes.
        if !std::fs::metadata(&path).is_ok_and(|m| m.len() == want) {
            return Err(bad(c, format!("can't write `{}`: {e}", path.display())));
        }
    }
    Ok(path)
}

/// `library.sounds {}` → `{folder, sounds: [{id, name, note, seconds, background, path}], stickers: [{id, name, emoji?}]}`.
fn list(s: &mut Session, _p: &Value) -> Result<Value> {
    const C: &str = "library.sounds";
    let dir = sounds_dir(s);
    let mut sounds = vec![];
    for sound in &sfx::SOUNDS {
        let path = ensure_sound(&dir, sound, C)?;
        sounds.push(json!({"id": sound.id, "name": sound.name, "note": sound.note, "seconds": sound.seconds, "background": sound.ambient, "path": path.to_string_lossy()}));
    }
    let mut stickers_: Vec<Value> = stickers::stickers().iter().map(|k| json!({"id": k.id, "name": k.name})).collect();
    stickers_.extend(stickers::EMOJI.iter().map(|(id, name, e)| json!({"id": id, "name": name, "emoji": e})));
    Ok(json!({"folder": dir.to_string_lossy(), "sounds": sounds, "stickers": stickers_}))
}

/// The first track of a kind (`audio`), from `from` up, with no clip over `[t, t + dur)` that is
/// neither locked nor off (a muted audio track, a hidden video track) and, for video, no caption
/// track; `None` when every track up to the last one is taken (a busy given
/// track, a muted one and the last one were used, overwriting the sound there or playing unheard).
pub(crate) fn free_lane(comp: &Comp, lay: &edit_sequence::Layout, audio: bool, t: Tick, dur: Tick, from: u16) -> Option<u16> {
    let edit = comp.edit.clone().unwrap_or_default();
    let kind = if audio { BarKind::Audio } else { BarKind::Video };
    let closed = |lane: u16| edit.tracks(audio).get(lane as usize).is_some_and(|tr| tr.locked || tr.off || (!audio && tr.captions.is_some()));
    let busy =
        |lane: u16| lay.bars.iter().any(|b| b.kind == kind && b.lane == lane && comp.layer(b.layer).is_some_and(|l| l.in_point < t + dur && l.out_point > t));
    (from.min(64)..=64).find(|l| !closed(*l) && !busy(*l))
}

/// `library.addSound {comp?, id, time? (s), lane?, duration? (s; a background sound)}`: the sound's footage joins the project (once)
/// and goes on an audio track at `time` (default the playhead): the first track from `lane`
/// (default A1) that is free for its length and neither locked nor muted, as an overwrite there
/// (so it never pushes the clips after it, and has nothing to overwrite).
fn add_sound(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "library.addSound";
    let cid = seq_id(s, p, C)?;
    let id = str_p(p, "id").ok_or_else(|| bad(C, "missing `id`"))?;
    let sound = sfx::find(id).ok_or_else(|| bad(C, format!("sound: {}", sfx::SOUNDS.iter().map(|x| x.id).collect::<Vec<_>>().join(" | "))))?;
    let length = match f_p(p, "duration") {
        None => None,
        Some(_) if !sound.ambient => return Err(bad(C, "`duration` is for the background sounds: rain | wind | room | street")),
        Some(d) if d > 0.0 && d <= sfx::LONGEST => Some(d),
        Some(_) => return Err(bad(C, format!("duration: seconds, more than 0, at most {}", sfx::LONGEST))),
    };
    let dir = sounds_dir(s);
    // Longer than the sound: the sound over and over, in a file of its own.
    let path = match length.filter(|d| *d > sound.seconds) {
        Some(d) => write_sound(&dir, sound, sfx::wav_for(sound, d), C)?,
        None => ensure_sound(&dir, sound, C)?,
    };
    let path = path.to_string_lossy().to_string();
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let t = fr.snap_nearest(tick_p(p, "time").unwrap_or_else(|| s.time_of(cid))).max(Tick::ZERO);
    // The clip's length as `clip.add` makes it (whole frames), when that rounds up.
    let dur = Tick::from_seconds_f64(length.unwrap_or(sound.seconds));
    let dur = fr.snap_nearest(dur).max(dur);
    let from = p.get("lane").and_then(Value::as_u64).map_or(0, |l| l.min(64) as u16);
    let lane = free_lane(comp, &edit_sequence::layout(&s.project, comp), true, t, dur, from).ok_or_else(|| bad(C, "no audio track is free there"))?;
    let snap = s.project.clone();
    let history = s.history.clone();
    let run = |s: &mut Session| -> Result<Value> {
        let known = s.project.items.values().find(|i| matches!(&i.kind, ItemKind::Footage(f) if f.path == path)).map(|i| i.id);
        let item = match known {
            Some(i) => i,
            None => {
                let r = s.execute("file.import", json!({"paths": [path]}))?;
                let err = r.get("errors").and_then(|e| e.get(0)).and_then(Value::as_str).unwrap_or("the sound didn't import").to_string();
                ItemId(r.get("items").and_then(|a| a.get(0)).and_then(Value::as_u64).ok_or_else(|| bad(C, err))?)
            }
        };
        let mut q = json!({"comp": cid.0, "item": item.0, "time": t.seconds(), "mode": "overwrite", "lane": lane});
        if let Some(d) = length {
            q["in"] = json!(0.0);
            q["out"] = json!(d);
        }
        let r = s.execute("clip.add", q)?;
        Ok(json!({"layer": r["layer"].clone(), "item": item.0, "lane": lane, "path": path}))
    };
    let r = run(s);
    fold(s, "Add Sound Effect", &snap, history, r)
}

/// The easy-eased key at `t` seconds; `dims` eases (3 for a scale, else 1).
fn key(t: f64, v: KV, dims: usize) -> Keyframe {
    let mut k = Keyframe::new(Tick::from_seconds_f64(t), v);
    k.in_interp = Interp::Bezier;
    k.out_interp = Interp::Bezier;
    k.in_ease = vec![effectcraft_keyframe::Ease::EASY; dims];
    k.out_ease = vec![effectcraft_keyframe::Ease::EASY; dims];
    k
}

/// The shape group of a vector sticker (its Contents: the shapes, Trim Paths when it draws on, the
/// strokes above the fills), keyed for its length.
fn sticker_group(ids: &mut Ids, st: &Sticker) -> effectcraft_project::PropGroup {
    let mut items = vec![];
    for part in &st.parts {
        items.push(match &part.shape {
            Shape::Ellipse { size } => build::shape_ellipse(ids, *size, [0.0, 0.0]),
            Shape::Star { points, outer, inner } => build::shape_star(ids, true, *points, [0.0, 0.0], *outer, *inner),
            Shape::Path(path) => build::shape_path(ids, path.clone()),
        });
        if let Some(draw) = st.draw_on {
            let mut trim = build::shape_trim(ids, 0.0, 100.0, 0.0);
            if let Some(end) = trim.get_mut("end") {
                end.keys = vec![key(0.0, KV::Scalar(0.0), 1), key(draw, KV::Scalar(100.0), 1)];
            }
            items.push(trim);
        }
        if let Some((colour, width)) = part.stroke {
            let mut stroke = build::shape_stroke(ids, colour, width);
            for (name, round) in [("cap", 1), ("join", 1)] {
                if let Some(pr) = stroke.get_mut(name) {
                    pr.value = KV::Enum(round);
                }
            }
            items.push(stroke);
        }
        if let Some(colour) = part.fill {
            items.push(build::shape_fill(ids, colour));
        }
    }
    build::shape_group(ids, st.name, items)
}

/// The animation every sticker has: the pop in, the fade out, and the nudge / spin of the ones
/// that have them. `k` is the sequence's height over 1080 for a vector sticker (the designs are
/// drawn at 1080), 1 for an emoji (its text size is already the sequence's).
fn animate(l: &mut Layer, secs: f64, k: f64, nudge: f64, spin: f64) {
    let scale = |v: f64| KV::Vec3([v * k, v * k, 100.0]);
    if let Some(pr) = l.props.prop_mut("transform/scale") {
        pr.keys = stickers::pop_keys(secs).iter().map(|(t, v)| key(*t, scale(*v), 3)).collect();
    }
    if let Some(pr) = l.props.prop_mut("transform/opacity") {
        pr.keys = stickers::fade_keys(secs).iter().map(|(t, v)| key(*t, KV::Scalar(*v), 1)).collect();
    }
    if nudge != 0.0
        && let Some(pr) = l.props.prop_mut("transform/position")
        && let KV::Vec3([x, y, z]) = pr.value
    {
        let d = nudge * k;
        pr.keys =
            [0.0, 0.25, 0.5, 0.75, 1.0].iter().enumerate().map(|(i, f)| key(secs * f, KV::Vec3([x + if i % 2 == 1 { d } else { 0.0 }, y, z]), 1)).collect();
    }
    if spin != 0.0
        && let Some(pr) = l.props.prop_mut("transform/rotation")
    {
        pr.keys = vec![key(0.0, KV::Scalar(0.0), 1), key(secs, KV::Scalar(spin), 1)];
    }
}

/// `library.addSticker {comp?, id, time? (s), duration? (s), lane?}`: a vector sticker (arrow,
/// circle, star-burst, speech-bubble, underline) or an emoji sticker (fire, star, thumbs-up, laugh,
/// party, hundred) as a clip at `time` (default the playhead) on the first video track from `lane`
/// (default above the clips there) that is free for its length, popping in and fading out, one
/// undo step. It never cuts or pushes another clip (a vector sticker went
/// through `clip.addLayer`'s placement, which overwrote a clip starting inside its length, or with
/// ripple on pushed the clips after it).
fn add_sticker(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "library.addSticker";
    let cid = seq_id(s, p, C)?;
    let id = str_p(p, "id").ok_or_else(|| bad(C, "missing `id`"))?;
    let vector = stickers::find(id);
    let emoji = stickers::emoji(id);
    if vector.is_none() && emoji.is_none() {
        let names: Vec<&str> = stickers::stickers().iter().map(|k| k.id).chain(stickers::EMOJI.iter().map(|e| e.0)).collect();
        return Err(bad(C, format!("sticker: {}", names.join(" | "))));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let k = f64::from(comp.height.max(1)) / 1080.0;
    let secs = f_p(p, "duration").filter(|d| d.is_finite() && *d > 0.0).unwrap_or_else(|| vector.as_ref().map_or(2.0, |v| v.seconds));
    let t = fr.snap_nearest(tick_p(p, "time").unwrap_or_else(|| s.time_of(cid))).max(Tick::ZERO);
    let dur = fr.snap_nearest(Tick::from_seconds_f64(secs)).max(fr.frame_duration());
    let lay = edit_sequence::layout(&s.project, comp);
    // From the given track, else the one above the clips under `t` (as Add Title).
    let from = match p.get("lane").and_then(Value::as_u64) {
        Some(l) => l.min(64) as u16,
        None => lay
            .bars
            .iter()
            .filter(|b| b.kind == BarKind::Video && comp.layer(b.layer).is_some_and(|l| l.in_point <= t && l.out_point > t))
            .map(|b| b.lane.saturating_add(1))
            .max()
            .unwrap_or(0),
    };
    let lane = free_lane(comp, &lay, false, t, dur, from).ok_or_else(|| bad(C, "no video track is free there"))?;
    let tracks0 = comp.edit.as_ref().map_or((0, 0), |e| (e.video_tracks.len(), e.audio_tracks.len()));
    let (nudge, spin) = vector.as_ref().map_or((0.0, 0.0), |v| (v.nudge, v.spin));
    let snap = s.project.clone();
    let history = s.history.clone();
    let run = |s: &mut Session| -> Result<LayerId> {
        let (made, group) = match (&vector, emoji) {
            // A shape layer placed here, as Add Title places its text layer: on the free track,
            // with nothing to overwrite and nothing pushed whatever the ripple mode.
            (Some(v), _) => (s.execute("layer.newShape", json!({"comp": cid.0, "kind": "none", "name": v.name}))?, Some(v)),
            (None, Some(e)) => {
                // The text size follows the sequence's height, so the scale below doesn't.
                let q = json!({"comp": cid.0, "text": e, "time": t.seconds(), "duration": dur.seconds(), "lane": lane, "size": (220.0 * k).round(), "strokeWidth": 0});
                (s.execute("clip.addTitle", q)?, None)
            }
            (None, None) => return Err(bad(C, "no such sticker")),
        };
        let lid = made["layer"].as_u64().map(LayerId).ok_or_else(|| bad(C, "no layer made"))?;
        s.edit("Add Sticker", None, |proj, st| {
            with_seq_keep_length(proj, cid, true, |_, c, next| {
                let i = c.layers.iter().position(|l| l.id == lid).ok_or_else(|| bad(C, "no sticker layer"))?;
                let mut l = c.layers.remove(i);
                let scale = match group {
                    Some(sticker) => {
                        let g = sticker_group(&mut Ids(next), sticker);
                        let contents = l.props.sub_mut("contents").ok_or_else(|| bad(C, "the sticker layer has no contents"))?;
                        contents.children.clear();
                        contents.children.push(g.into());
                        l.start_time = t;
                        l.in_point = t;
                        l.out_point = t + dur;
                        l.clip = Some(ClipMeta { video: Some(lane), ..ClipMeta::default() });
                        if c.duration < l.out_point {
                            if c.work_area.1 >= c.duration {
                                c.work_area.1 = l.out_point;
                            }
                            c.duration = l.out_point;
                        }
                        k
                    }
                    None => 1.0,
                };
                animate(&mut l, dur.seconds(), scale, nudge, spin);
                c.layers.insert(0, l);
                edit_sequence::drop_new_empty_tracks(c, tracks0.0, tracks0.1);
                st.selected_layers = vec![lid];
                Ok(())
            })
        })?;
        Ok(lid)
    };
    let r = run(s);
    let lid = fold(s, "Add Sticker", &snap, history, r)?;
    Ok(json!({"layer": lid.0}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        crate::query!("library.sounds", "Library Contents", "{}", list),
        cmd!(
            "library.addSound",
            "Add Sound Effect",
            [],
            None,
            "{comp?, id: whoosh|swoosh|pop|ding|riser|record-scratch|click|boom|rain|wind|room|street, time? (s), lane? (audio track), duration? (s, at most 600: how long a background sound (rain, wind, room, street) lasts; it repeats without a seam; default once, 16-24 s)}",
            has_sequence,
            add_sound
        ),
        cmd!(
            "library.addSticker",
            "Add Sticker",
            [],
            None,
            "{comp?, id: arrow|circle|star-burst|speech-bubble|underline|fire|star|thumbs-up|laugh|party|hundred, time? (s), duration? (s), lane?}",
            has_sequence,
            add_sticker
        ),
    ]
}
