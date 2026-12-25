//! Precomp clips' waveforms.
//!
//! The inner comp's sound is mixed down on a background thread (the render's comp mix, one
//! second at a time) into the same [`Summary`] footage waveforms use, and cached by comp and a
//! hash of its audio-relevant layers (sources, timing, Audio switches, Audio Levels, Time Remap,
//! effects), so a picture-only edit inside it doesn't mix again. The summary is the inner mix
//! (the inner layers' levels are in it); `waveform::draw` applies the outer clip's own Audio
//! Levels once, so nothing here applies levels again.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use effectcraft_engine::project::{Comp, ItemId, ItemKind, LayerSource, Project};
use effectcraft_engine::render::FootageSource;
use effectcraft_engine::time::Tick;

use super::stale_memo::ArcKey;
use super::waveform::{BINS_PER_SEC, Summary};
use crate::EffectcraftApp;

const MAX_DEPTH: usize = 16;

/// What a footage source's sound is (its file, length and whether it has
/// sound or is missing. Replace Footage keeps the item id, so the id alone kept the old waveform.
fn footage_sig(project: &Project, item: ItemId) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    if let Some(ItemKind::Footage(f)) = project.item(item).map(|i| &i.kind) {
        (&f.path, f.duration.0, f.has_audio, f.missing, f.loop_count).hash(&mut h);
    }
    h.finish()
}

fn hash_comp(h: &mut impl Hasher, project: &Project, cid: ItemId, depth: usize) {
    let Some(c) = project.comp(cid).filter(|_| depth < MAX_DEPTH) else { return };
    cid.0.hash(h);
    c.duration.0.hash(h);
    for l in &c.layers {
        l.id.0.hash(h);
        format!("{:?}", l.source).hash(h);
        (l.start_time.0, l.in_point.0, l.out_point.0).hash(h);
        l.stretch.to_bits().hash(h);
        (l.switches.audio, l.switches.solo).hash(h);
        for g in ["audio", "timeRemap", "effects"] {
            if let Some(n) = l.props.children.iter().find(|n| n.match_id() == g) {
                serde_json::to_string(n).unwrap_or_default().hash(h);
            }
        }
        if let Some(b) = &l.audio_bus {
            serde_json::to_string(b).unwrap_or_default().hash(h);
        }
        match l.source {
            LayerSource::Comp { item } => hash_comp(h, project, item, depth + 1),
            LayerSource::Footage { item } => footage_sig(project, item).hash(h),
            _ => {}
        }
    }
}

/// One part of a comp tree's signature (a comp version by identity (an `ArcKey`,
/// not its address, which a later comp could reuse once the old one is freed) or a footage
/// source's [`footage_sig`].
#[derive(Clone, PartialEq)]
pub enum SigPart {
    Comp(ArcKey<Comp>),
    Footage(u64),
}

/// Which comp versions `comp`'s tree is made of (its `Arc`s, nested comps included): while it is
/// the same, so is [`audio_hash`] (an edit makes a new `Arc`), so the hash isn't redone each frame.
/// Footage sources add their [`footage_sig`] (footage items aren't `Arc`s).
pub fn tree_sig(project: &Project, cid: ItemId, depth: usize, out: &mut Vec<SigPart>) {
    let Some(c) = project.comp_arc(cid).filter(|_| depth < MAX_DEPTH) else { return };
    out.push(SigPart::Comp(ArcKey::of(&c)));
    for l in &c.layers {
        match l.source {
            LayerSource::Comp { item } => tree_sig(project, item, depth + 1, out),
            LayerSource::Footage { item } => out.push(SigPart::Footage(footage_sig(project, item))),
            _ => {}
        }
    }
}

/// A hash of what `comp`'s sound depends on (nested comps included); `None` without the comp.
pub fn audio_hash(project: &Project, comp: ItemId) -> Option<u64> {
    project.comp(comp)?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    hash_comp(&mut h, project, comp, 0);
    Some(h.finish())
}

/// The peak summary of `comp`'s mix over its duration, `bins_per_sec` entries per second.
pub fn build(project: &Project, footage: &dyn FootageSource, comp: ItemId, bins_per_sec: u32) -> Summary {
    let bins_per_sec = bins_per_sec.max(1);
    let bin = 20usize;
    let rate = bin as u32 * bins_per_sec;
    let dur = project.comp(comp).map(|c| c.duration).unwrap_or(Tick::ZERO);
    let total = (dur.seconds() * rate as f64).ceil().max(0.0) as usize;
    let mut peaks = Vec::with_capacity(total / bin + 1);
    let chunk = rate as usize;
    let mut at = 0usize;
    while at < total {
        let n = chunk.min(total - at);
        let start = Tick::from_seconds_f64(at as f64 / rate as f64);
        let samples = effectcraft_engine::render::audio::mix_comp(project, footage, None, comp, start, n, rate);
        peaks.extend(effectcraft_engine::render::audio::peak_summary(&samples, bin));
        at += n;
    }
    Summary { bins_per_sec, peaks }
}

/// Per comp: the last summary made (with the audio hash it was mixed for) and whether a mixdown
/// is running (one at a time per comp; a newer hash is mixed when it ends).
#[derive(Default)]
struct Entry {
    done: Option<(u64, Arc<Summary>)>,
    busy: bool,
    /// The tree signature the last hash was taken of, and that hash.
    sig: Option<(Vec<SigPart>, u64)>,
}

type Map = Arc<Mutex<HashMap<u64, Entry>>>;

fn map(ctx: &egui::Context) -> Map {
    let id = egui::Id::unique("comp-waveforms");
    ctx.data_mut(|d| d.get_temp_mut_or_default::<Map>(id).clone())
}

/// The waveform summary of precomp `comp`, mixed on first request and again when its audio hash
/// changes (the last one is shown meanwhile).
pub fn comp_summary(app: &EffectcraftApp, ctx: &egui::Context, comp: ItemId) -> Option<Arc<Summary>> {
    let project = &app.session.project;
    if !effectcraft_engine::render::audio::comp_has_audio(project, comp) {
        return None;
    }
    let m = map(ctx);
    let mut g = m.lock().ok()?;
    let e = g.entry(comp.0).or_default();
    let mut sig = vec![];
    tree_sig(project, comp, 0, &mut sig);
    let hash = match &e.sig {
        Some((s, h)) if *s == sig => *h,
        _ => {
            let h = audio_hash(project, comp)?;
            e.sig = Some((sig, h));
            h
        }
    };
    let last = e.done.as_ref().map(|(_, s)| s.clone());
    if e.done.as_ref().is_some_and(|(h, _)| *h == hash) || e.busy {
        return last;
    }
    e.busy = true;
    drop(g);
    let (project, footage, ctx, m2) = (project.clone(), app.session.footage.clone(), ctx.clone(), m.clone());
    let spawned = std::thread::Builder::new().name("ec-comp-waveform".into()).spawn(move || {
        let s = build(&project, footage.as_ref(), comp, BINS_PER_SEC);
        if let Ok(mut g) = m2.lock() {
            let e = g.entry(comp.0).or_default();
            e.done = Some((hash, Arc::new(s)));
            e.busy = false;
        }
        ctx.request_repaint();
    });
    if spawned.is_err()
        && let Ok(mut g) = m.lock()
    {
        g.entry(comp.0).or_default().busy = false;
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::Session;
    use serde_json::json;

    /// A sequence-less comp "Main" with precomp "Inner" (a 2 s solid with a Tone) as its layer.
    fn setup() -> (Session, ItemId, ItemId) {
        let mut s = Session::default();
        s.execute("comp.new", json!({"name": "Inner", "width": 8, "height": 8, "frameRate": 30, "duration": 2})).unwrap();
        let inner = s.active_comp_id().unwrap();
        s.execute("layer.newSolid", json!({"color": "#808080"})).unwrap();
        s.execute("effect.apply", json!({"effect": "ec.audio.tone"})).unwrap();
        s.execute("comp.new", json!({"name": "Main", "width": 8, "height": 8, "frameRate": 30, "duration": 2})).unwrap();
        let main = s.active_comp_id().unwrap();
        s.execute("layer.addItem", json!({"item": inner.0})).unwrap();
        (s, main, inner)
    }

    fn loudest(s: &Summary) -> f32 {
        s.peaks.iter().map(|p| p[1].max(-p[0])).fold(0.0, f32::max)
    }

    #[test]
    fn a_precomp_with_a_tone_gets_a_waveform_and_muting_it_flattens_it() {
        let (mut s, main, inner) = setup();
        let a = build(&s.project, s.footage.as_ref(), inner, BINS_PER_SEC);
        assert_eq!(a.peaks.len(), 2 * BINS_PER_SEC as usize);
        assert!(loudest(&a) > 0.05, "the tone: {}", loudest(&a));
        let h0 = audio_hash(&s.project, inner).unwrap();
        // A picture-only change inside keeps the hash.
        let lid = s.project.comp(inner).unwrap().layers[0].id;
        s.edit("move", None, |p, _| {
            if let Some(pr) = p.comp_mut(inner).and_then(|c| c.layer_mut(lid)).and_then(|l| l.props.prop_mut("transform/position")) {
                pr.value = effectcraft_engine::project::Value::Vec3([1.0, 2.0, 0.0]);
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(audio_hash(&s.project, inner), Some(h0));
        s.edit("mute", None, |p, _| {
            if let Some(l) = p.comp_mut(inner).and_then(|c| c.layer_mut(lid)) {
                l.switches.audio = false;
            }
            Ok(())
        })
        .unwrap();
        assert_ne!(audio_hash(&s.project, inner), Some(h0), "muting changes the hash");
        let b = build(&s.project, s.footage.as_ref(), inner, BINS_PER_SEC);
        assert!(loudest(&b) < 1e-6, "flat: {}", loudest(&b));
        let _ = main;
    }

    /// The summary is the inner mix only: the outer clip's Audio Levels don't change it (the
    /// timeline's `draw` applies them once), so −6 dB on the outer layer draws half the height.
    #[test]
    fn the_outer_levels_apply_once() {
        let (mut s, main, inner) = setup();
        let a = build(&s.project, s.footage.as_ref(), inner, BINS_PER_SEC);
        let outer = s.project.comp(main).unwrap().layers[0].clone();
        s.edit("levels", None, |p, _| {
            if let Some(pr) = p.comp_mut(main).and_then(|c| c.layer_mut(outer.id)).and_then(|l| l.props.prop_mut("audio/levels")) {
                pr.value = effectcraft_engine::project::Value::Vec2([-6.0206, -6.0206]);
            }
            Ok(())
        })
        .unwrap();
        let quiet = s.project.comp(main).unwrap().layers[0].clone();
        let b = build(&s.project, s.footage.as_ref(), inner, BINS_PER_SEC);
        assert_eq!(a.peaks, b.peaks, "the summary doesn't see the outer levels");
        let height = |layer: &effectcraft_engine::project::Layer| {
            let ctx = egui::Context::default();
            let tm = super::super::timeline_core::TMap { x0: 0.0, start: 0.0, pps: 100.0 };
            let clip = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(200.0, 80.0));
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                let p = egui::Painter::new(ui.ctx().clone(), egui::LayerId::background(), clip);
                super::super::waveform::draw(&p, clip, &tm, layer, &a, egui::Color32::WHITE);
            });
            out.textures_delta.clear();
            let mut tallest = 0.0f32;
            for c in out.shapes {
                if let egui::Shape::LineSegment { points, .. } = c.shape
                    && points[0].x == points[1].x
                {
                    tallest = tallest.max((points[1].y - points[0].y).abs());
                }
            }
            tallest
        };
        let (full, half) = (height(&outer), height(&quiet));
        assert!(full > 4.0, "{full}");
        assert!((half / full - 0.5).abs() < 0.1, "{half} vs {full}");
    }
}
