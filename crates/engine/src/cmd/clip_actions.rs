//! Hollistic: the clip menu's one-click actions.
//!
//! - `clip.removeBackground {layers?, kind, color?}`: one undo step ("Remove Background").
//!   - `green` / `blue` / `pick` / `color`: Screen Color Key (`ec.keying.keylight`, which always
//!     despills fully) keyed on the screen colour. `pick` samples the clip's dominant colour along
//!     its edges at the playhead ([`edge_colour`]); `green` / `blue` take that colour when it is a
//!     green (blue) one, else a usual chroma-key green (blue); `color` is the one given.
//!   - `black` / `white`: blending mode Screen / Multiply (a clip shot on black or white).
//!   - `unmult`: the Unmult effect (`ec.key.unmult`: black becomes see-through).
//!   - `subject` / `people` (real life), `character` / `characters` (animation): the main one, or
//!     each as an object of its own, found on the playhead's frame and carried through the clip
//!     (`cutout.auto {kind, background, propagate}`).
//!   - `hand`: the Remove Background tool on the clip (the interface picks the tool).
//!
//!   Every menu that offers them shows the same rows ([`CUT_OUT`]).
//! - `clip.removeObject {layer?}`: Content-Aware Fill on the clip's masks. Without a mask it says
//!   to draw one; masks that all add are turned into subtracting ones (the area to fill), then the
//!   Content-Aware Fill panel opens on the clip with the work area as its range.
//! - Smooth Motion ([`SMOOTH`]): frame blending in plain words (Off / Blend / Optical flow / AI);
//!   `clip.speedDuration {smooth}` sets it. It is only ever the user's pick: slowing a clip never
//!   turns it on by itself.

use effectcraft_project::{FrameBlend, GroupKind, ItemId, LayerId, MaskMode, Node};
use effectcraft_raster::Image;
use serde_json::{Value, json};

use super::{CommandSpec, app_more::grouped, bad, f_p, has_comp, layers_p, str_p};
use crate::{EngineError, Result, Session, cmd};

/// The Screen Color Key effect.
pub const KEYER: &str = "ec.keying.keylight";
/// The Unmult effect.
pub const UNMULT: &str = "ec.key.unmult";

/// One row of the Cut Out menu.
pub struct CutOut {
    pub label: &'static str,
    /// `clip.removeBackground`'s `kind`.
    pub kind: &'static str,
    pub tip: &'static str,
}

/// The Cut Out menu, the same in the clip's right-click menu, the AI menu and the Remove
/// Background tool's options bar: groups with a separator between them, real life and animation
/// first.
pub const CUT_OUT: &[&[CutOut]] = &[
    &[
        CutOut {
            label: "Real Life: Remove Background",
            kind: "subject",
            tip: "For filmed video. Keeps the main person and removes everything else, through the whole clip (AI)",
        },
        CutOut {
            label: "Real Life: Isolate Each Person",
            kind: "people",
            tip: "For filmed video. Selects everyone in the shot, each as a separate cutout you can show, hide or fix on its own (AI)",
        },
    ],
    &[
        CutOut {
            label: "Animation: Remove Background",
            kind: "character",
            tip: "For cartoons and drawn video. Keeps the main character and removes everything else, through the whole clip (AI)",
        },
        CutOut {
            label: "Animation: Isolate Each Character",
            kind: "characters",
            tip: "For cartoons and drawn video. Selects every character in the shot, each as a separate cutout you can show, hide or fix on its own (AI)",
        },
    ],
    &[
        CutOut { label: "Green Screen", kind: "green", tip: "Key out a green screen" },
        CutOut { label: "Blue Screen", kind: "blue", tip: "Key out a blue screen" },
        CutOut { label: "Pick Screen Colour", kind: "pick", tip: "Key out the colour around the clip's edges at the playhead" },
    ],
    &[
        CutOut { label: "Black Background", kind: "black", tip: "Show only what is brighter than black (blend mode Screen)" },
        CutOut { label: "White Background", kind: "white", tip: "Show only what is darker than white (blend mode Multiply)" },
        CutOut { label: "Remove Black", kind: "unmult", tip: "Make black see-through, keeping bright parts (Unmult)" },
    ],
    &[CutOut { label: "Click or Paint It Yourself", kind: "hand", tip: "Click, box or paint what to keep, with the Remove Background tool" }],
];

/// `cutout.auto`'s kind for a `clip.removeBackground` kind the AI does (`None`: the others).
pub fn ai_kind(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "subject" => "mainSubject",
        "people" => "allPeople",
        "character" => "mainCharacter",
        "characters" => "allCharacters",
        _ => return None,
    })
}

/// What `clip.removeObject` says about a clip without a mask.
pub const NO_MASK: &str = "Draw a mask around the object with the Shape or Pen tool first";

/// The screen colour `green` uses when the clip's edges aren't green.
pub const GREEN: [f32; 3] = [0.15, 0.7, 0.25];
/// The screen colour `blue` uses when the clip's edges aren't blue.
pub const BLUE: [f32; 3] = [0.1, 0.25, 0.8];

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "clip.removeBackground",
            "Remove Background",
            [],
            None,
            "{comp?, layers? (default the selection), kind: subject|people (filmed video: the main person, or each person) | character|characters (animation: the main character, or each one) | green|blue|pick|color|black|white|unmult | hand (the Remove Background tool, to click or paint it), color?: [r, g, b] (0-1, kind color), time? (comp s; pick: the frame sampled, default the playhead)}: one undo step; the effect kinds return the new effects (Effect Controls shows them)",
            has_comp,
            remove_background
        ),
        cmd!(
            "clip.removeObject",
            "Remove Object",
            [],
            None,
            "{comp?, layer? (default the first selected)}: Content-Aware Fill on the clip's masks: refused without a mask; masks that only add become subtracting ones; opens the Content-Aware Fill panel on the clip, over the work area",
            has_comp,
            remove_object
        ),
    ]
}

fn remove_background(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "clip.removeBackground";
    let kind = str_p(p, "kind")
        .ok_or_else(|| bad(c, "`kind` is subject, people, character, characters, green, blue, pick, color, black, white, unmult or hand"))?
        .to_string();
    let (cid, ids) = layers_p(s, p)?;
    if ids.is_empty() {
        return Err(bad(c, "select a clip first"));
    }
    if kind == "hand" {
        // The interface picks the tool; here the clip is only made ready for it.
        s.execute("layer.select", json!({"layers": ids_json(&ids)}))?;
        return Ok(json!({"kind": kind, "tool": "autoCutout"}));
    }
    if let Some(pick) = ai_kind(&kind) {
        let first = ids.first().copied().ok_or_else(|| bad(c, "select a clip first"))?;
        let mut q = json!({"comp": cid.0, "layer": first.0, "kind": pick, "background": true, "propagate": true});
        if let Some(t) = f_p(p, "time") {
            q["time"] = json!(t);
        }
        return s.execute("cutout.auto", q);
    }
    match kind.as_str() {
        "black" | "white" => {
            let mode = if kind == "black" { "Screen" } else { "Multiply" };
            grouped(s, "Remove Background", |s| s.execute("layer.setBlendMode", json!({"comp": cid.0, "layers": ids_json(&ids), "mode": mode})))?;
            Ok(json!({"kind": kind, "blendMode": mode}))
        }
        "unmult" => {
            let r = grouped(s, "Remove Background", |s| s.execute("effect.apply", json!({"comp": cid.0, "layers": ids_json(&ids), "effect": UNMULT})))?;
            Ok(json!({"kind": kind, "effects": r.get("effects").cloned().unwrap_or(Value::Null)}))
        }
        "green" | "blue" | "pick" | "color" => {
            let given = match kind.as_str() {
                "color" => Some(color_p(p).ok_or_else(|| bad(c, "kind color needs `color`: [r, g, b] from 0 to 1"))?),
                _ => None,
            };
            let mut colours = vec![];
            let r = grouped(s, "Remove Background", |s| {
                let r = s.execute("effect.apply", json!({"comp": cid.0, "layers": ids_json(&ids), "effect": KEYER}))?;
                let uids: Vec<u64> = r.get("effects").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
                for (lid, uid) in ids.iter().zip(&uids) {
                    let colour = match given {
                        Some(g) => g,
                        None => {
                            let seen = sample_edges(s, p, cid, *lid, *uid);
                            match kind.as_str() {
                                "green" => seen.filter(|c| hue_in(*c, 75.0, 165.0)).unwrap_or(GREEN),
                                "blue" => seen.filter(|c| hue_in(*c, 190.0, 260.0)).unwrap_or(BLUE),
                                _ => seen.ok_or_else(|| bad(c, "no clear screen colour along the clip's edges: try Green screen or Blue screen"))?,
                            }
                        }
                    };
                    let v: Vec<f64> = colour.iter().map(|x| f64::from(x.clamp(0.0, 1.0))).chain([1.0]).collect();
                    let prop = screen_prop(s, cid, *lid, *uid)?;
                    s.execute("prop.set", json!({"comp": cid.0, "layer": lid.0, "prop": prop, "value": v}))?;
                    colours.push(json!(v));
                }
                Ok(r)
            })?;
            Ok(json!({"kind": kind, "effects": r.get("effects").cloned().unwrap_or(Value::Null), "colors": colours}))
        }
        k => Err(bad(c, format!("`kind` is subject, people, character, characters, green, blue, pick, color, black, white, unmult or hand, not “{k}”"))),
    }
}

/// Smooth Motion's choices: (the clip menu's and dialogs' word, the `smooth` parameter, the frame
/// blending it sets, that blending's `layer.frameBlending` mode).
pub const SMOOTH: [(&str, &str, FrameBlend, &str); 4] = [
    ("Off", "off", FrameBlend::Off, "off"),
    ("Blend", "blend", FrameBlend::FrameMix, "frameMix"),
    ("Optical Flow", "flow", FrameBlend::PixelMotion, "pixelMotion"),
    ("AI", "ai", FrameBlend::Ai, "ai"),
];

/// The frame blending of a `smooth` parameter (`off`, `blend`, `flow`, `ai`).
pub fn smooth_mode(name: &str) -> Option<FrameBlend> {
    SMOOTH.iter().find(|s| s.1 == name).map(|s| s.2)
}

fn ids_json(ids: &[LayerId]) -> Value {
    json!(ids.iter().map(|l| l.0).collect::<Vec<_>>())
}

fn color_p(p: &Value) -> Option<[f32; 3]> {
    let a = p.get("color")?.as_array()?;
    let mut out = [0.0f32; 3];
    for (o, v) in out.iter_mut().zip(a.iter()) {
        *o = v.as_f64().filter(|x| x.is_finite())?.clamp(0.0, 1.0) as f32;
    }
    (a.len() >= 3).then_some(out)
}

/// The uid of the Screen Colour parameter of the keyer `uid` on layer `lid`.
fn screen_prop(s: &Session, cid: ItemId, lid: LayerId, uid: u64) -> Result<u64> {
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let layer = comp.layer(lid).ok_or(EngineError::NoComp)?;
    let g = layer.effects().and_then(|fx| fx.groups().find(|g| g.uid == uid)).ok_or_else(|| bad("clip.removeBackground", "the key effect is gone"))?;
    g.prop("screenColour").map(|pr| pr.uid).ok_or_else(|| bad("clip.removeBackground", "the key effect has no screen colour"))
}

/// The dominant colour along the edges of what the keyer `uid` of layer `lid` takes in (the
/// clip's own pixels, before the key), at `time` (default the playhead, kept inside the clip).
fn sample_edges(s: &Session, p: &Value, cid: ItemId, lid: LayerId, uid: u64) -> Option<[f32; 3]> {
    let comp = s.project.comp(cid)?;
    let layer = comp.layer(lid)?;
    let index = layer.effects()?.groups().position(|g| g.uid == uid)?;
    let last = layer.out_point - comp.frame_rate.frame_duration();
    let t = f_p(p, "time").filter(|t| t.is_finite()).map(effectcraft_time::Tick::from_seconds_f64).unwrap_or_else(|| s.time_of(cid));
    let t = t.clamp(layer.in_point, last.max(layer.in_point));
    let ctx = effectcraft_render::EvalCtx {
        project: &s.project,
        comp_id: cid,
        comp,
        time: t,
        expr: s.expr.as_deref(),
        footage: None,
        property_overrides: &[],
        media_overrides: &[],
        reads: None,
    };
    let mut r = effectcraft_render::Renderer::new(&s.project, &*s.footage, effectcraft_render::RenderOpts::default());
    r.expr = s.expr.as_deref();
    r.cache = Some(&s.layer_cache);
    let buf = effectcraft_render::ai::locally(|| r.layer_input(&ctx, layer, index))?;
    edge_colour(&buf.img)
}

/// Hue (degrees), saturation and value of a straight colour.
fn hsv(c: [f32; 3]) -> (f32, f32, f32) {
    let max = c[0].max(c[1]).max(c[2]);
    let min = c[0].min(c[1]).min(c[2]);
    let d = max - min;
    let s = if max > 1e-6 { d / max } else { 0.0 };
    let h = if d <= 1e-6 {
        0.0
    } else if max == c[0] {
        60.0 * ((c[1] - c[2]) / d).rem_euclid(6.0)
    } else if max == c[1] {
        60.0 * ((c[2] - c[0]) / d + 2.0)
    } else {
        60.0 * ((c[0] - c[1]) / d + 4.0)
    };
    (h, s, max)
}

/// Whether `c` is a clear colour (not grey) with a hue from `lo` to `hi` degrees.
pub fn hue_in(c: [f32; 3], lo: f32, hi: f32) -> bool {
    let (h, s, _) = hsv(c);
    s >= 0.25 && (lo..=hi).contains(&h)
}

/// The dominant clear colour (not grey, not dark) of the band along the edges of the opaque part
/// of `img` (premultiplied): the hue shared by the most edge pixels, 10° wide, averaged with its
/// neighbours. `None` when under a tenth of the edge has one.
pub fn edge_colour(img: &Image) -> Option<[f32; 3]> {
    let (w, h) = (img.width as usize, img.height as usize);
    if w == 0 || h == 0 || img.data.len() < w.saturating_mul(h) {
        return None;
    }
    let px = |x: usize, y: usize| img.data.get(y * w + x).copied().unwrap_or([0.0; 4]);
    // The opaque part's box.
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            if px(x, y)[3] > 0.5 {
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
            }
        }
    }
    if x0 > x1 || y0 > y1 {
        return None;
    }
    let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
    let band = ((bw.min(bh) as f32 * 0.08).round() as usize).max(1);
    const BINS: usize = 36;
    let mut weight = [0.0f32; BINS];
    let mut sum = [[0.0f32; 3]; BINS];
    let mut edge = 0usize;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let inside = x >= x0 + band && x + band <= x1 && y >= y0 + band && y + band <= y1;
            let c = px(x, y);
            if inside || c[3] <= 0.5 {
                continue;
            }
            edge += 1;
            let rgb = [(c[0] / c[3]).clamp(0.0, 1.0), (c[1] / c[3]).clamp(0.0, 1.0), (c[2] / c[3]).clamp(0.0, 1.0)];
            let (hue, sat, val) = hsv(rgb);
            if sat < 0.25 || val < 0.12 {
                continue;
            }
            let bin = ((hue / 10.0) as usize).min(BINS - 1);
            if let (Some(wt), Some(sm)) = (weight.get_mut(bin), sum.get_mut(bin)) {
                *wt += 1.0;
                (0..3).for_each(|i| sm[i] += rgb[i]);
            }
        }
    }
    let (best, n) = weight.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1))?;
    if edge == 0 || n < edge as f32 * 0.1 {
        return None;
    }
    let mut total = 0.0f32;
    let mut acc = [0.0f32; 3];
    for k in [best + BINS - 1, best, best + 1] {
        let k = k % BINS;
        total += weight[k];
        (0..3).for_each(|i| acc[i] += sum[k][i]);
    }
    (total > 0.0).then(|| acc.map(|v| v / total))
}

fn remove_object(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "clip.removeObject";
    let (cid, ids) = layers_p(s, p)?;
    let lid = match p.get("layer").filter(|v| !v.is_null()) {
        Some(_) => super::layer_p(s, p, c)?.1,
        None => ids.first().copied().ok_or_else(|| bad(c, "select a clip first"))?,
    };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let layer = comp.layer(lid).ok_or_else(|| bad(c, "no such clip"))?;
    let kinds: Vec<(MaskMode, bool)> = layer
        .masks()
        .map(|m| {
            m.groups()
                .filter_map(|g| match g.kind {
                    GroupKind::Mask { mode, inverted, .. } => Some((mode, inverted)),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();
    if kinds.is_empty() {
        return Err(bad(c, NO_MASK));
    }
    // Content-Aware Fill fills what the masks cut away: a mask drawn around the object (adding,
    // the tools' default) becomes a subtracting one, unless one already cuts something away.
    let cuts = kinds.iter().any(|(m, inv)| *m == MaskMode::Subtract || *inv);
    let mut converted = 0usize;
    if !cuts {
        converted = s.edit("Remove Object", None, |proj, _| {
            let l = super::layer_mut(proj, cid, lid)?;
            let mut n = 0;
            if let Some(m) = l.props.sub_mut("masks") {
                for child in &mut m.children {
                    if let Node::Group(g) = child
                        && let GroupKind::Mask { mode, inverted: false, .. } = &mut g.kind
                        && *mode == MaskMode::Add
                    {
                        *mode = MaskMode::Subtract;
                        n += 1;
                    }
                }
            }
            Ok(n)
        })?;
    }
    s.state.selected_layers = vec![lid];
    s.execute("contentFill.set", json!({"range": "workArea"}))?;
    s.events.push(crate::Event::Frontend { command: "window.panel".into(), params: json!({"panel": "contentAwareFill"}) });
    Ok(json!({"layer": lid.0, "masks": kinds.len(), "converted": converted}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn framed(edge: [f32; 4], inside: [f32; 4]) -> Image {
        let mut img = Image::new(50, 40);
        for y in 0..40 {
            for x in 0..50 {
                let border = !(6..44).contains(&x) || !(6..34).contains(&y);
                img.set(x, y, if border { edge } else { inside });
            }
        }
        img
    }

    #[test]
    fn the_edge_colour_is_the_screen_around_the_subject() {
        let green = [0.2, 0.75, 0.3, 1.0];
        let c = edge_colour(&framed(green, [0.9, 0.8, 0.7, 1.0])).unwrap();
        assert!((c[0] - 0.2).abs() < 1e-3 && (c[1] - 0.75).abs() < 1e-3 && (c[2] - 0.3).abs() < 1e-3, "{c:?}");
        assert!(hue_in(c, 75.0, 165.0) && !hue_in(c, 190.0, 260.0));
        // Premultiplied pixels read as their straight colour.
        let c = edge_colour(&framed([0.06, 0.12, 0.42, 0.6], [0.5, 0.5, 0.5, 1.0])).unwrap();
        assert!(hue_in(c, 190.0, 260.0), "{c:?}");
    }

    #[test]
    fn grey_or_empty_edges_have_no_screen_colour() {
        assert!(edge_colour(&framed([0.5, 0.5, 0.5, 1.0], [0.1, 0.9, 0.1, 1.0])).is_none());
        assert!(edge_colour(&Image::new(8, 8)).is_none());
        assert!(edge_colour(&Image { width: 4, height: 4, data: vec![] }).is_none());
    }
}
