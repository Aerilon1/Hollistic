//! Signatures as 0.22–0.24 wrote them, to recognise the keys those releases saved. Nothing new is
//! keyed with them. They hash derived `Debug` text, so `tests::analysis_signature` pins keys
//! those releases saved: if a type change alters this text, write that part out here.

use effectcraft_project::{Footage, GroupKind, ItemId, ItemKind, Layer, LayerSource, ParamUi, Project, PropGroup, Property, Uid};

use super::fnv;

/// The signatures a saved key of `layer` may have been made from. The footage's availability is
/// tried both ways: those releases hashed it, though it isn't part of the footage. Before
/// `Footage::placed_page` was added in 0.23, the footage text ended without that field.
pub(crate) fn signatures(p: &Project, comp: ItemId, layer: &Layer) -> Vec<String> {
    let src = match &layer.source {
        LayerSource::Footage { item } | LayerSource::Solid { item } | LayerSource::Comp { item } => match p.item(*item).map(|i| &i.kind) {
            // Those releases never had the fork's frame-changing fields: with one
            // set, a key they saved was made from other frames.
            Some(ItemKind::Footage(f)) if super::fork::changes_frames(f) => return vec![],
            Some(ItemKind::Footage(f)) => {
                let mut out = Vec::with_capacity(4);
                for missing in [false, true] {
                    out.push(signature_with_source(p, comp, layer, &footage_text(f, missing, true)));
                    if matches!(layer.source, LayerSource::Footage { .. }) && !f.placed_page {
                        out.push(signature_with_source(p, comp, layer, &footage_text(f, missing, false)));
                    }
                }
                return out;
            }
            Some(ItemKind::Solid(s)) => format!("{s:?}"),
            Some(ItemKind::Comp(c)) => format!("{}x{}@{:?}/{:?}", c.width, c.height, c.frame_rate, c.duration),
            _ => String::new(),
        },
        _ => String::new(),
    };
    vec![signature_with_source(p, comp, layer, &src)]
}

/// A Roto Brush Input Key as 0.22–0.24 made it from a [`signatures`] entry.
pub(crate) fn input_key_of(mut s: String, layer: &Layer, uid: Uid) -> String {
    if let Some(m) = layer.masks() {
        s.push_str(&format!("{m:?}"));
    }
    if let Some(fx) = layer.effects() {
        for g in fx.groups() {
            if g.uid == uid {
                break;
            }
            match as_saved(g) {
                Some(old) => s.push_str(&format!("{old:?}")),
                None => s.push_str(&format!("{g:?}")),
            }
        }
    }
    format!("{:016x}", fnv(&s))
}

/// Hard ranges widened since 0.24: `(effect, parameter, min, max)` as those
/// releases saved them with each instance. Opening a project refreshes an instance's ranges
/// (`effectcraft_effects::migrate`), so the text above is written with these to keep matching the
/// keys those releases hashed (a frozen Roto Brush matte below a Gaussian Blur stayed frozen).
const RANGES_0_24: &[(&str, &str, f64, f64)] = &[
    ("ec.blur.gaussian", "blurriness", 0.0, 3000.0),
    ("ec.blur.fastbox", "radius", 0.0, 3000.0),
    ("ec.blur.channel", "redBlurriness", 0.0, 3000.0),
    ("ec.blur.channel", "greenBlurriness", 0.0, 3000.0),
    ("ec.blur.channel", "blueBlurriness", 0.0, 3000.0),
    ("ec.blur.channel", "alphaBlurriness", 0.0, 3000.0),
    ("ec.blur.compound", "maximumBlur", 0.0, 1000.0),
    ("ec.blur.radial", "amount", 0.0, 100.0),
    ("ec.blur.ccradial", "amount", -100.0, 100.0),
    ("ec.blur.sharpen", "amount", 0.0, 500.0),
    ("ec.perspective.dropshadow", "softness", 0.0, 1000.0),
    ("ec.distort.turbulentdisplace", "amount", -1000.0, 1000.0),
    ("ec.distort.ccpowerpin", "expandTop", -100.0, 1000.0),
    ("ec.distort.ccpowerpin", "expandLeft", -100.0, 1000.0),
    ("ec.distort.ccpowerpin", "expandRight", -100.0, 1000.0),
    ("ec.distort.ccpowerpin", "expandBottom", -100.0, 1000.0),
];

/// `g` with the hard ranges 0.24 saved ([`RANGES_0_24`]), when one of them was widened since;
/// `None` when the instance has none of those parameters.
fn as_saved(g: &PropGroup) -> Option<PropGroup> {
    let GroupKind::Effect { effect } = &g.kind else { return None };
    let rows: Vec<_> = RANGES_0_24.iter().filter(|r| r.0 == effect).collect();
    if rows.is_empty() {
        return None;
    }
    let mut old = g.clone();
    let mut changed = false;
    for &&(_, param, lo, hi) in &rows {
        if let Some(Property { ui: ParamUi::Slider { min, max, .. }, .. }) = old.get_mut(param) {
            changed |= *min != lo || *max != hi;
            *min = lo;
            *max = hi;
        }
    }
    changed.then_some(old)
}

/// A footage item as 0.23–0.24 wrote it into a signature (without `placed_page` before 0.23),
/// with `missing` in place of the item's.
pub(crate) fn footage_text(f: &Footage, missing: bool, placed_page: bool) -> String {
    format!("{:?}", FootageText { f, missing, placed_page })
}

struct FootageText<'a> {
    f: &'a Footage,
    missing: bool,
    placed_page: bool,
}

impl std::fmt::Debug for FootageText<'_> {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Every field is named so that a new one doesn't compile until it is decided here: a new
        // field was never in these keys, so it stays out.
        let Footage {
            path,
            kind,
            width,
            height,
            pixel_aspect,
            frame_rate,
            native_rate,
            duration,
            has_video,
            has_audio,
            alpha,
            premul_color,
            loop_count,
            codec,
            missing: _,
            sequence,
            color_profile,
            layer,
            fields,
            invert_alpha,
            linear_light,
            preserve_rgb,
            cineon,
            data,
            page,
            alphabetical,
            start_timecode,
            file_timecode,
            markers,
            placed_page,
            // The fork's fields were never in these keys either.
            audio_tracks: _,
            dedup: _,
            transcripts: _,
            ai: _,
            depth_bake: _,
            marks: _,
            user_markers: _,
            vfr: _, // Hollistic
        } = self.f;
        let mut d = out.debug_struct("Footage");
        d.field("path", path)
            .field("kind", kind)
            .field("width", width)
            .field("height", height)
            .field("pixel_aspect", pixel_aspect)
            .field("frame_rate", frame_rate)
            .field("native_rate", native_rate)
            .field("duration", duration)
            .field("has_video", has_video)
            .field("has_audio", has_audio)
            .field("alpha", alpha)
            .field("premul_color", premul_color)
            .field("loop_count", loop_count)
            .field("codec", codec)
            .field("missing", &self.missing)
            .field("sequence", sequence)
            .field("color_profile", color_profile)
            .field("layer", layer)
            .field("fields", fields)
            .field("invert_alpha", invert_alpha)
            .field("linear_light", linear_light)
            .field("preserve_rgb", preserve_rgb)
            .field("cineon", cineon)
            .field("data", data)
            .field("page", page)
            .field("alphabetical", alphabetical)
            .field("start_timecode", start_timecode)
            .field("file_timecode", file_timecode)
            .field("markers", markers);
        if self.placed_page {
            d.field("placed_page", placed_page);
        }
        d.finish()
    }
}

fn signature_with_source(p: &Project, comp: ItemId, layer: &Layer, src: &str) -> String {
    let rate = p.comp(comp).map(|c| format!("{:?}", c.frame_rate)).unwrap_or_default();
    let s = format!(
        "{:?}|{src}|{:?}|{:?}|{:?}|{}|{:?}|{rate}",
        layer.source,
        layer.in_point,
        layer.out_point,
        layer.start_time,
        layer.stretch,
        layer.props.get("timeRemap")
    );
    format!("{:016x}", fnv(&s))
}
