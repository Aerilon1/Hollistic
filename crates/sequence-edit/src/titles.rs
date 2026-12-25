//! Title presets and end credits, as pure geometry: where a preset's text box
//! sits in the frame, how credits text splits into columns and how far a roll or crawl travels.
//! No `Session`, no commands: the engine's `edit_tracks::titles` module builds the layers from these.

use effectcraft_project::{Layer, LayerId};

/// The title-safe margin: the viewer's 80 % guide leaves 10 % of the frame on each side.
pub const TITLE_SAFE: f64 = 0.1;

/// A ready-styled title the Edit toolbar's Title menu offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TitlePreset {
    /// "Name" over "Title" in the lower left of the title-safe area.
    LowerThird,
    /// One big line, centred in the frame.
    Centred,
    /// A subtitle-sized line at the bottom of the title-safe area, centred.
    CaptionSafe,
}

impl TitlePreset {
    pub const ALL: [TitlePreset; 3] = [TitlePreset::LowerThird, TitlePreset::Centred, TitlePreset::CaptionSafe];

    /// The id `clip.addTitle`'s `preset` takes.
    pub fn id(self) -> &'static str {
        match self {
            TitlePreset::LowerThird => "lowerThird",
            TitlePreset::Centred => "centred",
            TitlePreset::CaptionSafe => "captionSafe",
        }
    }

    pub fn parse(id: &str) -> Option<TitlePreset> {
        Self::ALL.into_iter().find(|p| p.id().eq_ignore_ascii_case(id))
    }
}

/// What a preset asks `layer.newText` for.
#[derive(Clone, Debug, PartialEq)]
pub struct TitleLayout {
    /// The text box `[x, y, w, h]` in comp pixels (top-left, size).
    pub bx: [f64; 4],
    /// `layer.setText`'s `justify`: `left`, `center` or `right`.
    pub justify: &'static str,
    /// Font size in comp pixels.
    pub size: f64,
    /// The text a new title starts with.
    pub text: &'static str,
}

/// How a `tw` × `th` template comp (`clip.addTemplate`) sits in a `cw` × `ch`
/// sequence: (scale %, the centre position when not the frame's centre). A sequence taller than
/// the template (vertical, square) fits its width and puts the template's title-safe bottom on the
/// sequence's, so a lower third stays low: one uniform fit, centred, left a 1920 × 1080 lower
/// third mid-frame and small in 1080 × 1920. Others fit whole, centred (16:9 unchanged).
pub fn template_fit(tw: f64, th: f64, cw: f64, ch: f64) -> (f64, Option<[f64; 2]>) {
    if !(tw > 0.0 && th > 0.0 && cw > 0.0 && ch > 0.0) {
        return (100.0, None);
    }
    let (kw, kh) = (cw / tw, ch / th);
    if kw >= kh {
        return (kh * 100.0, None);
    }
    let y = ch * (1.0 - TITLE_SAFE) - th * (0.5 - TITLE_SAFE) * kw;
    (kw * 100.0, Some([cw / 2.0, y]))
}

/// Where `preset` puts its text in a `w` × `h` frame: the box lies inside the title-safe area.
pub fn title_layout(preset: TitlePreset, w: f64, h: f64) -> TitleLayout {
    let (sx, sy) = (w * TITLE_SAFE, h * TITLE_SAFE);
    let (safe_w, bottom) = (w - 2.0 * sx, h - sy);
    match preset {
        TitlePreset::LowerThird => TitleLayout { bx: [sx, bottom - 0.2 * h, 0.5 * w, 0.2 * h], justify: "left", size: (0.07 * h).round(), text: "Name\nTitle" },
        TitlePreset::Centred => TitleLayout { bx: [sx, 0.5 * h - 0.1 * h, safe_w, 0.2 * h], justify: "center", size: (0.11 * h).round(), text: "Title" },
        TitlePreset::CaptionSafe => {
            TitleLayout { bx: [sx, bottom - 0.16 * h, safe_w, 0.16 * h], justify: "center", size: (0.055 * h).round(), text: "Caption" }
        }
    }
}

/// One line of credits text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreditLine {
    /// A blank line: a gap between groups.
    Blank,
    /// A line without "Role: Name", centred across both columns.
    Heading(String),
    /// "Role: Name": the role right-aligned, the name left-aligned.
    Pair { role: String, name: String },
}

/// Credits text parsed: "Role: Name" lines (the first colon splits), blank lines as gaps, every
/// other line (also "Cast:" with no name after it) as a heading.
pub fn parse_credits(text: &str) -> Vec<CreditLine> {
    let mut v: Vec<CreditLine> = text
        .lines()
        .map(|l| {
            let l = l.trim();
            match l.split_once(':') {
                _ if l.is_empty() => CreditLine::Blank,
                Some((role, name)) if !name.trim().is_empty() && !role.trim().is_empty() => {
                    CreditLine::Pair { role: role.trim().into(), name: name.trim().into() }
                }
                _ => CreditLine::Heading(l.into()),
            }
        })
        .collect();
    while v.last() == Some(&CreditLine::Blank) {
        v.pop();
    }
    let lead = v.iter().take_while(|l| **l == CreditLine::Blank).count();
    v.drain(..lead);
    v
}

/// The three text columns of a roll: every column has one line per credits line (an empty one
/// where the line isn't its own), so equal leading keeps them level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Columns {
    pub headings: String,
    pub roles: String,
    pub names: String,
    pub lines: usize,
}

pub fn columns(lines: &[CreditLine]) -> Columns {
    let (mut h, mut r, mut n) = (vec![], vec![], vec![]);
    for l in lines {
        let (a, b, c) = match l {
            CreditLine::Blank => ("", "", ""),
            CreditLine::Heading(t) => (t.as_str(), "", ""),
            CreditLine::Pair { role, name } => ("", role.as_str(), name.as_str()),
        };
        h.push(a);
        r.push(b);
        n.push(c);
    }
    Columns { headings: h.join("\n"), roles: r.join("\n"), names: n.join("\n"), lines: lines.len() }
}

/// A crawl's single line: each pair as "Role: Name", headings as they are, gaps as wider spaces.
pub fn crawl_line(lines: &[CreditLine]) -> String {
    let mut out = String::new();
    let mut gap = false;
    for l in lines {
        let item = match l {
            CreditLine::Blank => {
                gap = true;
                continue;
            }
            CreditLine::Heading(t) => t.clone(),
            CreditLine::Pair { role, name } => format!("{role}: {name}"),
        };
        if !out.is_empty() {
            out.push_str(if gap { "          " } else { "      " });
        }
        gap = false;
        out.push_str(&item);
    }
    out
}

/// How credits move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreditsMode {
    /// Up the frame, line by line.
    Roll,
    /// Right to left along the bottom.
    Crawl,
}

impl CreditsMode {
    pub fn parse(s: &str) -> Option<CreditsMode> {
        match s.to_ascii_lowercase().as_str() {
            "roll" => Some(CreditsMode::Roll),
            "crawl" => Some(CreditsMode::Crawl),
            _ => None,
        }
    }
}

/// The travel of a block of `extent` pixels (its height for a roll, its width for a crawl) through
/// a frame of `frame` pixels: from `pad` outside the far edge to `pad` outside the near one, so the
/// first line enters at the clip's start and the last one has left at its end. `pad` keeps stroke
/// and descenders out of the frame at the end. Returns the block centre's coordinate at the start
/// and at the end, and the distance covered.
pub fn travel(frame: f64, extent: f64, pad: f64) -> (f64, f64, f64) {
    let start = frame + extent / 2.0 + pad;
    let end = -extent / 2.0 - pad;
    (start, end, start - end)
}

/// A clip's length in seconds: `duration` when given, else the distance at `speed` pixels per
/// second, else the distance at a tenth of the frame per second; never under a second.
pub fn credits_seconds(distance: f64, frame: f64, duration: Option<f64>, speed: Option<f64>) -> f64 {
    let d = match (duration, speed) {
        (Some(d), _) if d.is_finite() && d > 0.0 => d,
        (_, Some(v)) if v.is_finite() && v > 0.0 => distance / v,
        _ => distance / (frame / 10.0).max(1.0),
    };
    d.max(1.0)
}

/// What a credits layer's comment says about its clip.
#[derive(Clone, Debug, PartialEq)]
pub struct CreditsTag {
    pub mode: CreditsMode,
    /// The link id the clip's layers share.
    pub link: u64,
    pub part: String,
    /// The credits text the layers were built from.
    pub text: String,
}

const TAG: &str = "credits:v1:";

/// The comment a credits layer carries: a first line naming the clip, then the credits text, so
/// the clip can be rebuilt when the text is edited.
pub fn credits_tag(mode: CreditsMode, link: u64, part: &str, text: &str) -> String {
    let m = match mode {
        CreditsMode::Roll => "roll",
        CreditsMode::Crawl => "crawl",
    };
    format!("{TAG}{link}:{m}:{part}\n{text}")
}

pub fn parse_credits_tag(comment: &str) -> Option<CreditsTag> {
    let (head, text) = comment.split_once('\n').unwrap_or((comment, ""));
    let mut it = head.strip_prefix(TAG)?.split(':');
    let link = it.next()?.parse().ok()?;
    let mode = CreditsMode::parse(it.next()?)?;
    let part = it.next()?.to_string();
    Some(CreditsTag { mode, link, part, text: text.to_string() })
}

/// A rebuilt credits layer (`new`, just made from the edited text) takes
/// over what the user gave the layer it replaces (`old`, the same part): its effects, masks, other
/// properties and keys, switches, label, name and markers, and its text's font, style and colours.
/// What the credits own comes from `new`: the text with its box, size, leading and justification,
/// Position's value (the caller keys it after) and the layer's id. A parent or track matte that was
/// another layer of the old clip (`members`) is dropped: those layers are gone.
pub fn carry_credits_layer(old: &Layer, new: &mut Layer, members: &[LayerId]) {
    use effectcraft_keyframe::Value as KV;
    let mut l = old.clone();
    l.id = new.id;
    l.source = new.source.clone();
    l.stretch = new.stretch;
    l.parent = old.parent.filter(|p| !members.contains(p));
    l.track_matte = old.track_matte.filter(|m| !members.contains(&m.layer));
    l.switches.locked = false;
    let look = old.props.prop("text/sourceText").and_then(|p| match p.keys.first().map(|k| &k.value).unwrap_or(&p.value) {
        KV::Text(d) => Some(d.as_ref().clone()),
        _ => None,
    });
    if let (Some(src), Some(slot)) = (new.props.prop("text/sourceText"), l.props.prop_mut("text/sourceText")) {
        let mut doc = match &src.value {
            KV::Text(d) => d.as_ref().clone(),
            _ => effectcraft_keyframe::TextDoc::default(),
        };
        if let Some(o) = look {
            doc.font = o.font;
            doc.style = o.style;
            doc.fill = o.fill;
            doc.stroke = o.stroke;
            doc.stroke_width = o.stroke_width;
            doc.apply_fill = o.apply_fill;
            doc.apply_stroke = o.apply_stroke;
            doc.stroke_over_fill = o.stroke_over_fill;
            doc.line_join = o.line_join;
            doc.tracking = o.tracking;
            doc.faux_bold = o.faux_bold;
            doc.faux_italic = o.faux_italic;
            doc.all_caps = o.all_caps;
            doc.small_caps = o.small_caps;
        }
        slot.value = KV::Text(Box::new(doc));
        slot.keys.clear();
    }
    if let (Some(src), Some(slot)) = (new.props.prop("transform/position"), l.props.prop_mut("transform/position")) {
        slot.value = src.value.clone();
        slot.keys.clear();
    }
    *new = l;
}
