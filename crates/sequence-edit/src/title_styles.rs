//! Hollistic — ready-made title and lower-third styles (`clip.addTitle {style}`), as pure
//! geometry: each style is a few ordinary text and shape clips (the parts), stacked on tracks and
//! linked, with a short entrance. Nothing is locked: after adding, every part is a text or shape
//! clip the user edits like any other. The engine's `edit_tracks::titles` makes the layers.
//!
//! Sizes are designed for a 1920 × 1080 frame and scaled by [`scale`] (a vertical or square
//! frame fits the design's width). Titles centre on the frame; lower thirds hang from the
//! bottom-left corner of the title-safe area ([`super::titles::TITLE_SAFE`]).

use super::titles::TITLE_SAFE;

/// Where a style is offered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StyleGroup {
    Title,
    LowerThird,
}

impl StyleGroup {
    pub fn id(self) -> &'static str {
        match self {
            StyleGroup::Title => "title",
            StyleGroup::LowerThird => "lowerThird",
        }
    }
}

/// A title style's name and group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TitleStyle {
    /// What `clip.addTitle`'s `style` takes.
    pub id: &'static str,
    pub name: &'static str,
    pub group: StyleGroup,
}

const fn style(id: &'static str, name: &'static str, group: StyleGroup) -> TitleStyle {
    TitleStyle { id, name, group }
}

/// Every style, in the Titles page's order.
pub const STYLES: [TitleStyle; 15] = [
    style("boldCenter", "Bold", StyleGroup::Title),
    style("boxed", "Boxed", StyleGroup::Title),
    style("cinematic", "Cinematic", StyleGroup::Title),
    style("neon", "Neon", StyleGroup::Title),
    style("headlineBar", "Headline Bar", StyleGroup::Title),
    style("twoLine", "Title and Subtitle", StyleGroup::Title),
    style("chapter", "Chapter", StyleGroup::Title),
    style("outline", "Outline", StyleGroup::Title),
    style("badge", "Badge", StyleGroup::Title),
    style("ltAccent", "Accent Bar", StyleGroup::LowerThird),
    style("ltBox", "Dark Box", StyleGroup::LowerThird),
    style("ltTwoTone", "Two Tone", StyleGroup::LowerThird),
    style("ltUnderline", "Underline", StyleGroup::LowerThird),
    style("ltTag", "Name Tag", StyleGroup::LowerThird),
    style("ltNews", "News Strip", StyleGroup::LowerThird),
];

pub fn find(id: &str) -> Option<TitleStyle> {
    STYLES.into_iter().find(|s| s.id.eq_ignore_ascii_case(id))
}

/// How a part comes in (then every part fades out over the clip's last moments).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Enter {
    /// Opacity from 0.
    Fade,
    /// Fades in while it moves from this far away (comp pixels) to its place.
    Slide([f64; 2]),
    /// Scale from 0 (a shape: it grows from its middle).
    Grow,
    /// Width from 0 (a shape: it grows sideways from its middle).
    GrowX,
}

/// A text part.
#[derive(Clone, Debug, PartialEq)]
pub struct TextPart {
    pub text: &'static str,
    /// Font size in comp pixels.
    pub size: f64,
    pub font: &'static str,
    pub style: &'static str,
    /// `#RRGGBB`; `None`: outline only.
    pub fill: Option<&'static str>,
    /// Colour and width (comp pixels).
    pub stroke: Option<(&'static str, f64)>,
    /// `left`, `center` or `right`.
    pub justify: &'static str,
    /// Letter spacing (thousandths of an em).
    pub tracking: f64,
    pub caps: bool,
}

/// What a part is.
#[derive(Clone, Debug, PartialEq)]
pub enum PartKind {
    Text(TextPart),
    /// `rect`, `rounded` or `ellipse`, `#RRGGBB`, opacity %.
    Shape {
        shape: &'static str,
        fill: &'static str,
        opacity: f64,
    },
}

/// One clip of a style, in comp pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub name: &'static str,
    pub kind: PartKind,
    /// `[x, y, w, h]`: a text's paragraph box, a shape's bounds.
    pub rect: [f64; 4],
    pub enter: Enter,
    /// Seconds after the clip's start the entrance begins.
    pub delay: f64,
}

/// The design's scale in a `w` × `h` frame: 1 at 1920 × 1080; a taller frame fits the width.
pub fn scale(w: f64, h: f64) -> f64 {
    let k = w.min(h * 16.0 / 9.0) / 1920.0;
    if k.is_finite() && k > 0.0 { k } else { 1.0 }
}

/// The seconds an entrance takes.
pub const ENTER_S: f64 = 0.45;
/// The seconds the fade out at the end takes.
pub const EXIT_S: f64 = 0.4;

fn text(text: &'static str, size: f64, style: &'static str, fill: &'static str) -> TextPart {
    TextPart { text, size, font: "Inter", style, fill: Some(fill), stroke: None, justify: "left", tracking: 0.0, caps: false }
}

fn centred(mut t: TextPart) -> TextPart {
    t.justify = "center";
    t
}

/// Design-unit parts of style `id` (1920 × 1080 units, relative to the anchor), bottom first.
fn design(id: &str) -> Option<Vec<(&'static str, PartKind, [f64; 4], Enter, f64)>> {
    use Enter::*;
    use PartKind::{Shape, Text};
    let shape = |shape, fill, opacity| Shape { shape, fill, opacity };
    let up = Slide([0.0, 40.0]);
    let from_left = Slide([-120.0, 0.0]);
    Some(match id {
        "boldCenter" => {
            let mut t = centred(text("YOUR TITLE", BOLD_MAX, "Bold", "#FFFFFF"));
            t.stroke = Some(("#000000", 8.0));
            vec![("Title", Text(t), [-900.0, -0.63 * BOLD_MAX, 1800.0, 1.33 * BOLD_MAX], up, 0.0)]
        }
        "boxed" => vec![
            ("Box", shape("rounded", "#FF3B6B", 100.0), [-560.0, -110.0, 1120.0, 220.0], GrowX, 0.0),
            ("Title", Text(centred(text("BOXED TITLE", 110.0, "Bold", "#FFFFFF"))), [-560.0, -72.0, 1120.0, 160.0], Fade, 0.25),
        ],
        "cinematic" => {
            let mut t = centred(text("THE JOURNEY", 120.0, "Regular", "#FFFFFF"));
            t.font = "Noto Serif";
            t.tracking = 300.0;
            vec![
                ("Line Above", shape("rect", "#FFFFFF", 90.0), [-320.0, -130.0, 640.0, 4.0], GrowX, 0.0),
                ("Line Below", shape("rect", "#FFFFFF", 90.0), [-320.0, 120.0, 640.0, 4.0], GrowX, 0.0),
                ("Title", Text(t), [-950.0, -82.0, 1900.0, 170.0], Fade, 0.3),
            ]
        }
        "neon" => {
            let mut t = centred(text("NEON NIGHTS", 140.0, "Bold", "#FF3CC7"));
            t.stroke = Some(("#3CF2FF", 6.0));
            vec![("Title", Text(t), [-900.0, -90.0, 1800.0, 190.0], Fade, 0.0)]
        }
        "headlineBar" => vec![
            ("Bar", shape("rect", "#111111", 85.0), [-1000.0, -95.0, 2000.0, 190.0], GrowX, 0.0),
            ("Headline", Text(centred(text("BREAKING HEADLINE", 96.0, "Bold", "#FFD400"))), [-900.0, -62.0, 1800.0, 130.0], from_left, 0.2),
        ],
        "twoLine" => vec![
            ("Title", Text(centred(text("Main Title", 130.0, "Bold", "#FFFFFF"))), [-900.0, -170.0, 1800.0, 170.0], up, 0.0),
            ("Line", shape("rect", "#FFB000", 100.0), [-160.0, 22.0, 320.0, 6.0], GrowX, 0.2),
            ("Subtitle", Text(centred(text("A subtitle that sets the scene", 54.0, "Regular", "#E6E6E6"))), [-900.0, 56.0, 1800.0, 80.0], up, 0.35),
        ],
        "chapter" => {
            let mut c = text("CHAPTER ONE", 48.0, "SemiBold", "#FFB000");
            c.tracking = 300.0;
            let mut t = text("The Beginning", 130.0, "Regular", "#FFFFFF");
            t.font = "Noto Serif";
            vec![("Chapter", Text(c), [-760.0, -140.0, 1520.0, 70.0], from_left, 0.0), ("Title", Text(t), [-760.0, -70.0, 1520.0, 170.0], from_left, 0.15)]
        }
        "outline" => {
            let mut t = centred(text("OUTLINE", 170.0, "Bold", "#FFFFFF"));
            t.fill = None;
            t.stroke = Some(("#FFFFFF", 5.0));
            vec![("Title", Text(t), [-900.0, -110.0, 1800.0, 220.0], up, 0.0)]
        }
        "badge" => vec![
            ("Circle", shape("ellipse", "#FFD400", 100.0), [-210.0, -210.0, 420.0, 420.0], Grow, 0.0),
            ("Text", Text(centred(text("NEW!", 120.0, "Bold", "#111111"))), [-210.0, -75.0, 420.0, 160.0], Fade, 0.25),
        ],
        // Lower thirds: (0, 0) is the bottom-left corner of the title-safe area.
        "ltAccent" => {
            let mut name = text("Alex Rivera", 64.0, "Bold", "#FFFFFF");
            name.stroke = Some(("#000000", 2.0));
            let mut role = text("Motion Designer", 38.0, "Regular", "#DDE6FF");
            role.stroke = Some(("#000000", 1.5));
            vec![
                ("Accent", shape("rect", "#3D8BFF", 100.0), [0.0, -170.0, 12.0, 150.0], Grow, 0.0),
                ("Name", Text(name), [36.0, -178.0, 1000.0, 80.0], from_left, 0.15),
                ("Role", Text(role), [36.0, -98.0, 1000.0, 60.0], from_left, 0.25),
            ]
        }
        "ltBox" => vec![
            ("Box", shape("rect", "#000000", 65.0), [0.0, -190.0, 760.0, 170.0], GrowX, 0.0),
            ("Name", Text(text("Jordan Park", 60.0, "Bold", "#FFFFFF")), [40.0, -172.0, 700.0, 76.0], Fade, 0.2),
            ("Role", Text(text("Producer", 36.0, "Regular", "#CFCFCF")), [40.0, -98.0, 700.0, 56.0], Fade, 0.3),
        ],
        "ltTwoTone" => vec![
            ("Name Box", shape("rect", "#FF3B6B", 100.0), [0.0, -200.0, 640.0, 96.0], from_left, 0.0),
            ("Name", Text(text("Riley Chen", 60.0, "Bold", "#FFFFFF")), [28.0, -186.0, 600.0, 80.0], from_left, 0.0),
            ("Role Box", shape("rect", "#FFFFFF", 100.0), [0.0, -104.0, 540.0, 64.0], from_left, 0.12),
            ("Role", Text(text("Lead Engineer", 36.0, "Medium", "#222222")), [28.0, -95.0, 500.0, 56.0], from_left, 0.12),
        ],
        "ltUnderline" => {
            let mut name = text("Sam Lee", 64.0, "Bold", "#FFFFFF");
            name.stroke = Some(("#000000", 2.0));
            let mut role = text("Director of Photography", 38.0, "Regular", "#EEEEEE");
            role.stroke = Some(("#000000", 1.5));
            vec![
                ("Name", Text(name), [0.0, -190.0, 1000.0, 80.0], up, 0.0),
                ("Line", shape("rect", "#FFB000", 100.0), [0.0, -104.0, 420.0, 6.0], GrowX, 0.15),
                ("Role", Text(role), [0.0, -88.0, 1000.0, 60.0], up, 0.25),
            ]
        }
        "ltTag" => {
            let mut name = text("Casey Moore", 60.0, "SemiBold", "#FFFFFF");
            name.stroke = Some(("#000000", 2.0));
            let mut role = text("Special guest", 34.0, "Regular", "#DDDDDD");
            role.stroke = Some(("#000000", 1.5));
            vec![
                ("Tag", shape("rounded", "#22C55E", 100.0), [0.0, -190.0, 160.0, 56.0], Grow, 0.0),
                ("Tag Text", Text(centred(text("GUEST", 32.0, "Bold", "#FFFFFF"))), [0.0, -182.0, 160.0, 46.0], Fade, 0.15),
                ("Name", Text(name), [0.0, -122.0, 1000.0, 76.0], from_left, 0.2),
                ("Role", Text(role), [0.0, -52.0, 1000.0, 50.0], from_left, 0.3),
            ]
        }
        "ltNews" => vec![
            ("Strip", shape("rect", "#0E1A3A", 92.0), [-300.0, -110.0, 2600.0, 96.0], GrowX, 0.0),
            ("Label", shape("rect", "#E11D2E", 100.0), [0.0, -110.0, 220.0, 96.0], from_left, 0.15),
            ("Label Text", Text(centred(text("LIVE", 52.0, "Bold", "#FFFFFF"))), [0.0, -96.0, 220.0, 72.0], from_left, 0.15),
            ("Headline", Text(text("Your headline goes here", 50.0, "SemiBold", "#FFFFFF")), [250.0, -94.0, 1400.0, 72.0], Fade, 0.3),
        ],
        _ => return None,
    })
}

/// The parts of style `id` in a `w` × `h` frame, bottom first; `None` for an unknown style.
pub fn parts(id: &str, w: f64, h: f64) -> Option<Vec<Part>> {
    let st = find(id)?;
    let k = scale(w, h);
    let anchor = match st.group {
        StyleGroup::Title => [w / 2.0, h / 2.0],
        StyleGroup::LowerThird => [w * TITLE_SAFE, h * (1.0 - TITLE_SAFE)],
    };
    let parts = design(st.id)?
        .into_iter()
        .map(|(name, kind, r, enter, delay)| {
            let kind = match kind {
                PartKind::Text(mut t) => {
                    t.size = (t.size * k).round().max(4.0);
                    t.stroke = t.stroke.map(|(c, wd)| (c, (wd * k).max(0.5)));
                    PartKind::Text(t)
                }
                s => s,
            };
            let enter = match enter {
                Enter::Slide([x, y]) => Enter::Slide([x * k, y * k]),
                e => e,
            };
            Part { name, kind, rect: [anchor[0] + r[0] * k, anchor[1] + r[1] * k, r[2] * k, r[3] * k], enter, delay }
        })
        .collect();
    Some(parts)
}

/// The Bold style's letters at 1080p: this big for a short title, down to [`BOLD_MIN`] for a long
/// one (they were always the small size, a third of the frame for a short word).
const BOLD_MAX: f64 = 230.0;
const BOLD_MIN: f64 = 150.0;

/// Size style `id`'s letters to `words`: the Bold title fills the frame's width without breaking a
/// line that fits at its smallest size. The other styles keep their size.
pub fn fit_words(id: &str, parts: &mut [Part], words: &str) {
    if !id.eq_ignore_ascii_case("boldCenter") {
        return;
    }
    let longest = words.lines().map(|l| l.chars().count()).max().unwrap_or(0).max(1) as f64;
    for p in parts {
        if let PartKind::Text(t) = &mut p.kind {
            let k = t.size / BOLD_MAX;
            // Capitals of Inter Bold are about 0.74 of the size wide, spacing included.
            let size = (p.rect[2] / (0.74 * longest)).clamp(BOLD_MIN * k, t.size).round();
            let (middle, by) = (p.rect[1] + p.rect[3] / 2.0, size / t.size);
            p.rect[3] *= by;
            p.rect[1] = middle - p.rect[3] / 2.0;
            t.size = size;
        }
    }
}

/// The words for a style's `n` text parts (in part order: a lower third's name,
/// then its role) from the caller's `text`: one line each; lines past the last part join it; a
/// part with no line is left out of the result. A style with one text
/// part takes the whole text.
pub fn text_lines(text: &str, n: usize) -> Vec<String> {
    if n <= 1 {
        return vec![text.to_string()];
    }
    let lines: Vec<&str> = text.split('\n').map(|l| l.strip_suffix('\r').unwrap_or(l)).collect();
    let mut out: Vec<String> = lines.iter().take(n - 1).map(|l| l.to_string()).collect();
    if let Some(rest) = lines.get(n - 1..).filter(|r| !r.is_empty()) {
        out.push(rest.join("\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_style_has_parts_in_the_frame_and_a_unique_id() {
        let ids: std::collections::HashSet<&str> = STYLES.iter().map(|s| s.id).collect();
        assert_eq!(ids.len(), STYLES.len());
        assert!(STYLES.iter().filter(|s| s.group == StyleGroup::Title).count() >= 8);
        assert!(STYLES.iter().filter(|s| s.group == StyleGroup::LowerThird).count() >= 6);
        for (w, h) in [(1920.0, 1080.0), (1080.0, 1920.0), (1080.0, 1080.0), (640.0, 360.0)] {
            for s in STYLES {
                let parts = parts(s.id, w, h).unwrap_or_else(|| panic!("{}", s.id));
                assert!(!parts.is_empty() && parts.len() <= 6, "{}", s.id);
                assert!(parts.iter().any(|p| matches!(p.kind, PartKind::Text(_))), "{}: no words to edit", s.id);
                for p in &parts {
                    let [x, y, pw, ph] = p.rect;
                    assert!(pw > 0.0 && ph > 0.0 && [x, y, pw, ph].iter().all(|v| v.is_finite()), "{} {}", s.id, p.name);
                    // The words stay in the frame (a strip may run past its sides).
                    if let PartKind::Text(t) = &p.kind {
                        assert!(x >= -1.0 && x + pw <= w + 1.0 && y >= 0.0 && y + ph <= h, "{} {} {:?} in {w}x{h}", s.id, p.name, p.rect);
                        assert!(t.size >= 4.0);
                    }
                }
            }
        }
        assert_eq!(find("LTNEWS").map(|s| s.id), Some("ltNews"));
        assert!(parts("nope", 1920.0, 1080.0).is_none());
    }

    #[test]
    fn the_bold_title_is_big_and_a_long_one_shrinks_to_fit() {
        let size = |words: &str| {
            let mut p = parts("boldCenter", 1920.0, 1080.0).unwrap();
            fit_words("boldCenter", &mut p, words);
            let PartKind::Text(t) = &p[0].kind else { panic!() };
            (t.size, p[0].rect)
        };
        let (short, r) = size("HELLO");
        assert_eq!(short, BOLD_MAX);
        let (long, q) = size("A MUCH LONGER TITLE");
        assert_eq!(long, BOLD_MIN);
        assert!(((r[1] + r[3] / 2.0) - (q[1] + q[3] / 2.0)).abs() < 1e-6, "the same middle");
        let (mid, _) = size("TWELVE CHARS");
        assert!(mid > BOLD_MIN && mid < BOLD_MAX, "{mid}");
        let mut p = parts("neon", 1920.0, 1080.0).unwrap();
        fit_words("neon", &mut p, "A MUCH LONGER TITLE");
        assert_eq!(Some(p), parts("neon", 1920.0, 1080.0));
    }

    #[test]
    fn a_vertical_frame_fits_the_design_width() {
        assert_eq!(scale(1920.0, 1080.0), 1.0);
        assert!((scale(1080.0, 1920.0) - 0.5625).abs() < 1e-12);
        assert_eq!(scale(0.0, 0.0), 1.0);
        assert_eq!(scale(f64::NAN, 1080.0), 1.0);
    }
}
