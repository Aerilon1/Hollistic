//! Style and placement: a caption's Source Text document, whether a line fits, and where the
//! block sits (hemmed to the comp edges with a gap, inside the platform safe zone).

use std::collections::{BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};

use effectcraft_keyframe::text_doc::{Direction, Justify, LineJoin, TextDoc, paragraph_ranges};
use effectcraft_project::caption_theme::{Align, CaptionTheme, Case};
use effectcraft_project::captions::{Anchor, Animation, HAnchor, Placement, QuoteStyle, Style};
use effectcraft_text::{Caps, TextStyle};

pub use crate::format::Punct;

/// Font size in pixels for a comp height.
pub fn size_px(style: &Style, comp_h: u32) -> f64 {
    (style.size * comp_h as f64).clamp(4.0, 2000.0)
}

/// Stroke width in pixels for a comp height.
pub fn stroke_px(style: &Style, comp_h: u32) -> f64 {
    (style.stroke_width * comp_h as f64).clamp(0.0, 200.0)
}

/// Display text of a token: case and punctuation as the track shows them.
pub fn display(raw: &str, style: &Style, punctuation: bool) -> String {
    cased(punctuated(raw, if punctuation { Punct::Full } else { Punct::Off }), if style.uppercase { Case::Upper } else { Case::AsSpoken }, false)
}

/// `t` in `case` (CJK text stays as it is). `starts`: a sentence starts with this
/// word (Sentence case capitalises its first letter).
fn cased(t: String, case: Case, starts: bool) -> String {
    if t.chars().any(effectcraft_text::is_cjk) {
        return t;
    }
    match case {
        Case::AsSpoken => t,
        Case::Upper => t.to_uppercase(),
        Case::Lower => t.to_lowercase(),
        Case::Sentence if starts => capitalised(&t),
        Case::Sentence => t,
    }
}

/// `t` with its first letter capitalised (a script without case stays as it is).
fn capitalised(t: &str) -> String {
    let Some((i, c)) = t.char_indices().find(|(_, c)| c.is_alphabetic()) else { return t.to_string() };
    format!("{}{}{}", t.get(..i).unwrap_or(""), c.to_uppercase(), t.get(i + c.len_utf8()..).unwrap_or(""))
}

/// `raw` with its punctuation, or without it. or with the marks that end a
/// sentence only.
fn punctuated(raw: &str, punct: Punct) -> String {
    match punct {
        Punct::Full => raw.to_string(),
        Punct::Off | Punct::EndOfSentence => {
            // Keep inner apostrophes and hyphens ("don't", "well-known"), drop the rest.
            // And the `*` of a masked word.
            let chars: Vec<char> = raw.chars().collect();
            let n = chars.len();
            let mut out: String = chars
                .iter()
                .enumerate()
                .filter(|(i, c)| c.is_alphanumeric() || **c == '*' || ((**c == '\'' || **c == '’' || **c == '-') && *i > 0 && *i + 1 < n))
                .map(|(_, c)| *c)
                .collect();
            if punct == Punct::EndOfSentence {
                // The word's own trailing punctuation, down to the marks that end a sentence.
                let tail: String = raw.chars().rev().take_while(|c| !c.is_alphanumeric() && *c != '*').collect::<Vec<_>>().into_iter().rev().collect();
                out.extend(tail.chars().filter(|c| matches!(c, '.' | '?' | '!' | '…' | '。' | '？' | '！')));
            }
            out
        }
    }
}

/// The Source Text document of a caption: centred point text in the track's style.
/// [`theme_doc`] of a theme made from the style.
pub fn doc(style: &Style, comp_h: u32, text: &str) -> TextDoc {
    theme_doc(&CaptionTheme::from_style("", style, Animation::default()), comp_h, text)
}

fn text_style(style: &Style, comp_h: u32) -> TextStyle {
    TextStyle {
        family: style.font.clone(),
        style: style.font_style.clone(),
        size: size_px(style, comp_h) as f32,
        tracking: style.tracking as f32,
        caps: Caps::Normal,
        ..Default::default()
    }
}

/// The usable rectangle `[left, top, right, bottom]` (pixels) after the margins and safe zone.
pub fn usable(pl: &Placement, w: u32, h: u32) -> [f64; 4] {
    let (w, h) = (w.max(1) as f64, h.max(1) as f64);
    let [zt, zb, zl, zr] = pl.safe_zone.margins();
    let (sx, sy) = (w / 1080.0, h / 1920.0);
    let left = (zl * sx).max(pl.margin_x * w);
    let right = w - (zr * sx).max(pl.margin_x * w);
    let top = (zt * sy).max(pl.margin_y * h);
    let bottom = h - (zb * sy).max(pl.margin_y * h);
    [left, top, right.max(left + 1.0), bottom.max(top + 1.0)]
}

/// The widest a line may be (pixels), stroke included.
pub fn max_width(pl: &Placement, w: u32, h: u32) -> f64 {
    let [l, _, r, _] = usable(pl, w, h);
    (r - l).min(pl.max_width.clamp(0.1, 1.0) * w as f64).max(1.0)
}

fn measure_cache() -> &'static Mutex<HashMap<(u64, String), f32>> {
    static C: OnceLock<Mutex<HashMap<(u64, String), f32>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The width of `text` set in `style` (cached: the segmenter asks about many candidate lines).
pub fn measure(style: &Style, comp_h: u32, text: &str) -> f64 {
    let ts = text_style(style, comp_h);
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    ts.family.hash(&mut hasher);
    ts.style.hash(&mut hasher);
    ts.size.to_bits().hash(&mut hasher);
    ts.tracking.to_bits().hash(&mut hasher);
    // Han text is set in the CJK language's fallback faces (as the render key has it).
    effectcraft_text::fonts::cjk_fallback_key().hash(&mut hasher);
    let key = (hasher.finish(), text.to_string());
    let lock = || match measure_cache().lock() {
        Ok(c) => c,
        Err(e) => e.into_inner(),
    };
    if let Some(v) = lock().get(&key) {
        return *v as f64;
    }
    // Measured without the lock: a first measure loads fonts, and other threads keep reading.
    let v = effectcraft_text::measure(text, &ts);
    let mut c = lock();
    if c.len() > 100_000 {
        c.clear();
    }
    c.insert(key, v);
    v as f64
}

/// Whether one line of `text` fits the placement's width.
pub fn fits(style: &Style, pl: &Placement, w: u32, h: u32, text: &str) -> bool {
    measure(style, h, text) + stroke_px(style, h) * 2.0 <= max_width(pl, w, h) + 0.5
}

// ---------------------------------------------------------------- quote captions

/// The look of a quote as a caption [`Style`] (size, font, case, spacing). No stroke: the
/// gradient and a soft shadow carry it. the quote theme's [`Style`] view.
pub fn quote_style(q: &QuoteStyle, track: &Style) -> Style {
    CaptionTheme::from_quote(q, track, Animation::default()).to_style()
}

/// Display text of a quote's token: without its quotation marks, in the quote's case.
pub fn quote_display(raw: &str, q: &QuoteStyle, punctuation: bool) -> String {
    theme_display(raw, &CaptionTheme::from_quote(q, &Style::default(), Animation::default()), punctuation)
}

/// A quote's Source Text document: [`doc`] in the quote's look, on its variable font axes.
pub fn quote_doc(q: &QuoteStyle, track: &Style, comp_h: u32, text: &str) -> TextDoc {
    theme_doc(&CaptionTheme::from_quote(q, track, Animation::default()), comp_h, text)
}

/// Whether one line of a quote fits the placement's width.
pub fn quote_fits(q: &QuoteStyle, track: &Style, pl: &Placement, w: u32, h: u32, text: &str) -> bool {
    theme_fits(&CaptionTheme::from_quote(q, track, Animation::default()), pl, w, h, text)
}

// ---------------------------------------------------------------- themes

/// Font size in pixels for a comp height.
pub fn theme_size_px(t: &CaptionTheme, comp_h: u32) -> f64 {
    (t.text.size * comp_h as f64).clamp(4.0, 2000.0)
}

/// Stroke width in pixels for a comp height.
pub fn theme_stroke_px(t: &CaptionTheme, comp_h: u32) -> f64 {
    (t.stroke.width * comp_h as f64).clamp(0.0, 200.0)
}

/// Whether a caption's text is mostly full-width characters (Chinese, Japanese, Korean):
/// their glyphs fill the em box, so a stroke or glow drawn round them reaches into the next one.
pub fn full_width(text: &str) -> bool {
    let (mut wide, mut all) = (0usize, 0usize);
    for c in text.chars().filter(|c| !c.is_whitespace()) {
        all += 1;
        if effectcraft_text::is_cjk(c) {
            wide += 1;
        }
    }
    all > 0 && wide * 2 >= all
}

/// The widest stroke (each side, a fraction of the font size) full-width glyphs take.
pub const FULL_WIDTH_STROKE: f64 = 0.035;
/// The space (1/1000 em) full-width glyphs keep apart beyond their strokes, under a glow.
const FULL_WIDTH_GLOW_GAP: f64 = 40.0;

/// The stroke (pixels, each side) a theme's text gets: full-width text a thinner one.
pub fn text_stroke_px(t: &CaptionTheme, comp_h: u32, text: &str) -> f64 {
    let s = theme_stroke_px(t, comp_h);
    if full_width(text) { s.min(theme_size_px(t, comp_h) * FULL_WIDTH_STROKE) } else { s }
}

/// The tracking (1/1000 em) a theme's text is set with: full-width text keeps its glyphs
/// apart by the stroke on both sides (the theme's and the spoken word's glow) and, under a glow,
/// a little more, so neighbours never overlap.
pub fn text_tracking(t: &CaptionTheme, comp_h: u32, text: &str) -> f64 {
    if !full_width(text) {
        return t.text.tracking;
    }
    let size = theme_size_px(t, comp_h).max(1.0);
    let stroke = text_stroke_px(t, comp_h, text) / size;
    let active = if t.active.look() == effectcraft_project::caption_theme::ActiveKind::Glow { crate::anim::GLOW_WIDTH_FULL } else { 0.0 };
    let glow = if t.glow.on || active > 0.0 { FULL_WIDTH_GLOW_GAP } else { 0.0 };
    t.text.tracking.max(0.0) + 1000.0 * 2.0 * stroke.max(active / 2.0) + glow
}

/// Display text of a token in a theme: its case, the track's punctuation, and without its
/// quotation marks when the theme hides them.
pub fn theme_display(raw: &str, t: &CaptionTheme, punctuation: bool) -> String {
    theme_display_in(raw, t, if punctuation { Punct::Full } else { Punct::Off }, false)
}

/// [`theme_display`] with the punctuation the track shows and whether a sentence
/// starts with this word (Sentence case).
pub fn theme_display_in(raw: &str, t: &CaptionTheme, punct: Punct, starts_sentence: bool) -> String {
    if t.text.hide_quote_marks {
        cased(punctuated(&crate::quotes::strip_marks(raw), punct), t.text.case, starts_sentence).trim().to_string()
    } else {
        cased(punctuated(raw, punct), t.text.case, starts_sentence)
    }
}

/// A caption's Source Text document in a theme: point text in its font (on its variable axes),
/// size, fill (white under a gradient: the gradient overlay colours it), stroke and spacing.
pub fn theme_doc(t: &CaptionTheme, comp_h: u32, text: &str) -> TextDoc {
    check_font(t);
    let size = theme_size_px(t, comp_h);
    // full-width text: a thinner stroke, the glyphs set apart (`text_tracking`).
    let stroke = text_stroke_px(t, comp_h, text);
    let mut d = TextDoc {
        text: text.to_string(),
        font: t.text.font.clone(),
        style: t.text.font_style.clone(),
        variations: t.text.variations.clone(),
        size,
        fill: t.solid(),
        stroke: t.stroke.colour,
        stroke_width: stroke * 2.0,
        apply_fill: true,
        apply_stroke: stroke > 0.0,
        stroke_over_fill: t.stroke.over,
        tracking: text_tracking(t, comp_h, text),
        leading: Some(size * t.text.leading.clamp(0.5, 3.0)),
        justify: match t.text.align {
            Align::Left => Justify::Left,
            Align::Centre => Justify::Center,
            Align::Right => Justify::Right,
        },
        small_caps: t.text.small_caps,
        // Captions keep the round joins every stroke had before upstream's Line
        // Join, whose new documents default to Miter.
        line_join: LineJoin::Round,
        ..Default::default()
    };
    set_line_directions(&mut d);
    d
}

/// Whether a caption line reads right to left as a whole: its first strong letter
/// is right to left (Hebrew, Arabic), the base direction the Unicode bidi rules pick. Latin words
/// and numbers inside it then take their place in the right-to-left order ("שלום New York חברים"
/// starts on the right). [`theme_doc`] gives such a line a Right-to-Left paragraph.
pub fn line_rtl(line: &str) -> bool {
    unicode_bidi::get_base_direction(line) == unicode_bidi::Direction::Rtl
}

/// Each line (paragraph) of a caption document that [`line_rtl`] reads right to
/// left takes a Right-to-Left paragraph direction: the layout's default Left-to-Right one drew a
/// Hebrew line holding Latin words left to right, its first word on the left. A document without
/// such a line is left as it was.
fn set_line_directions(d: &mut TextDoc) {
    let rtl: Vec<bool> = paragraph_ranges(&d.text).map(|p| d.text.get(p.bytes).is_some_and(line_rtl)).collect();
    if !rtl.contains(&true) {
        return;
    }
    let mut paras = d.paras();
    for (p, r) in paras.iter_mut().zip(rtl) {
        if r {
            p.direction = Direction::Rtl;
        }
    }
    d.set_paras(paras);
}

/// The width of `text` set in a theme (cached with [`measure`]'s widths).
pub(crate) fn theme_measure(t: &CaptionTheme, comp_h: u32, text: &str) -> f64 {
    let ts = TextStyle {
        family: t.text.font.clone(),
        style: t.text.font_style.clone(),
        size: theme_size_px(t, comp_h) as f32,
        tracking: text_tracking(t, comp_h, text) as f32, // As `theme_doc` sets it
        caps: if t.text.small_caps { Caps::Small } else { Caps::Normal },
        variations: t.text.variations.clone(),
        ..Default::default()
    };
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (&ts.family, &ts.style, ts.size.to_bits(), ts.tracking.to_bits(), effectcraft_text::fonts::cjk_fallback_key(), "theme").hash(&mut hasher);
    if t.text.small_caps {
        "smcp".hash(&mut hasher);
    }
    for (a, v) in &ts.variations {
        (a, v.to_bits()).hash(&mut hasher);
    }
    let key = (hasher.finish(), text.to_string());
    let lock = || match measure_cache().lock() {
        Ok(c) => c,
        Err(e) => e.into_inner(),
    };
    if let Some(v) = lock().get(&key) {
        return *v as f64;
    }
    // Measured without the lock, as in `measure`.
    let v = effectcraft_text::measure(text, &ts);
    let mut c = lock();
    if c.len() > 100_000 {
        c.clear();
    }
    c.insert(key, v);
    v as f64
}

/// Whether one line of `text` in a theme fits the placement's width.
pub fn theme_fits(t: &CaptionTheme, pl: &Placement, w: u32, h: u32, text: &str) -> bool {
    // A box round the lines takes its padding on each side too.
    let pad = t.background.line_padding() * theme_size_px(t, h);
    theme_measure(t, h, text) + text_stroke_px(t, h, text) * 2.0 + pad * 2.0 <= max_width(pl, w, h) + 0.5
}

fn checked_fonts() -> &'static Mutex<BTreeSet<(String, String)>> {
    static R: OnceLock<Mutex<BTreeSet<(String, String)>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(BTreeSet::new()))
}

/// A theme font that isn't installed is drawn in the bundled Inter (the text layout's fallback);
/// that is logged once per family and style, not per caption.
fn check_font(t: &CaptionTheme) {
    let key = (t.text.font.clone(), t.text.font_style.clone());
    let lock = || match checked_fonts().lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    if lock().contains(&key) {
        return;
    }
    // Resolved without the lock (a first miss scans the system fonts).
    let missing = effectcraft_text::fonts::resolve(&key.0, &key.1).missing;
    let (font, style) = (key.0.clone(), key.1.clone());
    if lock().insert(key) && missing {
        log::warn!("caption theme font \"{font} {style}\" isn't installed: its captions use Inter");
    }
}

/// The theme fonts checked so far that aren't installed (each was logged once).
pub fn missing_fonts() -> Vec<(String, String)> {
    let seen = match checked_fonts().lock() {
        Ok(g) => g.clone(),
        Err(e) => e.into_inner().clone(),
    };
    seen.into_iter().filter(|(f, s)| effectcraft_text::fonts::resolve(f, s).missing).collect()
}

/// Where a laid-out block goes: (position, anchor point) in comp / layer pixels. `bounds` are the
/// text's layer-space bounds `[x0, y0, x1, y1]`; `row` stacks a block above (or below, for Top)
/// others shown at the same time; `height` is a row's height.
pub fn position(pl: &Placement, w: u32, h: u32, bounds: [f64; 4], row: usize, row_h: f64) -> ([f64; 2], [f64; 2]) {
    let [l, t, r, b] = usable(pl, w, h);
    let anchor = [(bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0];
    let half = ((bounds[3] - bounds[1]) / 2.0).max(0.0);
    // The block's edge on the side margin it keeps to.
    let half_w = ((bounds[2] - bounds[0]) / 2.0).max(0.0);
    let x = match pl.h_anchor {
        HAnchor::Centre => (l + r) / 2.0,
        HAnchor::Left => l + half_w,
        HAnchor::Right => r - half_w,
    };
    let shift = row as f64 * row_h;
    let y = match pl.anchor {
        Anchor::Bottom => b - half - shift,
        Anchor::Top => t + half + shift,
        Anchor::Centre => h as f64 / 2.0 - shift,
        Anchor::Custom(f) => (f.clamp(0.0, 1.0) * h as f64 - shift).clamp(t + half, (b - half).max(t + half)),
    };
    ([x, y], anchor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_project::captions::{Mode, SafeZone};

    #[test]
    fn horizontal_defaults_hem_the_bottom() {
        let pl = Placement::for_comp(1920, 1080);
        let [l, _, r, b] = usable(&pl, 1920, 1080);
        assert_eq!((l, r, b), (192.0, 1728.0, 972.0));
        let (pos, anchor) = position(&pl, 1920, 1080, [-300.0, -40.0, 300.0, 10.0], 0, 60.0);
        assert_eq!(anchor, [0.0, -15.0]);
        // The block's bottom sits on the margin.
        assert!((pos[1] + 25.0 - 972.0).abs() < 1e-9);
        assert_eq!(pos[0], 960.0);
    }

    /// Left puts the block's left edge on the left margin, Right its right
    /// edge on the right one; the vertical place doesn't change.
    #[test]
    fn a_block_keeps_to_the_side_its_anchor_names() {
        let mut pl = Placement::for_comp(1920, 1080);
        let bounds = [-250.0, -40.0, 350.0, 10.0];
        let (centre, anchor) = position(&pl, 1920, 1080, bounds, 0, 60.0);
        pl.h_anchor = HAnchor::Left;
        let (left, a) = position(&pl, 1920, 1080, bounds, 0, 60.0);
        assert_eq!(a, anchor);
        assert!((left[0] - anchor[0] + bounds[0] - 192.0).abs() < 1e-9, "{left:?}");
        pl.h_anchor = HAnchor::Right;
        let (right, _) = position(&pl, 1920, 1080, bounds, 0, 60.0);
        assert!((right[0] - anchor[0] + bounds[2] - 1728.0).abs() < 1e-9, "{right:?}");
        assert_eq!((left[1], right[1]), (centre[1], centre[1]));
    }

    /// Small caps set lower-case letters as small capitals: taller than the
    /// x-height, shorter than the capitals (Inter has no `smcp`: capitals scaled down); capitals
    /// stay; and they are measured as small capitals.
    #[test]
    fn small_caps_set_lower_case_at_the_small_caps_height() {
        let mut t = CaptionTheme::default();
        let h = |t: &CaptionTheme, s: &str| {
            let b = effectcraft_text::layout_doc(&theme_doc(t, 1080, s)).bounds;
            b[3] - b[1]
        };
        let (x, cap) = (h(&t, "xxxx"), h(&t, "XXXX"));
        let plain_w = theme_measure(&t, 1080, "xxxx");
        t.text.small_caps = true;
        let sc = h(&t, "xxxx");
        assert!(sc > x + 1.0 && sc < cap - 1.0, "x-height {x}, small caps {sc}, capitals {cap}");
        assert!((h(&t, "XXXX") - cap).abs() < 0.01, "capitals stay");
        assert!((theme_measure(&t, 1080, "xxxx") - plain_w).abs() > 0.5, "measured as small capitals, not from the plain text's cache");
    }

    #[test]
    fn vertical_defaults_use_the_tiktok_zone() {
        let pl = Placement::for_comp(1080, 1920);
        assert_eq!(pl.safe_zone, SafeZone::TikTok);
        let [l, t, r, b] = usable(&pl, 1080, 1920);
        assert_eq!((l, r), (86.4, 916.0));
        assert_eq!((t, b), (200.0, 1550.0));
        assert!((max_width(&pl, 1080, 1920) - 829.6).abs() < 1e-6);
        let (pos, _) = position(&pl, 1080, 1920, [-200.0, -50.0, 200.0, 20.0], 0, 100.0);
        assert!((pos[1] - 1248.0).abs() < 1e-9);
    }

    #[test]
    fn display_text_applies_case_and_punctuation() {
        let s = Style::for_mode(Mode::Short);
        assert_eq!(display("don't,", &s, false), "DON'T");
        assert_eq!(display("well-known.", &s, true), "WELL-KNOWN.");
        assert_eq!(display("東京", &s, true), "東京");
    }

    /// A theme naming a font that isn't installed is drawn in the bundled
    /// Inter, keeps its family (it is used once installed), and is reported once, not per caption.
    #[test]
    fn a_missing_theme_font_draws_in_inter_and_is_reported_once() {
        let mut t = CaptionTheme::default();
        t.text.font = "No Such Family 0870".into();
        let a = theme_doc(&t, 1080, "HELLO THERE");
        let b = theme_doc(&t, 1080, "AGAIN");
        assert_eq!(a.font, "No Such Family 0870");
        let missing: Vec<_> = missing_fonts().into_iter().filter(|(f, _)| f == "No Such Family 0870").collect();
        assert_eq!(missing.len(), 1, "{missing:?}");
        let r = effectcraft_text::fonts::resolve(&a.font, &a.style);
        assert!(r.missing);
        let inter = effectcraft_text::fonts::resolve("Inter", &a.style);
        assert_eq!(r.face, inter.face, "drawn with Inter");
        for d in [a, b] {
            let bounds = effectcraft_text::layout_doc(&d).bounds;
            assert!(bounds[2] - bounds[0] > 10.0, "{bounds:?}");
        }
        // The themes' own fonts: Inter is bundled.
        assert!(!effectcraft_text::fonts::resolve("Inter", "SemiBold").missing);
    }

    /// The old functions are the theme functions over a theme made from the style.
    #[test]
    fn style_and_quote_documents_are_theme_documents() {
        let s = Style::for_mode(Mode::Short);
        let t = CaptionTheme::from_style("", &s, Animation::default());
        assert_eq!(doc(&s, 1920, "HI"), theme_doc(&t, 1920, "HI"));
        assert_eq!(display("don't,", &s, false), theme_display("don't,", &t, false));
        let q = QuoteStyle::default();
        let qt = CaptionTheme::from_quote(&q, &s, Animation::default());
        let d = quote_doc(&q, &s, 1920, "WE WILL");
        assert_eq!(d, theme_doc(&qt, 1920, "WE WILL"));
        assert_eq!((d.fill, d.apply_stroke, d.variations.clone()), ([1.0, 1.0, 1.0, 1.0], false, q.variations.clone()));
        assert_eq!(quote_display("\"We", &q, true), "WE");
        assert_eq!(theme_display("\"We", &qt, true), "WE");
        let mut lower = t.clone();
        lower.text.case = Case::Lower;
        assert_eq!(theme_display("Hello,", &lower, true), "hello,");
    }

    #[test]
    fn a_wider_size_fits_fewer_characters() {
        let pl = Placement::for_comp(1080, 1920);
        let mut s = Style::for_mode(Mode::Short);
        assert!(fits(&s, &pl, 1080, 1920, "TWO WORDS"));
        s.size = 0.09;
        assert!(!fits(&s, &pl, 1080, 1920, "TWO WORDS"));
    }
}
