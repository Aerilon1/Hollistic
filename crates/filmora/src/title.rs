//! Text titles: a clip's `scriptBuf` (a JSON document of the text and its style).

use serde_json::Value;

use crate::parse::{flag, inner, int, list, num, text};
use crate::{Align, Report, Title};

/// Filmora 13+'s `FontSize` → pixels of the title's view (`ViewSize`). Measured on a Filmora 16
/// render: a size-64 Arial title in a 1920 × 1080 view draws its text 140.8 px high (its line
/// of 40 characters spans 2425 px, which is also the width its box records: `ScaleX` 1.263 × 1920),
/// and the box it records is 3 × the font size high (`ScaleY` 0.1778 × 1080 = 192). Filmora 9's
/// layout gives about the same factor for its default titles (2.35 to 2.45; see `old.rs`).
pub(crate) const PX_PER_FONT_SIZE: f64 = 2.2;

/// A title's name in the project: the first line of its text.
pub(crate) fn name_of(t: &Title) -> String {
    let line = t.text.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("Title");
    let mut name: String = line.chars().take(40).collect();
    if line.chars().count() > 40 {
        name.push('…');
    }
    name
}

/// Filmora stores colours as 24-bit integers, red in the high byte; -1 is white.
pub(crate) fn colour(c: i64, alpha: f64) -> [f32; 4] {
    let c = if c < 0 { 0xFF_FFFF } else { c & 0xFF_FFFF };
    let ch = |shift: i64| ((c >> shift) & 0xFF) as f32 / 255.0;
    [ch(16), ch(8), ch(0), (alpha / 255.0).clamp(0.0, 1.0) as f32]
}

pub(crate) fn title(c: &Value, report: &mut Report) -> Title {
    let mut t = Title {
        text: String::new(),
        font: String::new(),
        bold: false,
        italic: false,
        size: 72.0 * PX_PER_FONT_SIZE,
        view_height: 1080.0,
        color: [1.0; 4],
        stroke: None,
        align: Align::Center,
        position: None,
    };
    let Some(s) = inner(c, "scriptBuf") else {
        report.add("Titles whose text could not be read (shown as “Title”)");
        t.text = "Title".into();
        return t;
    };
    t.text = text(&s, "Text").unwrap_or_default().replace("\r\n", "\n").replace('\r', "\n");
    if let Some((_, h)) = text(&s, "ViewSize").and_then(|v| v.split_once(':')) {
        t.view_height = h.trim().parse::<f64>().ok().filter(|h| h.is_finite() && *h >= 16.0 && *h <= 30_000.0).unwrap_or(1080.0);
    }
    let data = list(&s, "TextData");
    if data.len() > 1 {
        report.add("Titles with several text styles (the first style was used)");
    }
    if let Some(d) = data.first() {
        if t.text.is_empty() {
            t.text = text(d, "CharData").unwrap_or_default().to_string();
        }
        if let Some(b) = d.get("Basic") {
            t.font = text(b, "FontName").unwrap_or_default().to_string();
            t.size = num(b, "FontSize").filter(|v| *v > 0.0).map_or(72.0, |v| v.clamp(1.0, 5000.0)) * PX_PER_FONT_SIZE;
            t.bold = flag(b, "FontBold").unwrap_or(false);
            t.italic = flag(b, "FontItalic").unwrap_or(false);
            let alpha = num(b, "TextAlpha").unwrap_or(255.0);
            if let Some(cv) = list(b, "TextColor").first().and_then(|x| int(x, "Color")) {
                t.color = colour(cv, alpha);
            }
            if list(b, "TextColor").len() > 1 || d.get("Gradient").and_then(|g| flag(g, "Enable")) == Some(true) {
                report.add("Title color gradients (the first color was used)");
            }
        }
        if let Some(bd) = d.get("Border").filter(|b| flag(b, "Enable") == Some(true)) {
            // In the font size's units (scaled with the text).
            let w = num(bd, "Size").unwrap_or(0.0).clamp(0.0, 500.0) * PX_PER_FONT_SIZE;
            if w > 0.0 {
                t.stroke = Some((colour(int(bd, "Color").unwrap_or(0), num(bd, "Alpha").unwrap_or(255.0)), w));
            }
        }
        if d.get("Shadow").and_then(|x| flag(x, "Enable")) == Some(true) {
            report.add("Title shadows");
        }
    }
    if s.get("Glow").and_then(|g| flag(g, "enable")) == Some(true) {
        report.add("Title glow");
    }
    if s.get("Background").and_then(|g| flag(g, "Enable")) == Some(true) {
        report.add("Title backgrounds");
    }
    if s.get("Curve").and_then(|g| flag(g, "Enable")) == Some(true) {
        report.add("Text on a curve (shown straight)");
    }
    if !text(&s, "TemplatePath").unwrap_or_default().is_empty() {
        report.add("Title templates and their animation (the text was kept)");
    }
    t.align = match s.get("Layout").and_then(|l| text(l, "TextAlign")).unwrap_or("center") {
        "left" => Align::Left,
        "right" => Align::Right,
        _ => Align::Center,
    };
    if let (Some(x), Some(y)) = (num(&s, "PosX"), num(&s, "PosY")) {
        t.position = Some((x.clamp(-10.0, 10.0), y.clamp(-10.0, 10.0)));
    }
    if c.get("animation").and_then(|a| int(a, "type")).is_some_and(|ty| ty != 0)
        && c.get("animation").and_then(|a| text(a, "charXml")).is_some_and(|x| !x.contains("Type=\"0\""))
    {
        report.add("Title animations");
    }
    if t.text.trim().is_empty() {
        t.text = " ".into();
    }
    t
}
