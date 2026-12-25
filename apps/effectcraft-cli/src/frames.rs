//! `render-frames` — many frames of one comp from a single project load, written one PNG
//! each (`--out-dir`) or as one labelled contact sheet (`--out`).
//!
//! ```text
//! effectcraft-cli render-frames --project P.ecproj [--comp C] --times 9.6,23.2 | --frames 10,20 | --every S
//!     [--max-side PX | --scale K] (--out-dir DIR | --out sheet.png [--grid COLS] [--label])
//! ```
//!
//! The label strip under each tile is drawn with the small built-in bitmap font below (no new
//! dependency): the comp name and time, and the comment of the marker at that time, if any.

use image::{Rgba, RgbaImage};
use serde_json::{Value, json};

use crate::{Args, Failure, backend, emit, reference, tool, usage_err, write_line};

/// The comp a frame list is for.
pub(crate) struct CompInfo {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: f64,
}

impl CompInfo {
    pub(crate) fn read(b: &mut effectcraft_automation::Backend, comp: Option<&Value>) -> Result<CompInfo, Failure> {
        let c = tool(b, "get_comp", json!({"comp": comp}))?;
        Ok(CompInfo {
            name: c["name"].as_str().unwrap_or("comp").to_string(),
            width: c["width"].as_u64().unwrap_or(0) as u32,
            height: c["height"].as_u64().unwrap_or(0) as u32,
            fps: c["frameRate"].as_f64().filter(|f| *f > 0.0).unwrap_or(30.0),
            duration: c["duration"].as_f64().unwrap_or(0.0),
        })
    }
}

/// Most times one call may ask for (`--every` on a long comp could otherwise ask for millions).
const MAX_TIMES: usize = 2000;

fn number_list(opt: &str, text: &str) -> Result<Vec<f64>, Failure> {
    text.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| p.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| Failure::Usage(format!("{opt}: not a number: {p}"))))
        .collect()
}

/// The comp times asked for with `--time`, `--times`, `--frames` or `--every`, each checked to lie
/// inside the comp (a time past its end is an error naming it, before anything renders).
pub(crate) fn time_list(args: &Args, comp: &CompInfo) -> Result<Vec<f64>, Failure> {
    let given = ["--time", "--times", "--frames", "--every"].iter().filter(|o| args.opt(o).is_some()).count();
    if given != 1 {
        return usage_err("give exactly one of --time S, --times a,b,c, --frames n,m or --every S");
    }
    let times = if let Some(t) = args.opt("--time") {
        number_list("--time", t)?
    } else if let Some(t) = args.opt("--times") {
        number_list("--times", t)?
    } else if let Some(f) = args.opt("--frames") {
        number_list("--frames", f)?.into_iter().map(|n| n / comp.fps).collect()
    } else {
        let step = args.num("--every").map_err(Failure::Usage)?.unwrap_or(0.0);
        if !(step > 0.0 && step.is_finite()) {
            return usage_err("--every needs a number of seconds above 0");
        }
        let mut v = vec![];
        let mut k = 0u64;
        while (k as f64) * step < comp.duration {
            v.push(k as f64 * step);
            k += 1;
            if v.len() > MAX_TIMES {
                return usage_err(&format!("--every {step} gives more than {MAX_TIMES} times"));
            }
        }
        v
    };
    if times.is_empty() {
        return usage_err("no times given");
    }
    if times.len() > MAX_TIMES {
        return usage_err(&format!("more than {MAX_TIMES} times"));
    }
    for t in &times {
        if *t < 0.0 || *t >= comp.duration {
            return Err(Failure::Error(format!("time {t} s is outside comp \"{}\" (0 to {} s)", comp.name, comp.duration)));
        }
    }
    Ok(times)
}

/// Longest side of the renders: `--max-side`, or `--scale` of the comp's longer side (0 = full).
fn max_side(args: &Args, comp: &CompInfo) -> Result<u32, Failure> {
    let mut m = args.num("--max-side").map_err(Failure::Usage)?.map(|m| m.max(0.0) as u32).unwrap_or(0);
    if let Some(k) = args.num("--scale").map_err(Failure::Usage)? {
        m = (comp.width.max(comp.height) as f64 * k).round().max(1.0) as u32;
    }
    Ok(m)
}

/// A comp name as a file name part.
fn file_part(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    if s.is_empty() { "comp".into() } else { s }
}

/// `<comp>_<time padded>.png`: the time in seconds, zero padded so the files sort in time order.
fn frame_file_name(comp: &str, t: f64) -> String {
    format!("{}_{:09.3}.png", file_part(comp), t)
}

/// The comment of the comp marker at comp time `t` (a marker covers its duration, or one frame).
fn marker_at(markers: &[(f64, f64, String)], t: f64, fps: f64) -> Option<&str> {
    let eps = 0.5 / fps;
    markers.iter().find(|(m, d, c)| !c.is_empty() && t + 1e-9 >= *m && t < m + d.max(1.0 / fps) + eps).map(|(_, _, c)| c.as_str())
}

pub(crate) fn run(args: &Args, json_out: bool) -> Result<(), Failure> {
    let (out_dir, out) = (args.opt("--out-dir"), args.opt("--out"));
    match (out_dir, out) {
        (Some(_), Some(_)) => return usage_err("give --out-dir or --out, not both"),
        (None, None) => return usage_err("render-frames needs --out-dir DIR or --out sheet.png"),
        _ => {}
    }
    if out_dir.is_some() && (args.flag("--label") || args.opt("--grid").is_some()) {
        return usage_err("--grid and --label are for a contact sheet (--out)");
    }
    let cols_arg = match args.opt("--grid") {
        Some(g) => {
            Some(g.parse::<usize>().ok().filter(|c| *c >= 1).ok_or_else(|| Failure::Usage(format!("--grid: a number of columns of 1 or more, not `{g}`")))?)
        }
        None => None,
    };
    let mut b = backend(args, true)?;
    let comp = args.opt("--comp").and_then(reference);
    let info = CompInfo::read(&mut b, comp.as_ref())?;
    let times = time_list(args, &info)?;
    let side = max_side(args, &info)?;
    let markers: Vec<(f64, f64, String)> = match (args.flag("--label"), b.session()) {
        (true, Some(s)) => match s.resolve_comp(comp.as_ref()).ok().and_then(|id| s.project.comp(id)) {
            Some(c) => c.markers.iter().map(|m| (m.time.seconds(), m.duration.seconds(), m.comment.clone())).collect(),
            None => vec![],
        },
        _ => vec![],
    };
    let t0 = std::time::Instant::now();
    let result = if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir).map_err(|e| Failure::Error(format!("cannot create {dir}: {e}")))?;
        let mut files = vec![];
        for t in &times {
            let path = std::path::Path::new(dir).join(frame_file_name(&info.name, *t)).to_string_lossy().into_owned();
            b.render_to_file(comp.as_ref(), Some(*t), side, false, &path)?;
            files.push(json!({"time": t, "file": path}));
        }
        json!({"frames": files})
    } else {
        let sheet_path = out.unwrap_or_default();
        let mut tiles: Vec<RgbaImage> = vec![];
        for t in &times {
            let f = b.render(comp.as_ref(), Some(*t), side)?;
            let img = image::load_from_memory(&f.png).map_err(|e| Failure::Error(format!("the frame at {t} s did not decode: {e}")))?;
            tiles.push(img.to_rgba8());
        }
        let cols = cols_arg.unwrap_or_else(|| (tiles.len() as f64).sqrt().ceil() as usize).clamp(1, tiles.len().max(1));
        let labels: Vec<[String; 2]> =
            times.iter().map(|t| [format!("{}  {t:.3}s", info.name), marker_at(&markers, *t, info.fps).unwrap_or("").to_string()]).collect();
        let (sheet, rects) = contact_sheet(&tiles, cols, args.flag("--label").then_some(&labels[..]))?;
        b.check_output(sheet_path)?;
        sheet.save(sheet_path).map_err(|e| Failure::Error(format!("cannot write {sheet_path}: {e}")))?;
        let tiles_json: Vec<Value> = times.iter().zip(&rects).map(|(t, (x, y, w, h))| json!({"time": t, "x": x, "y": y, "width": w, "height": h})).collect();
        json!({"sheet": sheet_path, "width": sheet.width(), "height": sheet.height(), "columns": cols, "tiles": tiles_json})
    };
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    if json_out {
        emit(&result, true);
    } else {
        match (out_dir, out) {
            (Some(d), _) => say!("rendered {} frames into {d} in {ms:.0} ms", times.len()),
            (_, Some(o)) => say!("rendered {} frames into the contact sheet {o} in {ms:.0} ms", times.len()),
            _ => {}
        }
    }
    Ok(())
}

/// A strip scale for the label text: 1 px per font pixel up to a tile 240 wide, growing with it.
fn text_scale(tile_w: u32) -> u32 {
    (tile_w / 240).clamp(1, 4)
}

/// Height of the label strip under a tile of width `tile_w`: two text lines (comp and time, then
/// the marker) with a pixel of space around each.
pub(crate) fn strip_height(tile_w: u32) -> u32 {
    let s = text_scale(tile_w);
    2 * (7 * s + 2 * s) + s
}

/// The tiles in `cols` columns, each in a cell of the first tile's size plus, with `labels`, a strip
/// holding its two lines of text. The rectangles are each tile's `(x, y, width, height)` in the sheet.
fn contact_sheet(tiles: &[RgbaImage], cols: usize, labels: Option<&[[String; 2]]>) -> Result<(RgbaImage, Vec<(u32, u32, u32, u32)>), Failure> {
    let first = tiles.first().ok_or_else(|| Failure::Error("no frames to put in a sheet".into()))?;
    let (tw, th) = first.dimensions();
    let strip = if labels.is_some() { strip_height(tw) } else { 0 };
    let rows = tiles.len().div_ceil(cols);
    let (cell_h, w, h) = (th + strip, tw as u64 * cols as u64, (th + strip) as u64 * rows as u64);
    if w > 65_535 || h > 65_535 || w * h > 400_000_000 {
        return Err(Failure::Error(format!("the sheet would be {w}x{h} px: use --max-side or --scale for smaller tiles, or more --grid columns")));
    }
    let mut sheet = RgbaImage::from_pixel(w as u32, h as u32, Rgba([24, 24, 24, 255]));
    let mut rects = vec![];
    for (i, tile) in tiles.iter().enumerate() {
        let (x, y) = ((i % cols) as u32 * tw, (i / cols) as u32 * cell_h);
        image::imageops::replace(&mut sheet, tile, x as i64, y as i64);
        if let Some(lines) = labels.and_then(|l| l.get(i)) {
            let s = text_scale(tw);
            for (n, line) in lines.iter().enumerate() {
                draw_text(&mut sheet, x + 2 * s, y + th + s + n as u32 * 9 * s, s, line, tw.saturating_sub(4 * s));
            }
        }
        rects.push((x, y, tw, th));
    }
    Ok((sheet, rects))
}

/// 5x7 glyphs, each row the low five bits (bit 4 is the left pixel). Letters are drawn in capitals;
/// anything not listed is a box.
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        ' ' => [0; 7],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0, 0, 0, 0, 0, 0x0C, 0x0C],
        ',' => [0, 0, 0, 0, 0x0C, 0x04, 0x08],
        ':' => [0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0],
        ';' => [0, 0x0C, 0x0C, 0, 0x0C, 0x04, 0x08],
        '-' => [0, 0, 0, 0x1F, 0, 0, 0],
        '_' => [0, 0, 0, 0, 0, 0, 0x1F],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '\'' => [0x04, 0x04, 0x08, 0, 0, 0, 0],
        '"' => [0x0A, 0x0A, 0, 0, 0, 0, 0],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0, 0x04],
        '=' => [0, 0, 0x1F, 0, 0x1F, 0, 0],
        '+' => [0, 0x04, 0x04, 0x1F, 0x04, 0x04, 0],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        _ => [0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F],
    }
}

/// Draw `text` at (`x`, `y`) in white with each font pixel `scale` px square, cut off at `max_w` px.
fn draw_text(img: &mut RgbaImage, x: u32, y: u32, scale: u32, text: &str, max_w: u32) {
    let advance = 6 * scale;
    for (i, c) in text.chars().enumerate() {
        let gx = x.saturating_add(i as u32 * advance);
        if gx.saturating_add(5 * scale) > x.saturating_add(max_w) {
            break;
        }
        for (row, bits) in glyph(c).iter().enumerate() {
            for col in 0..5u32 {
                if bits & (0x10 >> col) == 0 {
                    continue;
                }
                for dy in 0..scale {
                    for dx in 0..scale {
                        let (px, py) = (gx + col * scale + dx, y + row as u32 * scale + dy);
                        if px < img.width() && py < img.height() {
                            img.put_pixel(px, py, Rgba([235, 235, 235, 255]));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_names_sort_by_time() {
        assert_eq!(frame_file_name("Main Comp", 9.6), "Main_Comp_00009.600.png");
        assert!(frame_file_name("a", 9.6) < frame_file_name("a", 23.2));
    }

    #[test]
    fn a_marker_covers_its_time_and_a_frame() {
        let m = vec![(2.0, 0.0, "hook".to_string()), (5.0, 1.0, "".to_string()), (8.0, 2.0, "long".to_string())];
        assert_eq!(marker_at(&m, 2.0, 25.0), Some("hook"));
        assert_eq!(marker_at(&m, 2.03, 25.0), Some("hook"));
        assert_eq!(marker_at(&m, 3.0, 25.0), None);
        assert_eq!(marker_at(&m, 5.5, 25.0), None, "a marker without a comment says nothing");
        assert_eq!(marker_at(&m, 9.5, 25.0), Some("long"));
    }

    #[test]
    fn the_sheet_is_columns_by_rows_of_tiles_plus_strips() -> Result<(), String> {
        let tile = RgbaImage::from_pixel(100, 60, Rgba([200, 0, 0, 255]));
        let tiles = vec![tile.clone(), tile.clone(), tile];
        let labels: Vec<[String; 2]> = (0..3).map(|i| [format!("Main {i}.0s"), String::new()]).collect();
        let (plain, rects) = contact_sheet(&tiles, 2, None).map_err(|_| "plain contact_sheet failed".to_string())?;
        assert_eq!(plain.dimensions(), (200, 120));
        assert_eq!(rects.get(2), Some(&(0, 60, 100, 60)));
        let (labelled, rects) = contact_sheet(&tiles, 2, Some(&labels)).map_err(|_| "labelled contact_sheet failed".to_string())?;
        assert_eq!(labelled.dimensions(), (200, 2 * (60 + strip_height(100))));
        assert_eq!(rects.get(1), Some(&(100, 0, 100, 60)));
        assert!(labelled.pixels().any(|p| p.0 == [235, 235, 235, 255]), "the label strip has text in it");
        Ok(())
    }
}
