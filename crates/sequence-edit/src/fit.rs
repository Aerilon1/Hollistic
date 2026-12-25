//! The Scale a clip takes in a sequence of another size (Settings ▸ Editing ▸ Scale
//! Clips to Sequence), and the zoom a clip has on top of it (Auto Reframe keeps a punch-in).

/// A picture format a sequence takes from its first clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipFormat {
    pub width: u32,
    pub height: u32,
    pub pixel_aspect: f64,
    pub frame_rate: effectcraft_time::FrameRate,
}

/// The format sequence `c` takes from `it` when `it` is put into it:
/// `Some` only for a sequence that asks for it (`match_first_clip`) and holds no clip yet, and an
/// item with pictures and a frame rate (a movie, an image sequence, a composition).
pub fn first_clip_format(c: &effectcraft_project::Comp, it: &effectcraft_project::Item) -> Option<ClipFormat> {
    use effectcraft_project::ItemKind;
    if !c.edit.as_ref().is_some_and(|e| e.match_first_clip) || !c.layers.is_empty() {
        return None;
    }
    let (width, height) = it.dimensions().filter(|(w, h)| *w > 0 && *h > 0)?;
    let frame_rate = it.frame_rate().filter(|r| r.as_f64() > 0.0)?;
    let pixel_aspect = match &it.kind {
        ItemKind::Footage(f) => f.pixel_aspect,
        ItemKind::Comp(x) => x.pixel_aspect,
        _ => 1.0,
    };
    Some(ClipFormat { width, height, pixel_aspect: if pixel_aspect > 0.0 { pixel_aspect } else { 1.0 }, frame_rate })
}

/// Give `c` the format `f` and stop matching.
pub fn take_format(c: &mut effectcraft_project::Comp, f: ClipFormat) {
    c.width = f.width;
    c.height = f.height;
    c.pixel_aspect = f.pixel_aspect;
    c.frame_rate = f.frame_rate;
    if let Some(e) = c.edit.as_mut() {
        e.match_first_clip = false;
    }
}

/// How a clip whose picture size differs from its sequence's is scaled when it is added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipFit {
    /// 100 %.
    None,
    /// The whole picture inside the frame.
    Fit,
    /// The frame covered by the picture.
    Fill,
}

impl ClipFit {
    /// `none | fit | fill`.
    pub fn from_id(s: &str) -> Option<ClipFit> {
        match s {
            "none" => Some(ClipFit::None),
            "fit" => Some(ClipFit::Fit),
            "fill" => Some(ClipFit::Fill),
            _ => None,
        }
    }
}

/// The Scale (percent) a `size` picture takes in a `frame` (width, height) sequence: 100 % when
/// the sizes are the same (or either is empty), else as `fit` says.
pub fn clip_scale(fit: ClipFit, size: (u32, u32), frame: (u32, u32)) -> f64 {
    if size == frame || size.0 == 0 || size.1 == 0 || frame.0 == 0 || frame.1 == 0 {
        return 100.0;
    }
    let (kx, ky) = (frame.0 as f64 / size.0 as f64, frame.1 as f64 / size.1 as f64);
    match fit {
        ClipFit::None => 100.0,
        ClipFit::Fit => kx.min(ky) * 100.0,
        ClipFit::Fill => kx.max(ky) * 100.0,
    }
}

/// The zoom `scale` (percent) holds over the clip's own size in a `frame` sequence: `scale` over
/// whichever of 100 %, the Fit and the Fill scales ([`clip_scale`]) it is nearest to (by ratio).
/// A clip added at Fit and punched in to 108 % of it has a zoom of 1.08, and so does one added at
/// 100 % and punched in; a clip already filling the frame has none.
pub fn zoom_over_base(scale: f64, size: (u32, u32), frame: (u32, u32)) -> f64 {
    if !scale.is_finite() || scale <= 0.0 {
        return 1.0;
    }
    let bases = [100.0, clip_scale(ClipFit::Fit, size, frame), clip_scale(ClipFit::Fill, size, frame)];
    let base =
        bases.into_iter().filter(|b| b.is_finite() && *b > 0.0).min_by(|a, b| (scale / a).ln().abs().total_cmp(&(scale / b).ln().abs())).unwrap_or(100.0);
    scale / base
}
