//! The footage frames a render of a comp will ask for, so they can be decoded
//! ahead ([`crate::FootageSource::decode_ahead`]).
//!
//! Only plain footage layers of movies (the [`crate::plain_footage::plain`]: no masks,
//! effects, styles, mattes, frame blending, time-reading processing, proxies or interpretation),
//! of the comp itself (never inside a precomp), drawn at that time ([`crate::Renderer::visible_layers`]:
//! active, with video, solo and the render's guide-layer setting applied). Such a layer's frame is
//! read at its source time as `plain_footage::frame` reads it: reduced at Half / Quarter
//! (`level`), else full size in sRGB.

use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerSource};
use effectcraft_time::Tick;

use crate::Renderer;

/// One frame a render will read: the footage item, its footage, the source time and the
/// reduced level (0: full size, as [`crate::FootageSource::frame_with`] with no size, sRGB).
pub type Ahead<'a> = (ItemId, &'a Footage, Tick, u8);

/// The movie frames the render of comp `comp` at comp time `t` reads through the plain path.
pub fn plain_movie_frames<'a>(r: &Renderer<'a>, comp: ItemId, t: Tick) -> Vec<Ahead<'a>> {
    if !crate::plain_footage::enabled() {
        return vec![];
    }
    let Some(ctx) = r.eval_ctx(comp, t) else { return vec![] };
    let mut out = vec![];
    for layer in r.visible_layers(&ctx) {
        let LayerSource::Footage { item } = &layer.source else { continue };
        let item = &ctx.media_item(layer, *item); // Media Replacement
        let Some(ItemKind::Footage(f)) = r.project.item(*item).map(|i| &i.kind) else { continue };
        // (removed duplicates map the time to another file frame: not planned)
        let movie = f.kind == FootageKind::Video && f.dedup.as_ref().is_none_or(|d| d.kept.is_empty());
        if !movie || !crate::plain_footage::plain(r, &ctx, layer, *item, f) {
            continue;
        }
        let level = r.reduced_level(&ctx, layer, *item, f).unwrap_or(0);
        out.push((*item, f, ctx.source_time(layer), level));
    }
    out
}

/// Hollistic: [`plain_movie_frames`] and the movie frames of footage layers drawn the usual way
/// whose read is predictable ([`Renderer::ahead_frame`]: a Warp Stabilizer or colour effect
/// on a clip, a crop mask): those were decoded inside the render, one after another. Their
/// level carries [`crate::AHEAD_LEVELS8`] when they are read as 8-bit levels.
pub fn movie_frames_ahead<'a>(r: &Renderer<'a>, comp: ItemId, t: Tick) -> Vec<Ahead<'a>> {
    if !crate::plain_footage::enabled() {
        return vec![];
    }
    let Some(ctx) = r.eval_ctx(comp, t) else { return vec![] };
    let mut out = vec![];
    for layer in r.visible_layers(&ctx) {
        let LayerSource::Footage { item } = &layer.source else { continue };
        let item = &ctx.media_item(layer, *item);
        let Some(ItemKind::Footage(f)) = r.project.item(*item).map(|i| &i.kind) else { continue };
        let movie = f.kind == FootageKind::Video && f.dedup.as_ref().is_none_or(|d| d.kept.is_empty());
        if !movie {
            continue;
        }
        if crate::plain_footage::plain(r, &ctx, layer, *item, f) {
            let level = r.reduced_level(&ctx, layer, *item, f).unwrap_or(0);
            out.push((*item, f, ctx.source_time(layer), level));
        } else if let Some(q8) = r.ahead_frame(&ctx, layer, *item, f) {
            out.push((*item, f, ctx.source_time(layer), if q8 { crate::AHEAD_LEVELS8 } else { 0 }));
        }
    }
    out
}
