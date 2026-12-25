//! React to's runtime side.
//!
//! `prelude_custom.js` defines `react(value, spec)`, evaluated right after the prelude. It asks
//! the host for the raw signal with op 900 ([`Req::Feature`](crate::host::Req::Feature), memoised
//! like every host request; one request per call, whatever the source) and shapes it with op 901
//! ([`OP_SHAPE`], answered at once: pure maths). The spec, its canonical text and the maths are
//! `effectcraft_render::react`.
//!
//! Budget: the resolver arm reads the audio feature cache, which analyses at most the chunks
//! around `t` (≈ 11 s of sound each, plus the ≤ 2 s smoothing look-back), whatever the file's
//! length, outside the script's counted steps; renders always resolve it, so exports are exact.
//! Without footage (panel contexts) it reads only chunks a render already analysed.

use boa_engine::object::builtins::JsArray;
use boa_engine::{Context, JsResult, JsValue};
use effectcraft_project::{ItemId, LayerId};
use effectcraft_render::react::{self, ReactSpec, Source};
use effectcraft_render::{EvalCtx, source_size};
use effectcraft_time::Tick;

use crate::host::{Own, Resp};

/// The JS side, evaluated after `prelude.js`.
pub(crate) const PRELUDE: &str = include_str!("prelude_custom.js");

/// `__h(901, specJson, raw, value)`: the shaped value (op 900 is the host request).
pub(crate) const OP_SHAPE: i64 = 901;

/// Numbers of a JS number or array of numbers (`None`: anything else).
fn numbers(v: &JsValue, ctx: &mut Context) -> Option<Vec<f64>> {
    if let Some(n) = v.as_number() {
        return Some(vec![n]);
    }
    let arr = JsArray::from_object(v.as_object()?.clone()).ok()?;
    let n = arr.length(ctx).ok()?.min(64);
    (0..n).map(|i| arr.get(i, ctx).ok()?.as_number()).collect()
}

/// Op 901. Bad arguments give back `value` unchanged (never an exception).
pub(crate) fn shape_native(args: &[JsValue], ctx: &mut Context) -> JsResult<JsValue> {
    let value = args.get(3).cloned().unwrap_or_default();
    let spec = args.get(1).and_then(|s| s.as_string()).and_then(|s| serde_json::from_str::<ReactSpec>(&s.to_std_string_escaped()).ok());
    let raw = args.get(2).and_then(|r| numbers(r, ctx));
    let (Some(spec), Some(raw), Some(vals)) = (spec, raw, numbers(&value, ctx)) else { return Ok(value) };
    let out = react::shape(&spec, &raw, &vals);
    if value.is_number() {
        return Ok(out.first().map_or(value, |x| JsValue::from(*x)));
    }
    Ok(JsArray::from_iter(out.into_iter().map(JsValue::from), ctx).into())
}

/// [`Req::Feature`](crate::host::Req::Feature): the raw signal of `spec` (JSON) at comp time `t`
/// for a property of `layer` in `comp`; `Resp::Null` = the static value.
pub(crate) fn resolve(base: &EvalCtx, own: &Own, comp: u64, layer: u64, spec: &str, t: f64) -> Option<Resp> {
    let Ok(spec) = serde_json::from_str::<ReactSpec>(spec) else { return Some(Resp::Null) };
    let c = if comp == base.comp_id.0 { base.comp } else { base.project.comp(ItemId(comp))? };
    let ctx = EvalCtx { comp_id: ItemId(comp), comp: c, time: Tick::from_seconds_f64(t), ..*base };
    let l = if comp == own.comp && layer == own.layer.id.0 { own.layer } else { c.layer(LayerId(layer))? };
    let raw = match &spec.src {
        Source::Luma(src) => {
            let Some(target) = c.layer_by_name(&src.layer) else { return Some(Resp::Null) };
            let [x, y, w, h] = src.rect.unwrap_or_else(|| {
                let (w, h) = source_size(ctx.project, target);
                [0.0, 0.0, f64::from(w), f64::from(h)]
            });
            let Some(rgba) = crate::sample::sample_image(ctx, ItemId(comp), target, [x + w / 2.0, y + h / 2.0], [w / 2.0, h / 2.0], true, t) else {
                return Some(Resp::Null);
            };
            vec![react::luma(rgba)]
        }
        _ => match react::raw(&ctx, l, &spec, t) {
            Ok(v) => v,
            Err(_) => return Some(Resp::Null),
        },
    };
    Some(Resp::List(raw.into_iter().map(Resp::Num).collect()))
}
