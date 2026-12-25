// React to (`src/react.rs`). Evaluated after
// prelude.js, not passed through the array-maths rewriter.
//
// `react(value, spec)`: the property's value shaped by what `spec` reacts to (the JSON of
// `effectcraft_render::react::ReactSpec`). Anything the host can't answer gives `value` back.

var __FEATURE = 900, __RSHAPE = 901;

function react(v, spec) {
  v = __v(v);
  if (spec === null || typeof spec !== 'object') return v;
  if (typeof v !== 'number' && !Array.isArray(v)) return v;
  var s = JSON.stringify(spec);
  var raw = __h(__FEATURE, __S.c, __S.l, s, time);
  if (raw === null) return v;
  return __h(__RSHAPE, s, raw, v);
}
