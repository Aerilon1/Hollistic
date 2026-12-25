// Integer atomics for deterministic sums (`fx_sig/atomics.rs`): the prelude of
// every atomics module. Values are quantised to fixed point (`at_q`: round(v · one), ties to
// even) and summed as 64-bit two's complement integers on pairs of u32 words with a carry
// (`at_add`): integer addition is associative, so a sum is the same bits in any order.
//
// Sum `i` lives in words 2i (low) and 2i + 1 (high) of `at_acc`. A kernel may first sum a tile
// in workgroup memory (`atomic<i32>`, its own array) and flush each partial with `at_add_i32`
// (the per-tile scale keeps a partial inside an i32: `Scale::fit_tile`).
//
// Direct3D 12 / FXC: storage atomics become `InterlockedAdd` on a byte-address buffer; no vector
// component is written by a dynamic index.

@group(0) @binding(9) var<storage, read_write> at_acc: array<atomic<u32>>;

// Negate a two's complement (lo, hi) pair.
fn at_neg(q: vec2<u32>) -> vec2<u32> {
    let lo = ~q.x + 1u;
    let hi = ~q.y + select(0u, 1u, lo == 0u);
    return vec2<u32>(lo, hi);
}

// round(v · one) as an i64 (lo, hi). |v · one| must stay below 2^62 (the caller clamps v); a
// value that isn't finite counts as 0.
fn at_q(v: f32, one: f32) -> vec2<u32> {
    let x = round(v * one);
    let bits = bitcast<u32>(x);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return vec2<u32>(0u, 0u);
    }
    let m = abs(x);
    let hi_f = floor(m / 4294967296.0);
    let lo_f = m - hi_f * 4294967296.0;
    let q = vec2<u32>(u32(lo_f), u32(hi_f));
    if (x < 0.0) {
        return at_neg(q);
    }
    return q;
}

// Add the i64 `q` to sum `i`.
fn at_add(i: u32, q: vec2<u32>) {
    let old = atomicAdd(&at_acc[2u * i], q.x);
    // The low word wrapped: carry one into the high word.
    let carry = select(0u, 1u, old + q.x < old);
    let hi = q.y + carry;
    if (hi != 0u) {
        atomicAdd(&at_acc[2u * i + 1u], hi);
    }
}

// Add an i32 (a workgroup partial) to sum `i`.
fn at_add_i32(i: u32, v: i32) {
    at_add(i, vec2<u32>(bitcast<u32>(v), select(0u, 0xffffffffu, v < 0)));
}

// Sum `i` as (lo, hi), once the kernels adding to it have finished.
fn at_get(i: u32) -> vec2<u32> {
    return vec2<u32>(atomicLoad(&at_acc[2u * i]), atomicLoad(&at_acc[2u * i + 1u]));
}

// An i64 (lo, hi) as f32: sign and magnitude, hi · 2^32 + lo.
fn at_f32(q: vec2<u32>) -> f32 {
    let neg = (q.y & 0x80000000u) != 0u;
    var m = q;
    if (neg) {
        m = at_neg(q);
    }
    let v = f32(m.y) * 4294967296.0 + f32(m.x);
    return select(v, -v, neg);
}

// The i64 (lo, hi) is above zero.
fn at_positive(q: vec2<u32>) -> bool {
    return (q.y & 0x80000000u) == 0u && (q.x != 0u || q.y != 0u);
}
