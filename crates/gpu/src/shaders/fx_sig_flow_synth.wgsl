// Flow Retime's synthesis on the GPU (`fx_sig/flow/synth.rs`, `splat.rs`): Cel Synth
// and Motion Weighted of `effectcraft_flow::synth`, with the CPU as the oracle. A module of its
// own after the atomics prelude (`fx_sig_atomics.wgsl`, `fx_sig/atomics.rs`): the estimate's
// module already binds eight storage buffers (the default per-stage limit), so the accumulator
// can't join it. Prefix `ofl_` like the estimate's kernels (each module is its own namespace).
//
// Direct3D 12 / FXC rules as in `fx_sig_flow.wgsl`: no write to a dynamically indexed vector
// component, no function-local arrays, barriers only in uniform control flow.

struct Params {
    u: array<vec4<u32>, 4>,
    f: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> r0: array<f32>;
@group(0) @binding(2) var<storage, read> r1: array<f32>;
@group(0) @binding(3) var<storage, read> r2: array<f32>;
@group(0) @binding(4) var<storage, read> r3: array<f32>;
@group(0) @binding(5) var<storage, read_write> w0: array<f32>;
@group(0) @binding(6) var<storage, read_write> w1: array<f32>;

fn ofl_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

// Bilinear corners of continuous plane coordinates (`fx` = x − 0.5, `fy` = y − 0.5) on a w × h
// grid, edges repeated (as the estimate module's `ofl_bil`).
struct Bil {
    i00: u32,
    i10: u32,
    i01: u32,
    i11: u32,
    tx: f32,
    ty: f32,
};

fn ofl_bil(fx: f32, fy: f32, w: u32, h: u32) -> Bil {
    let x0f = floor(fx);
    let y0f = floor(fy);
    let tx = fx - x0f;
    let ty = fy - y0f;
    let wm = i32(w) - 1;
    let hm = i32(h) - 1;
    let x0 = i32(clamp(x0f, -2.0, f32(w) + 1.0));
    let y0 = i32(clamp(y0f, -2.0, f32(h) + 1.0));
    let xa = u32(clamp(x0, 0, wm));
    let xb = u32(clamp(x0 + 1, 0, wm));
    let ya = u32(clamp(y0, 0, hm));
    let yb = u32(clamp(y0 + 1, 0, hm));
    var b: Bil;
    b.i00 = ya * w + xa;
    b.i10 = ya * w + xb;
    b.i01 = yb * w + xa;
    b.i11 = yb * w + xb;
    b.tx = tx;
    b.ty = ty;
    return b;
}

fn ofl_mix(a: f32, b: f32, c: f32, d: f32, tx: f32, ty: f32) -> f32 {
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    return top + (bot - top) * ty;
}

// Buffers (4 floats per pixel unless said): image = premultiplied rgba; vec = [fw.x,
// fw.y, bw.x, bw.y]; aux = [conf, conf_bw, occ_fw, occ_bw] (occlusion 0 / 1). The splat's sums
// are 64-bit fixed point in `at_acc` (the atomics prelude), 7 per output pixel in the CPU's
// channel order (rgba × weight, confidence × weight, weight, coverage): the same bits in any
// thread order.

fn ofl_mix4(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>, tx: f32, ty: f32) -> vec4<f32> {
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    return top + (bot - top) * ty;
}

fn ofl_r0v(i: u32) -> vec4<f32> {
    return vec4<f32>(r0[4u * i], r0[4u * i + 1u], r0[4u * i + 2u], r0[4u * i + 3u]);
}
fn ofl_r1v(i: u32) -> vec4<f32> {
    return vec4<f32>(r1[4u * i], r1[4u * i + 1u], r1[4u * i + 2u], r1[4u * i + 3u]);
}
fn ofl_r2v(i: u32) -> vec4<f32> {
    return vec4<f32>(r2[4u * i], r2[4u * i + 1u], r2[4u * i + 2u], r2[4u * i + 3u]);
}
fn ofl_r3v(i: u32) -> vec4<f32> {
    return vec4<f32>(r3[4u * i], r3[4u * i + 1u], r3[4u * i + 2u], r3[4u * i + 3u]);
}
fn ofl_w0v(i: u32) -> vec4<f32> {
    return vec4<f32>(w0[4u * i], w0[4u * i + 1u], w0[4u * i + 2u], w0[4u * i + 3u]);
}
fn ofl_put_w0(i: u32, v: vec4<f32>) {
    w0[4u * i] = v.x;
    w0[4u * i + 1u] = v.y;
    w0[4u * i + 2u] = v.z;
    w0[4u * i + 3u] = v.w;
}
fn ofl_put_w1(i: u32, v: vec4<f32>) {
    w1[4u * i] = v.x;
    w1[4u * i + 1u] = v.y;
    w1[4u * i + 2u] = v.z;
    w1[4u * i + 3u] = v.w;
}

// The field (r0 vec, r1 aux, w × h) resampled to W × H with its vectors scaled (`FlowField::
// scaled_to`): u[0] = (w, h, W, H), f[0] = (W / w, H / h) → w0 vec, w1 aux.
@compute @workgroup_size(16, 16, 1)
fn ofl_fscale(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    let ow = P.u[0].z;
    let oh = P.u[0].w;
    if (g.x >= ow || g.y >= oh) {
        return;
    }
    let kx = P.f[0].x;
    let ky = P.f[0].y;
    let sx = (f32(g.x) + 0.5) / kx;
    let sy = (f32(g.y) + 0.5) / ky;
    let k = ofl_bil(clamp(sx - 0.5, 0.0, f32(w - 1u)), clamp(sy - 0.5, 0.0, f32(h - 1u)), w, h);
    let v = ofl_mix4(ofl_r0v(k.i00), ofl_r0v(k.i10), ofl_r0v(k.i01), ofl_r0v(k.i11), k.tx, k.ty);
    let a = ofl_mix4(ofl_r1v(k.i00), ofl_r1v(k.i10), ofl_r1v(k.i01), ofl_r1v(k.i11), k.tx, k.ty);
    let nx = min(u32(max(floor(sx), 0.0)), w - 1u);
    let ny = min(u32(max(floor(sy), 0.0)), h - 1u);
    let near = ofl_r1v(ny * w + nx);
    let o = g.y * ow + g.x;
    ofl_put_w0(o, vec4<f32>(v.x * kx, v.y * ky, v.z * kx, v.w * ky));
    ofl_put_w1(o, vec4<f32>(a.x, a.y, near.z, near.w));
}

// One bilinear corner of a splat: output pixel (ox, oy) of w × h takes footprint `f`.
fn ofl_splat_to(ox: i32, oy: i32, w: u32, h: u32, f: f32, e: f32, one: f32, c: vec4<f32>, q: f32) {
    if (ox < 0 || oy < 0 || ox >= i32(w) || oy >= i32(h)) {
        return;
    }
    let wq = round(e * f * one);
    let cov = round(f * one);
    if (wq <= 0.0 || cov <= 0.0) {
        return;
    }
    let base = 7u * (u32(oy) * w + u32(ox));
    at_add(base, at_q(c.x * wq, 1.0));
    at_add(base + 1u, at_q(c.y * wq, 1.0));
    at_add(base + 2u, at_q(c.z * wq, 1.0));
    at_add(base + 3u, at_q(c.w * wq, 1.0));
    at_add(base + 4u, at_q(q * wq, 1.0));
    at_add(base + 5u, at_q(wq, 1.0));
    at_add(base + 6u, at_q(cov, 1.0));
}

// Forward softmax splat of one side (`flow::splat`): every pixel of r0 (image) moves by t · its
// vector (side 0: A by fw, side 1: B by bw; r1 vec, r2 aux) and lands on the four pixels around
// it with weight exp(z), z = 4·conf − 6·occ clamped ±10. u[0] = (w, h, side), f[0] = (t, one).
@compute @workgroup_size(16, 16, 1)
fn ofl_splat(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let side = P.u[0].z;
    let t = P.f[0].x;
    let one = P.f[0].y;
    let i = g.y * w + g.x;
    // u[0].w = 1: the source pixels r3 marks (the line layer's fill exclusion) don't
    // splat.
    if (P.u[0].w == 1u && r3[i] > 0.5) {
        return;
    }
    let vv = ofl_r1v(i);
    let av = ofl_r2v(i);
    var v = vec2<f32>(vv.x, vv.y);
    var conf = av.x;
    var occ = av.z;
    if (side == 1u) {
        v = vec2<f32>(vv.z, vv.w);
        conf = av.y;
        occ = av.w;
    }
    let px = f32(g.x) + t * v.x;
    let py = f32(g.y) + t * v.y;
    if (!ofl_finite(px) || !ofl_finite(py) || px <= -1.0 || py <= -1.0 || px >= f32(w) || py >= f32(h)) {
        return;
    }
    var cq = 0.0;
    if (ofl_finite(conf)) {
        cq = clamp(conf, 0.0, 1.0);
    }
    var z = 4.0 * cq - select(0.0, 6.0, occ > 0.5);
    z = clamp(z, -10.0, 10.0);
    let e = exp(z);
    let s = ofl_r0v(i);
    var cr = 0.0;
    var cg = 0.0;
    var cb = 0.0;
    var ca = 0.0;
    if (ofl_finite(s.x)) {
        cr = clamp(s.x, -64.0, 64.0);
    }
    if (ofl_finite(s.y)) {
        cg = clamp(s.y, -64.0, 64.0);
    }
    if (ofl_finite(s.z)) {
        cb = clamp(s.z, -64.0, 64.0);
    }
    if (ofl_finite(s.w)) {
        ca = clamp(s.w, -64.0, 64.0);
    }
    let c = vec4<f32>(cr, cg, cb, ca);
    let x0 = floor(px);
    let y0 = floor(py);
    let tx = px - x0;
    let ty = py - y0;
    let ix = i32(x0);
    let iy = i32(y0);
    ofl_splat_to(ix, iy, w, h, (1.0 - tx) * (1.0 - ty), e, one, c, cq);
    ofl_splat_to(ix + 1, iy, w, h, tx * (1.0 - ty), e, one, c, cq);
    ofl_splat_to(ix, iy + 1, w, h, (1.0 - tx) * ty, e, one, c, cq);
    ofl_splat_to(ix + 1, iy + 1, w, h, tx * ty, e, one, c, cq);
}

// A resolved splatted pixel: colour, confidence, coverage (−1: nothing landed).
struct Side {
    c: vec4<f32>,
    conf: f32,
    cover: f32,
};

fn ofl_resolve(i: u32, one: f32) -> Side {
    var s: Side;
    s.c = vec4<f32>(0.0);
    s.conf = 0.0;
    s.cover = -1.0;
    let base = 7u * i;
    let wt = at_get(base + 5u);
    let cv = at_get(base + 6u);
    if (!at_positive(wt) || !at_positive(cv)) {
        return s;
    }
    let d = at_f32(wt);
    s.c = vec4<f32>(at_f32(at_get(base)) / d, at_f32(at_get(base + 1u)) / d, at_f32(at_get(base + 2u)) / d, at_f32(at_get(base + 3u)) / d);
    s.conf = at_f32(at_get(base + 4u)) / d;
    s.cover = at_f32(cv) / one;
    return s;
}

fn ofl_resolve_a(i: u32) -> Side {
    var s: Side;
    s.c = ofl_r0v(i);
    s.conf = r1[2u * i];
    s.cover = r1[2u * i + 1u];
    return s;
}

// Normalise a splat (`Accum::at`). u[0] = (w, h, mode), f[0] = (t, one, min cover, conf floor).
// Mode 0 (side A): → w0 colour, w1 [conf, cover] (2 per pixel). Mode 1 (side B): r0 / r1 side A
// as mode 0 wrote it; the two sides combined (`cel_splat`) → w0 colour, w1 coverage (1 / 0).
@compute @workgroup_size(16, 16, 1)
fn ofl_norm(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    let t = P.f[0].x;
    let one = P.f[0].y;
    let min_cover = P.f[0].z;
    let floor_c = P.f[0].w;
    let b = ofl_resolve(i, one);
    if (P.u[0].z == 0u) {
        ofl_put_w0(i, b.c);
        w1[2u * i] = b.conf;
        w1[2u * i + 1u] = b.cover;
        return;
    }
    let a = ofl_resolve_a(i);
    let has_a = a.cover >= min_cover;
    let has_b = b.cover >= min_cover;
    var out = vec4<f32>(0.0);
    var cov = 1.0;
    if (has_a && has_b) {
        let wa = (1.0 - t) * (a.conf + floor_c) * min(a.cover, 1.0);
        let wb = t * (b.conf + floor_c) * min(b.cover, 1.0);
        let s = wa + wb;
        if (s <= 0.0 || !ofl_finite(s)) {
            out = a.c;
        } else {
            out = (a.c * wa + b.c * wb) / s;
        }
    } else if (has_a) {
        out = a.c;
    } else if (has_b) {
        out = b.c;
    } else {
        cov = 0.0;
    }
    ofl_put_w0(i, out);
    w1[i] = cov;
}

// Pull: one 2× level of covered averages (`fill::Level::half`). u[0] = (fine w, fine h, coarse
// w, coarse h); r0 fine colour, r1 fine coverage → w0 coarse colour, w1 coarse coverage.
@compute @workgroup_size(16, 16, 1)
fn ofl_pp_down(@builtin(global_invocation_id) g: vec3<u32>) {
    let fw = P.u[0].x;
    let fh = P.u[0].y;
    let cw = P.u[0].z;
    let ch = P.u[0].w;
    if (g.x >= cw || g.y >= ch) {
        return;
    }
    var s = vec4<f32>(0.0);
    var ks = 0.0;
    for (var d = 0u; d < 4u; d = d + 1u) {
        let sx = 2u * g.x + (d & 1u);
        let sy = 2u * g.y + (d >> 1u);
        if (sx < fw && sy < fh) {
            let j = sy * fw + sx;
            let k = r1[j];
            s = s + ofl_r0v(j) * k;
            ks = ks + k;
        }
    }
    let o = g.y * cw + g.x;
    var c = vec4<f32>(0.0);
    if (ks > 0.0) {
        c = s / ks;
    }
    ofl_put_w0(o, c);
    w1[o] = min(ks, 1.0);
}

// Push: a fine level's pixels keep their colour by their coverage and take the rest from the
// filled coarser level, bilinear (`fill::pull_push`). u[0] = (fine w, fine h, coarse w, coarse
// h); r0 coarse colour, r1 fine coverage; w0 fine colour (in place).
@compute @workgroup_size(16, 16, 1)
fn ofl_pp_up(@builtin(global_invocation_id) g: vec3<u32>) {
    let fw = P.u[0].x;
    let fh = P.u[0].y;
    let cw = P.u[0].z;
    let ch = P.u[0].w;
    if (g.x >= fw || g.y >= fh) {
        return;
    }
    let i = g.y * fw + g.x;
    let kk = r1[i];
    if (kk >= 1.0) {
        return;
    }
    let fx = clamp((f32(g.x) + 0.5) / 2.0 - 0.5, 0.0, f32(cw - 1u));
    let fy = clamp((f32(g.y) + 0.5) / 2.0 - 0.5, 0.0, f32(ch - 1u));
    let k = ofl_bil(fx, fy, cw, ch);
    let u = ofl_mix4(ofl_r0v(k.i00), ofl_r0v(k.i10), ofl_r0v(k.i01), ofl_r0v(k.i11), k.tx, k.ty);
    let own = ofl_w0v(i);
    ofl_put_w0(i, own * kk + u * (1.0 - kk));
}

var<workgroup> ofl_fs_sum: array<f32, 256>;
var<workgroup> ofl_fs_n: array<f32, 256>;

// The fail-safe's tile statistic (`failsafe::hold_mask`): one workgroup per tile; each pixel
// counts its better direction (max of the confidences whose vector stays in the frame). u[0] =
// (w, h, tile), u[1] = (tiles across, tiles down), f[0] = (hold below); r0 vec, r1 aux → w0 (per
// tile) 1 where the mean is below `hold below`.
@compute @workgroup_size(16, 16, 1)
fn ofl_fs_tile(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    let tile = P.u[0].z;
    let tw = P.u[1].x;
    let th = P.u[1].y;
    var sum = 0.0;
    var n = 0.0;
    let count = tile * tile;
    for (var j = li; j < count; j = j + 256u) {
        let x = wg.x * tile + j % tile;
        let y = wg.y * tile + j / tile;
        if (x < w && y < h && wg.x < tw && wg.y < th) {
            let i = y * w + x;
            let v = ofl_r0v(i);
            let a = ofl_r1v(i);
            let cx = f32(x) + 0.5;
            let cy = f32(y) + 0.5;
            let fpx = cx + v.x;
            let fpy = cy + v.y;
            let bpx = cx + v.z;
            let bpy = cy + v.w;
            let fin = fpx >= 0.0 && fpy >= 0.0 && fpx <= f32(w) && fpy <= f32(h) && ofl_finite(a.x);
            let bin = bpx >= 0.0 && bpy >= 0.0 && bpx <= f32(w) && bpy <= f32(h) && ofl_finite(a.y);
            if (fin && bin) {
                sum = sum + max(a.x, a.y);
                n = n + 1.0;
            } else if (fin) {
                sum = sum + a.x;
                n = n + 1.0;
            } else if (bin) {
                sum = sum + a.y;
                n = n + 1.0;
            }
        }
    }
    ofl_fs_sum[li] = sum;
    ofl_fs_n[li] = n;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (li < s) {
            ofl_fs_sum[li] = ofl_fs_sum[li] + ofl_fs_sum[li + s];
            ofl_fs_n[li] = ofl_fs_n[li] + ofl_fs_n[li + s];
        }
        workgroupBarrier();
    }
    if (li == 0u && wg.x < tw && wg.y < th) {
        let total = ofl_fs_n[0];
        let low = total > 0.0 && ofl_fs_sum[0] / total < P.f[0].x;
        w0[wg.y * tw + wg.x] = select(0.0, 1.0, low);
    }
}

// How well Cel Synth's two splats agree per pixel (`synth::agreement`, the hold's
// `HoldRule::Disagreement`): after side B's normalisation, the accumulator still holds side B; r0
// side A's colour, r1 side A's [conf, cover] (`ofl_norm` mode 0) → w0 exp(−(d / σ)²) of the largest
// channel difference where both sides reach, −1 elsewhere. u[0] = (w, h), f[0] = (one, min cover,
// σ).
@compute @workgroup_size(16, 16, 1)
fn ofl_agree(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    let min_cover = P.f[0].y;
    let b = ofl_resolve(i, P.f[0].x);
    let a_cover = r1[2u * i + 1u];
    if (!(a_cover >= min_cover) || !(b.cover >= min_cover)) {
        w0[i] = -1.0;
        return;
    }
    let d = abs(ofl_r0v(i) - b.c);
    let m = max(max(d.x, d.y), max(d.z, d.w)) / P.f[0].z;
    var q = 0.0;
    if (ofl_finite(m)) {
        q = exp(-m * m);
    }
    w0[i] = q;
}

// `ofl_fs_tile` from a per-pixel quality (`failsafe::hold_mask_of`): r0 quality
// (negative: no information) → w0 (per tile) 1 where the mean of the rest is below `hold below`.
// u[0] = (w, h, tile), u[1] = (tiles across, tiles down), f[0] = (hold below).
@compute @workgroup_size(16, 16, 1)
fn ofl_fs_tile_q(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    let tile = P.u[0].z;
    let tw = P.u[1].x;
    let th = P.u[1].y;
    var sum = 0.0;
    var n = 0.0;
    let count = tile * tile;
    for (var j = li; j < count; j = j + 256u) {
        let x = wg.x * tile + j % tile;
        let y = wg.y * tile + j / tile;
        if (x < w && y < h && wg.x < tw && wg.y < th) {
            let q = r0[y * w + x];
            if (q >= 0.0 && ofl_finite(q)) {
                sum = sum + q;
                n = n + 1.0;
            }
        }
    }
    ofl_fs_sum[li] = sum;
    ofl_fs_n[li] = n;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (li < s) {
            ofl_fs_sum[li] = ofl_fs_sum[li] + ofl_fs_sum[li + s];
            ofl_fs_n[li] = ofl_fs_n[li] + ofl_fs_n[li + s];
        }
        workgroupBarrier();
    }
    if (li == 0u && wg.x < tw && wg.y < th) {
        let total = ofl_fs_n[0];
        let low = total > 0.0 && ofl_fs_sum[0] / total < P.f[0].x;
        w0[wg.y * tw + wg.x] = select(0.0, 1.0, low);
    }
}

// The held tiles: the low ones grown by one tile (3 × 3). u[1] = (tiles across, tiles down); r0
// low → w0 held.
@compute @workgroup_size(16, 16, 1)
fn ofl_fs_dilate(@builtin(global_invocation_id) g: vec3<u32>) {
    let tw = P.u[1].x;
    let th = P.u[1].y;
    if (g.x >= tw || g.y >= th) {
        return;
    }
    var held = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let x = i32(g.x) + dx;
            let y = i32(g.y) + dy;
            if (x >= 0 && y >= 0 && x < i32(tw) && y < i32(th)) {
                if (r0[u32(y) * tw + u32(x)] > 0.5) {
                    held = 1.0;
                }
            }
        }
    }
    w0[g.y * tw + g.x] = held;
}

// The hold: the nearer drawing (r1) where a tile is held, feathered over `feather` px outside it
// (`failsafe::apply`). u[0] = (w, h, tile), u[1] = (tiles across, tiles down, reach, span), f[0]
// = (feather); r0 held → w0 the synthesis, in place.
@compute @workgroup_size(16, 16, 1)
fn ofl_failsafe(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let tile = P.u[0].z;
    let tw = P.u[1].x;
    let th = P.u[1].y;
    let reach = P.u[1].z;
    let span = i32(P.u[1].w);
    let feather = P.f[0].x;
    let tx = g.x / tile;
    let ty = g.y / tile;
    var m = 0.0;
    if (r0[ty * tw + tx] > 0.5) {
        m = 1.0;
    } else if (reach > 0u) {
        let cx = f32(g.x) + 0.5;
        let cy = f32(g.y) + 0.5;
        for (var dy = -span; dy <= span; dy = dy + 1) {
            for (var dx = -span; dx <= span; dx = dx + 1) {
                let ux = i32(tx) + dx;
                let uy = i32(ty) + dy;
                if (ux >= 0 && uy >= 0 && ux < i32(tw) && uy < i32(th)) {
                    if (r0[u32(uy) * tw + u32(ux)] > 0.5) {
                        let x0 = f32(u32(ux) * tile);
                        let y0 = f32(u32(uy) * tile);
                        let x1 = f32(min((u32(ux) + 1u) * tile, w));
                        let y1 = f32(min((u32(uy) + 1u) * tile, h));
                        let ddx = max(max(x0 - cx, cx - x1), 0.0);
                        let ddy = max(max(y0 - cy, cy - y1), 0.0);
                        let d = sqrt(ddx * ddx + ddy * ddy);
                        m = max(m, clamp(1.0 - d / feather, 0.0, 1.0));
                    }
                }
            }
        }
    }
    let i = g.y * w + g.x;
    if (m >= 1.0) {
        ofl_put_w0(i, ofl_r1v(i));
    } else if (m > 0.0) {
        let p = ofl_w0v(i);
        ofl_put_w0(i, p + (ofl_r1v(i) - p) * m);
    }
}

// Motion Weighted (`synth::motion_weighted`): A gathered at x − t·fw(x), B at x + (1 − t)·fw(x),
// bilinear with edges clamped, blended by t and the confidence at each sample. u[0] = (w, h),
// f[0] = (t, conf floor); r0 A, r1 B, r2 vec, r3 aux → w0.
@compute @workgroup_size(16, 16, 1)
fn ofl_mw(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let t = P.f[0].x;
    let floor_c = P.f[0].y;
    let i = g.y * w + g.x;
    let v = ofl_r2v(i);
    let cx = f32(g.x) + 0.5;
    let cy = f32(g.y) + 0.5;
    let ax = cx - t * v.x;
    let ay = cy - t * v.y;
    let bx = cx + (1.0 - t) * v.x;
    let by = cy + (1.0 - t) * v.y;
    let ka = ofl_bil(ax - 0.5, ay - 0.5, w, h);
    let kb = ofl_bil(bx - 0.5, by - 0.5, w, h);
    let pa = ofl_mix4(ofl_r0v(ka.i00), ofl_r0v(ka.i10), ofl_r0v(ka.i01), ofl_r0v(ka.i11), ka.tx, ka.ty);
    let pb = ofl_mix4(ofl_r1v(kb.i00), ofl_r1v(kb.i10), ofl_r1v(kb.i01), ofl_r1v(kb.i11), kb.tx, kb.ty);
    let qa = ofl_mix(r3[4u * ka.i00], r3[4u * ka.i10], r3[4u * ka.i01], r3[4u * ka.i11], ka.tx, ka.ty);
    let qb = ofl_mix(r3[4u * kb.i00 + 1u], r3[4u * kb.i10 + 1u], r3[4u * kb.i01 + 1u], r3[4u * kb.i11 + 1u], kb.tx, kb.ty);
    var ca = 0.0;
    if (ofl_finite(qa)) {
        ca = clamp(qa, 0.0, 1.0);
    }
    var cb = 0.0;
    if (ofl_finite(qb)) {
        cb = clamp(qb, 0.0, 1.0);
    }
    let wa = (1.0 - t) * (ca + floor_c);
    let wb = t * (cb + floor_c);
    let s = wa + wb;
    var out = pa;
    if (s > 0.0 && ofl_finite(s)) {
        out = (pa * wa + pb * wb) / s;
    }
    ofl_put_w0(i, out);
}

// ---------------------------------------------------------------- Cel Synth's palette snap

// `flow::palette` on the GPU: per 32 px tile the 8 most populous colours of both drawings
// (`ofl_palette_build`), then the gated snap (`ofl_palette_snap`). The same f32 arithmetic as the
// CPU's per pixel (Lab with `pow` for the cube root).

fn ofl_lin(v: f32) -> f32 {
    if (v <= 0.04045) {
        return v / 12.92;
    }
    return pow((v + 0.055) / 1.055, 2.4);
}

fn ofl_labf(t: f32) -> f32 {
    if (t > 0.008856) {
        return pow(t, 1.0 / 3.0);
    }
    return 7.787 * t + 16.0 / 116.0;
}

// CIE Lab (D65) of a straight colour read as sRGB (`quantize::lab`).
fn ofl_lab(c: vec3<f32>) -> vec3<f32> {
    let r = ofl_lin(clamp(c.x, 0.0, 1.0));
    let g = ofl_lin(clamp(c.y, 0.0, 1.0));
    let b = ofl_lin(clamp(c.z, 0.0, 1.0));
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.072175 * b;
    let z = (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883;
    let fx = ofl_labf(x);
    let fy = ofl_labf(y);
    let fz = ofl_labf(z);
    return vec3<f32>(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz));
}

fn ofl_de2(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let d = a - b;
    return d.x * d.x + d.y * d.y + d.z * d.z;
}

// The straight colour of a premultiplied pixel, clamped to 0..1 (`palette::straight`).
fn ofl_straight(p: vec4<f32>) -> vec3<f32> {
    if (!ofl_finite(p.w) || p.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let x = p.x / p.w;
    let y = p.y / p.w;
    let z = p.z / p.w;
    return vec3<f32>(select(0.0, clamp(x, 0.0, 1.0), ofl_finite(x)), select(0.0, clamp(y, 0.0, 1.0), ofl_finite(y)), select(0.0, clamp(z, 0.0, 1.0), ofl_finite(z)));
}

fn ofl_clampi(v: i32, n: u32) -> u32 {
    return u32(clamp(v, 0, i32(n) - 1));
}

// The palette snap's flatness gate (`palette::one_index`): the 3 × 3 of one
// drawing's palette indices around (x, y) (edges repeated) is one index; r3 from `base` holds A's
// index + 256 × B's per pixel, `shift` 0 picks A's, 8 B's.
fn ofl_one_index(base: u32, shift: u32, x: i32, y: i32, w: u32, h: u32) -> bool {
    let first = (u32(r3[base + ofl_clampi(y, h) * w + ofl_clampi(x, w)]) >> shift) & 255u;
    var same = true;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let yy = ofl_clampi(y + dy, h);
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let xx = ofl_clampi(x + dx, w);
            if (((u32(r3[base + yy * w + xx]) >> shift) & 255u) != first) {
                same = false;
            }
        }
    }
    return same;
}

// The pixel continuous position v falls in on an n-pixel axis (clamped; not a number: 0).
fn ofl_cell(v: f32, n: u32) -> i32 {
    if (!ofl_finite(v)) {
        return 0;
    }
    return i32(clamp(floor(v), 0.0, f32(n - 1u)));
}

var<workgroup> ofl_pb_hist: array<atomic<u32>, 128>;
var<workgroup> ofl_pb_lab: array<vec4<f32>, 128>;
var<workgroup> ofl_pb_rgb: array<vec4<f32>, 128>;

// One workgroup per 32 × 32 tile (`palette::palettes`): the tile's pixels counted by palette
// index (A's, then B's: an integer histogram in workgroup memory), the counted colours merged in
// that order (dE76 <= 4 joins the first cluster near it) and the 8 most populous kept (ties to the
// earlier). u[0] = (w, h, tiles across, tiles down); r0 A's indices, r1 B's, r2 the entries (A's
// 64 then B's 64: L, a, b, valid, r, g, b, 0) → w0 per tile 8 slots (L, a, b, present, r, g, b, 0),
// then per pixel A's index + 256 × B's (`ofl_palette_snap`'s flatness gate).
@compute @workgroup_size(16, 16, 1)
fn ofl_palette_build(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    let tw = P.u[0].z;
    let th = P.u[0].w;
    if (li < 128u) {
        atomicStore(&ofl_pb_hist[li], 0u);
    }
    workgroupBarrier();
    for (var j = li; j < 1024u; j = j + 256u) {
        let x = wg.x * 32u + j % 32u;
        let y = wg.y * 32u + j / 32u;
        if (x < w && y < h) {
            let i = y * w + x;
            let ia = u32(max(r0[i], 0.0));
            let ib = u32(max(r1[i], 0.0));
            if (ia < 64u && r2[ia * 8u + 3u] > 0.5) {
                atomicAdd(&ofl_pb_hist[ia], 1u);
            }
            if (ib < 64u && r2[(64u + ib) * 8u + 3u] > 0.5) {
                atomicAdd(&ofl_pb_hist[64u + ib], 1u);
            }
            w0[tw * th * 64u + i] = f32(min(ia, 255u) + 256u * min(ib, 255u));
        }
    }
    workgroupBarrier();
    if (li != 0u || wg.x >= tw || wg.y >= th) {
        return;
    }
    var nc = 0u;
    for (var k = 0u; k < 128u; k = k + 1u) {
        let n = atomicLoad(&ofl_pb_hist[k]);
        if (n == 0u) {
            continue;
        }
        let e = k * 8u;
        let l = vec3<f32>(r2[e], r2[e + 1u], r2[e + 2u]);
        var found = 128u;
        for (var c = 0u; c < nc; c = c + 1u) {
            if (ofl_de2(ofl_pb_lab[c].xyz, l) <= 16.0) {
                found = c;
                break;
            }
        }
        if (found < 128u) {
            let q = ofl_pb_lab[found];
            ofl_pb_lab[found] = vec4<f32>(q.xyz, q.w + f32(n));
        } else {
            ofl_pb_lab[nc] = vec4<f32>(l, f32(n));
            ofl_pb_rgb[nc] = vec4<f32>(r2[e + 4u], r2[e + 5u], r2[e + 6u], 0.0);
            nc = nc + 1u;
        }
    }
    let base = (wg.y * tw + wg.x) * 64u;
    for (var s = 0u; s < 8u; s = s + 1u) {
        var best = 128u;
        var bc = 0.0;
        for (var c = 0u; c < nc; c = c + 1u) {
            let q = ofl_pb_lab[c].w;
            if (q > bc) {
                bc = q;
                best = c;
            }
        }
        let o = base + s * 8u;
        var lab = vec4<f32>(0.0);
        var rgb = vec4<f32>(0.0);
        if (best < 128u) {
            let q = ofl_pb_lab[best];
            lab = vec4<f32>(q.xyz, 1.0);
            rgb = vec4<f32>(ofl_pb_rgb[best].xyz, 0.0);
            ofl_pb_lab[best] = vec4<f32>(q.xyz, 0.0);
        }
        w0[o] = lab.x;
        w0[o + 1u] = lab.y;
        w0[o + 2u] = lab.z;
        w0[o + 3u] = lab.w;
        w0[o + 4u] = rgb.x;
        w0[o + 5u] = rgb.y;
        w0[o + 6u] = rgb.z;
        w0[o + 7u] = 0.0;
    }
}

// The snap (`palette::snap_pixel`), in place on w0's colour: the tile's nearest colour within
// dE `tol`, where A around x - t fw(x) or B around x + (1 - t) fw(x) is flat (its
// 3 × 3 is one palette index) and the colour is nearer to what they show there than the pixel is.
// u[0] = (w, h, tiles across, tiles down), f[0] = (t, tol); r0 A, r1 B, r2 vec, r3 the tiles'
// palettes then the per-pixel indices (`ofl_palette_build`).
@compute @workgroup_size(16, 16, 1)
fn ofl_palette_snap(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let tw = P.u[0].z;
    let t = P.f[0].x;
    let tol = P.f[0].y;
    let i = g.y * w + g.x;
    let px = ofl_w0v(i);
    let alpha = px.w;
    if (!(ofl_finite(alpha) && alpha > 1e-6) || !(tol > 0.0)) {
        return;
    }
    let base = ((g.y / 32u) * tw + g.x / 32u) * 64u;
    let c = ofl_lab(ofl_straight(px));
    var best = 8u;
    var bd = 0.0;
    for (var s = 0u; s < 8u; s = s + 1u) {
        let o = base + s * 8u;
        if (r3[o + 3u] > 0.5) {
            let d = ofl_de2(c, vec3<f32>(r3[o], r3[o + 1u], r3[o + 2u]));
            if (best == 8u || d < bd) {
                best = s;
                bd = d;
            }
        }
    }
    if (best == 8u || bd > tol * tol) {
        return;
    }
    let o = base + best * 8u;
    let pl = vec3<f32>(r3[o], r3[o + 1u], r3[o + 2u]);
    let v = ofl_r2v(i);
    let cx = f32(g.x) + 0.5;
    let cy = f32(g.y) + 0.5;
    let pax = cx - t * v.x;
    let pay = cy - t * v.y;
    let pbx = cx + (1.0 - t) * v.x;
    let pby = cy + (1.0 - t) * v.y;
    let ax = ofl_cell(pax, w);
    let ay = ofl_cell(pay, h);
    let bx = ofl_cell(pbx, w);
    let by = ofl_cell(pby, h);
    let idx = P.u[0].z * P.u[0].w * 64u;
    if (!ofl_one_index(idx, 0u, ax, ay, w, h) && !ofl_one_index(idx, 8u, bx, by, w, h)) {
        return;
    }
    // What the drawings show there, bilinear (`Image::sample_bilinear_clamped`).
    let ka = ofl_bil(select(0.0, pax, ofl_finite(pax)) - 0.5, select(0.0, pay, ofl_finite(pay)) - 0.5, w, h);
    let kb = ofl_bil(select(0.0, pbx, ofl_finite(pbx)) - 0.5, select(0.0, pby, ofl_finite(pby)) - 0.5, w, h);
    let sa = ofl_mix4(ofl_r0v(ka.i00), ofl_r0v(ka.i10), ofl_r0v(ka.i01), ofl_r0v(ka.i11), ka.tx, ka.ty);
    let sb = ofl_mix4(ofl_r1v(kb.i00), ofl_r1v(kb.i10), ofl_r1v(kb.i01), ofl_r1v(kb.i11), kb.tx, kb.ty);
    let la = ofl_lab(ofl_straight(sa));
    let lb = ofl_lab(ofl_straight(sb));
    let d_out = min(ofl_de2(c, la), ofl_de2(c, lb));
    let d_p = min(ofl_de2(pl, la), ofl_de2(pl, lb));
    // SNAP_MARGIN (1 dE squared).
    if (d_p + 1.0 < d_out) {
        ofl_put_w0(i, vec4<f32>(r3[o + 4u] * alpha, r3[o + 5u] * alpha, r3[o + 6u] * alpha, alpha));
    }
}

// ---------------------------------------------------------------- Cel Synth's line layer

// `flow::line_layer` on the GPU: the side's centre-line points land in the cell their moved
// centre falls in (`ofl_line_splat`, the largest id kept: an integer max), each output pixel takes
// the landed point (and its centre-line links) that covers it most (`ofl_line_thin`), and the
// layer is composited over the fill (`ofl_line_comp`). Bindings of the first two: r0 vec, r1 the
// side's radius per pixel (0: no point), r2 its shift flags (1: half a pixel right, 2: down);
// u[0] = (w, h, side 0 A / 1 B), f[0] = (tau); the cell grid is the accumulator's first w × h words.

fn ofl_line_vec(i: u32, side: u32) -> vec2<f32> {
    let v = ofl_r0v(i);
    if (side == 1u) {
        return vec2<f32>(v.z, v.w);
    }
    return vec2<f32>(v.x, v.y);
}

// Where point i (of a w-wide side) lands (`line_layer::landed`).
fn ofl_line_pos(i: u32, w: u32, side: u32, tau: f32) -> vec2<f32> {
    let f = u32(max(r2[i], 0.0));
    let sx = select(0.5, 1.0, (f & 1u) != 0u);
    let sy = select(0.5, 1.0, (f & 2u) != 0u);
    let v = ofl_line_vec(i, side);
    return vec2<f32>(f32(i % w) + sx + tau * v.x, f32(i / w) + sy + tau * v.y);
}

fn ofl_line_point(x: i32, y: i32, w: u32, h: u32) -> bool {
    if (x < 0 || y < 0 || x >= i32(w) || y >= i32(h)) {
        return false;
    }
    return r1[u32(y) * w + u32(x)] > 0.0;
}

// Link k of the 8 (`line_layer::LINKS`: the axis ones, then the diagonals).
fn ofl_line_link(k: u32) -> vec2<i32> {
    switch k {
        case 0u: {
            return vec2<i32>(1, 0);
        }
        case 1u: {
            return vec2<i32>(0, 1);
        }
        case 2u: {
            return vec2<i32>(-1, 0);
        }
        case 3u: {
            return vec2<i32>(0, -1);
        }
        case 4u: {
            return vec2<i32>(1, 1);
        }
        case 5u: {
            return vec2<i32>(-1, 1);
        }
        case 6u: {
            return vec2<i32>(-1, -1);
        }
        default: {
            return vec2<i32>(1, -1);
        }
    }
}

fn ofl_segdist(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let ux = bx - ax;
    let uy = by - ay;
    let vx = px - ax;
    let vy = py - ay;
    let l2 = ux * ux + uy * uy;
    var k = 0.0;
    if (l2 > 0.0) {
        k = clamp((vx * ux + vy * uy) / l2, 0.0, 1.0);
    }
    let dx = vx - k * ux;
    let dy = vy - k * uy;
    return sqrt(dx * dx + dy * dy);
}

// The distance from (px, py) to moved point `src` and its moved centre-line links
// (`line_layer::reach`).
fn ofl_line_reach(src: u32, px: f32, py: f32, w: u32, h: u32, side: u32, tau: f32) -> f32 {
    let q = ofl_line_pos(src, w, side, tau);
    let ex = px - q.x;
    let ey = py - q.y;
    var d = sqrt(ex * ex + ey * ey);
    let x = i32(src % w);
    let y = i32(src / w);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let l = ofl_line_link(k);
        if (!ofl_line_point(x + l.x, y + l.y, w, h)) {
            continue;
        }
        if (k >= 4u && (ofl_line_point(x + l.x, y, w, h) || ofl_line_point(x, y + l.y, w, h))) {
            continue;
        }
        let j = u32(y + l.y) * w + u32(x + l.x);
        let qj = ofl_line_pos(j, w, side, tau);
        d = min(d, ofl_segdist(px, py, q.x, q.y, qj.x, qj.y));
    }
    return d;
}

@compute @workgroup_size(16, 16, 1)
fn ofl_line_splat(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    if (!(r1[i] > 0.0)) {
        return;
    }
    let q = ofl_line_pos(i, w, P.u[0].z, P.f[0].x);
    if (!ofl_finite(q.x) || !ofl_finite(q.y) || q.x < 0.0 || q.y < 0.0 || q.x >= f32(w) || q.y >= f32(h)) {
        return;
    }
    let cell = min(u32(q.y), h - 1u) * w + min(u32(q.x), w - 1u);
    atomicMax(&at_acc[cell], i + 1u);
}

// → w0 coverage, w1 the covering point's id (source pixel + 1, as f32; 0: none).
@compute @workgroup_size(16, 16, 1)
fn ofl_line_thin(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let side = P.u[0].z;
    let tau = P.f[0].x;
    let px = f32(g.x) + 0.5;
    let py = f32(g.y) + 0.5;
    var best = 0.0;
    var bid = 0u;
    for (var dy = -4; dy <= 4; dy = dy + 1) {
        let yy = i32(g.y) + dy;
        if (yy < 0 || yy >= i32(h)) {
            continue;
        }
        for (var dx = -4; dx <= 4; dx = dx + 1) {
            let xx = i32(g.x) + dx;
            if (xx < 0 || xx >= i32(w)) {
                continue;
            }
            let k = atomicLoad(&at_acc[u32(yy) * w + u32(xx)]);
            if (k == 0u) {
                continue;
            }
            let src = k - 1u;
            let d = ofl_line_reach(src, px, py, w, h, side, tau);
            // `line_layer::FRINGE` (1 px past the radius).
            let c = clamp(r1[src] + 1.0 - d, 0.0, 1.0);
            if (c > best || (c == best && c > 0.0 && k < bid)) {
                best = c;
                bid = k;
            }
        }
    }
    let i = g.y * w + g.x;
    w0[i] = best;
    w1[i] = select(0.0, f32(bid), best > 0.0);
}

// The layer over the fill, in place on w0's colour (`line_layer::composite`): the side's frame
// sampled where the covering point's motion brings the pixel from. u[0] = (w, h, side), f[0] =
// (tau); r0 coverage, r1 id, r2 the side's frame, r3 vec.
@compute @workgroup_size(16, 16, 1)
fn ofl_line_comp(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = P.u[0].x;
    let h = P.u[0].y;
    if (g.x >= w || g.y >= h) {
        return;
    }
    let i = g.y * w + g.x;
    let c = r0[i];
    let id = u32(max(r1[i], 0.0));
    if (!(c > 0.0) || id == 0u) {
        return;
    }
    let vq = ofl_r3v(id - 1u);
    var v = vec2<f32>(vq.x, vq.y);
    if (P.u[0].z == 1u) {
        v = vec2<f32>(vq.z, vq.w);
    }
    let tau = P.f[0].x;
    let sx = f32(g.x) + 0.5 - tau * v.x;
    let sy = f32(g.y) + 0.5 - tau * v.y;
    if (!ofl_finite(sx) || !ofl_finite(sy)) {
        return;
    }
    let k = ofl_bil(sx - 0.5, sy - 0.5, w, h);
    let lc = ofl_mix4(ofl_r2v(k.i00), ofl_r2v(k.i10), ofl_r2v(k.i01), ofl_r2v(k.i11), k.tx, k.ty);
    let px = ofl_w0v(i);
    ofl_put_w0(i, px * (1.0 - c) + lc * c);
}
