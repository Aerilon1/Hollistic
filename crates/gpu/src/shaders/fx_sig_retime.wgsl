// Flow Retime on the GPU compositor (`fx_sig/flow/retime.rs`). Motion Weighted /
// Cel Synth run in the flow module's storage buffers (`fx_sig/flow/synth.rs`); this copies the
// in-between's rgba floats (`data`, 4 per pixel, row by row) into the effect's image.

@compute @workgroup_size(16, 16, 1)
fn fr_store(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = sig_pixel(gid);
    if (p.x < 0) {
        return;
    }
    let w = u32(out_dims().x);
    let i = 4u * (u32(p.y) * w + u32(p.x));
    textureStore(out, p, vec4<f32>(data[i], data[i + 1u], data[i + 2u], data[i + 3u]));
}
