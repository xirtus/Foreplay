// SPDX-License-Identifier: MPL-2.0
// Tessera scatter: built-in outdoor light around the caller's `scatter_material`.

@fragment
fn fs_main(i: VsOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
    let m = scatter_material(surface_of(i, ff));   // rgb albedo (linear), a = ambient occlusion
    let n = facing_normal(i, ff);
    let two_sided = (protos[i.seed_proto.y].flags & 1u) != 0u;
    let l = normalize(frame.sun_dir.xyz);
    let ndl = dot(n, l);
    var direct = max(ndl, 0.0);
    if (two_sided) {
        // thin leaves and moss blades let light through from behind
        direct = direct + frame.sun_color.w * max(-ndl, 0.0);
    }
    let hemi = mix(frame.ground_color.rgb, frame.sky_color.rgb, n.y * 0.5 + 0.5);
    let rgb = m.rgb * (frame.sun_color.rgb * direct + hemi * m.a);
    return vec4f(rgb, 1.0);
}
