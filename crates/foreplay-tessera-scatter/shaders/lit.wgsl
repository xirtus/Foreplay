// SPDX-License-Identifier: MPL-2.0
// Tessera scatter: built-in outdoor light around the caller's `scatter_material`.

@fragment
fn fs_main(i: VsOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
    let m = scatter_material(surface_of(i, ff));   // rgb albedo (linear), a = ambient occlusion
    let n = facing_normal(i, ff);
    let two_sided = (protos[i.seed_proto.y].flags & 1u) != 0u;
    let l = normalize(frame.sun_dir.xyz);
    let ndl = dot(n, l);
    let sun = scatter_sunlight(i.world, select(n, -n, ndl < 0.0), i.clip.xy);
    var direct = max(ndl, 0.0);
    if (two_sided) {
        // thin leaves and moss blades let light through from behind
        direct = direct + frame.sun_color.w * max(-ndl, 0.0);
    }
    let hemi = mix(frame.ground_color.rgb, frame.sky_color.rgb, n.y * 0.5 + 0.5);
    // wet things shine: a thin water film over the surface
    let wet = clamp(i.a_sat_scale.y, 0.0, 1.0);
    let v = normalize(frame.cam_pos_proj_scale.xyz - i.world);
    let ndh = max(dot(n, normalize(l + v)), 0.0);
    let film = wet * (0.02 + 0.98 * pow(1.0 - max(dot(n, v), 0.0), 5.0));
    let shine = film * (frame.sun_color.rgb * sun * max(ndl, 0.0) * 14.0 * pow(ndh, 90.0) + frame.sky_color.rgb * m.a * 0.5);
    let rgb = m.rgb * (frame.sun_color.rgb * direct * sun + hemi * m.a) + shine;
    return vec4f(rgb, 1.0);
}
