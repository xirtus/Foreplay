// SPDX-License-Identifier: MPL-2.0
// Tessera scatter: soft sun shadows from the renderer's own shadow map.

@group(3) @binding(0) var shadow_map: texture_depth_2d;
@group(3) @binding(1) var shadow_cmp: sampler_comparison;

/// Share of sunlight reaching `p` (1 = lit), softened over the penumbra.
fn scatter_sunlight(p: vec3f, n: vec3f, pixel: vec2f) -> f32 {
    if (frame.shadow.x == 0.0) { return 1.0; }
    let q = frame.shadow_vp * vec4f(p + n * frame.shadow.w, 1.0);
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    let edge = max(abs(q.x), abs(q.y));
    if (edge >= 1.0 || q.z >= 1.0) { return 1.0; }
    // golden-angle spiral, turned per pixel so banding becomes fine grain
    let turn = 6.2831853 * fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
    var lit = 0.0;
    for (var i = 0; i < 12; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 12.0) * frame.shadow.z;
        let a = f32(i) * 2.3999632 + turn;
        lit += textureSampleCompareLevel(shadow_map, shadow_cmp, uv + r * vec2f(cos(a), sin(a)), q.z);
    }
    return mix(lit / 12.0, 1.0, smoothstep(0.9, 1.0, edge));
}
