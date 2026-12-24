// SPDX-License-Identifier: MPL-2.0
fn ombre_sheen(patches: ptr<function, array<vec4f, 32>>, at: vec2f, facing: f32) -> vec4f {
    var thick = 0.0;
    for (var i = 0; i < 32; i++) { let p = (*patches)[i]; let d = (at - p.xy) * p.z; thick += p.w * max(1.0 - dot(d, d), 0.0); }
    let n1 = 1.48; let n2 = 1.339; let c0 = clamp(facing, 0.02, 1.0); let s2 = 1.0 - c0 * c0;
    let c1 = sqrt(1.0 - s2 / (n1 * n1)); let c2 = sqrt(1.0 - s2 / (n2 * n2));
    // both ways light can swing, air to oil and oil to water
    let a = vec2f((c0 - n1 * c1) / (c0 + n1 * c1), (n1 * c0 - c1) / (n1 * c0 + c1));
    let b = vec2f((n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2), (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2));
    // colours wash out as the film gets thicker than light's own order; three narrow bands would not
    let nm = array<vec3f, 3>(vec3f(585.0, 520.0, 435.0), vec3f(610.0, 545.0, 455.0), vec3f(640.0, 570.0, 480.0));
    let share = vec3f(0.3, 0.4, 0.3); var rgb = vec3f(0.0);
    for (var k = 0; k < 3; k++) {
        let swing = 12.56637 * n1 * c1 * thick * 1e9 / nm[k]; let wash = exp(-pow(thick / 1.1e-6, 2.0));
        let co = cos(swing) * wash;
        for (var j = 0; j < 2; j++) { let ab = a[j] * b[j]; rgb += 0.5 * share[k] * (a[j] * a[j] + b[j] * b[j] + 2.0 * ab * co) / (1.0 + ab * ab + 2.0 * ab * co); }
    }
    return vec4f(rgb, smoothstep(0.0, 4.0e-8, thick));
}
