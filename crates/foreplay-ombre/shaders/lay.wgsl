// SPDX-License-Identifier: MPL-2.0
// `glow` holds the light so far and, in its last part, how much no solid drop hides yet.
// Lays one slab of depth behind those already there, and at the end all of them over the scene.
@group(0) @binding(0) var<uniform> bands: Bands;
@group(0) @binding(1) var col_t: texture_2d<f32>;
@group(0) @binding(2) var light_t: texture_2d<f32>;
@group(0) @binding(3) var before_t: texture_2d<f32>;
@group(0) @binding(4) var glow_t: texture_2d<f32>;
@group(0) @binding(5) var lin: sampler;
struct Full { @builtin(position) clip: vec4f, @location(0) uv: vec2f }
@vertex fn full_vs(@builtin(vertex_index) i: u32) -> Full {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return Full(vec4f(p * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), p);
}
struct Two { @location(0) before: vec4f, @location(1) glow: vec4f }
@fragment fn under_fs(i: Full) -> Two {
    let px = vec2i(i.clip.xy);
    let col = textureLoad(col_t, px, 0); let before = textureLoad(before_t, px, 0); var glow = textureLoad(glow_t, px, 0);
    let l = textureLoad(light_t, px, 0);
    if (l.w > 0.0) {
        let light = l.rgb / l.w; var rgb = vec3f(0.0);
        for (var b = 0; b < 8; b++) {
            let k = bands.swallow[b]; let s = bands.scatter[b];
            rgb += bands.to_rgb[b].rgb * slab(dot(k, col), dot(s, col)).back * slab(dot(k, before), dot(s, before)).through * glow.w;
        }
        glow += vec4f(max(rgb, vec3f(0.0)) * light, 0.0);
    }
    return Two(before + col, glow);
}
// what is left of the scene behind: light that went straight through
@fragment fn left_fs(i: Full) -> @location(0) vec4f {
    let c = textureSampleLevel(before_t, lin, i.uv, 0.0); let open_ = textureSampleLevel(glow_t, lin, i.uv, 0.0).w;
    if (all(c == vec4f(0.0))) { return vec4f(vec3f(open_), 1.0); }
    var rgb = vec3f(0.0);
    for (var b = 0; b < 8; b++) { rgb += bands.to_rgb[b].rgb * exp(-dot(bands.swallow[b] + bands.scatter[b], c)); }
    return vec4f(max(rgb, vec3f(0.0)) * open_, 1.0);
}
@fragment fn glow_fs(i: Full) -> @location(0) vec4f { return vec4f(textureSampleLevel(glow_t, lin, i.uv, 0.0).rgb, 0.0); }
