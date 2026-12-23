// SPDX-License-Identifier: MPL-2.0
// A thin lens over a finished picture: what is off the plane of focus spreads into a disc.

struct Lens {
    unproject: mat4x4<f32>,
    // focus distance (m), blur in pixels per 1/m of defocus, widest blur (px), 1 if the target is sRGB
    dial: vec4<f32>,
    forward: vec4<f32>,
    eye: vec4<f32>,
};
@group(0) @binding(0) var<uniform> lens: Lens;
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var depth: texture_depth_2d;
@group(0) @binding(3) var smooth_s: sampler;

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// x: signed blur radius in pixels (negative in front of the focus), y: distance.
fn blur_at(px: vec2<i32>, size: vec2<i32>) -> vec2<f32> {
    let q = clamp(px, vec2<i32>(0), size - 1);
    let d = min(textureLoad(depth, q, 0), 0.999999);
    let ndc = (vec2<f32>(q) + 0.5) / vec2<f32>(size) * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    let w = lens.unproject * vec4<f32>(ndc, d, 1.0);
    let far = max(dot(w.xyz / w.w - lens.eye.xyz, lens.forward.xyz), 0.02);
    let r = lens.dial.y * (1.0 / lens.dial.x - 1.0 / far);
    return vec2<f32>(clamp(r, -lens.dial.z, lens.dial.z), far);
}
fn light(c: vec3<f32>) -> vec3<f32> { return select(pow(c, vec3<f32>(2.2)), c, lens.dial.w > 0.5); }

// The picture is already exposed; give clipped highlights back some of their strength.
fn bright(uv: vec2<f32>) -> vec3<f32> {
    let c = light(textureSampleLevel(picture, smooth_s, uv, 0.0).rgb);
    return c * (1.0 + 5.0 * smoothstep(0.75, 1.0, max(c.r, max(c.g, c.b))));
}

@fragment
fn fs_lens(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(picture));
    let here = blur_at(vec2<i32>(at.xy), size);
    var sum = vec4<f32>(0.0);
    const TAPS = 120;
    // Radius to search: the widest disc nearby may reach this pixel.
    var reach = abs(here.x);
    for (var i = 0; i < 8; i++) {
        let a = f32(i) * 0.7854;
        let b = blur_at(vec2<i32>(at.xy + vec2<f32>(cos(a), sin(a)) * lens.dial.z * 0.6), size);
        if (b.x < 0.0) { reach = max(reach, -b.x); }
    }
    if (reach < 0.6) { return vec4<f32>(textureLoad(picture, vec2<i32>(at.xy), 0).rgb, 1.0); }
    for (var i = 0; i < TAPS; i++) {
        let r = sqrt((f32(i) + 0.5) / f32(TAPS)) * reach;
        let a = f32(i) * 2.399963;
        let p = at.xy + vec2<f32>(cos(a), sin(a)) * r;
        let b = blur_at(vec2<i32>(p), size);
        // Something behind this point cannot spread over it further than this point itself blurs.
        let own = select(abs(b.x), min(abs(b.x), abs(here.x)), b.y > here.y * 1.01);
        let w = clamp(own - r + 1.0, 0.0, 1.0) / max(own * own, 0.5);
        // Four looks around each tap close the gaps between taps, or a sparkle would show them.
        let gap = 0.045 * reach;
        let px = 1.0 / vec2<f32>(size);
        let turn = vec2<f32>(cos(a), sin(a)) * gap;
        let side = vec2<f32>(-turn.y, turn.x);
        var c = bright((p + turn) * px) + bright((p - turn) * px) + bright((p + side) * px) + bright((p - side) * px);
        c *= 0.25;
        sum += vec4<f32>(c, 1.0) * w;
    }
    let sharp = light(textureLoad(picture, vec2<i32>(at.xy), 0).rgb);
    let own = 1.0 / max(here.x * here.x, 0.5);
    var c = (sum.rgb + sharp * own) / (sum.a + own);
    c = select(pow(c, vec3<f32>(1.0 / 2.2)), c, lens.dial.w > 0.5);
    return vec4<f32>(c, 1.0);
}
