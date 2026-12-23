// SPDX-License-Identifier: MPL-2.0
// Paint and gold leaf on the webs, ribs and bosses of the vaults.
@group(3) @binding(6) var pages: texture_2d_array<f32>;
@group(3) @binding(7) var smooth_page: sampler;

const GOLD_LEAF = vec3f(0.93, 0.64, 0.25);

// gold in a dim room: it gives back the light of the walls and windows, ragged from the beaten leaf
fn gild(o0: Look, w: vec3f, much: f32) -> Look {
    var o = o0;
    let leaf = 1.05 + 0.50 * vnoise(w * 7.0) + 0.25 * vnoise(w * 31.0);
    o.albedo = mix(o.albedo, GOLD_LEAF * leaf, much);
    o.metal = 0.30 * much;
    o.rough = mix(o.rough, 0.34, much);
    return o;
}

fn painted(s: ScatterSurface, o0: Look, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    let w = s.world_pos;
    if (s.a < 89.5) { return o; }
    // seen from below only
    if (s.a >= 99.5) {
        if (n0.y > 0.2) { return o; }
        let layer = i32(s.a - 99.5);
        var pages_known = LOW_PAGES;
        let low = (pages_known[layer / 32] >> u32(layer % 32)) & 1u;
        let step = select(PAGE_STEP.x, PAGE_STEP.y, low == 1u);
        // the page is found by its place in metres, so its scale on screen is known
        let px = dist * 0.00085 / max(abs(dot(n0, normalize(frame.cam_pos_proj_scale.xyz - w))), 0.25);
        let t = textureSampleLevel(pages, smooth_page, s.uv / (step * PAGE_TEXELS), layer, max(log2(max(px / step, 1.0)) - 0.5, 0.0));
        o.albedo = t.rgb * (0.90 + 0.20 * fbm3(w * 1.7));
        o.rough = 0.86;
        o.n = normalize(mix(n0, o.n, 0.4));
        return gild(o, w, t.a);
    }
    let low = s.a > 91.5;
    if (s.a > 92.5 || (s.a > 90.5 && !low)) {
        // the boss: gilded leaves on red
        return gild(o, w, 1.0);
    }
    // ribs: gilt edges, bands of red and blue wound round between them
    let x = abs(s.uv.x);
    let run = (s.uv.y + 0.13 * x) / 0.62;
    let f = fract(run);
    let px = 0.0009 * dist;
    if (low) {
        // lighter: cream and rose stones drawn on plaster, a red line along each edge
        let g = fract((s.uv.y + 0.02 * x) / 0.70);
        let rose = smoothstep(0.5 - px, 0.5 + px, g) * smoothstep(1.0, 1.0 - 2.0 * px, g);
        var c = mix(vec3f(0.62, 0.53, 0.38), vec3f(0.50, 0.23, 0.13), rose) * (0.84 + 0.30 * fbm3(w * 2.3));
        let joint = min(min(g, 1.0 - g), abs(g - 0.5)) * 0.70;
        let line = max(smoothstep(0.016 + px, 0.008, joint), smoothstep(0.80, 0.84, x) * smoothstep(0.96, 0.92, x));
        c = mix(c, vec3f(0.27, 0.050, 0.030), 0.85 * line);
        o.albedo = mix(c, o.albedo, 0.55 * smoothstep(0.62, 0.80, fbm3(w * 5.3 + 9.0)));
        o.rough = 0.88;
        return o;
    }
    let blue = smoothstep(0.5 - px, 0.5 + px, f) * smoothstep(1.0, 1.0 - 2.0 * px, f);
    var c = mix(vec3f(0.36, 0.045, 0.022), vec3f(0.022, 0.070, 0.27), blue);
    c *= 0.82 + 0.34 * fbm3(w * 2.3);
    // worn through to the stone here and there
    c = mix(c, o.albedo, 0.45 * smoothstep(0.64, 0.80, fbm3(w * 5.3 + 9.0)));
    o.albedo = c;
    o.rough = 0.80;
    let line = min(min(f, 1.0 - f), abs(f - 0.5)) * 0.62;
    let edge = smoothstep(0.030 + px, 0.020, line);
    let rim = smoothstep(0.80, 0.84, x);
    return gild(o, w, clamp(max(edge, rim), 0.0, 1.0));
}
