// SPDX-License-Identifier: MPL-2.0
// Walks through a box of gas ray by ray.

@group(0) @binding(0) var<uniform> s: Shot;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var gas: texture_3d<f32>;
@group(0) @binding(3) var vel: texture_3d<f32>;
@group(0) @binding(4) var full: texture_3d<f32>;
@group(0) @binding(5) var sun_tex: texture_3d<f32>;
@group(0) @binding(6) var fire_tex: texture_3d<f32>;
@group(0) @binding(7) var rough: texture_3d<f32>;
@group(0) @binding(8) var tile: sampler;
@group(1) @binding(0) var depth: texture_depth_2d;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
fn far_point(uv: vec2f, d: f32) -> vec4f {
    return s.inv_view_proj * vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), d, 1.0);
}
fn dither(q: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(q + 5.588238 * f32(s.n.w % 64u), vec2f(0.06711056, 0.00583715))));
}
/// Detail finer than the grid that travels with the gas: two layers take turns and are renewed.
/// Both keep one clock for the whole box. A clock that ran faster where the gas is faster would
/// draw lines around equal speeds.
fn carried(q: vec3f, v: vec3f, size: f32) -> vec4f {
    let span = max(s.fire.z, 1e-4);
    let safe_size = max(size, 1e-4);
    let beat = s.eye.w / span;
    let a = fract(beat); let b = fract(beat + 0.5);
    // carried further than this, a layer would be pulled out of shape
    let way = v * span; let far = length(way);
    let go = way / (1.0 + far / (3.0 * safe_size));
    let na = textureSampleLevel(rough, tile, (q - go * (a - 0.5)) / (safe_size * 4.0) + floor(beat) * vec3f(0.37, 0.11, 0.73), 0.0);
    let nb = textureSampleLevel(rough, tile, (q - go * (b - 0.5)) / (safe_size * 4.0) + floor(beat + 0.5) * vec3f(0.53, 0.29, 0.17) + 0.5, 0.0);
    let w = abs(2.0 * a - 1.0);
    // mixing flattens both, so stretch it back
    return clamp((mix(na, nb, w) - 0.5) / sqrt(w * w + (1.0 - w) * (1.0 - w)) + 0.5, vec4f(0.0), vec4f(1.0));
}
/// Smoke on the first few cells of the way to the sun: the shadows of single billows, which the
/// coarse light grid cannot hold. Ends where that grid takes over.
fn near_sun(q: vec3f, first: f32, size: vec3f) -> f32 {
    var sum = 0.0;
    var t = first; var from_ = 0.0;
    for (var i = 0; i < 3; i++) {
        let u = (q + s.sun.xyz * t - s.origin.xyz) / size;
        let m = thick(textureSampleLevel(gas, lin, u, 0.0), s.soot.w, s.dust.w);
        let to = t * 1.5;
        sum += (m.x + m.y) * (to - from_);
        from_ = to; t *= 2.0;
    }
    return sum;
}
fn wind_at(y: f32) -> vec3f {
    return vec3f(s.wind.x, 0.0, s.wind.z) * clamp(pow(max(y, 0.0) / max(s.wind.y, 0.1), 0.2), 0.0, 1.4);
}
/// How light is turned, 1 when it goes everywhere alike.
fn turned(c: f32, g: f32) -> f32 { return (1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * c, 1e-3), 1.5); }


@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let shrink = max(s.wind.w, 1.0);
    let px = vec2f(textureDimensions(depth));
    let at_ = pos.xy * shrink;
    let uv = at_ / px;
    let d = textureLoad(depth, vec2i(min(at_, px - 1.0)), 0);
    let clear = select(1.0, 0.0, s.sun.w > 0.5);
    let eye = s.eye.xyz;
    // a point halfway in depth gives the direction even without a far plane
    let some = far_point(uv, 0.5);
    let ray = normalize(some.xyz / some.w - eye);
    var far = 1e9;
    if (d != clear) { let hit = far_point(uv, d); far = distance(hit.xyz / hit.w, eye); }
    let h = max(s.origin.w, 1e-4);
    let size = max(vec3f(s.n.xyz), vec3f(1.0)) * h;
    let inv = 1.0 / select(ray, vec3f(1e-6), abs(ray) < vec3f(1e-6));
    let t0 = (s.origin.xyz - eye) * inv; let t1 = (s.origin.xyz + size - eye) * inv;
    let lo = min(t0, t1); let hi = max(t0, t1);
    let start = max(max(lo.x, max(lo.y, lo.z)), 0.0);
    let end = min(min(hi.x, min(hi.y, hi.z)), far);
    if (end <= start) { return vec4f(0.0); }

    let cosine = dot(ray, s.sun.xyz);
    let p1 = turned(cosine, s.fire.w) * 0.65 + turned(cosine, -0.2) * 0.35;
    let p2 = turned(cosine, s.fire.w * 0.45);
    let base = h / max(s.sun_colour.w, 0.25);
    let jitter = dither(pos.xy);
    var t = start + base * jitter;
    var through = 1.0;
    var sum = vec3f(0.0);
    let full_dim = vec3f(textureDimensions(full));
    let blocks = vec3f(s.n.xyz) / 8.0;
    let side = 8.0 * h;
    var fine_ = 1.0;
    for (var i = 0; i < 700 && t < end && through > 0.01; i++) {
        let q = eye + ray * t;
        let u = (q - s.origin.xyz) / size;
        let block = clamp(floor(u * blocks), vec3f(0.0), full_dim - 1.0);
        let most = textureLoad(full, vec3i(block), 0).xy;
        if (most.x <= 0.0) {
            let a = (s.origin.xyz + block * side - q) * inv; let b = a + side * abs(inv) * sign(inv);
            let away = max(a, b);
            // whole steps only: rays that all began again at the edge of a block would show it
            t += base * ceil(max(min(away.x, min(away.y, away.z)) / base, 0.5));
            continue;
        }
        // the further away, the longer the steps
        let step = base * (1.0 + 0.0015 * t / h) * fine_;
        var m = textureSampleLevel(gas, lin, u, 0.0);
        if (m.y + m.w * 30.0 + m.x < 0.004) { t += step; continue; }
        var eat = 1.0;
        var raw = thick(m, s.soot.w, s.dust.w);
        if (s.sky.w > 1e-4 && (through > 0.02 || m.x >= 0.5)) {
            let v = textureSampleLevel(vel, lin, u, 0.0).xyz + wind_at(q.y);
            let rags = carried(q, v, s.ground.w);
            let fine = carried(q + 13.7, v, s.ground.w * 0.27);
            // shift the place we look at, so that edges curl, then eat into thin parts
            let bent = u + ((rags.xyz - 0.5) * 2.2 + (fine.xyz - 0.5) * 0.8) * h * s.sky.w / size;
            m = textureSampleLevel(gas, lin, bent, 0.0);
            raw = thick(m, s.soot.w, s.dust.w);
            if (raw.x + raw.y > 1e-5 || (m.z > 1e-5 && m.x * (1.0 + 0.275 * s.sky.w) > 0.5)) {
                let tiny = carried(q + 5.1, v, s.ground.w * 0.085);
                let r = rags.w * 0.50 + fine.w * 0.30 + tiny.w * 0.20;
                // Thick smoke has billows; where it thins out it is torn into shreds with clear air between.
                let body_ = smoothstep(0.1, 1.6, (raw.x + raw.y + young(m)) * h);
                eat = mix(1.0, mix(clamp((r - 0.40) * 6.0, 0.0, 2.4), clamp(2.9 * r - 0.45, 0.02, 3.0), body_), s.sky.w);
                m.x *= 1.0 + s.sky.w * 0.55 * (r - 0.5);
            }
        }
        let k = raw * eat;
        let glowing_soot = young(m) * eat;
        let all_ = k.x + k.y + glowing_soot;
        // where a ray enters something thick, go back and take smaller steps: with long ones the
        // skin would show where each ray happened to begin
        if (all_ * step > 0.7 && fine_ > 0.3 && through > 0.2) { t -= step * 0.5; fine_ *= 0.5; continue; }
        fine_ = min(fine_ * 1.25, 1.0);
        if (all_ > 1e-5) {
            // three looks reach six cells: from there on the coarse grid knows
            let close = near_sun(q, h, size) * (0.55 + 0.45 * eat);
            let sun = textureSampleLevel(sun_tex, lin, u + s.sun.xyz * h * 6.0 / size, 0.0);
            let above = textureSampleLevel(sun_tex, lin, u, 0.0).y;
            let near_fire = textureSampleLevel(fire_tex, lin, u, 0.0).rgb;
            // light that has been scattered again and again reaches deeper and goes everywhere
            let once = sun.x * exp(-close) * p1 * 0.25;
            let often = sun.z * exp(-close * 0.32) * p2 * 0.20 + sun.w * exp(-close * 0.09) * 0.16;
            let white = (s.soot.rgb * k.x + s.dust.rgb * k.y) / max(k.x + k.y, 1e-5);
            // the sky from above, and what the lit ground throws back up under the billows
            let around = s.sky.rgb * 0.68 * above + s.ground.rgb * (0.32 + 0.35 * s.sun.y * s.sun_colour.rgb) * (0.35 + 0.65 * above);
            let lit = s.sun_colour.rgb * (once + often * white * white) + around * 0.62 * (0.35 + 0.65 * white) + near_fire * 0.0796 * 2.0;
            let body = white * lit * (k.x + k.y);
            let e = glowing(m.x + T0, s.fire.y) * s.fire.x * (k.x * (1.0 - s.soot.x) + glowing_soot);
            let keep = exp(-all_ * step);
            sum += through * (1.0 - keep) * (body + e) / all_;
            through *= keep;
        }
        t += step;
    }
    return vec4f(sum, 1.0 - through);
}

@group(0) @binding(9) var small: texture_2d<f32>;
@fragment fn enlarge(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let shrink = max(s.wind.w, 1.0);
    let n = vec2f(textureDimensions(small));
    let q = pos.xy / shrink - 0.5;
    let b = floor(q); let t = q - b;
    let own = textureLoad(depth, vec2i(pos.xy), 0);
    let top = vec2i(textureDimensions(depth)) - 1;
    var sum = vec4f(0.0); var all_ = 0.0;
    // 4 x 4 pixels: over that many the grain of the ray starts evens out
    for (var i = 0; i < 16; i++) {
        let o = vec2f(f32(i & 3), f32(i >> 2)) - 1.0;
        let c = clamp(b + o, vec2f(0.0), n - 1.0);
        let w = max(1.0 - abs(o - t) * 0.5, vec2f(0.0));
        // only from pixels that saw about as deep, unless the smoke hides what is there anyway
        let there = textureLoad(depth, min(vec2i((c + 0.5) * shrink), top), 0);
        let seen = textureLoad(small, vec2i(c), 0);
        let k = w.x * w.y / (1e-3 + max(0.985 - seen.a, 0.0) * abs(there - own) / max(max(own, there), 1e-6));
        sum += seen * k; all_ += k;
    }
    return sum / max(all_, 1e-6);
}
