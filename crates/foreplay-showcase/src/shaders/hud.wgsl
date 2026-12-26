// HUD: solid rectangles and signed-distance stroke-font glyphs (play/hud.rs).

@group(0) @binding(0) var t_font: texture_2d<f32>;
@group(0) @binding(1) var s_font: sampler;

// must match play/hud.rs (DIST_RANGE / PX_PER_UNIT)
const DIST_UNITS: f32 = 4.0;

struct HIn {
    @location(0) pos: vec2f,
    @location(1) uv: vec2f,
    @location(2) color: vec4f,
    @location(3) params: vec4f,
    @location(4) more: vec4f,
}

struct HOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
    @location(2) params: vec4f,
    @location(3) more: vec4f,
}

@vertex
fn vs_hud(i: HIn) -> HOut {
    var o: HOut;
    o.pos = vec4f(i.pos, 0.0, 1.0);
    o.uv = i.uv;
    o.color = i.color;
    o.params = i.params;
    o.more = i.more;
    return o;
}

// Distance to the edge of a shape in pixels, inside negative (kinds: play/hud.rs, HudVertex).
fn shape_edge(p: vec2f, k: vec4f, more: vec4f) -> f32 {
    if k.x < 2.5 {
        let q = abs(p) - k.yz + k.w;
        let d = length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - k.w;
        return select(d, abs(d + more.x) - more.x, more.x > 0.0);
    }
    if k.x < 3.5 {
        // turned so that the middle of the bow is at the top, and folded
        let c = cos(more.x);
        let s = sin(more.x);
        let q = vec2f(abs(p.x * c + p.y * s), p.x * s - p.y * c);
        let e = vec2f(sin(more.y), cos(more.y));
        let on = more.y > 3.1415 || e.y * q.x <= e.x * q.y;
        return select(length(q - e * k.y), abs(length(q) - k.y), on) - k.z;
    }
    let b = k.yz;
    let t = clamp(dot(p, b) / max(dot(b, b), 1e-6), 0.0, 1.0);
    return length(p - b * t) - k.w;
}

@fragment
fn fs_hud(i: HOut) -> @location(0) vec4f {
    if i.params.x > 1.5 {
        let e = shape_edge(i.uv, i.params, i.more);
        let a = 1.0 - smoothstep(-0.6 - i.more.z, 0.6 + i.more.z, e);
        return vec4f(i.color.rgb, i.color.a * a);
    }
    // distance to the stroke centre line, in font units
    let d = (1.0 - textureSampleLevel(t_font, s_font, i.uv, 0.0).r) * DIST_UNITS;
    let aa = max(fwidth(d) * 0.75, 0.02) + i.params.z;
    let a = 1.0 - smoothstep(i.params.y - aa, i.params.y + aa, d);
    return select(i.color, vec4f(i.color.rgb, i.color.a * a), i.params.x > 0.5);
}
