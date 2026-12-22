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
}

struct HOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
    @location(2) params: vec4f,
}

@vertex
fn vs_hud(i: HIn) -> HOut {
    var o: HOut;
    o.pos = vec4f(i.pos, 0.0, 1.0);
    o.uv = i.uv;
    o.color = i.color;
    o.params = i.params;
    return o;
}

@fragment
fn fs_hud(i: HOut) -> @location(0) vec4f {
    // distance to the stroke centre line, in font units
    let d = (1.0 - textureSampleLevel(t_font, s_font, i.uv, 0.0).r) * DIST_UNITS;
    let aa = max(fwidth(d) * 0.75, 0.02) + i.params.z;
    let a = 1.0 - smoothstep(i.params.y - aa, i.params.y + aa, d);
    return select(i.color, vec4f(i.color.rgb, i.color.a * a), i.params.x > 0.5);
}
