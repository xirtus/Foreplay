struct Sheet { @builtin(position) clip: vec4f, @location(0) uv: vec2f }
@group(0) @binding(0) var pic: texture_2d<f32>;
@group(0) @binding(1) var soft: sampler;
@group(0) @binding(2) var glare: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> gain: array<f32>;
@vertex
fn sheet(@builtin(vertex_index) i: u32) -> Sheet {
    let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return Sheet(vec4f(q * 2.0 - 1.0, 0.0, 1.0), vec2f(q.x, 1.0 - q.y));
}
fn thirteen(uv: vec2f) -> vec3f {
    let t = 1.0 / vec2f(textureDimensions(pic));
    var c = textureSampleLevel(pic, soft, uv, 0.0).xyz * 0.125;
    for (var i = 0; i < 4; i++) {
        let s = vec2f(f32(i & 1) * 2.0 - 1.0, f32(i >> 1) * 2.0 - 1.0);
        c += textureSampleLevel(pic, soft, uv + s * t, 0.0).xyz * 0.125;
        c += textureSampleLevel(pic, soft, uv + s * t * 2.0, 0.0).xyz * 0.03125;
        c += textureSampleLevel(pic, soft, uv + select(vec2f(s.x, 0.0), vec2f(0.0, s.x), i > 1) * t * 2.0, 0.0).xyz * 0.0625;
    }
    return c;
}
@fragment
fn first(s: Sheet) -> @location(0) vec4f {
    return vec4f(clamp(thirteen(s.uv) - 1.3 / gain[0], vec3f(0.0), vec3f(8.0 / gain[0])), 1.0);
}
@fragment
fn down(s: Sheet) -> @location(0) vec4f { return vec4f(thirteen(s.uv), 1.0); }
@fragment
fn up(s: Sheet) -> @location(0) vec4f {
    let t = 1.0 / vec2f(textureDimensions(pic));
    var c = vec3f(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            c += textureSampleLevel(pic, soft, s.uv + vec2f(f32(x), f32(y)) * t, 0.0).xyz * f32((2 - abs(x)) * (2 - abs(y))) / 16.0;
        }
    }
    return vec4f(c, 1.0);
}
@fragment
fn finish(s: Sheet) -> @location(0) vec4f {
    let c = textureLoad(pic, vec2i(s.clip.xy), 0).xyz + textureSampleLevel(glare, soft, s.uv, 0.0).xyz * 0.10;
    var x = c * gain[0] * 0.95;
    let l = (x.x + x.y + x.z) / 3.0;
    x = mix(x, vec3f(l), min(l * 0.05, 0.5));
    let y = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
    let g = select(1.055 * pow(y, vec3f(1.0 / 2.4)) - 0.055, y * 12.92, y <= vec3f(0.0031308));
    let p = vec2u(s.clip.xy);
    let grain = (f32((p.x * 73u + p.y * 151u) & 255u) / 255.0 - 0.5) / 255.0;
    return vec4f(g + grain, 1.0);
}
