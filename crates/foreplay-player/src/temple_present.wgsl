// MPL-2.0. Upscale the finished sRGB frame directly from the compute output.
@group(0) @binding(0) var<storage, read> pixels: array<u32>;
override width: u32;
override height: u32;
override srgb_attachment: bool;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex fn vs(@builtin(vertex_index) index: u32) -> Vertex {
    let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return Vertex(vec4f(uv * vec2f(2, -2) + vec2f(-1, 1), 0, 1), uv);
}

fn color(p: vec2i) -> vec3f {
    let bounded = vec2u(clamp(p, vec2i(0), vec2i(i32(width)-1, i32(height)-1)));
    return unpack4x8unorm(pixels[bounded.y * width + bounded.x]).rgb;
}

@fragment fn present(v: Vertex) -> @location(0) vec4f {
    let p = v.uv * vec2f(f32(width), f32(height)) - 0.5;
    let i = vec2i(floor(p));
    let t = fract(p);
    let top = mix(color(i), color(i + vec2i(1, 0)), t.x);
    let bottom = mix(color(i + vec2i(0, 1)), color(i + vec2i(1, 1)), t.x);
    let rgb = mix(top, bottom, t.y);
    if srgb_attachment {
        let linear = select(rgb / 12.92, pow((rgb + 0.055) / 1.055, vec3f(2.4)),
                            rgb > vec3f(0.04045));
        return vec4f(linear, 1);
    }
    return vec4f(rgb, 1);
}
