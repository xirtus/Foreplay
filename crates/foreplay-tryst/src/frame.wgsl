// SPDX-License-Identifier: MPL-2.0
// Tryst: the one frame block (foreplay_tryst::FrameUniform).
struct TrystFrame {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    prev_view_proj: mat4x4f,
    eye: vec4f,          // xyz eye, w near plane
    screen: vec4f,       // width, height, 1/width, 1/height
    sun_dir: vec4f,
    sun_color: vec4f,
    sky_color: vec4f,
    ground_color: vec4f,
    wind: vec4f,         // velocity x, velocity z, gusts, time
    wind_drift: vec4f,   // drift x, drift z
    weather: vec4f,      // rain mm/h, wetness, snow cover
    time: vec4f,         // time, dt, 1 if depth reversed, pixels per metre at 1 m
};

fn tryst_reversed(f: TrystFrame) -> bool {
    return f.time.z > 0.5;
}

// True when depth value `a` is nearer the camera than `b`.
fn tryst_nearer(f: TrystFrame, a: f32, b: f32) -> bool {
    return select((a < b), (a > b), tryst_reversed(f));
}

// World position of a pixel (uv 0..1, top left origin) at depth-buffer value `d`.
fn tryst_world(f: TrystFrame, uv: vec2f, d: f32) -> vec3f {
    let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = f.inv_view_proj * ndc;
    return w.xyz / w.w;
}

// Screen-space motion (uv per frame) of a world point between last frame and this one.
fn tryst_motion(f: TrystFrame, p: vec3f) -> vec2f {
    let c = f.view_proj * vec4f(p, 1.0);
    let o = f.prev_view_proj * vec4f(p, 1.0);
    return (c.xy / c.w - o.xy / o.w) * vec2f(0.5, -0.5);
}

// Sky above, ground below.
fn tryst_ambient(f: TrystFrame, n: vec3f) -> vec3f {
    return mix(f.ground_color.rgb, f.sky_color.rgb, n.y * 0.5 + 0.5);
}
