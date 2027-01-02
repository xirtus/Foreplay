// SPDX-License-Identifier: MPL-2.0
struct Camera {
    matrix: mat4x4<f32>,
    eye: vec4<f32>,
    layer: vec4<f32>,
}
@group(0) @binding(0) var<uniform> camera: Camera;

struct Raster {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) tint: vec3<f32>,
    @location(2) @interpolate(flat) kind: f32,
    @location(3) normal: vec3<f32>,
}
@vertex
fn vs(@location(0) world: vec3<f32>, @location(1) tint: vec3<f32>, @location(2) kind: f32, @location(3) normal: vec3<f32>) -> Raster {
    return Raster(camera.matrix * vec4(world, 1.0), world, tint, kind, normal);
}
@fragment
fn fs(in: Raster) -> @location(0) vec4<f32> {
    let crossed = cross(dpdx(in.world), dpdy(in.world));
    let normal = normalize(select(crossed, in.normal, dot(in.normal, in.normal) > 0.5) + vec3(0.0, 1.0e-10, 0.0));
    let eye = normalize(camera.eye.xyz - in.world);
    let n = select(-normal, normal, dot(normal, eye) > 0.0);
    if in.kind == 0.0 {
        let tile = in.world.xz * 4.0;
        let d = abs(fract(tile - 0.5) - 0.5) / max(fwidth(tile), vec2(0.0001));
        let line = 1.0 - smoothstep(0.0, 1.1, min(d.x, d.y));
        let falloff = exp(-0.42 * dot(in.world.xz, in.world.xz));
        let marks = line * vec3(0.08, 0.15, 0.17) * falloff;
        return vec4(in.tint * (0.35 + 0.65 * falloff) + marks, 1.0);
    }
    if camera.layer.x > 0.5 && in.kind == 1.0 && camera.layer.y * in.world.x > -0.03 {
        discard;
    }
    let key = normalize(vec3(0.45, 0.72, 0.58));
    let fill = normalize(vec3(-0.62, 0.20, 0.60));
    let light = 0.31 + 0.76 * max(dot(n, key), 0.0) + 0.23 * max(dot(n, fill), 0.0);
    let rim = pow(1.0 - max(dot(n, eye), 0.0), 3.0);
    let glow = vec3(0.05, 0.087, 0.10) * (0.15 + 0.9 * max(dot(n, fill), 0.0)) * rim;
    return vec4(in.tint * light + glow, 1.0);
}
