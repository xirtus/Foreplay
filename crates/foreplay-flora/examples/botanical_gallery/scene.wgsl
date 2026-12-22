// SPDX-License-Identifier: MPL-2.0

struct Camera {
    view_projection: mat4x4<f32>,
    sun_projection: mat4x4<f32>,
    eye: vec4<f32>,
    focus: vec4<f32>,
    sun: vec4<f32>,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var shadow: texture_depth_2d;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;

struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) pigment: vec3<f32>,
    @location(3) transmission: f32,
}

struct Varyings {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) pigment: vec3<f32>,
    @location(3) transmission: f32,
    @location(4) shadow_position: vec4<f32>,
}

@vertex fn shadow_vertex(v: Vertex) -> @builtin(position) vec4<f32> {
    return camera.sun_projection * vec4(v.position, 1.0);
}

@vertex fn plant_vertex(v: Vertex) -> Varyings {
    let world = vec4(v.position, 1.0);
    return Varyings(camera.view_projection * world, v.position, v.normal,
        v.pigment, v.transmission, camera.sun_projection * world);
}

fn hash(p: vec2<f32>) -> f32 {
    let q = fract(vec3(p.xyx) * 0.1031);
    let m = q + dot(q, q.yzx + 33.33);
    return fract((m.x + m.y) * m.z);
}

fn noise(p: vec2<f32>) -> f32 {
    let f = fract(p);
    let i = floor(p);
    let u = smoothstep(vec2(0.0), vec2(1.0), f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}

fn visibility(v: Varyings, n: vec3<f32>, sun: vec3<f32>) -> f32 {
    let clip = v.shadow_position.xyz / v.shadow_position.w;
    let uv = clip.xy * vec2(0.5, -0.5) + 0.5;
    if (any(uv < vec2(0.01)) || any(uv > vec2(0.99))) {
        return 1.0;
    }
    let texel = 1.0 / f32(textureDimensions(shadow).x);
    let bias = 0.0009 + (1.0 - abs(dot(n, sun))) * 0.0011;
    var shade = 0.0;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            shade += textureSampleCompareLevel(shadow, shadow_sampler,
                uv + vec2(f32(x), f32(y)) * texel * 2.0, clip.z - bias);
        }
    }
    return shade / 25.0;
}

@fragment fn plant_fragment(v: Varyings) -> @location(0) vec4<f32> {
    let view = normalize(camera.eye.xyz - v.world);
    let source_normal = normalize(v.normal);
    let n = select(-source_normal, source_normal, dot(source_normal, view) >= 0.0);
    let sun = camera.sun.xyz;
    let shade = visibility(v, n, sun);
    let key = max(0.0, dot(n, sun));
    let back = max(0.0, -dot(n, sun));
    let sky = 0.22 + 0.22 * max(0.0, n.y);
    let fill = max(0.0, dot(n, normalize(vec3(0.85, 0.7, -0.7))));
    let spec = pow(max(0.0, dot(n, normalize(view + sun))), 26.0) * shade;
    let grain = noise(v.world.xz * 310.0 + v.world.y * vec2(113.0, 176.0));
    var pigment = v.pigment;
    var shine = 0.038;
    var transmission = max(0.0, v.transmission);
    if (v.transmission < -0.5) {
        let large = noise(v.world.xz * 18.0);
        let stone = noise(v.world.xz * 53.0);
        let flecks = smoothstep(0.78, 1.0, noise(v.world.xz * 350.0));
        let pebbles = smoothstep(0.75, 0.92, stone);
        pigment = mix(vec3(0.036, 0.027, 0.012), vec3(0.092, 0.080, 0.044), large)
            + vec3(0.038, 0.027, 0.012) * (pebbles + flecks * 0.8);
        pigment *= 0.83 + 0.23 * grain;
        shine = 0.012;
        transmission = 0.0;
    } else {
        pigment *= 0.94 + 0.12 * grain;
    }
    let warm = vec3(1.15, 0.99, 0.80);
    let cool = vec3(0.79, 0.92, 1.16);
    let light = cool * (sky + fill * 0.30) + warm * (0.24 + shade * 0.64) * key;
    let transmitted = pigment * vec3(1.26, 1.0, 0.51) * back
        * transmission * (0.20 + 0.86 * shade);
    let rim = pow(1.0 - max(0.0, dot(n, view)), 4.0) * fill * 0.075;
    let lit = pigment * light + transmitted + (spec * shine + rim) * vec3(1.0, 0.97, 0.84);
    let crop = distance(v.world.xz, camera.focus.xz) / camera.focus.w;
    let depth_fade = smoothstep(0.67, 2.10, crop)
        * select(0.15, 1.0, v.transmission < -0.5);
    let haze = vec3(0.019, 0.028, 0.018);
    return vec4(mix(lit / (0.80 + lit * 0.34), haze, depth_fade), 1.0);
}

struct SplatVertex {
    @location(0) position: vec3<f32>,
    @location(1) coordinate: vec2<f32>,
    @location(2) pigment_opacity: vec4<f32>,
    @location(3) normal_transmission: vec4<f32>,
}

struct SplatVaryings {
    @builtin(position) clip: vec4<f32>,
    @location(0) coordinate: vec2<f32>,
    @location(1) world: vec3<f32>,
    @location(2) pigment_opacity: vec4<f32>,
    @location(3) normal_transmission: vec4<f32>,
}

@vertex fn splat_vertex(v: SplatVertex) -> SplatVaryings {
    return SplatVaryings(camera.view_projection * vec4(v.position, 1.0),
        v.coordinate, v.position, v.pigment_opacity, v.normal_transmission);
}

@fragment fn splat_fragment(v: SplatVaryings) -> @location(0) vec4<f32> {
    let distance2 = dot(v.coordinate, v.coordinate);
    if (distance2 > 8.0) { discard; }
    let eye = normalize(camera.eye.xyz - v.world);
    let source_normal = normalize(v.normal_transmission.xyz);
    let n = select(-source_normal, source_normal, dot(eye, source_normal) > 0.0);
    let cosine = dot(n, camera.sun.xyz);
    let lit = v.pigment_opacity.rgb * (vec3(0.41, 0.48, 0.49)
        + max(0.0, cosine) * vec3(0.79, 0.67, 0.54)
        + max(0.0, -cosine) * v.normal_transmission.w * vec3(1.1, 0.91, 0.54));
    return vec4(lit / (0.80 + lit * 0.34), exp(-0.5 * distance2) * v.pigment_opacity.a);
}
