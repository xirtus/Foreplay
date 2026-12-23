// SPDX-License-Identifier: MPL-2.0

struct CameraUniforms {
    view_proj: mat4x4<f32>,
    un_jittered_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    viewport_depth: vec4<f32>,
};

struct ModelUniforms {
    model: mat4x4<f32>,
    prev_model: mat4x4<f32>,
    albedo: vec4<f32>,
    emission: vec4<f32>,
    params: vec4<f32>,
    extras: vec4<f32>,
};

@group(1) @binding(0) var<uniform> camera: CameraUniforms;
@group(1) @binding(1) var<storage, read> bone_palettes: array<mat4x4<f32>>;
@group(1) @binding(2) var<uniform> model: ModelUniforms;

struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
};

struct TransparentVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) @interpolate(flat) roughness_metallic: vec2<f32>,
    @location(5) @interpolate(flat) emission: vec3<f32>,
};

@vertex
fn transparent_vertex(input: Vertex) -> TransparentVertex {
    var transform = model.model;
    if (model.params.z > 0.5) {
        let offset = u32(model.params.w) * 64u;
        let skin = input.weights.x * bone_palettes[offset + input.joints.x]
            + input.weights.y * bone_palettes[offset + input.joints.y]
            + input.weights.z * bone_palettes[offset + input.joints.z]
            + input.weights.w * bone_palettes[offset + input.joints.w];
        transform = transform * skin;
    }
    let world = transform * vec4<f32>(input.position, 1.0);
    return TransparentVertex(camera.view_proj * world, world.xyz,
        normalize((transform * vec4<f32>(input.normal, 0.0)).xyz),
        input.uv, input.color * model.albedo, model.params.xy, model.emission.rgb);
}
