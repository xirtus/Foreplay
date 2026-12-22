// SPDX-License-Identifier: MPL-2.0

@group(2) @binding(0) var material_sampler: sampler;
@group(2) @binding(1) var albedo_map: texture_2d<f32>;
@group(2) @binding(2) var normal_map: texture_2d<f32>;
@group(2) @binding(3) var roughness_map: texture_2d<f32>;
@group(2) @binding(4) var anisotropy_map: texture_2d<f32>;
// cos(rotation), sin(rotation), strength, presence of a source direction texture
@group(2) @binding(5) var<uniform> anisotropy_params: vec4<f32>;
@group(2) @binding(6) var anisotropy_sampler: sampler;

struct TransparentVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) @interpolate(flat) roughness_metallic: vec2<f32>,
    @location(5) @interpolate(flat) emission: vec3<f32>,
};

@fragment
fn transparent_fragment(input: TransparentVertex, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let albedo = textureSample(albedo_map, material_sampler, input.uv) * input.color;
    let normal_sample = (textureSample(normal_map, material_sampler, input.uv).rgb * 255.0 - 128.0) / 127.0;
    let surface = textureSample(roughness_map, material_sampler, input.uv).gb * input.roughness_metallic;
    let roughness = clamp(surface.x, 0.04, 1.0);
    let metallic = clamp(surface.y, 0.0, 1.0);
    let dp_x = dpdx(input.world_position);
    let dp_y = dpdy(input.world_position);
    let duv_x = dpdx(input.uv);
    let duv_y = dpdy(input.uv);
    let determinant = duv_x.x * duv_y.y - duv_y.x * duv_x.y;
    var n = normalize(input.normal) * select(-1.0, 1.0, front);
    let normal_mapping = dot(normal_sample.xy, normal_sample.xy) > 1e-7;
    var anisotropy = vec4<f32>(0.0);
    if (abs(determinant) > 1e-12 && (normal_mapping || anisotropy_params.z > 0.0)) {
        let along_u = (dp_x * duv_y.y - dp_y * duv_x.y) / determinant;
        let along_v = (dp_y * duv_x.x - dp_x * duv_y.x) / determinant;
        let across_normal = along_u - dot(along_u, n) * n;
        if (dot(across_normal, across_normal) > 1e-12) {
            let tangent = normalize(across_normal);
            let bitangent = cross(n, tangent);
            let handedness = sign(dot(bitangent, along_v));
            if (normal_mapping) {
                n = normalize(tangent * normal_sample.x + bitangent * handedness * normal_sample.y
                    + n * normal_sample.z);
            }
            if (anisotropy_params.z > 0.0) {
                var direction = vec2<f32>(1.0, 0.0);
                var strength = anisotropy_params.z;
                if (anisotropy_params.w > 0.0) {
                    let mapped = textureSampleLevel(anisotropy_map, anisotropy_sampler, input.uv, 0.0).rgb;
                    let rg = mapped.rg * 2.0 - 1.0;
                    if (dot(rg, rg) > 1e-8) {
                        direction = normalize(rg);
                    }
                    strength *= mapped.b;
                }
                let rotation = anisotropy_params.xy;
                let angle = vec2<f32>(direction.x * rotation.x - direction.y * rotation.y,
                    direction.x * rotation.y + direction.y * rotation.x);
                let source_axis = tangent * angle.x + bitangent * (handedness * angle.y);
                let axis = source_axis - n * dot(source_axis, n);
                if (dot(axis, axis) > 1e-12) {
                    anisotropy = vec4<f32>(normalize(axis), strength);
                }
            }
        }
    }
    if (albedo.a <= 0.0) { discard; }
    let lit = unified_direct_lighting(input.world_position, n, albedo.rgb, roughness, metallic,
        input.position.xy, anisotropy);
    // This forward pass follows opaque screen-space lighting. Use ambient diffuse fill
    // for the newly drawn surface without applying the opaque surface's GI a second time.
    return vec4<f32>(lit + input.emission + albedo.rgb * (0.18 * (1.0 - metallic)), clamp(albedo.a, 0.0, 1.0));
}
