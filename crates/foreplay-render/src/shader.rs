//! Clean-room Godot 4 ShaderLanguage AST + `VisualShaderGraph` -> Valid WGSL Compiler.
//!
//! Mirrors `ShaderLanguage` (`servers/rendering/shader_language.cpp`),
//! `ShaderPreprocessor` (`servers/rendering/shader_preprocessor.cpp`), and
//! `VisualShader` (`scene/resources/visual_shader.cpp`) across all five Godot 4 shader
//! domains (`spatial`, `canvas_item`, `particles`, `sky`, `fog`), compiling type-checked
//! ASTs into validated WebGPU WGSL with full Cook-Torrance PBR, custom `light()`, typed
//! `render_mode` pipeline descriptors, and std140 UBO reflection.

#[path = "gdshader/mod.rs"]
pub mod gdshader;

pub use gdshader::ast::{
    BlendMode, CullMode, DepthDrawMode, DiffuseMode, InterpQualifier, RenderPipelineState,
    SamplerFilter, SamplerRepeat, ShaderCompileError, ShaderProgram, ShaderType, ShaderUniform,
    Span, SpecularMode, Type, UniformHint, UniformHints, UniformScope, UniformType,
};
pub use gdshader::preprocessor::{
    FnIncludeResolver, IncludeResolver, MapIncludeResolver, NoopIncludeResolver,
};
pub use gdshader::typecheck::ShaderUsageFlags;
pub use gdshader::visual::{VisualShaderGraph, VisualShaderNode};
pub use gdshader::wgsl_emit::{
    CompiledShader, CompiledUniform, CompiledVarying, UniformBufferLayout,
};
pub use gdshader::{
    CompileOptions, compile_gdshader, compile_gdshader_to_wgsl,
    compile_gdshader_to_wgsl_with_options, compile_gdshader_with_options,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    fn shared_wgpu_device() -> Option<&'static wgpu::Device> {
        static DEVICE: OnceLock<Option<wgpu::Device>> = OnceLock::new();
        DEVICE
            .get_or_init(|| {
                let instance = wgpu::Instance::default();
                let adapter =
                    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::LowPower,
                        force_fallback_adapter: false,
                        compatible_surface: None,
                        ..Default::default()
                    }))
                    .ok()?;
                let (device, _queue) =
                    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                        label: Some("gdshader_test_device"),
                        required_features: wgpu::Features::empty(),
                        required_limits: wgpu::Limits::downlevel_defaults(),
                        memory_hints: wgpu::MemoryHints::default(),
                        trace: wgpu::Trace::Off,
                        experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    }))
                    .ok()?;
                Some(device)
            })
            .as_ref()
    }

    fn validate_wgsl(label: &str, wgsl: &str) {
        use wgpu::naga::{
            front::wgsl as naga_wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };

        // 1. Always validate with Naga parser + full validator (works even without GPU adapter)
        let module = naga_wgsl::parse_str(wgsl).unwrap_or_else(|err| {
            panic!(
                "[{label}] Naga WGSL parse failed:\n{}\n--- WGSL ---\n{wgsl}",
                err.emit_to_string(wgsl)
            );
        });
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|err| {
                panic!(
                    "[{label}] Naga WGSL validation failed:\n{}\n--- WGSL ---\n{wgsl}",
                    err.emit_to_string(wgsl)
                );
            });

        // 2. Real hardware wgpu::Device::create_shader_module validation
        if let Some(device) = shared_wgpu_device() {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            if let Some(err) = pollster::block_on(scope.pop()) {
                panic!(
                    "[{label}] wgpu::Device::create_shader_module validation error:\n{err}\n--- WGSL ---\n{wgsl}"
                );
            }
        }
    }

    #[test]
    fn preprocessor_defines_conditionals_and_virtual_includes() {
        let resolver = MapIncludeResolver::new()
            .with_file(
                "res://shaders/common.gdshaderinc",
                r#"
#define SCALE_COLOR(c, k) ((c) * (k))
const float COMMON_GAIN = 1.25;
vec3 tint_color(vec3 base, float strength) {
    return SCALE_COLOR(base, strength * COMMON_GAIN);
}
"#,
            )
            .with_file(
                "res://shaders/cycle_a.gdshaderinc",
                "#include \"res://shaders/cycle_b.gdshaderinc\"\n",
            )
            .with_file(
                "res://shaders/cycle_b.gdshaderinc",
                "#include \"res://shaders/cycle_a.gdshaderinc\"\n",
            );

        let src = r#"
shader_type spatial;
#include "res://shaders/common.gdshaderinc"
#define USE_BOOST
#define BOOST_LEVEL 2

uniform vec3 base_tint : source_color = vec3(0.4, 0.7, 1.0);

void fragment() {
#ifdef USE_BOOST
    #if BOOST_LEVEL >= 2 && defined(USE_BOOST)
        ALBEDO = tint_color(base_tint, 1.5);
    #else
        ALBEDO = base_tint;
    #endif
#else
    ALBEDO = vec3(0.0);
#endif
#ifndef UNDEFINED_SYM
    ROUGHNESS = 0.25;
#endif
}
"#;

        let opts = CompileOptions::with_resolver(&resolver);
        let compiled =
            compile_gdshader_with_options(src, &opts).expect("preprocessed shader compiles");
        assert!(compiled.wgsl.contains("fn tint_color("));
        assert!(compiled.wgsl.contains("const COMMON_GAIN: f32 = 1.25;"));
        assert!(compiled.wgsl.contains("ROUGHNESS = 0.25;"));
        validate_wgsl("preprocessor_include_and_macros", &compiled.wgsl);

        // External define override via CompileOptions
        let toggle_src = r#"
shader_type spatial;
void fragment() {
#ifdef FORCE_RED
    ALBEDO = vec3(1.0, 0.0, 0.0);
#else
    ALBEDO = vec3(0.0, 1.0, 0.0);
#endif
}
"#;
        let opts_red = CompileOptions::with_resolver(&resolver).define("FORCE_RED", "1");
        let red_wgsl =
            compile_gdshader_to_wgsl_with_options(toggle_src, &opts_red).expect("define override");
        assert!(red_wgsl.contains("vec3<f32>(1.0, 0.0, 0.0)"));
        validate_wgsl("preprocessor_external_define", &red_wgsl);

        // Cyclic #include must cleanly error
        let cyclic_src = "shader_type spatial;\n#include \"res://shaders/cycle_a.gdshaderinc\"\n";
        let err = compile_gdshader_with_options(cyclic_src, &opts).unwrap_err();
        assert!(matches!(err, ShaderCompileError::PreprocessError { .. }));
    }

    #[test]
    fn all_uniform_types_hints_structs_consts_arrays_and_varyings_validate_on_wgpu() {
        let src = r#"
shader_type spatial;
render_mode cull_back, depth_draw_opaque, blend_mix;

struct SurfaceSample {
    vec3 color;
    float weights[2];
};

const int KERNEL_LEN = 4;
const float[4] KERNEL_WEIGHTS = { 0.1, 0.2, 0.3, 0.4 };

uniform float u_float : hint_range(-2.0, 2.0, 0.05) = 0.5;
uniform int u_int = 2;
uniform uint u_uint = 3u;
uniform bool u_bool = true;
uniform vec2 u_vec2 = vec2(1.0, 2.0);
uniform vec3 u_vec3 : source_color = vec3(0.2, 0.4, 0.6);
uniform vec4 u_vec4 : source_color = vec4(1.0, 0.5, 0.25, 1.0);
uniform ivec2 u_ivec2 = ivec2(1, 2);
uniform ivec3 u_ivec3 = ivec3(1, 2, 3);
uniform ivec4 u_ivec4 = ivec4(1, 2, 3, 4);
uniform uvec2 u_uvec2 = uvec2(1u, 2u);
uniform uvec3 u_uvec3 = uvec3(1u, 2u, 3u);
uniform uvec4 u_uvec4 = uvec4(1u, 2u, 3u, 4u);
uniform mat2 u_mat2 = mat2(1.0);
uniform mat3 u_mat3 = mat3(1.0);
uniform mat4 u_mat4 = mat4(1.0);
uniform float u_weights[KERNEL_LEN];
uniform vec2 u_offsets[2];
uniform sampler2D u_tex2d : source_color, filter_linear_mipmap, repeat_enable;
uniform sampler2DArray u_tex_arr : filter_linear, repeat_disable;
uniform samplerCube u_tex_cube : filter_linear_mipmap_anisotropic;
uniform sampler3D u_tex_3d : filter_nearest;
uniform sampler2D u_screen_tex : hint_screen_texture, filter_linear_mipmap;
uniform sampler2D u_depth_tex : hint_depth_texture, filter_nearest;
uniform sampler2D u_norm_rough_tex : hint_normal_roughness_texture, filter_linear;

varying vec3 v_world_offset;
flat varying int v_material_id;
varying mat3 v_basis;

void accumulate_sample(inout SurfaceSample s, float factor) {
    s.color = s.color * factor;
    s.weights[0] += 0.1;
}

void vertex() {
    vec2 rot_uv = u_mat2 * UV;
    UV = rot_uv + u_offsets[0];
    v_world_offset = (u_mat3 * VERTEX) + (u_mat4 * vec4(VERTEX, 1.0)).xyz * 0.01;
    v_material_id = u_int + u_ivec2.x;
    v_basis = u_mat3;
}

void fragment() {
    SurfaceSample samp = SurfaceSample(u_vec3, float[2](0.5, 0.5));
    accumulate_sample(samp, u_bool ? 1.0 : 0.5);

    vec4 c2d = texture(u_tex2d, UV);
    vec4 carr = texture(u_tex_arr, vec3(UV, 1.0));
    vec4 ccube = texture(u_tex_cube, normalize(v_basis * NORMAL));
    vec4 c3d = texture(u_tex_3d, vec3(UV, 0.5));
    vec4 cscr = texture(u_screen_tex, SCREEN_UV);
    float dval = texture(u_depth_tex, SCREEN_UV).r;
    vec4 nr = texture(u_norm_rough_tex, SCREEN_UV);

    float w_sum = 0.0;
    for (int i = 0; i < KERNEL_WEIGHTS.length(); i++) {
        w_sum += KERNEL_WEIGHTS[i] * u_weights[i];
    }
    int tag = v_material_id + int(u_uint) + u_ivec3.y + u_ivec4.z + int(u_uvec2.x + u_uvec3.y + u_uvec4.z);
    float tag_f = float(tag) * 0.0001;

    ALBEDO = (samp.color + c2d.rgb + carr.rgb + ccube.rgb + c3d.rgb + cscr.rgb + nr.rgb) * 0.15 + vec3(w_sum + dval * 0.01 + tag_f + u_float * 0.01);
    ROUGHNESS = clamp(nr.a + u_vec2.x * 0.1, 0.05, 1.0);
    ALPHA = u_vec4.a;
}
"#;

        let compiled = compile_gdshader(src).expect("full type matrix compiles");
        assert_eq!(compiled.shader_type, ShaderType::Spatial);
        assert!(compiled.usage.uses_screen_texture);
        assert!(compiled.usage.uses_depth_texture);
        assert!(compiled.usage.uses_normal_roughness_texture);
        assert_eq!(compiled.varyings.len(), 3);
        assert!(compiled.ubo_layout.total_size_bytes >= 256);

        // Verify hint reflection
        let tex2d = compiled
            .uniforms
            .iter()
            .find(|u| u.name == "u_tex2d")
            .unwrap();
        assert!(tex2d.hints.source_color);
        assert_eq!(tex2d.hints.filter, SamplerFilter::LinearMipmap);
        assert_eq!(tex2d.hints.repeat, SamplerRepeat::Enable);

        let depth = compiled
            .uniforms
            .iter()
            .find(|u| u.name == "u_depth_tex")
            .unwrap();
        assert!(depth.hints.depth_texture);
        assert_eq!(depth.hints.filter, SamplerFilter::Nearest);

        let rng = compiled
            .uniforms
            .iter()
            .find(|u| u.name == "u_float")
            .unwrap();
        assert_eq!(rng.hints.range, Some((-2.0, 2.0, Some(0.05))));

        validate_wgsl("all_types_hints_structs_arrays_varyings", &compiled.wgsl);
    }

    #[test]
    fn spatial_pbr_cook_torrance_and_custom_light_and_render_modes_validate_on_wgpu() {
        // 1. Default Spatial PBR Cook-Torrance (NOT unlit ALBEDO + EMISSION!)
        let pbr_src = r#"
shader_type spatial;
render_mode cull_back, blend_mix, depth_draw_opaque;

uniform sampler2D albedo_map : source_color;
uniform sampler2D normal_tex : hint_normal;
uniform float metalness : hint_range(0.0, 1.0) = 0.85;
uniform float rough : hint_range(0.0, 1.0) = 0.25;

void fragment() {
    vec4 base = texture(albedo_map, UV);
    ALBEDO = base.rgb;
    METALLIC = metalness;
    ROUGHNESS = rough;
    NORMAL_MAP = texture(normal_tex, UV).rgb;
    NORMAL_MAP_DEPTH = 0.9;
    RIM = 0.35;
    CLEARCOAT = 0.5;
    ALPHA = base.a;
    ALPHA_SCISSOR_THRESHOLD = 0.25;
}
"#;
        let pbr = compile_gdshader(pbr_src).expect("spatial PBR compiles");
        assert!(pbr.wgsl.contains("fn gd_eval_pbr_light("));
        assert!(pbr.wgsl.contains("fn gd_compute_light_vec_and_atten("));
        assert!(pbr.usage.uses_normal_map);
        assert!(pbr.usage.uses_alpha_scissor);
        assert!(!pbr.pipeline_state.unshaded);
        assert_eq!(pbr.pipeline_state.wgpu_cull_mode(), Some(wgpu::Face::Back));
        assert!(pbr.pipeline_state.wgpu_depth_write_enabled());
        validate_wgsl("spatial_pbr_cook_torrance", &pbr.wgsl);

        // 2. Spatial custom void light() shader
        let custom_light_src = r#"
shader_type spatial;
render_mode cull_disabled, blend_add, depth_draw_never, world_vertex_coords;

uniform vec3 rim_color : source_color = vec3(0.2, 0.8, 1.0);
varying float v_height;

void vertex() {
    v_height = VERTEX.y;
}

void fragment() {
    ALBEDO = vec3(0.8, 0.4, 0.2);
    ROUGHNESS = 0.3;
    METALLIC = 0.1;
}

void light() {
    float ndl = max(dot(NORMAL, LIGHT), 0.0);
    float band = smoothstep(0.2, 0.25, ndl);
    DIFFUSE_LIGHT += ALBEDO * LIGHT_COLOR * ATTENUATION * band;
    vec3 h = normalize(LIGHT + VIEW);
    float spec = pow(max(dot(NORMAL, h), 0.0), 32.0);
    SPECULAR_LIGHT += rim_color * LIGHT_COLOR * ATTENUATION * spec * clamp(v_height, 0.2, 1.0);
}
"#;
        let custom_light = compile_gdshader(custom_light_src).expect("custom light() compiles");
        assert!(custom_light.usage.has_light_fn);
        assert!(custom_light.wgsl.contains("fn gd_custom_light("));
        assert_eq!(custom_light.pipeline_state.cull_mode, CullMode::Disabled);
        assert_eq!(custom_light.pipeline_state.wgpu_cull_mode(), None);
        assert_eq!(custom_light.pipeline_state.blend_mode, BlendMode::Add);
        assert_eq!(custom_light.pipeline_state.depth_draw, DepthDrawMode::Never);
        assert!(!custom_light.pipeline_state.wgpu_depth_write_enabled());
        assert!(custom_light.pipeline_state.world_vertex_coords);
        validate_wgsl("spatial_custom_light", &custom_light.wgsl);

        // 3. Toon diffuse + specular + cull_front + depth_draw_always + blend_mul
        let toon_src = r#"
shader_type spatial;
render_mode cull_front, blend_mul, depth_draw_always, diffuse_toon, specular_toon, skip_vertex_transform;

void vertex() {
    VERTEX += vec3(0.0, sin(TIME), 0.0) * 0.05;
}

void fragment() {
    ALBEDO = vec3(0.9, 0.6, 0.3);
    ROUGHNESS = 0.2;
}
"#;
        let toon = compile_gdshader(toon_src).expect("toon shader compiles");
        assert_eq!(toon.pipeline_state.cull_mode, CullMode::Front);
        assert_eq!(
            toon.pipeline_state.wgpu_cull_mode(),
            Some(wgpu::Face::Front)
        );
        assert_eq!(toon.pipeline_state.blend_mode, BlendMode::Mul);
        assert_eq!(toon.pipeline_state.depth_draw, DepthDrawMode::Always);
        assert_eq!(toon.pipeline_state.diffuse_mode, DiffuseMode::Toon);
        assert_eq!(toon.pipeline_state.specular_mode, SpecularMode::Toon);
        assert!(toon.pipeline_state.skip_vertex_transform);
        validate_wgsl("spatial_toon_and_skip_transform", &toon.wgsl);

        // 4. Vertex lighting + blend_sub
        let vlit_src = r#"
shader_type spatial;
render_mode vertex_lighting, blend_sub;
void fragment() {
    ALBEDO = vec3(0.5, 0.7, 0.9);
}
"#;
        let vlit = compile_gdshader(vlit_src).expect("vertex_lighting compiles");
        assert!(vlit.pipeline_state.vertex_lighting);
        assert_eq!(vlit.pipeline_state.blend_mode, BlendMode::Sub);
        assert!(vlit.wgsl.contains("vertex_light"));
        validate_wgsl("spatial_vertex_lighting", &vlit.wgsl);
    }

    #[test]
    fn all_five_shader_domains_validate_on_wgpu_device() {
        // Domain 1: Spatial (with control flow: switch, while, do-while, mod, inverse, matrixCompMult, outerProduct)
        let spatial_src = r#"
shader_type spatial;
uniform int mode = 1;
void fragment() {
    mat2 m2 = inverse(mat2(2.0, 0.0, 0.0, 2.0));
    mat3 m3 = inverse(mat3(1.0));
    mat4 m4 = inverse(mat4(1.0));
    mat2 mc = matrixCompMult(m2, outerProduct(vec2(1.0, 0.5), vec2(0.5, 1.0)));
    float acc = 0.0;
    int k = 0;
    while (k < 3) {
        acc += mod(UV.x + float(k) * 0.2, 0.5);
        k++;
    }
    do {
        acc *= 0.95;
        k--;
    } while (k > 0);
    switch (mode) {
        case 0:
            ALBEDO = vec3(acc, mc[0][0], m3[0][0]);
            break;
        case 1:
            ALBEDO = vec3(m4[0][0], acc, 0.4);
            break;
        default:
            ALBEDO = vec3(0.2);
            break;
    }
}
"#;
        let spatial = compile_gdshader(spatial_src).expect("spatial domain");
        assert_eq!(spatial.shader_type, ShaderType::Spatial);
        assert_eq!(spatial.entry_points, vec!["vs_main", "fs_main"]);
        validate_wgsl("domain_spatial", &spatial.wgsl);

        // Domain 2: CanvasItem (vertex + fragment + TEXTURE + custom 2D light())
        let canvas_src = r#"
shader_type canvas_item;
render_mode blend_mix;

uniform vec4 tint : source_color = vec4(1.0, 0.9, 0.8, 1.0);
varying vec2 v_local_uv;

void vertex() {
    VERTEX += vec2(sin(TIME) * 2.0, 0.0);
    v_local_uv = UV;
}

void fragment() {
    vec4 tex = texture(TEXTURE, v_local_uv);
    COLOR = tex * tint;
}

void light() {
    float ndl = max(dot(NORMAL, LIGHT_DIRECTION), 0.0);
    LIGHT = vec4(COLOR.rgb * LIGHT_COLOR.rgb * LIGHT_ENERGY * ndl, LIGHT_COLOR.a);
}
"#;
        let canvas = compile_gdshader(canvas_src).expect("canvas_item domain");
        assert_eq!(canvas.shader_type, ShaderType::CanvasItem);
        assert!(canvas.usage.uses_canvas_texture);
        assert!(canvas.usage.has_light_fn);
        validate_wgsl("domain_canvas_item", &canvas.wgsl);

        // Domain 3: Particles (start() + process() compute shaders)
        let particles_src = r#"
shader_type particles;
render_mode keep_data;

uniform vec3 gravity = vec3(0.0, -9.8, 0.0);
uniform float initial_speed : hint_range(0.0, 50.0) = 6.0;

float rand_from_seed(inout uint seed) {
    uint k = seed * 1664525u + 1013904223u;
    seed = k;
    return float(k & 65535u) / 65535.0;
}

void start() {
    uint s = RANDOM_SEED + INDEX;
    float angle = rand_from_seed(s) * TAU;
    TRANSFORM = EMISSION_TRANSFORM;
    VELOCITY = vec3(cos(angle), 1.5, sin(angle)) * initial_speed;
    COLOR = vec4(1.0, 0.7, 0.2, 1.0);
    CUSTOM = vec4(0.0, LIFETIME, 0.0, 1.0);
    ACTIVE = true;
}

void process() {
    VELOCITY += (gravity + ATTRACTOR_FORCE) * DELTA;
    CUSTOM.x += DELTA;
    if (CUSTOM.x >= LIFETIME) {
        ACTIVE = false;
    }
    if (COLLIDED) {
        VELOCITY = reflect(VELOCITY, COLLISION_NORMAL) * 0.6;
        emit_subparticle(TRANSFORM, VELOCITY, COLOR, CUSTOM, FLAG_EMIT_POSITION | FLAG_EMIT_VELOCITY);
    }
}
"#;
        let particles = compile_gdshader(particles_src).expect("particles domain");
        assert_eq!(particles.shader_type, ShaderType::Particles);
        assert_eq!(particles.entry_points, vec!["start_main", "process_main"]);
        assert!(particles.pipeline_state.keep_data);
        assert!(
            particles
                .wgsl
                .contains("@compute @workgroup_size(64, 1, 1)")
        );
        validate_wgsl("domain_particles", &particles.wgsl);

        // Domain 4: Sky (sky() shader with sun disc + cubemap RADIANCE sampling)
        let sky_src = r#"
shader_type sky;
render_mode use_half_res_pass;

uniform vec3 zenith_color : source_color = vec3(0.08, 0.25, 0.65);
uniform vec3 horizon_color : source_color = vec3(0.65, 0.80, 0.95);
uniform float sun_sharpness : hint_range(1.0, 512.0) = 128.0;

void sky() {
    float up = clamp(EYEDIR.y, 0.0, 1.0);
    vec3 sky_grad = mix(horizon_color, zenith_color, pow(up, 0.6));
    if (LIGHT0_ENABLED) {
        float sun = pow(max(dot(EYEDIR, LIGHT0_DIRECTION), 0.0), sun_sharpness);
        sky_grad += LIGHT0_COLOR * LIGHT0_ENERGY * sun;
    }
    vec3 env_sample = texture(RADIANCE, EYEDIR).rgb;
    COLOR = AT_CUBEMAP_PASS ? sky_grad : mix(sky_grad, env_sample, 0.1);
    ALPHA = 1.0;
}
"#;
        let sky = compile_gdshader(sky_src).expect("sky domain");
        assert_eq!(sky.shader_type, ShaderType::Sky);
        assert!(sky.usage.uses_sky_radiance);
        assert!(sky.pipeline_state.use_half_res_pass);
        assert_eq!(sky.entry_points, vec!["vs_main", "fs_main"]);
        validate_wgsl("domain_sky", &sky.wgsl);

        // Domain 5: Fog (fog() froxel compute shader)
        let fog_src = r#"
shader_type fog;

uniform float base_density : hint_range(0.0, 2.0) = 0.35;
uniform vec3 fog_albedo : source_color = vec3(0.75, 0.82, 0.9);
uniform vec3 glow_color : source_color = vec3(0.1, 0.2, 0.35);

void fog() {
    float edge_fade = smoothstep(0.0, -0.5, SDF);
    float height_falloff = exp(-max(WORLD_POSITION.y - OBJECT_POSITION.y, 0.0) * 0.25);
    float ripple = 0.5 + 0.5 * sin(UVW.x * TAU + TIME);
    DENSITY = base_density * edge_fade * height_falloff * (0.7 + 0.3 * ripple);
    ALBEDO = fog_albedo;
    EMISSION = glow_color * DENSITY;
}
"#;
        let fog = compile_gdshader(fog_src).expect("fog domain");
        assert_eq!(fog.shader_type, ShaderType::Fog);
        assert_eq!(fog.entry_points, vec!["fog_main"]);
        assert!(fog.wgsl.contains("@compute @workgroup_size(4, 4, 4)"));
        validate_wgsl("domain_fog", &fog.wgsl);
    }

    #[test]
    fn expanded_visual_shader_graph_spatial_sky_particles_fog_validate_on_wgpu() {
        // 1. Spatial VisualShaderGraph exercising EVERY required node type!
        let mut g = VisualShaderGraph::new(ShaderType::Spatial);
        let screen = g.add_node(VisualShaderNode::ScreenTexture);
        let depth = g.add_node(VisualShaderNode::DepthTexture);
        let fresnel = g.add_node(VisualShaderNode::Fresnel {
            invert: false,
            power: 3.0,
        });
        let color_a = g.add_node(VisualShaderNode::ColorConstant([0.1, 0.4, 0.9, 1.0]));
        let mix_node = g.add_node(VisualShaderNode::Mix);
        let clamp_node = g.add_node(VisualShaderNode::Clamp);
        let smoothstep_node = g.add_node(VisualShaderNode::Smoothstep);
        let step_node = g.add_node(VisualShaderNode::Step);
        let power_node = g.add_node(VisualShaderNode::Power);
        let decomp = g.add_node(VisualShaderNode::VectorDecompose);
        let comp = g.add_node(VisualShaderNode::VectorCompose);
        let normal_tex = g.add_node(VisualShaderNode::Texture2D {
            name: "bump_map".into(),
        });
        let normal_map = g.add_node(VisualShaderNode::NormalMap);
        let custom = g.add_node(VisualShaderNode::CustomExpression {
            name: "energy_boost".into(),
            input_ports: vec![
                ("col".into(), UniformType::Vec3),
                ("rim".into(), UniformType::Float),
            ],
            output_ports: vec![("out_col".into(), UniformType::Vec3)],
            expression: "out_col = col * (1.0 + rim * 2.0);".into(),
        });
        let edge0 = g.add_node(VisualShaderNode::FloatConstant(0.1));
        let edge1 = g.add_node(VisualShaderNode::FloatConstant(0.9));
        let exp_const = g.add_node(VisualShaderNode::FloatConstant(2.2));

        // Wire ScreenTexture & ColorConstant into Mix weighted by Fresnel
        g.connect_ports((screen, 0), (mix_node, 0));
        g.connect_ports((color_a, 0), (mix_node, 1));
        g.connect_ports((fresnel, 0), (mix_node, 2));
        // Clamp DepthTexture -> Smoothstep -> Step -> Power
        g.connect_ports((depth, 0), (clamp_node, 0));
        g.connect_ports((edge0, 0), (smoothstep_node, 0));
        g.connect_ports((edge1, 0), (smoothstep_node, 1));
        g.connect_ports((clamp_node, 0), (smoothstep_node, 2));
        g.connect_ports((edge0, 0), (step_node, 0));
        g.connect_ports((smoothstep_node, 0), (step_node, 1));
        g.connect_ports((smoothstep_node, 0), (power_node, 0));
        g.connect_ports((exp_const, 0), (power_node, 1));
        // Decompose mix output and recompose with Fresnel into CustomExpression
        g.connect_ports((mix_node, 0), (decomp, 0));
        g.connect_ports((decomp, 0), (comp, 0));
        g.connect_ports((decomp, 1), (comp, 1));
        g.connect_ports((decomp, 2), (comp, 2));
        g.connect_ports((comp, 0), (custom, 0));
        g.connect_ports((fresnel, 0), (custom, 1));
        // NormalMap node
        g.connect_ports((normal_tex, 0), (normal_map, 0));
        g.connect_ports((power_node, 0), (normal_map, 1));
        // OutputSpatial ports: ALBEDO=0, ROUGHNESS=1, METALLIC=2, EMISSION=3, NORMAL_MAP=5, NORMAL_MAP_DEPTH=6
        g.connect_ports((custom, 0), (0, 0));
        g.connect_ports((power_node, 0), (0, 1));
        g.connect_ports((step_node, 0), (0, 2));
        g.connect_ports((comp, 0), (0, 3));
        g.connect_ports((normal_map, 0), (0, 5));
        g.connect_ports((normal_map, 1), (0, 6));

        let spatial_compiled = g.compile().expect("expanded spatial visual graph compiles");
        assert!(spatial_compiled.usage.uses_screen_texture);
        assert!(spatial_compiled.usage.uses_depth_texture);
        assert!(spatial_compiled.usage.uses_normal_map);
        validate_wgsl("visual_graph_spatial_full", &spatial_compiled.wgsl);

        // 2. Sky VisualShaderGraph
        let mut sky_g = VisualShaderGraph::new(ShaderType::Sky);
        let eyedir = sky_g.add_node(VisualShaderNode::Input("EYEDIR".into()));
        let sky_dec = sky_g.add_node(VisualShaderNode::VectorDecompose);
        let sky_ss = sky_g.add_node(VisualShaderNode::Smoothstep);
        let horizon = sky_g.add_node(VisualShaderNode::Vec3Constant([0.8, 0.5, 0.3]));
        let zenith = sky_g.add_node(VisualShaderNode::Vec3Constant([0.05, 0.15, 0.5]));
        let sky_mix = sky_g.add_node(VisualShaderNode::Mix);
        sky_g.connect_ports((eyedir, 0), (sky_dec, 0));
        sky_g.connect_ports((sky_dec, 1), (sky_ss, 2));
        sky_g.connect_ports((horizon, 0), (sky_mix, 0));
        sky_g.connect_ports((zenith, 0), (sky_mix, 1));
        sky_g.connect_ports((sky_ss, 0), (sky_mix, 2));
        sky_g.connect_ports((sky_mix, 0), (0, 0)); // OutputSky COLOR
        let sky_compiled = sky_g.compile().expect("sky visual graph compiles");
        assert_eq!(sky_compiled.shader_type, ShaderType::Sky);
        validate_wgsl("visual_graph_sky", &sky_compiled.wgsl);

        // 3. Particles VisualShaderGraph
        let mut part_g = VisualShaderGraph::new(ShaderType::Particles);
        let vel_in = part_g.add_node(VisualShaderNode::Input("VELOCITY".into()));
        let vel_dec = part_g.add_node(VisualShaderNode::VectorDecompose);
        let drag = part_g.add_node(VisualShaderNode::FloatConstant(0.98));
        let mul_x = part_g.add_node(VisualShaderNode::Multiply);
        let vel_comp = part_g.add_node(VisualShaderNode::VectorCompose);
        let part_col = part_g.add_node(VisualShaderNode::ColorConstant([1.0, 0.4, 0.1, 1.0]));
        part_g.connect_ports((vel_in, 0), (vel_dec, 0));
        part_g.connect_ports((vel_dec, 0), (mul_x, 0));
        part_g.connect_ports((drag, 0), (mul_x, 1));
        part_g.connect_ports((mul_x, 0), (vel_comp, 0));
        part_g.connect_ports((vel_dec, 1), (vel_comp, 1));
        part_g.connect_ports((vel_dec, 2), (vel_comp, 2));
        part_g.connect_ports((vel_comp, 0), (0, 0)); // OutputParticles VELOCITY
        part_g.connect_ports((part_col, 0), (0, 1)); // OutputParticles COLOR
        let part_compiled = part_g.compile().expect("particles visual graph compiles");
        assert_eq!(part_compiled.shader_type, ShaderType::Particles);
        validate_wgsl("visual_graph_particles", &part_compiled.wgsl);

        // 4. Fog VisualShaderGraph
        let mut fog_g = VisualShaderGraph::new(ShaderType::Fog);
        let sdf = fog_g.add_node(VisualShaderNode::Input("SDF".into()));
        let fog_step = fog_g.add_node(VisualShaderNode::Smoothstep);
        let fog_col = fog_g.add_node(VisualShaderNode::Vec3Constant([0.6, 0.7, 0.8]));
        fog_g.connect_ports((sdf, 0), (fog_step, 2));
        fog_g.connect_ports((fog_col, 0), (0, 0)); // ALBEDO
        fog_g.connect_ports((fog_step, 0), (0, 1)); // DENSITY
        let fog_compiled = fog_g.compile().expect("fog visual graph compiles");
        assert_eq!(fog_compiled.shader_type, ShaderType::Fog);
        validate_wgsl("visual_graph_fog", &fog_compiled.wgsl);

        // 5. Cycle detection error
        let mut cyc = VisualShaderGraph::new(ShaderType::Spatial);
        let a = cyc.add_node(VisualShaderNode::Add);
        let b = cyc.add_node(VisualShaderNode::Multiply);
        cyc.connect_ports((a, 0), (b, 0));
        cyc.connect_ports((b, 0), (a, 0));
        assert!(matches!(
            cyc.compile_wgsl(),
            Err(ShaderCompileError::InvalidNodeConnection(_))
        ));
    }

    #[test]
    fn typechecker_and_safety_diagnostics() {
        // Assigning to uniform must fail typecheck
        let err = compile_gdshader(
            "shader_type spatial;\nuniform float x = 1.0;\nvoid fragment() { x = 2.0; }",
        )
        .unwrap_err();
        assert!(matches!(err, ShaderCompileError::TypeError { .. }));

        // Assigning to varying in fragment stage must fail typecheck
        let err = compile_gdshader(
            "shader_type spatial;\nvarying float v;\nvoid fragment() { v = 1.0; }",
        )
        .unwrap_err();
        assert!(matches!(err, ShaderCompileError::TypeError { .. }));

        // Duplicate write swizzle must fail typecheck
        let err =
            compile_gdshader("shader_type spatial;\nvoid fragment() { ALBEDO.xx = vec2(1.0); }")
                .unwrap_err();
        assert!(matches!(err, ShaderCompileError::TypeError { .. }));

        // Invalid render_mode for fog domain must fail cleanly
        let err = compile_gdshader("shader_type fog;\nrender_mode diffuse_toon;\nvoid fog() {}")
            .unwrap_err();
        assert!(matches!(err, ShaderCompileError::InvalidRenderMode { .. }));

        // WGSL reserved keyword names in user locals/structs must escape cleanly and validate on wgpu
        let reserved_src = r#"
shader_type spatial;
void fragment() {
    float var = 0.5;
    float let = 0.25;
    float input = var + let;
    ALBEDO = vec3(input);
}
"#;
        let compiled = compile_gdshader(reserved_src).expect("reserved keywords escape cleanly");
        validate_wgsl("wgsl_reserved_keyword_escaping", &compiled.wgsl);

        // Default editor shader must compile and pass real wgpu validation
        let editor_default = r#"shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_back;

uniform sampler2D albedo_texture : source_color;
uniform float rough_mult : hint_range(0.0, 1.0) = 0.65;
uniform vec4 skate_glow : source_color = vec4(0.2, 0.7, 1.0, 1.0);

void fragment() {
    vec2 uv_tiled = UV * 2.0;
    float pulse = (sin(TIME * 2.5) + 1.0) * 0.5;
    ALBEDO = texture(albedo_texture, uv_tiled).rgb;
    EMISSION = skate_glow.rgb * pulse * 0.4;
    ROUGHNESS = rough_mult;
}
"#;
        let ed = compile_gdshader(editor_default).expect("editor default shader compiles");
        validate_wgsl("editor_default_shader", &ed.wgsl);
    }
}
