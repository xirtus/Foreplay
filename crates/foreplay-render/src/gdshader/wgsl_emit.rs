//! Clean-room Godot 4 AST -> Valid WebGPU WGSL Emitter.
//!
//! Translates type-checked Godot 4 `.gdshader` programs across all 5 domains (`Spatial`,
//! `CanvasItem`, `Particles`, `Sky`, `Fog`) into validated WebGPU WGSL, complete with:
//! - Exact WGSL uniform buffer std140 alignment/padding & `bool`/array lowering.
//! - Real Cook-Torrance PBR + Disney Burley / Lambert / Toon BRDFs for `Spatial`.
//! - Custom `void light()` wiring in `Spatial` and `CanvasItem`.
//! - Compute shaders for `Particles` (`start_main`, `process_main`) and `Fog` (`fog_main`).
//! - Fullscreen sky shader for `Sky` (`vs_main`, `fs_main`).

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

use super::ast::{
    AssignOp, BinaryOp, DiffuseMode, Expr, ExprKind, FunctionDecl, InterpQualifier, ParamQualifier,
    RenderPipelineState, ShaderProgram, ShaderType, ShaderUniform, SpecularMode, Stmt, SwitchCase,
    Type, UnaryOp, UniformDecl, UniformHints, UniformScope, UniformType,
};
use super::typecheck::{CheckedProgram, FunctionStage, ShaderUsageFlags};

/// Reflection metadata for a single compiled uniform.
#[derive(Clone, PartialEq, Debug)]
pub struct CompiledUniform {
    pub name: String,
    pub uniform_type: UniformType,
    pub scope: UniformScope,
    pub hints: UniformHints,
    pub default_value: Option<String>,
    pub group: Option<String>,
    /// Bind group 0 binding index (`0` for UBO uniforms; `>= 2` for texture/sampler pairs).
    pub binding: u32,
    /// Sampler binding index when `uniform_type.is_sampler()`.
    pub sampler_binding: Option<u32>,
    /// Byte offset inside `MaterialUniforms` for non-sampler uniforms.
    pub byte_offset: Option<u32>,
    /// Byte size inside `MaterialUniforms` for non-sampler uniforms.
    pub byte_size: Option<u32>,
}

impl CompiledUniform {
    /// Convert to backward-compatible `ShaderUniform`.
    #[must_use]
    pub fn to_shader_uniform(&self) -> ShaderUniform {
        ShaderUniform {
            name: self.name.clone(),
            uniform_type: self.uniform_type.clone(),
            hint: self.hints.primary_hint(),
            default_value: self.default_value.clone(),
        }
    }
}

/// Computed WGSL `MaterialUniforms` std140 layout summary.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct UniformBufferLayout {
    pub total_size_bytes: u32,
    pub alignment_bytes: u32,
}

/// Reflection metadata for an inter-stage `varying`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CompiledVarying {
    pub name: String,
    pub ty: Type,
    pub interpolation: InterpQualifier,
    pub first_location: u32,
    pub location_count: u32,
}

/// Complete compiled shader artifact returned by `compile_gdshader`.
#[derive(Clone, PartialEq, Debug)]
pub struct CompiledShader {
    pub shader_type: ShaderType,
    pub wgsl: String,
    pub pipeline_state: RenderPipelineState,
    pub uniforms: Vec<CompiledUniform>,
    pub ubo_layout: UniformBufferLayout,
    pub varyings: Vec<CompiledVarying>,
    pub usage: ShaderUsageFlags,
    pub entry_points: Vec<String>,
    pub warnings: Vec<String>,
}

/// Emit valid WGSL and full reflection metadata from a type-checked `CheckedProgram`.
#[must_use]
pub fn emit_wgsl_program(checked: &CheckedProgram) -> CompiledShader {
    let mut emitter = WgslEmitter::new(&checked.program, &checked.usage);
    emitter.emit_all();
    CompiledShader {
        shader_type: checked.program.shader_type,
        wgsl: emitter.out,
        pipeline_state: checked.program.pipeline_state.clone(),
        uniforms: emitter.compiled_uniforms,
        ubo_layout: emitter.ubo_layout,
        varyings: emitter.compiled_varyings,
        usage: checked.usage.clone(),
        entry_points: emitter.entry_points,
        warnings: checked.warnings.clone(),
    }
}

struct WgslEmitter<'a> {
    program: &'a ShaderProgram,
    usage: &'a ShaderUsageFlags,
    out: String,
    compiled_uniforms: Vec<CompiledUniform>,
    ubo_layout: UniformBufferLayout,
    compiled_varyings: Vec<CompiledVarying>,
    entry_points: Vec<String>,
    /// Names of uniform buffer variables (`material.<name>`)
    ubo_uniform_types: BTreeMap<String, Type>,
    /// Names of uniform arrays that use 16-byte padded wrapper structs
    wrapped_ubo_arrays: HashSet<String>,
    /// Sampler uniforms (`name -> Type`)
    sampler_uniforms: BTreeMap<String, Type>,
    /// Function signatures (`name -> Vec<Vec<ParamQualifier>>`) for call-site lowering
    func_params: BTreeMap<String, Vec<Vec<(ParamQualifier, Type)>>>,
    /// Current stage being emitted
    current_stage: FunctionStage,
    /// Pointer-backed parameters/variables in the current function (require `(*name)` deref)
    ptr_vars: HashSet<String>,
    /// Sampler parameters in the current helper function
    sampler_params: HashSet<String>,
    /// Local variable names in current scope that shadow uniforms/consts
    local_shadows: Vec<HashSet<String>>,
    /// Temp counter for hoisted call temps
    temp_counter: u32,
}

impl<'a> WgslEmitter<'a> {
    fn new(program: &'a ShaderProgram, usage: &'a ShaderUsageFlags) -> Self {
        let mut func_params: BTreeMap<String, Vec<Vec<(ParamQualifier, Type)>>> = BTreeMap::new();
        for f in &program.functions {
            func_params.entry(f.name.clone()).or_default().push(
                f.params
                    .iter()
                    .map(|p| (p.qualifier, p.ty.clone()))
                    .collect(),
            );
        }
        Self {
            program,
            usage,
            out: String::with_capacity(4096),
            compiled_uniforms: Vec::new(),
            ubo_layout: UniformBufferLayout::default(),
            compiled_varyings: Vec::new(),
            entry_points: Vec::new(),
            ubo_uniform_types: BTreeMap::new(),
            wrapped_ubo_arrays: HashSet::new(),
            sampler_uniforms: BTreeMap::new(),
            func_params,
            current_stage: FunctionStage::Helper,
            ptr_vars: HashSet::new(),
            sampler_params: HashSet::new(),
            local_shadows: Vec::new(),
            temp_counter: 0,
        }
    }

    fn emit_all(&mut self) {
        let _ = writeln!(
            self.out,
            "// Generated by Foreplay Godot 4 ShaderLanguage AST -> WGSL Compiler (domain: {})",
            self.program.shader_type
        );
        self.out.push('\n');

        // 1. Math constants
        self.out
            .push_str("const GD_PI: f32 = 3.14159265358979323846;\n");
        self.out
            .push_str("const GD_TAU: f32 = 6.28318530717958647692;\n");
        self.out
            .push_str("const GD_E: f32 = 2.71828182845904523536;\n\n");

        // 2. User structs
        for s in &self.program.structs {
            let _ = writeln!(self.out, "struct {} {{", escape_ident(&s.name));
            for f in &s.fields {
                let _ = writeln!(
                    self.out,
                    "    {}: {},",
                    escape_ident(&f.name),
                    wgsl_type(&f.ty)
                );
            }
            self.out.push_str("};\n\n");
        }

        // 3. Top-level consts
        for c in &self.program.consts {
            let init_s = self.emit_expr(&c.init);
            let _ = writeln!(
                self.out,
                "const {}: {} = {};",
                escape_ident(&c.name),
                wgsl_type(&c.ty),
                init_s
            );
        }
        if !self.program.consts.is_empty() {
            self.out.push('\n');
        }

        // 4. MaterialUniforms + Scene/Domain bindings + Samplers
        self.emit_uniforms_and_bindings();

        // 5. On-demand GLSL-compat helpers (`mod`, `inverse`, diagonal `mat`, etc.)
        self.emit_compat_helpers();

        // 6. User helper functions (non-entry functions)
        self.emit_helper_functions();

        // 7. Domain-specific entry points & lighting pipelines
        match self.program.shader_type {
            ShaderType::Spatial => self.emit_spatial_domain(),
            ShaderType::CanvasItem => self.emit_canvas_item_domain(),
            ShaderType::Particles => self.emit_particles_domain(),
            ShaderType::Sky => self.emit_sky_domain(),
            ShaderType::Fog => self.emit_fog_domain(),
        }
    }

    fn emit_uniforms_and_bindings(&mut self) {
        let mut ubo_uniforms: Vec<&UniformDecl> = Vec::new();
        let mut sampler_uniforms: Vec<&UniformDecl> = Vec::new();
        let mut needed_wrappers: BTreeMap<String, String> = BTreeMap::new();

        for u in &self.program.uniforms {
            if u.ty.is_sampler() {
                sampler_uniforms.push(u);
                self.sampler_uniforms.insert(u.name.clone(), u.ty.clone());
            } else {
                ubo_uniforms.push(u);
                self.ubo_uniform_types.insert(u.name.clone(), u.ty.clone());
                if let Type::Array(elem, _) = &u.ty
                    && needs_ubo_array_wrapper(elem)
                {
                    let key = ubo_wrapper_struct_name(elem);
                    needed_wrappers.insert(key, wgsl_ubo_elem_type(elem));
                    self.wrapped_ubo_arrays.insert(u.name.clone());
                }
            }
        }

        for (wrapper_name, elem_wgsl) in &needed_wrappers {
            let _ = writeln!(
                self.out,
                "struct {wrapper_name} {{\n    @align(16) value: {elem_wgsl},\n}};\n"
            );
        }

        // Compute exact std140 UBO layout & emit MaterialUniforms
        self.out.push_str("struct MaterialUniforms {\n");
        let mut offset: u32 = 0;
        let mut max_align: u32 = 16;

        if ubo_uniforms.is_empty() {
            self.out.push_str("    _dummy: vec4<f32>,\n");
            offset = 16;
        } else {
            for u in &ubo_uniforms {
                let (align, size) = wgsl_ubo_align_size(&u.ty);
                max_align = max_align.max(align);
                offset = align_up(offset, align);
                let field_offset = offset;
                offset += size;

                let field_wgsl = wgsl_ubo_field_type(&u.ty);
                let _ = writeln!(self.out, "    {}: {},", escape_ident(&u.name), field_wgsl);

                self.compiled_uniforms.push(CompiledUniform {
                    name: u.name.clone(),
                    uniform_type: UniformType::from_type(&u.ty).unwrap_or(UniformType::Float),
                    scope: u.scope,
                    hints: u.hints.clone(),
                    default_value: u.default_source.clone(),
                    group: u.group.clone(),
                    binding: 0,
                    sampler_binding: None,
                    byte_offset: Some(field_offset),
                    byte_size: Some(size),
                });
            }
        }
        let total_size = align_up(offset.max(16), max_align);
        self.ubo_layout = UniformBufferLayout {
            total_size_bytes: total_size,
            alignment_bytes: max_align,
        };
        self.out.push_str("};\n\n");

        // Domain-specific SceneUniforms + storage buffers
        let mut next_binding: u32 = 2;
        match self.program.shader_type {
            ShaderType::Spatial => {
                self.out.push_str(SPATIAL_SCENE_UNIFORMS_WGSL);
                self.out
                    .push_str("@group(0) @binding(0) var<uniform> material: MaterialUniforms;\n");
                self.out
                    .push_str("@group(0) @binding(1) var<uniform> scene: SceneUniforms;\n");
            }
            ShaderType::CanvasItem => {
                self.out.push_str(CANVAS_SCENE_UNIFORMS_WGSL);
                self.out
                    .push_str("@group(0) @binding(0) var<uniform> material: MaterialUniforms;\n");
                self.out
                    .push_str("@group(0) @binding(1) var<uniform> scene: SceneUniforms;\n");
                if self.usage.uses_canvas_texture {
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({next_binding}) var gd_canvas_texture: texture_2d<f32>;"
                    );
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var gd_canvas_sampler: sampler;",
                        next_binding + 1
                    );
                    next_binding += 2;
                }
            }
            ShaderType::Particles => {
                self.out.push_str(PARTICLES_SCENE_UNIFORMS_WGSL);
                self.out
                    .push_str("@group(0) @binding(0) var<uniform> material: MaterialUniforms;\n");
                self.out.push_str(
                    "@group(0) @binding(1) var<uniform> scene: ParticlesSceneUniforms;\n",
                );
                self.out.push_str(
                    "@group(0) @binding(2) var<storage, read_write> particles: array<ParticleState>;\n",
                );
                next_binding = 3;
            }
            ShaderType::Sky => {
                self.out.push_str(SKY_SCENE_UNIFORMS_WGSL);
                self.out
                    .push_str("@group(0) @binding(0) var<uniform> material: MaterialUniforms;\n");
                self.out
                    .push_str("@group(0) @binding(1) var<uniform> scene: SkySceneUniforms;\n");
                if self.usage.uses_sky_radiance {
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({next_binding}) var gd_sky_radiance_texture: texture_cube<f32>;"
                    );
                    let _ = writeln!(
                        self.out,
                        "@group(0) @binding({}) var gd_sky_radiance_sampler: sampler;",
                        next_binding + 1
                    );
                    next_binding += 2;
                }
            }
            ShaderType::Fog => {
                self.out.push_str(FOG_SCENE_UNIFORMS_WGSL);
                self.out
                    .push_str("@group(0) @binding(0) var<uniform> material: MaterialUniforms;\n");
                self.out
                    .push_str("@group(0) @binding(1) var<uniform> scene: FogSceneUniforms;\n");
                self.out.push_str(
                    "@group(0) @binding(2) var<storage, read_write> froxels: array<FogFroxel>;\n",
                );
                next_binding = 3;
            }
        }

        // User sampler uniforms
        for s in &sampler_uniforms {
            let tex_wgsl = match s.ty {
                Type::Sampler2D => "texture_2d<f32>",
                Type::Sampler2DArray => "texture_2d_array<f32>",
                Type::SamplerCube => "texture_cube<f32>",
                Type::Sampler3D => "texture_3d<f32>",
                _ => "texture_2d<f32>",
            };
            let tex_bind = next_binding;
            let samp_bind = next_binding + 1;
            next_binding += 2;
            let name = escape_ident(&s.name);
            let _ = writeln!(
                self.out,
                "@group(0) @binding({tex_bind}) var {name}_texture: {tex_wgsl};"
            );
            let _ = writeln!(
                self.out,
                "@group(0) @binding({samp_bind}) var {name}_sampler: sampler;"
            );
            self.compiled_uniforms.push(CompiledUniform {
                name: s.name.clone(),
                uniform_type: UniformType::from_type(&s.ty).unwrap_or(UniformType::Sampler2D),
                scope: s.scope,
                hints: s.hints.clone(),
                default_value: s.default_source.clone(),
                group: s.group.clone(),
                binding: tex_bind,
                sampler_binding: Some(samp_bind),
                byte_offset: None,
                byte_size: None,
            });
        }
        self.out.push('\n');
    }

    fn emit_compat_helpers(&mut self) {
        if self.usage.uses_mod {
            self.out.push_str(
                "fn gd_mod_f32(x: f32, y: f32) -> f32 { return x - y * floor(x / y); }\n\
                 fn gd_mod_vec2(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> { return x - y * floor(x / y); }\n\
                 fn gd_mod_vec3(x: vec3<f32>, y: vec3<f32>) -> vec3<f32> { return x - y * floor(x / y); }\n\
                 fn gd_mod_vec4(x: vec4<f32>, y: vec4<f32>) -> vec4<f32> { return x - y * floor(x / y); }\n\n",
            );
        }
        if self.usage.uses_mat2_diag {
            self.out.push_str(
                "fn gd_mat2_diag(s: f32) -> mat2x2<f32> { return mat2x2<f32>(vec2<f32>(s, 0.0), vec2<f32>(0.0, s)); }\n",
            );
        }
        if self.usage.uses_mat3_diag {
            self.out.push_str(
                "fn gd_mat3_diag(s: f32) -> mat3x3<f32> { return mat3x3<f32>(vec3<f32>(s, 0.0, 0.0), vec3<f32>(0.0, s, 0.0), vec3<f32>(0.0, 0.0, s)); }\n",
            );
        }
        if self.usage.uses_mat4_diag {
            self.out.push_str(
                "fn gd_mat4_diag(s: f32) -> mat4x4<f32> { return mat4x4<f32>(vec4<f32>(s, 0.0, 0.0, 0.0), vec4<f32>(0.0, s, 0.0, 0.0), vec4<f32>(0.0, 0.0, s, 0.0), vec4<f32>(0.0, 0.0, 0.0, s)); }\n",
            );
        }
        if self.usage.uses_mat3_from_mat4 {
            self.out.push_str(
                "fn gd_mat3_from_mat4(m: mat4x4<f32>) -> mat3x3<f32> { return mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz); }\n",
            );
        }
        if self.usage.uses_mat4_from_mat3 {
            self.out.push_str(
                "fn gd_mat4_from_mat3(m: mat3x3<f32>) -> mat4x4<f32> { return mat4x4<f32>(vec4<f32>(m[0], 0.0), vec4<f32>(m[1], 0.0), vec4<f32>(m[2], 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0)); }\n",
            );
        }
        if self.usage.uses_inverse_mat2 {
            self.out.push_str(INVERSE_MAT2_WGSL);
        }
        if self.usage.uses_inverse_mat3 {
            self.out.push_str(INVERSE_MAT3_WGSL);
        }
        if self.usage.uses_inverse_mat4 {
            self.out.push_str(INVERSE_MAT4_WGSL);
        }
        if self.usage.uses_matrix_comp_mult {
            self.out.push_str(MATRIX_COMP_MULT_WGSL);
        }
        if self.usage.uses_outer_product {
            self.out.push_str(OUTER_PRODUCT_WGSL);
        }
        if self.usage.uses_emit_subparticle {
            self.out.push_str(
                "fn gd_emit_subparticle(_xform: mat4x4<f32>, _vel: vec3<f32>, _col: vec4<f32>, _custom: vec4<f32>, _flags: u32) -> bool { return true; }\n\n",
            );
        }
    }

    fn emit_helper_functions(&mut self) {
        let mut overload_counts: BTreeMap<String, usize> = BTreeMap::new();
        for f in &self.program.functions {
            if self.is_entry_point(&f.name) {
                continue;
            }
            let idx = overload_counts.entry(f.name.clone()).or_insert(0);
            let fn_name = if *idx == 0 {
                escape_ident(&f.name)
            } else {
                format!("{}_{}", escape_ident(&f.name), *idx)
            };
            *idx += 1;

            self.current_stage = FunctionStage::Helper;
            self.ptr_vars.clear();
            self.sampler_params.clear();
            self.local_shadows.clear();
            self.local_shadows.push(HashSet::new());

            let ret_part = if f.return_ty == Type::Void {
                String::new()
            } else {
                format!(" -> {}", wgsl_type(&f.return_ty))
            };

            let mutated_in: HashSet<String> = f
                .params
                .iter()
                .filter(|p| {
                    !p.ty.is_sampler()
                        && matches!(p.qualifier, ParamQualifier::In)
                        && stmt_list_mutates_ident(&f.body, &p.name)
                })
                .map(|p| p.name.clone())
                .collect();

            let mut clean_params = Vec::new();
            for p in &f.params {
                let pname = escape_ident(&p.name);
                if p.ty.is_sampler() {
                    if let Some(s) = self.local_shadows.last_mut() {
                        s.insert(p.name.clone());
                    }
                    let tex_ty = match p.ty {
                        Type::Sampler2D => "texture_2d<f32>",
                        Type::Sampler2DArray => "texture_2d_array<f32>",
                        Type::SamplerCube => "texture_cube<f32>",
                        Type::Sampler3D => "texture_3d<f32>",
                        _ => "texture_2d<f32>",
                    };
                    self.sampler_params.insert(p.name.clone());
                    clean_params.push(format!("{pname}_texture: {tex_ty}"));
                    clean_params.push(format!("{pname}_sampler: sampler"));
                } else if matches!(p.qualifier, ParamQualifier::Out | ParamQualifier::InOut) {
                    self.ptr_vars.insert(p.name.clone());
                    clean_params.push(format!("{pname}: ptr<function, {}>", wgsl_type(&p.ty)));
                } else if mutated_in.contains(&p.name) {
                    if let Some(s) = self.local_shadows.last_mut() {
                        s.insert(p.name.clone());
                    }
                    clean_params.push(format!("_gd_in_{pname}: {}", wgsl_type(&p.ty)));
                } else {
                    if let Some(s) = self.local_shadows.last_mut() {
                        s.insert(p.name.clone());
                    }
                    clean_params.push(format!("{pname}: {}", wgsl_type(&p.ty)));
                }
            }

            let _ = writeln!(
                self.out,
                "fn {fn_name}({}){ret_part} {{",
                clean_params.join(", ")
            );
            if stmt_list_reads_ident(&f.body, "TIME") {
                let _ = writeln!(self.out, "    let TIME: f32 = scene.time;");
            }
            for p in &f.params {
                if mutated_in.contains(&p.name) {
                    let pname = escape_ident(&p.name);
                    let _ = writeln!(
                        self.out,
                        "    var {pname}: {} = _gd_in_{pname};",
                        wgsl_type(&p.ty)
                    );
                }
            }

            for stmt in &f.body {
                self.emit_stmt(stmt, 1);
            }
            self.out.push_str("}\n\n");
        }
    }

    fn is_entry_point(&self, name: &str) -> bool {
        matches!(
            (self.program.shader_type, name),
            (
                ShaderType::Spatial | ShaderType::CanvasItem,
                "vertex" | "fragment" | "light"
            ) | (ShaderType::Particles, "start" | "process")
                | (ShaderType::Sky, "sky")
                | (ShaderType::Fog, "fog")
        )
    }

    fn find_entry(&self, name: &str) -> Option<&'a FunctionDecl> {
        self.program.functions.iter().find(|f| f.name == name)
    }

    // =========================================================================
    // Domain 1: Spatial (Full PBR Cook-Torrance + Toon/Burley + Custom light())
    // =========================================================================

    fn emit_spatial_domain(&mut self) {
        self.entry_points.push("vs_main".into());
        self.entry_points.push("fs_main".into());

        // Emit PBR & lighting helper routines if shaded
        if !self.program.pipeline_state.unshaded {
            self.emit_spatial_lighting_helpers();
        }

        // Vertex input struct
        self.out.push_str(
            "struct VertexInput {\n\
             \x20   @location(0) position: vec3<f32>,\n\
             \x20   @location(1) normal: vec3<f32>,\n\
             \x20   @location(2) uv: vec2<f32>,\n\
             \x20   @location(3) color: vec4<f32>,\n\
             \x20   @location(4) tangent: vec4<f32>,\n\
             \x20   @location(5) uv2: vec2<f32>,\n\
             };\n\n",
        );

        // VertexOutput struct with built-ins + custom varyings
        self.out.push_str(
            "struct VertexOutput {\n\
             \x20   @builtin(position) clip_position: vec4<f32>,\n\
             \x20   @location(0) uv: vec2<f32>,\n\
             \x20   @location(1) normal: vec3<f32>,\n\
             \x20   @location(2) world_pos: vec3<f32>,\n\
             \x20   @location(3) color: vec4<f32>,\n\
             \x20   @location(4) tangent: vec3<f32>,\n\
             \x20   @location(5) binormal: vec3<f32>,\n\
             \x20   @location(6) uv2: vec2<f32>,\n",
        );
        let mut next_loc = 7u32;
        if self.program.pipeline_state.vertex_lighting && !self.program.pipeline_state.unshaded {
            let _ = writeln!(
                self.out,
                "    @location({next_loc}) vertex_light: vec3<f32>,"
            );
            next_loc += 1;
        }
        self.emit_varying_struct_fields(next_loc);
        self.out.push_str("};\n\n");

        // Optional custom light() helper function
        if let Some(light_fn) = self.find_entry("light") {
            self.emit_spatial_custom_light_fn(light_fn);
        }

        // Vertex shader
        self.current_stage = FunctionStage::Vertex;
        self.ptr_vars.clear();
        self.sampler_params.clear();
        self.local_shadows.clear();
        self.local_shadows.push(HashSet::new());

        self.out.push_str(
            "@vertex\nfn vs_main(v_in: VertexInput, @builtin(vertex_index) gd_vid: u32, @builtin(instance_index) gd_iid: u32) -> VertexOutput {\n\
             \x20   var out: VertexOutput;\n\
             \x20   let MODEL_MATRIX: mat4x4<f32> = scene.model;\n\
             \x20   let MODEL_NORMAL_MATRIX: mat3x3<f32> = mat3x3<f32>(scene.model[0].xyz, scene.model[1].xyz, scene.model[2].xyz);\n\
             \x20   let VIEW_MATRIX: mat4x4<f32> = scene.view;\n\
             \x20   let INV_VIEW_MATRIX: mat4x4<f32> = scene.inv_view;\n\
             \x20   let MAIN_CAM_INV_VIEW_MATRIX: mat4x4<f32> = scene.inv_view;\n\
             \x20   let PROJECTION_MATRIX: mat4x4<f32> = scene.proj;\n\
             \x20   let INV_PROJECTION_MATRIX: mat4x4<f32> = scene.inv_proj;\n\
             \x20   var MODELVIEW_MATRIX: mat4x4<f32> = scene.view * scene.model;\n\
             \x20   var MODELVIEW_NORMAL_MATRIX: mat3x3<f32> = mat3x3<f32>(MODELVIEW_MATRIX[0].xyz, MODELVIEW_MATRIX[1].xyz, MODELVIEW_MATRIX[2].xyz);\n\
             \x20   let NODE_POSITION_WORLD: vec3<f32> = scene.model[3].xyz;\n\
             \x20   let NODE_POSITION_VIEW: vec3<f32> = (scene.view * vec4<f32>(NODE_POSITION_WORLD, 1.0)).xyz;\n\
             \x20   let CAMERA_POSITION_WORLD: vec3<f32> = scene.camera_pos;\n\
             \x20   let CAMERA_DIRECTION_WORLD: vec3<f32> = -scene.inv_view[2].xyz;\n\
             \x20   let CAMERA_VISIBLE_LAYERS: u32 = 0xffffffffu;\n\
             \x20   let OUTPUT_IS_SRGB: bool = false;\n\
             \x20   let VIEWPORT_SIZE: vec2<f32> = scene.viewport_size;\n\
             \x20   let VERTEX_ID: i32 = i32(gd_vid);\n\
             \x20   let INSTANCE_ID: i32 = i32(gd_iid);\n\
             \x20   let INSTANCE_CUSTOM: vec4<f32> = vec4<f32>(0.0);\n\
             \x20   let TIME: f32 = scene.time;\n",
        );

        if self.program.pipeline_state.world_vertex_coords {
            self.out.push_str(
                "    var VERTEX: vec3<f32> = (scene.model * vec4<f32>(v_in.position, 1.0)).xyz;\n\
                 \x20   var NORMAL: vec3<f32> = normalize(MODEL_NORMAL_MATRIX * v_in.normal);\n\
                 \x20   var TANGENT: vec3<f32> = normalize(MODEL_NORMAL_MATRIX * v_in.tangent.xyz);\n",
            );
        } else {
            self.out.push_str(
                "    var VERTEX: vec3<f32> = v_in.position;\n\
                 \x20   var NORMAL: vec3<f32> = v_in.normal;\n\
                 \x20   var TANGENT: vec3<f32> = v_in.tangent.xyz;\n",
            );
        }
        self.out.push_str(
            "    var BINORMAL: vec3<f32> = cross(NORMAL, TANGENT) * v_in.tangent.w;\n\
             \x20   var UV: vec2<f32> = v_in.uv;\n\
             \x20   var UV2: vec2<f32> = v_in.uv2;\n\
             \x20   var COLOR: vec4<f32> = v_in.color;\n\
             \x20   var POSITION: vec4<f32> = vec4<f32>(VERTEX, 1.0);\n\
             \x20   var POINT_SIZE: f32 = 1.0;\n\
             \x20   var ROUGHNESS: f32 = 0.5;\n",
        );

        // Local writable varying shadow vars
        for v in &self.program.varyings {
            let vname = escape_ident(&v.name);
            let _ = writeln!(self.out, "    var {vname}: {};", wgsl_type(&v.ty));
        }
        self.out.push('\n');

        if let Some(vfn) = self.find_entry("vertex") {
            for stmt in &vfn.body {
                self.emit_stmt(stmt, 1);
            }
            self.out.push('\n');
        }

        // Transform outputs honoring render_mode flags
        if self.usage.uses_position_builtin {
            self.out.push_str(
                "    let world_pos_v: vec3<f32> = (scene.model * vec4<f32>(VERTEX, 1.0)).xyz;\n\
                 \x20   let world_n_v: vec3<f32> = normalize(MODEL_NORMAL_MATRIX * NORMAL);\n\
                 \x20   let world_t_v: vec3<f32> = normalize(MODEL_NORMAL_MATRIX * TANGENT);\n\
                 \x20   let world_b_v: vec3<f32> = normalize(MODEL_NORMAL_MATRIX * BINORMAL);\n\
                 \x20   out.clip_position = POSITION;\n",
            );
        } else if self.program.pipeline_state.skip_vertex_transform {
            self.out.push_str(
                "    let world_pos_v: vec3<f32> = VERTEX;\n\
                 \x20   let world_n_v: vec3<f32> = normalize(NORMAL);\n\
                 \x20   let world_t_v: vec3<f32> = normalize(TANGENT);\n\
                 \x20   let world_b_v: vec3<f32> = normalize(BINORMAL);\n\
                 \x20   out.clip_position = scene.proj * vec4<f32>(VERTEX, 1.0);\n",
            );
        } else if self.program.pipeline_state.world_vertex_coords {
            self.out.push_str(
                "    let world_pos_v: vec3<f32> = VERTEX;\n\
                 \x20   let world_n_v: vec3<f32> = normalize(NORMAL);\n\
                 \x20   let world_t_v: vec3<f32> = normalize(TANGENT);\n\
                 \x20   let world_b_v: vec3<f32> = normalize(BINORMAL);\n\
                 \x20   out.clip_position = scene.view_proj * vec4<f32>(world_pos_v, 1.0);\n",
            );
        } else {
            self.out.push_str(
                "    let world_pos_v: vec3<f32> = (scene.model * vec4<f32>(VERTEX, 1.0)).xyz;\n\
                 \x20   let world_n_v: vec3<f32> = normalize(MODEL_NORMAL_MATRIX * NORMAL);\n\
                 \x20   let world_t_v: vec3<f32> = normalize(MODEL_NORMAL_MATRIX * TANGENT);\n\
                 \x20   let world_b_v: vec3<f32> = normalize(MODEL_NORMAL_MATRIX * BINORMAL);\n\
                 \x20   out.clip_position = scene.view_proj * vec4<f32>(world_pos_v, 1.0);\n",
            );
        }

        self.out.push_str(
            "    out.uv = UV;\n\
             \x20   out.normal = world_n_v;\n\
             \x20   out.world_pos = world_pos_v;\n\
             \x20   out.color = COLOR;\n\
             \x20   out.tangent = world_t_v;\n\
             \x20   out.binormal = world_b_v;\n\
             \x20   out.uv2 = UV2;\n",
        );

        if self.program.pipeline_state.vertex_lighting && !self.program.pipeline_state.unshaded {
            self.out.push_str(
                "    var v_accum: vec3<f32> = vec3<f32>(0.0);\n\
                 \x20   let v_view: vec3<f32> = normalize(scene.camera_pos - world_pos_v);\n\
                 \x20   let v_light_n: u32 = min(scene.light_count, 8u);\n\
                 \x20   for (var li: u32 = 0u; li < v_light_n; li += 1u) {\n\
                 \x20       let ld: SceneLight = scene.lights[li];\n\
                 \x20       let la: vec4<f32> = gd_compute_light_vec_and_atten(ld, world_pos_v);\n\
                 \x20       let ndl: f32 = max(dot(world_n_v, la.xyz), 0.0);\n\
                 \x20       v_accum += ld.color_energy.rgb * ld.color_energy.w * la.w * ndl;\n\
                 \x20   }\n\
                 \x20   out.vertex_light = v_accum;\n",
            );
        }

        self.emit_varying_pack_to_out();
        self.out.push_str("    return out;\n}\n\n");

        // Fragment shader
        self.current_stage = FunctionStage::Fragment;
        self.ptr_vars.clear();
        self.sampler_params.clear();
        self.local_shadows.clear();
        self.local_shadows.push(HashSet::new());

        self.out.push_str(
            "@fragment\nfn fs_main(f_in: VertexOutput, @builtin(front_facing) FRONT_FACING: bool) -> @location(0) vec4<f32> {\n\
             \x20   var ALBEDO: vec3<f32> = vec3<f32>(1.0, 1.0, 1.0);\n\
             \x20   var ALPHA: f32 = 1.0;\n\
             \x20   var ALPHA_SCISSOR_THRESHOLD: f32 = 0.0;\n\
             \x20   var ALPHA_HASH_SCALE: f32 = 1.0;\n\
             \x20   var ALPHA_ANTIALIASING_EDGE: f32 = 0.0;\n\
             \x20   var METALLIC: f32 = 0.0;\n\
             \x20   var SPECULAR: f32 = 0.5;\n\
             \x20   var ROUGHNESS: f32 = 0.5;\n\
             \x20   var RIM: f32 = 0.0;\n\
             \x20   var RIM_TINT: f32 = 0.5;\n\
             \x20   var CLEARCOAT: f32 = 0.0;\n\
             \x20   var CLEARCOAT_ROUGHNESS: f32 = 0.1;\n\
             \x20   var ANISOTROPY: f32 = 0.0;\n\
             \x20   var ANISOTROPY_FLOW: vec2<f32> = vec2<f32>(1.0, 0.0);\n\
             \x20   var SSS_STRENGTH: f32 = 0.0;\n\
             \x20   var SSS_TRANSMITTANCE_COLOR: vec4<f32> = vec4<f32>(0.0);\n\
             \x20   var SSS_TRANSMITTANCE_DEPTH: f32 = 0.1;\n\
             \x20   var SSS_TRANSMITTANCE_BOOST: f32 = 0.0;\n\
             \x20   var BACKLIGHT: vec3<f32> = vec3<f32>(0.0);\n\
             \x20   var AO: f32 = 1.0;\n\
             \x20   var AO_LIGHT_AFFECT: f32 = 0.0;\n\
             \x20   var EMISSION: vec3<f32> = vec3<f32>(0.0, 0.0, 0.0);\n\
             \x20   var FOG: vec4<f32> = vec4<f32>(0.0);\n\
             \x20   var RADIANCE: vec4<f32> = vec4<f32>(0.0);\n\
             \x20   var IRRADIANCE: vec4<f32> = vec4<f32>(0.0);\n\
             \x20   var NORMAL: vec3<f32> = normalize(f_in.normal);\n\
             \x20   var NORMAL_MAP: vec3<f32> = vec3<f32>(0.5, 0.5, 1.0);\n\
             \x20   var NORMAL_MAP_DEPTH: f32 = 1.0;\n\
             \x20   var TANGENT: vec3<f32> = normalize(f_in.tangent);\n\
             \x20   var BINORMAL: vec3<f32> = normalize(f_in.binormal);\n\
             \x20   var DEPTH: f32 = f_in.clip_position.z;\n\
             \x20   let VERTEX: vec3<f32> = f_in.world_pos;\n\
             \x20   let UV: vec2<f32> = f_in.uv;\n\
             \x20   let UV2: vec2<f32> = f_in.uv2;\n\
             \x20   let COLOR: vec4<f32> = f_in.color;\n\
             \x20   let VIEW: vec3<f32> = normalize(scene.camera_pos - f_in.world_pos);\n\
             \x20   let FRAGCOORD: vec4<f32> = f_in.clip_position;\n\
             \x20   let VIEWPORT_SIZE: vec2<f32> = max(scene.viewport_size, vec2<f32>(1.0));\n\
             \x20   let SCREEN_UV: vec2<f32> = FRAGCOORD.xy / VIEWPORT_SIZE;\n\
             \x20   let POINT_COORD: vec2<f32> = UV;\n\
             \x20   let TIME: f32 = scene.time;\n\
             \x20   let MODEL_MATRIX: mat4x4<f32> = scene.model;\n\
             \x20   let VIEW_MATRIX: mat4x4<f32> = scene.view;\n\
             \x20   let INV_VIEW_MATRIX: mat4x4<f32> = scene.inv_view;\n\
             \x20   let PROJECTION_MATRIX: mat4x4<f32> = scene.proj;\n\
             \x20   let INV_PROJECTION_MATRIX: mat4x4<f32> = scene.inv_proj;\n\
             \x20   let MODELVIEW_MATRIX: mat4x4<f32> = scene.view * scene.model;\n\
             \x20   let NODE_POSITION_WORLD: vec3<f32> = scene.model[3].xyz;\n\
             \x20   let NODE_POSITION_VIEW: vec3<f32> = (scene.view * vec4<f32>(NODE_POSITION_WORLD, 1.0)).xyz;\n\
             \x20   let CAMERA_POSITION_WORLD: vec3<f32> = scene.camera_pos;\n\
             \x20   let CAMERA_DIRECTION_WORLD: vec3<f32> = -scene.inv_view[2].xyz;\n\
             \x20   let OUTPUT_IS_SRGB: bool = false;\n",
        );

        self.emit_varying_unpack_from_in("f_in");
        self.out.push('\n');

        if let Some(ffn) = self.find_entry("fragment") {
            for stmt in &ffn.body {
                self.emit_stmt(stmt, 1);
            }
            self.out.push('\n');
        }

        if self.usage.uses_alpha_scissor {
            self.out
                .push_str("    if (ALPHA < ALPHA_SCISSOR_THRESHOLD) { discard; }\n");
        }

        // Normal perturbation when NORMAL_MAP was written
        if self.usage.uses_normal_map {
            self.out.push_str(
                "    let gd_nm_xy: vec2<f32> = (NORMAL_MAP.xy * 2.0 - vec2<f32>(1.0)) * NORMAL_MAP_DEPTH;\n\
                 \x20   let gd_nm_z: f32 = sqrt(max(1.0 - dot(gd_nm_xy, gd_nm_xy), 0.0001));\n\
                 \x20   var N_shaded: vec3<f32> = normalize(TANGENT * gd_nm_xy.x + BINORMAL * gd_nm_xy.y + NORMAL * gd_nm_z);\n",
            );
        } else {
            self.out
                .push_str("    var N_shaded: vec3<f32> = normalize(NORMAL);\n");
        }
        self.out
            .push_str("    if (!FRONT_FACING) { N_shaded = -N_shaded; }\n");

        if self.program.pipeline_state.unshaded {
            self.out.push_str(
                "    let final_color: vec3<f32> = ALBEDO + EMISSION;\n\
                 \x20   return vec4<f32>(final_color, ALPHA);\n",
            );
        } else if self.usage.has_light_fn {
            // Custom void light() loop
            let mut var_args = String::new();
            for v in &self.program.varyings {
                let _ = write!(var_args, ", {}", escape_ident(&v.name));
            }
            self.out.push_str(
                "    var DIFFUSE_LIGHT: vec3<f32> = vec3<f32>(0.0);\n\
                 \x20   var SPECULAR_LIGHT: vec3<f32> = vec3<f32>(0.0);\n\
                 \x20   let light_total: u32 = min(scene.light_count, 8u);\n\
                 \x20   for (var li: u32 = 0u; li < light_total; li += 1u) {\n\
                 \x20       let ld: SceneLight = scene.lights[li];\n\
                 \x20       let la: vec4<f32> = gd_compute_light_vec_and_atten(ld, f_in.world_pos);\n\
                 \x20       let l_dir: vec3<f32> = la.xyz;\n\
                 \x20       let l_att: f32 = la.w;\n\
                 \x20       let l_col: vec3<f32> = ld.color_energy.rgb * ld.color_energy.w;\n\
                 \x20       let l_is_dir: bool = ld.position_type.w < 0.5;\n",
            );
            let _ = writeln!(
                self.out,
                "        gd_custom_light(VIEW, N_shaded, l_dir, l_col, l_att, ALBEDO, BACKLIGHT, METALLIC, ROUGHNESS, SPECULAR, l_is_dir, UV, UV2, FRAGCOORD, SCREEN_UV, &DIFFUSE_LIGHT, &SPECULAR_LIGHT, &ALPHA{var_args});"
            );
            self.out.push_str(
                "    }\n\
                 \x20   let ao_direct: f32 = mix(1.0, AO, AO_LIGHT_AFFECT);\n\
                 \x20   let ambient_term: vec3<f32> = scene.ambient_color.rgb * scene.ambient_color.a * ALBEDO * (1.0 - METALLIC) * AO;\n\
                 \x20   let lit_color: vec3<f32> = (DIFFUSE_LIGHT + SPECULAR_LIGHT) * ao_direct + ambient_term + EMISSION;\n\
                 \x20   let final_color: vec3<f32> = mix(lit_color, FOG.rgb, clamp(FOG.a, 0.0, 1.0));\n\
                 \x20   return vec4<f32>(final_color, ALPHA);\n",
            );
        } else if self.program.pipeline_state.vertex_lighting {
            self.out.push_str(
                "    let ambient_term: vec3<f32> = scene.ambient_color.rgb * scene.ambient_color.a * ALBEDO * AO;\n\
                 \x20   let lit_color: vec3<f32> = ALBEDO * f_in.vertex_light / GD_PI + ambient_term + EMISSION;\n\
                 \x20   let final_color: vec3<f32> = mix(lit_color, FOG.rgb, clamp(FOG.a, 0.0, 1.0));\n\
                 \x20   return vec4<f32>(final_color, ALPHA);\n",
            );
        } else {
            // Full PBR Cook-Torrance (+ diffuse_toon/burley/lambert, specular_toon/disabled, rim, clearcoat, backlight)
            self.out.push_str(
                "    let pbr_roughness: f32 = clamp(ROUGHNESS, 0.045, 1.0);\n\
                 \x20   let pbr_metallic: f32 = clamp(METALLIC, 0.0, 1.0);\n\
                 \x20   var DIFFUSE_LIGHT: vec3<f32> = vec3<f32>(0.0);\n\
                 \x20   var SPECULAR_LIGHT: vec3<f32> = vec3<f32>(0.0);\n\
                 \x20   let light_total: u32 = min(scene.light_count, 8u);\n\
                 \x20   for (var li: u32 = 0u; li < light_total; li += 1u) {\n\
                 \x20       let ld: SceneLight = scene.lights[li];\n\
                 \x20       let la: vec4<f32> = gd_compute_light_vec_and_atten(ld, f_in.world_pos);\n\
                 \x20       let l_dir: vec3<f32> = la.xyz;\n\
                 \x20       let l_rad: vec3<f32> = ld.color_energy.rgb * ld.color_energy.w * la.w;\n\
                 \x20       gd_eval_pbr_light(N_shaded, VIEW, l_dir, l_rad, ALBEDO, pbr_roughness, pbr_metallic, SPECULAR, BACKLIGHT, RIM, RIM_TINT, CLEARCOAT, CLEARCOAT_ROUGHNESS, &DIFFUSE_LIGHT, &SPECULAR_LIGHT);\n\
                 \x20   }\n\
                 \x20   let ao_direct: f32 = mix(1.0, AO, AO_LIGHT_AFFECT);\n\
                 \x20   let f0_ibl: vec3<f32> = mix(vec3<f32>(0.08 * SPECULAR * SPECULAR), ALBEDO, pbr_metallic);\n\
                 \x20   let ndotv_ibl: f32 = max(dot(N_shaded, VIEW), 0.0);\n\
                 \x20   let f_ibl: vec3<f32> = f0_ibl + (max(vec3<f32>(1.0 - pbr_roughness), f0_ibl) - f0_ibl) * pow(clamp(1.0 - ndotv_ibl, 0.0, 1.0), 5.0);\n\
                 \x20   let sky_hemi: f32 = N_shaded.y * 0.5 + 0.5;\n\
                 \x20   let hemi_tint: vec3<f32> = mix(vec3<f32>(0.25, 0.28, 0.34), vec3<f32>(1.0, 1.0, 1.0), sky_hemi);\n\
                 \x20   let env_diffuse: vec3<f32> = mix(scene.ambient_color.rgb * scene.ambient_color.a * hemi_tint, IRRADIANCE.rgb, clamp(IRRADIANCE.a, 0.0, 1.0));\n\
                 \x20   let env_specular: vec3<f32> = mix(scene.ambient_color.rgb * scene.ambient_color.a * hemi_tint, RADIANCE.rgb, clamp(RADIANCE.a, 0.0, 1.0));\n\
                 \x20   let ambient_term: vec3<f32> = ((vec3<f32>(1.0) - f_ibl) * (1.0 - pbr_metallic) * ALBEDO * env_diffuse + f_ibl * env_specular) * AO;\n\
                 \x20   let lit_color: vec3<f32> = (DIFFUSE_LIGHT + SPECULAR_LIGHT) * ao_direct + ambient_term + EMISSION;\n\
                 \x20   let final_color: vec3<f32> = mix(lit_color, FOG.rgb, clamp(FOG.a, 0.0, 1.0));\n\
                 \x20   return vec4<f32>(final_color, ALPHA);\n",
            );
        }

        self.out.push_str("}\n");
    }

    fn emit_spatial_lighting_helpers(&mut self) {
        self.out.push_str(LIGHT_ATTENUATION_WGSL);

        let diffuse_code = match self.program.pipeline_state.diffuse_mode {
            DiffuseMode::Burley => {
                "    let fd90: f32 = 0.5 + 2.0 * roughness * ldoth * ldoth;\n\
                 \x20   let fd_l: f32 = 1.0 + (fd90 - 1.0) * pow(clamp(1.0 - ndotl, 0.0, 1.0), 5.0);\n\
                 \x20   let fd_v: f32 = 1.0 + (fd90 - 1.0) * pow(clamp(1.0 - ndotv, 0.0, 1.0), 5.0);\n\
                 \x20   let diffuse_brdf: vec3<f32> = kd * albedo * (fd_l * fd_v / GD_PI) * ndotl;\n"
            }
            DiffuseMode::Lambert => {
                "    let diffuse_brdf: vec3<f32> = kd * (albedo / GD_PI) * ndotl;\n"
            }
            DiffuseMode::LambertWrap => {
                "    let wrap: f32 = clamp((dot(n, l) + roughness) / ((1.0 + roughness) * (1.0 + roughness)), 0.0, 1.0);\n\
                 \x20   let diffuse_brdf: vec3<f32> = kd * (albedo / GD_PI) * wrap;\n"
            }
            DiffuseMode::Toon => {
                "    let toon_diff: f32 = smoothstep(-roughness, max(roughness, 0.001), dot(n, l));\n\
                 \x20   let diffuse_brdf: vec3<f32> = kd * (albedo / GD_PI) * toon_diff;\n"
            }
        };

        let specular_code = match self.program.pipeline_state.specular_mode {
            SpecularMode::SchlickGgx => {
                "    let a: f32 = roughness * roughness;\n\
                 \x20   let a2: f32 = a * a;\n\
                 \x20   let denom_d: f32 = ndoth * ndoth * (a2 - 1.0) + 1.0;\n\
                 \x20   let ndf: f32 = a2 / max(GD_PI * denom_d * denom_d, 0.00001);\n\
                 \x20   let k_g: f32 = ((roughness + 1.0) * (roughness + 1.0)) * 0.125;\n\
                 \x20   let g_v: f32 = ndotv / max(ndotv * (1.0 - k_g) + k_g, 0.0001);\n\
                 \x20   let g_l: f32 = ndotl / max(ndotl * (1.0 - k_g) + k_g, 0.0001);\n\
                 \x20   let geom: f32 = g_v * g_l;\n\
                 \x20   let spec_brdf: vec3<f32> = (ndf * geom * fresnel) / max(4.0 * ndotv * ndotl, 0.0001) * ndotl;\n"
            }
            SpecularMode::Toon => {
                "    let mid: f32 = (1.0 - roughness) * 0.5;\n\
                 \x20   let toon_spec: f32 = smoothstep(mid - roughness * 0.5, mid + roughness * 0.5 + 0.001, ndoth);\n\
                 \x20   let spec_brdf: vec3<f32> = fresnel * toon_spec * ndotl;\n"
            }
            SpecularMode::Disabled => "    let spec_brdf: vec3<f32> = vec3<f32>(0.0);\n",
        };

        let _ = write!(
            self.out,
            "fn gd_eval_pbr_light(\n\
             \x20   n: vec3<f32>,\n\
             \x20   v: vec3<f32>,\n\
             \x20   l: vec3<f32>,\n\
             \x20   radiance: vec3<f32>,\n\
             \x20   albedo: vec3<f32>,\n\
             \x20   roughness: f32,\n\
             \x20   metallic: f32,\n\
             \x20   specular: f32,\n\
             \x20   backlight: vec3<f32>,\n\
             \x20   rim: f32,\n\
             \x20   rim_tint: f32,\n\
             \x20   clearcoat: f32,\n\
             \x20   clearcoat_roughness: f32,\n\
             \x20   out_diffuse: ptr<function, vec3<f32>>,\n\
             \x20   out_specular: ptr<function, vec3<f32>>,\n\
             ) {{\n\
             \x20   let ndotl: f32 = max(dot(n, l), 0.0);\n\
             \x20   let ndotv: f32 = max(dot(n, v), 0.0001);\n\
             \x20   let h: vec3<f32> = normalize(v + l);\n\
             \x20   let ndoth: f32 = max(dot(n, h), 0.0);\n\
             \x20   let ldoth: f32 = max(dot(l, h), 0.0);\n\
             \x20   let f0: vec3<f32> = mix(vec3<f32>(0.08 * specular * specular), albedo, metallic);\n\
             \x20   let fresnel: vec3<f32> = f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - ldoth, 0.0, 1.0), 5.0);\n\
             \x20   let kd: vec3<f32> = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);\n\
             {diffuse_code}\
             {specular_code}\
             \x20   let back_ndotl: f32 = max(dot(-n, l), 0.0);\n\
             \x20   let back_term: vec3<f32> = backlight * albedo * (back_ndotl / GD_PI);\n\
             \x20   let rim_f: f32 = rim * pow(clamp(1.0 - ndotv, 0.0, 1.0), 3.0) * ndotl;\n\
             \x20   let rim_col: vec3<f32> = mix(vec3<f32>(1.0), albedo, rim_tint) * rim_f;\n\
             \x20   var cc_spec: vec3<f32> = vec3<f32>(0.0);\n\
             \x20   if (clearcoat > 0.0001) {{\n\
             \x20       let cc_r: f32 = clamp(clearcoat_roughness, 0.045, 1.0);\n\
             \x20       let cc_a2: f32 = cc_r * cc_r * cc_r * cc_r;\n\
             \x20       let cc_den: f32 = ndoth * ndoth * (cc_a2 - 1.0) + 1.0;\n\
             \x20       let cc_d: f32 = cc_a2 / max(GD_PI * cc_den * cc_den, 0.00001);\n\
             \x20       let cc_f: f32 = 0.04 + 0.96 * pow(clamp(1.0 - ldoth, 0.0, 1.0), 5.0);\n\
             \x20       cc_spec = vec3<f32>(clearcoat * cc_d * cc_f * 0.25 * ndotl);\n\
             \x20   }}\n\
             \x20   (*out_diffuse) += (diffuse_brdf + back_term + rim_col) * radiance;\n\
             \x20   (*out_specular) += (spec_brdf + cc_spec) * radiance;\n\
             }}\n\n"
        );
    }

    fn emit_spatial_custom_light_fn(&mut self, light_fn: &'a FunctionDecl) {
        self.current_stage = FunctionStage::Light;
        self.ptr_vars.clear();
        self.ptr_vars.insert("DIFFUSE_LIGHT".into());
        self.ptr_vars.insert("SPECULAR_LIGHT".into());
        self.ptr_vars.insert("ALPHA".into());
        self.sampler_params.clear();
        self.local_shadows.clear();
        self.local_shadows.push(HashSet::new());

        let mut extra_params = String::new();
        for v in &self.program.varyings {
            let _ = write!(
                extra_params,
                ",\n    {}: {}",
                escape_ident(&v.name),
                wgsl_type(&v.ty)
            );
        }

        let _ = writeln!(
            self.out,
            "fn gd_custom_light(\n\
             \x20   VIEW: vec3<f32>,\n\
             \x20   NORMAL: vec3<f32>,\n\
             \x20   LIGHT: vec3<f32>,\n\
             \x20   LIGHT_COLOR: vec3<f32>,\n\
             \x20   ATTENUATION: f32,\n\
             \x20   ALBEDO: vec3<f32>,\n\
             \x20   BACKLIGHT: vec3<f32>,\n\
             \x20   METALLIC: f32,\n\
             \x20   ROUGHNESS: f32,\n\
             \x20   SPECULAR_AMOUNT: f32,\n\
             \x20   LIGHT_IS_DIRECTIONAL: bool,\n\
             \x20   UV: vec2<f32>,\n\
             \x20   UV2: vec2<f32>,\n\
             \x20   FRAGCOORD: vec4<f32>,\n\
             \x20   SCREEN_UV: vec2<f32>,\n\
             \x20   DIFFUSE_LIGHT: ptr<function, vec3<f32>>,\n\
             \x20   SPECULAR_LIGHT: ptr<function, vec3<f32>>,\n\
             \x20   ALPHA: ptr<function, f32>{extra_params}\n\
             ) {{\n\
             \x20   let TIME: f32 = scene.time;\n\
             \x20   let VIEWPORT_SIZE: vec2<f32> = scene.viewport_size;\n\
             \x20   let MODEL_MATRIX: mat4x4<f32> = scene.model;\n\
             \x20   let VIEW_MATRIX: mat4x4<f32> = scene.view;\n\
             \x20   let INV_VIEW_MATRIX: mat4x4<f32> = scene.inv_view;\n\
             \x20   let PROJECTION_MATRIX: mat4x4<f32> = scene.proj;\n\
             \x20   let NODE_POSITION_WORLD: vec3<f32> = scene.model[3].xyz;\n\
             \x20   let CAMERA_POSITION_WORLD: vec3<f32> = scene.camera_pos;"
        );

        for stmt in &light_fn.body {
            self.emit_stmt(stmt, 1);
        }
        self.out.push_str("}\n\n");
        self.ptr_vars.clear();
    }

    // =========================================================================
    // Domain 2: CanvasItem (2D Sprites/UI + Custom 2D light())
    // =========================================================================

    fn emit_canvas_item_domain(&mut self) {
        self.entry_points.push("vs_main".into());
        self.entry_points.push("fs_main".into());

        self.out.push_str(
            "struct VertexInput {\n\
             \x20   @location(0) position: vec2<f32>,\n\
             \x20   @location(1) uv: vec2<f32>,\n\
             \x20   @location(2) color: vec4<f32>,\n\
             };\n\n\
             struct VertexOutput {\n\
             \x20   @builtin(position) clip_position: vec4<f32>,\n\
             \x20   @location(0) uv: vec2<f32>,\n\
             \x20   @location(1) color: vec4<f32>,\n\
             \x20   @location(2) vertex_pos: vec2<f32>,\n",
        );
        self.emit_varying_struct_fields(3);
        self.out.push_str("};\n\n");

        if let Some(light_fn) = self.find_entry("light") {
            self.emit_canvas_custom_light_fn(light_fn);
        }

        // Vertex shader
        self.current_stage = FunctionStage::Vertex;
        self.ptr_vars.clear();
        self.sampler_params.clear();
        self.local_shadows.clear();
        self.local_shadows.push(HashSet::new());

        self.out.push_str(
            "@vertex\nfn vs_main(v_in: VertexInput, @builtin(vertex_index) gd_vid: u32, @builtin(instance_index) gd_iid: u32) -> VertexOutput {\n\
             \x20   var out: VertexOutput;\n\
             \x20   var VERTEX: vec2<f32> = v_in.position;\n\
             \x20   var UV: vec2<f32> = v_in.uv;\n\
             \x20   var COLOR: vec4<f32> = v_in.color;\n\
             \x20   var POINT_SIZE: f32 = 1.0;\n\
             \x20   let TIME: f32 = scene.time;\n\
             \x20   let MODEL_MATRIX: mat4x4<f32> = scene.model;\n\
             \x20   let CANVAS_MATRIX: mat4x4<f32> = scene.canvas_matrix;\n\
             \x20   let SCREEN_MATRIX: mat4x4<f32> = scene.screen_matrix;\n\
             \x20   let TEXTURE_PIXEL_SIZE: vec2<f32> = scene.texture_pixel_size;\n\
             \x20   let VERTEX_ID: i32 = i32(gd_vid);\n\
             \x20   let INSTANCE_ID: i32 = i32(gd_iid);\n\
             \x20   let INSTANCE_CUSTOM: vec4<f32> = vec4<f32>(0.0);\n\
             \x20   let AT_LIGHT_PASS: bool = false;\n",
        );
        for v in &self.program.varyings {
            let _ = writeln!(
                self.out,
                "    var {}: {};",
                escape_ident(&v.name),
                wgsl_type(&v.ty)
            );
        }
        self.out.push('\n');

        if let Some(vfn) = self.find_entry("vertex") {
            for stmt in &vfn.body {
                self.emit_stmt(stmt, 1);
            }
            self.out.push('\n');
        }

        if self.program.pipeline_state.skip_vertex_transform {
            self.out
                .push_str("    out.clip_position = vec4<f32>(VERTEX, 0.0, 1.0);\n");
        } else {
            self.out.push_str(
                "    out.clip_position = scene.screen_matrix * scene.canvas_matrix * scene.model * vec4<f32>(VERTEX, 0.0, 1.0);\n",
            );
        }
        self.out.push_str(
            "    out.uv = UV;\n\
             \x20   out.color = COLOR;\n\
             \x20   out.vertex_pos = VERTEX;\n",
        );
        self.emit_varying_pack_to_out();
        self.out.push_str("    return out;\n}\n\n");

        // Fragment shader
        self.current_stage = FunctionStage::Fragment;
        self.ptr_vars.clear();
        self.sampler_params.clear();
        self.local_shadows.clear();
        self.local_shadows.push(HashSet::new());

        self.out.push_str(
            "@fragment\nfn fs_main(f_in: VertexOutput) -> @location(0) vec4<f32> {\n\
             \x20   var COLOR: vec4<f32> = f_in.color;\n\
             \x20   var NORMAL: vec3<f32> = vec3<f32>(0.0, 0.0, 1.0);\n\
             \x20   var NORMAL_MAP: vec3<f32> = vec3<f32>(0.5, 0.5, 1.0);\n\
             \x20   var NORMAL_MAP_DEPTH: f32 = 1.0;\n\
             \x20   var SPECULAR_SHININESS: vec4<f32> = vec4<f32>(1.0);\n\
             \x20   var LIGHT_VERTEX: vec3<f32> = vec3<f32>(f_in.vertex_pos, 0.0);\n\
             \x20   let UV: vec2<f32> = f_in.uv;\n\
             \x20   let VERTEX: vec2<f32> = f_in.vertex_pos;\n\
             \x20   let FRAGCOORD: vec4<f32> = f_in.clip_position;\n\
             \x20   let SCREEN_PIXEL_SIZE: vec2<f32> = scene.screen_pixel_size;\n\
             \x20   let SCREEN_UV: vec2<f32> = FRAGCOORD.xy * SCREEN_PIXEL_SIZE;\n\
             \x20   let POINT_COORD: vec2<f32> = UV;\n\
             \x20   let TEXTURE_PIXEL_SIZE: vec2<f32> = scene.texture_pixel_size;\n\
             \x20   let TIME: f32 = scene.time;\n\
             \x20   let AT_LIGHT_PASS: bool = false;\n",
        );
        self.emit_varying_unpack_from_in("f_in");
        self.out.push('\n');

        if let Some(ffn) = self.find_entry("fragment") {
            for stmt in &ffn.body {
                self.emit_stmt(stmt, 1);
            }
            self.out.push('\n');
        }

        if !self.program.pipeline_state.unshaded && self.usage.has_light_fn {
            let mut var_args = String::new();
            for v in &self.program.varyings {
                let _ = write!(var_args, ", {}", escape_ident(&v.name));
            }
            self.out.push_str(
                "    var lit_accum: vec4<f32> = select(COLOR, vec4<f32>(0.0, 0.0, 0.0, COLOR.a), scene.light_only != 0u);\n\
                 \x20   let l_count: u32 = min(scene.light_count, 4u);\n\
                 \x20   for (var li: u32 = 0u; li < l_count; li += 1u) {\n\
                 \x20       let cl: CanvasLight2D = scene.lights[li];\n\
                 \x20       var LIGHT: vec4<f32> = vec4<f32>(0.0);\n",
            );
            let _ = writeln!(
                self.out,
                "        gd_canvas_custom_light(UV, COLOR, NORMAL, SPECULAR_SHININESS, cl.color, cl.params.x, cl.position_height.xyz, cl.direction_is_dir.xyz, cl.direction_is_dir.w > 0.5, vec4<f32>(1.0), SCREEN_UV, FRAGCOORD, &LIGHT, &LIGHT_VERTEX{var_args});"
            );
            self.out.push_str(
                "        lit_accum = vec4<f32>(lit_accum.rgb + LIGHT.rgb * LIGHT.a, lit_accum.a);\n\
                 \x20   }\n\
                 \x20   return lit_accum;\n",
            );
        } else {
            self.out.push_str("    return COLOR;\n");
        }
        self.out.push_str("}\n");
    }

    fn emit_canvas_custom_light_fn(&mut self, light_fn: &'a FunctionDecl) {
        self.current_stage = FunctionStage::Light;
        self.ptr_vars.clear();
        self.ptr_vars.insert("LIGHT".into());
        self.ptr_vars.insert("LIGHT_VERTEX".into());
        self.sampler_params.clear();
        self.local_shadows.clear();
        self.local_shadows.push(HashSet::new());

        let mut extra_params = String::new();
        for v in &self.program.varyings {
            let _ = write!(
                extra_params,
                ",\n    {}: {}",
                escape_ident(&v.name),
                wgsl_type(&v.ty)
            );
        }
        let _ = writeln!(
            self.out,
            "fn gd_canvas_custom_light(\n\
             \x20   UV: vec2<f32>,\n\
             \x20   COLOR: vec4<f32>,\n\
             \x20   NORMAL: vec3<f32>,\n\
             \x20   SPECULAR_SHININESS: vec4<f32>,\n\
             \x20   LIGHT_COLOR: vec4<f32>,\n\
             \x20   LIGHT_ENERGY: f32,\n\
             \x20   LIGHT_POSITION: vec3<f32>,\n\
             \x20   LIGHT_DIRECTION: vec3<f32>,\n\
             \x20   LIGHT_IS_DIRECTIONAL: bool,\n\
             \x20   SHADOW_MODULATE: vec4<f32>,\n\
             \x20   SCREEN_UV: vec2<f32>,\n\
             \x20   FRAGCOORD: vec4<f32>,\n\
             \x20   LIGHT: ptr<function, vec4<f32>>,\n\
             \x20   LIGHT_VERTEX: ptr<function, vec3<f32>>{extra_params}\n\
             ) {{\n\
             \x20   let TIME: f32 = scene.time;\n\
             \x20   let TEXTURE_PIXEL_SIZE: vec2<f32> = scene.texture_pixel_size;"
        );
        for stmt in &light_fn.body {
            self.emit_stmt(stmt, 1);
        }
        self.out.push_str("}\n\n");
        self.ptr_vars.clear();
    }

    // =========================================================================
    // Domain 3: Particles (`start()` & `process()` GPU Compute Kernels)
    // =========================================================================

    fn emit_particles_domain(&mut self) {
        self.entry_points.push("start_main".into());
        self.entry_points.push("process_main".into());

        // start_main
        self.emit_particles_entry(
            "start_main",
            FunctionStage::Start,
            self.find_entry("start"),
            false,
        );
        // process_main
        self.emit_particles_entry(
            "process_main",
            FunctionStage::Process,
            self.find_entry("process"),
            true,
        );
    }

    fn emit_particles_entry(
        &mut self,
        entry_name: &str,
        stage: FunctionStage,
        func: Option<&'a FunctionDecl>,
        is_process: bool,
    ) {
        self.current_stage = stage;
        self.ptr_vars.clear();
        self.sampler_params.clear();
        self.local_shadows.clear();
        self.local_shadows.push(HashSet::new());

        let _ = writeln!(
            self.out,
            "@compute @workgroup_size(64, 1, 1)\n\
             fn {entry_name}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
             \x20   let idx: u32 = gid.x;\n\
             \x20   if (idx >= scene.particle_count) {{ return; }}\n\
             \x20   var p: ParticleState = particles[idx];\n\
             \x20   var TRANSFORM: mat4x4<f32> = p.transform;\n\
             \x20   var VELOCITY: vec3<f32> = p.velocity_mass.xyz;\n\
             \x20   var MASS: f32 = max(p.velocity_mass.w, 0.0001);\n\
             \x20   var COLOR: vec4<f32> = p.color;\n\
             \x20   var CUSTOM: vec4<f32> = p.custom;\n\
             \x20   var ACTIVE: bool = p.flags_state.x != 0u;\n\
             \x20   var USERDATA1: vec4<f32> = p.userdata1;\n\
             \x20   var USERDATA2: vec4<f32> = p.userdata2;\n\
             \x20   var USERDATA3: vec4<f32> = vec4<f32>(0.0);\n\
             \x20   var USERDATA4: vec4<f32> = vec4<f32>(0.0);\n\
             \x20   var USERDATA5: vec4<f32> = vec4<f32>(0.0);\n\
             \x20   var USERDATA6: vec4<f32> = vec4<f32>(0.0);\n\
             \x20   let TIME: f32 = scene.time;\n\
             \x20   let DELTA: f32 = scene.delta;\n\
             \x20   let LIFETIME: f32 = scene.lifetime;\n\
             \x20   let INDEX: u32 = idx;\n\
             \x20   let NUMBER: u32 = p.flags_state.y;\n\
             \x20   let RANDOM_SEED: u32 = scene.random_seed ^ (idx * 747796405u + 2891336453u);\n\
             \x20   let EMISSION_TRANSFORM: mat4x4<f32> = scene.emission_transform;\n\
             \x20   let ATTRACTOR_FORCE: vec3<f32> = scene.attractor_force.xyz;\n\
             \x20   let AMOUNT_RATIO: f32 = scene.attractor_force.w;\n\
             \x20   let COLLIDED: bool = p.flags_state.z != 0u;\n\
             \x20   let COLLISION_NORMAL: vec3<f32> = p.collision.xyz;\n\
             \x20   let COLLISION_DEPTH: f32 = p.collision.w;\n\
             \x20   let RESTART: bool = {};\n\
             \x20   let RESTART_POSITION: bool = RESTART;\n\
             \x20   let RESTART_ROT_SCALE: bool = RESTART;\n\
             \x20   let RESTART_VELOCITY: bool = RESTART;\n\
             \x20   let RESTART_COLOR: bool = RESTART;\n\
             \x20   let RESTART_CUSTOM: bool = RESTART;\n\
             \x20   let FLAG_EMIT_POSITION: u32 = 1u;\n\
             \x20   let FLAG_EMIT_ROT_SCALE: u32 = 2u;\n\
             \x20   let FLAG_EMIT_VELOCITY: u32 = 4u;\n\
             \x20   let FLAG_EMIT_COLOR: u32 = 8u;\n\
             \x20   let FLAG_EMIT_CUSTOM: u32 = 16u;\n",
            if is_process { "false" } else { "true" }
        );

        if let Some(f) = func {
            for stmt in &f.body {
                self.emit_stmt(stmt, 1);
            }
            self.out.push('\n');
        }

        if is_process && !self.program.pipeline_state.disable_velocity {
            self.out.push_str(
                "    if (ACTIVE) {\n\
                 \x20       TRANSFORM[3] = vec4<f32>(TRANSFORM[3].xyz + VELOCITY * DELTA, 1.0);\n\
                 \x20   }\n",
            );
        }

        self.out.push_str(
            "    p.transform = TRANSFORM;\n\
             \x20   p.velocity_mass = vec4<f32>(VELOCITY, MASS);\n\
             \x20   p.color = COLOR;\n\
             \x20   p.custom = CUSTOM;\n\
             \x20   p.flags_state.x = select(0u, 1u, ACTIVE);\n\
             \x20   p.userdata1 = USERDATA1;\n\
             \x20   p.userdata2 = USERDATA2;\n\
             \x20   particles[idx] = p;\n\
             }\n\n",
        );
    }

    // =========================================================================
    // Domain 4: Sky (`sky()` Fullscreen Atmospheric / Procedural Shader)
    // =========================================================================

    fn emit_sky_domain(&mut self) {
        self.entry_points.push("vs_main".into());
        self.entry_points.push("fs_main".into());

        self.out.push_str(
            "struct SkyVertexOutput {\n\
             \x20   @builtin(position) clip_position: vec4<f32>,\n\
             \x20   @location(0) screen_uv: vec2<f32>,\n\
             };\n\n\
             @vertex\n\
             fn vs_main(@builtin(vertex_index) vid: u32) -> SkyVertexOutput {\n\
             \x20   var out: SkyVertexOutput;\n\
             \x20   let x: f32 = f32((vid & 1u) << 2u) - 1.0;\n\
             \x20   let y: f32 = f32((vid & 2u) << 1u) - 1.0;\n\
             \x20   out.clip_position = vec4<f32>(x, y, 1.0, 1.0);\n\
             \x20   out.screen_uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);\n\
             \x20   return out;\n\
             }\n\n",
        );

        self.current_stage = FunctionStage::Sky;
        self.ptr_vars.clear();
        self.sampler_params.clear();
        self.local_shadows.clear();
        self.local_shadows.push(HashSet::new());

        self.out.push_str(
            "@fragment\n\
             fn fs_main(f_in: SkyVertexOutput) -> @location(0) vec4<f32> {\n\
             \x20   let SCREEN_UV: vec2<f32> = f_in.screen_uv;\n\
             \x20   let FRAGCOORD: vec4<f32> = f_in.clip_position;\n\
             \x20   let ndc: vec4<f32> = vec4<f32>(SCREEN_UV.x * 2.0 - 1.0, 1.0 - SCREEN_UV.y * 2.0, 1.0, 1.0);\n\
             \x20   let view_ray: vec4<f32> = scene.inv_proj * ndc;\n\
             \x20   let EYEDIR: vec3<f32> = normalize((scene.inv_view * vec4<f32>(normalize(view_ray.xyz), 0.0)).xyz);\n\
             \x20   let SKY_COORDS: vec2<f32> = vec2<f32>(atan2(EYEDIR.x, -EYEDIR.z) / GD_TAU + 0.5, acos(clamp(EYEDIR.y, -1.0, 1.0)) / GD_PI);\n\
             \x20   let POSITION: vec3<f32> = scene.camera_pos;\n\
             \x20   let TIME: f32 = scene.time;\n\
             \x20   let AT_CUBEMAP_PASS: bool = (scene.pass_flags & 1u) != 0u;\n\
             \x20   let AT_HALF_RES_PASS: bool = (scene.pass_flags & 2u) != 0u;\n\
             \x20   let AT_QUARTER_RES_PASS: bool = (scene.pass_flags & 4u) != 0u;\n\
             \x20   let HALF_RES_COLOR: vec4<f32> = vec4<f32>(0.0);\n\
             \x20   let QUARTER_RES_COLOR: vec4<f32> = vec4<f32>(0.0);\n\
             \x20   var COLOR: vec3<f32> = vec3<f32>(0.0);\n\
             \x20   var ALPHA: f32 = 1.0;\n\
             \x20   var FOG: vec4<f32> = vec4<f32>(0.0);\n",
        );

        for idx in 0..4 {
            let _ = writeln!(
                self.out,
                "    let LIGHT{idx}_ENABLED: bool = scene.lights[{idx}].color_energy.w > 0.0;\n\
                 \x20   let LIGHT{idx}_DIRECTION: vec3<f32> = normalize(scene.lights[{idx}].direction_size.xyz);\n\
                 \x20   let LIGHT{idx}_COLOR: vec3<f32> = scene.lights[{idx}].color_energy.rgb;\n\
                 \x20   let LIGHT{idx}_ENERGY: f32 = scene.lights[{idx}].color_energy.w;\n\
                 \x20   let LIGHT{idx}_SIZE: f32 = scene.lights[{idx}].direction_size.w;"
            );
        }
        self.out.push('\n');

        if let Some(sfn) = self.find_entry("sky") {
            for stmt in &sfn.body {
                self.emit_stmt(stmt, 1);
            }
            self.out.push('\n');
        }

        self.out.push_str(
            "    return vec4<f32>(mix(COLOR, FOG.rgb, clamp(FOG.a, 0.0, 1.0)), ALPHA);\n}\n",
        );
    }

    // =========================================================================
    // Domain 5: Fog (`fog()` Volumetric Froxel Compute Injection)
    // =========================================================================

    fn emit_fog_domain(&mut self) {
        self.entry_points.push("fog_main".into());

        self.current_stage = FunctionStage::Fog;
        self.ptr_vars.clear();
        self.sampler_params.clear();
        self.local_shadows.clear();
        self.local_shadows.push(HashSet::new());

        self.out.push_str(
            "@compute @workgroup_size(4, 4, 4)\n\
             fn fog_main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
             \x20   let dims: vec3<u32> = scene.froxel_dims.xyz;\n\
             \x20   if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z) { return; }\n\
             \x20   let UVW: vec3<f32> = (vec3<f32>(gid) + vec3<f32>(0.5)) / max(vec3<f32>(dims), vec3<f32>(1.0));\n\
             \x20   let SIZE: vec3<f32> = scene.volume_size.xyz;\n\
             \x20   let EXTENTS: vec3<f32> = SIZE * 0.5;\n\
             \x20   let OBJECT_POSITION: vec3<f32> = scene.volume_origin.xyz;\n\
             \x20   let local_pos: vec3<f32> = (UVW - vec3<f32>(0.5)) * SIZE;\n\
             \x20   let WORLD_POSITION: vec3<f32> = OBJECT_POSITION + local_pos;\n\
             \x20   let q_sdf: vec3<f32> = abs(local_pos) - EXTENTS;\n\
             \x20   let SDF: f32 = length(max(q_sdf, vec3<f32>(0.0))) + min(max(q_sdf.x, max(q_sdf.y, q_sdf.z)), 0.0);\n\
             \x20   let TIME: f32 = scene.time;\n\
             \x20   var ALBEDO: vec3<f32> = vec3<f32>(1.0, 1.0, 1.0);\n\
             \x20   var DENSITY: f32 = 0.0;\n\
             \x20   var EMISSION: vec3<f32> = vec3<f32>(0.0, 0.0, 0.0);\n\n",
        );

        if let Some(ffn) = self.find_entry("fog") {
            for stmt in &ffn.body {
                self.emit_stmt(stmt, 1);
            }
            self.out.push('\n');
        }

        self.out.push_str(
            "    let flat_idx: u32 = gid.x + gid.y * dims.x + gid.z * dims.x * dims.y;\n\
             \x20   froxels[flat_idx].albedo_density = vec4<f32>(ALBEDO, max(DENSITY, 0.0));\n\
             \x20   froxels[flat_idx].emission_pad = vec4<f32>(EMISSION, 0.0);\n\
             }\n",
        );
    }

    // =========================================================================
    // Varying Packing / Unpacking
    // =========================================================================

    fn emit_varying_struct_fields(&mut self, start_loc: u32) {
        let mut loc = start_loc;
        for v in &self.program.varyings {
            let vname = escape_ident(&v.name);
            let first = loc;
            let flat_attr =
                if v.interpolation == InterpQualifier::Flat || v.ty.requires_flat_interpolation() {
                    "@interpolate(flat) "
                } else {
                    ""
                };
            match &v.ty {
                Type::Bool => {
                    let _ = writeln!(
                        self.out,
                        "    @location({loc}) @interpolate(flat) gd_var_{vname}: u32,"
                    );
                    loc += 1;
                }
                Type::Mat2 => {
                    for c in 0..2 {
                        let _ = writeln!(
                            self.out,
                            "    @location({loc}) {flat_attr}gd_var_{vname}_c{c}: vec2<f32>,"
                        );
                        loc += 1;
                    }
                }
                Type::Mat3 => {
                    for c in 0..3 {
                        let _ = writeln!(
                            self.out,
                            "    @location({loc}) {flat_attr}gd_var_{vname}_c{c}: vec3<f32>,"
                        );
                        loc += 1;
                    }
                }
                Type::Mat4 => {
                    for c in 0..4 {
                        let _ = writeln!(
                            self.out,
                            "    @location({loc}) {flat_attr}gd_var_{vname}_c{c}: vec4<f32>,"
                        );
                        loc += 1;
                    }
                }
                Type::Array(inner, len) => {
                    let elem_ty = wgsl_varying_scalar_or_vec(inner);
                    let elem_flat = if v.interpolation == InterpQualifier::Flat
                        || inner.requires_flat_interpolation()
                    {
                        "@interpolate(flat) "
                    } else {
                        ""
                    };
                    for idx in 0..*len {
                        let _ = writeln!(
                            self.out,
                            "    @location({loc}) {elem_flat}gd_var_{vname}_e{idx}: {elem_ty},"
                        );
                        loc += 1;
                    }
                }
                _ => {
                    let _ = writeln!(
                        self.out,
                        "    @location({loc}) {flat_attr}gd_var_{vname}: {},",
                        wgsl_varying_scalar_or_vec(&v.ty)
                    );
                    loc += 1;
                }
            }
            self.compiled_varyings.push(CompiledVarying {
                name: v.name.clone(),
                ty: v.ty.clone(),
                interpolation: v.interpolation,
                first_location: first,
                location_count: loc - first,
            });
        }
    }

    fn emit_varying_pack_to_out(&mut self) {
        for v in &self.program.varyings {
            let vname = escape_ident(&v.name);
            match &v.ty {
                Type::Bool => {
                    let _ = writeln!(
                        self.out,
                        "    out.gd_var_{vname} = select(0u, 1u, {vname});"
                    );
                }
                Type::Mat2 => {
                    let _ = writeln!(self.out, "    out.gd_var_{vname}_c0 = {vname}[0];");
                    let _ = writeln!(self.out, "    out.gd_var_{vname}_c1 = {vname}[1];");
                }
                Type::Mat3 => {
                    for c in 0..3 {
                        let _ = writeln!(self.out, "    out.gd_var_{vname}_c{c} = {vname}[{c}];");
                    }
                }
                Type::Mat4 => {
                    for c in 0..4 {
                        let _ = writeln!(self.out, "    out.gd_var_{vname}_c{c} = {vname}[{c}];");
                    }
                }
                Type::Array(inner, len) => {
                    for idx in 0..*len {
                        if matches!(inner.as_ref(), Type::Bool) {
                            let _ = writeln!(
                                self.out,
                                "    out.gd_var_{vname}_e{idx} = select(0u, 1u, {vname}[{idx}]);"
                            );
                        } else {
                            let _ = writeln!(
                                self.out,
                                "    out.gd_var_{vname}_e{idx} = {vname}[{idx}];"
                            );
                        }
                    }
                }
                _ => {
                    let _ = writeln!(self.out, "    out.gd_var_{vname} = {vname};");
                }
            }
        }
    }

    fn emit_varying_unpack_from_in(&mut self, in_name: &str) {
        for v in &self.program.varyings {
            let vname = escape_ident(&v.name);
            match &v.ty {
                Type::Bool => {
                    let _ = writeln!(
                        self.out,
                        "    let {vname}: bool = {in_name}.gd_var_{vname} != 0u;"
                    );
                }
                Type::Mat2 => {
                    let _ = writeln!(
                        self.out,
                        "    let {vname}: mat2x2<f32> = mat2x2<f32>({in_name}.gd_var_{vname}_c0, {in_name}.gd_var_{vname}_c1);"
                    );
                }
                Type::Mat3 => {
                    let _ = writeln!(
                        self.out,
                        "    let {vname}: mat3x3<f32> = mat3x3<f32>({in_name}.gd_var_{vname}_c0, {in_name}.gd_var_{vname}_c1, {in_name}.gd_var_{vname}_c2);"
                    );
                }
                Type::Mat4 => {
                    let _ = writeln!(
                        self.out,
                        "    let {vname}: mat4x4<f32> = mat4x4<f32>({in_name}.gd_var_{vname}_c0, {in_name}.gd_var_{vname}_c1, {in_name}.gd_var_{vname}_c2, {in_name}.gd_var_{vname}_c3);"
                    );
                }
                Type::Array(inner, len) => {
                    let elems: Vec<String> = (0..*len)
                        .map(|idx| {
                            if matches!(inner.as_ref(), Type::Bool) {
                                format!("({in_name}.gd_var_{vname}_e{idx} != 0u)")
                            } else {
                                format!("{in_name}.gd_var_{vname}_e{idx}")
                            }
                        })
                        .collect();
                    let _ = writeln!(
                        self.out,
                        "    let {vname}: {} = {}({});",
                        wgsl_type(&v.ty),
                        wgsl_type(&v.ty),
                        elems.join(", ")
                    );
                }
                _ => {
                    let _ = writeln!(
                        self.out,
                        "    let {vname}: {} = {in_name}.gd_var_{vname};",
                        wgsl_type(&v.ty)
                    );
                }
            }
        }
    }

    // =========================================================================
    // Statement Emission
    // =========================================================================

    fn emit_stmt(&mut self, stmt: &Stmt, indent: usize) {
        let pad = "    ".repeat(indent);
        match stmt {
            Stmt::Empty => {}
            Stmt::Block(stmts) => {
                self.local_shadows.push(HashSet::new());
                let _ = writeln!(self.out, "{pad}{{");
                for s in stmts {
                    self.emit_stmt(s, indent + 1);
                }
                let _ = writeln!(self.out, "{pad}}}");
                self.local_shadows.pop();
            }
            Stmt::VarDecl {
                is_const, decls, ..
            } => {
                let kw = if *is_const { "let" } else { "var" };
                for d in decls {
                    let name = escape_ident(&d.name);
                    let ty_s = wgsl_type(&d.ty);
                    if let Some(init) = &d.init {
                        let init_s = self.emit_expr_for_type(init, &d.ty);
                        let _ = writeln!(self.out, "{pad}{kw} {name}: {ty_s} = {init_s};");
                    } else {
                        let _ = writeln!(self.out, "{pad}{kw} {name}: {ty_s};");
                    }
                    if let Some(scope) = self.local_shadows.last_mut() {
                        scope.insert(d.name.clone());
                    }
                }
            }
            Stmt::Expr { expr, .. } => {
                self.emit_expr_stmt(expr, &pad);
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let c = self.emit_expr(cond);
                let _ = writeln!(self.out, "{pad}if ({c}) {{");
                self.emit_stmt_as_block_body(then_branch, indent + 1);
                if let Some(el) = else_branch {
                    let _ = writeln!(self.out, "{pad}}} else {{");
                    self.emit_stmt_as_block_body(el, indent + 1);
                }
                let _ = writeln!(self.out, "{pad}}}");
            }
            Stmt::For {
                init,
                cond,
                post,
                body,
                ..
            } => {
                self.local_shadows.push(HashSet::new());
                let init_s = match init.as_deref() {
                    Some(Stmt::VarDecl {
                        is_const, decls, ..
                    }) if decls.len() == 1 => {
                        let d = &decls[0];
                        let kw = if *is_const { "let" } else { "var" };
                        let name = escape_ident(&d.name);
                        let ty_s = wgsl_type(&d.ty);
                        let s = if let Some(e) = &d.init {
                            format!(
                                "{kw} {name}: {ty_s} = {}",
                                self.emit_expr_for_type(e, &d.ty)
                            )
                        } else {
                            format!("{kw} {name}: {ty_s}")
                        };
                        if let Some(scope) = self.local_shadows.last_mut() {
                            scope.insert(d.name.clone());
                        }
                        s
                    }
                    Some(Stmt::Expr { expr, .. }) => self.emit_inline_stmt_expr(expr),
                    _ => String::new(),
                };
                let cond_s = cond.as_ref().map(|c| self.emit_expr(c)).unwrap_or_default();
                let post_s = post
                    .as_ref()
                    .map(|p| self.emit_inline_stmt_expr(p))
                    .unwrap_or_default();
                let _ = writeln!(self.out, "{pad}for ({init_s}; {cond_s}; {post_s}) {{");
                self.emit_stmt_as_block_body(body, indent + 1);
                let _ = writeln!(self.out, "{pad}}}");
                self.local_shadows.pop();
            }
            Stmt::While { cond, body, .. } => {
                let c = self.emit_expr(cond);
                let _ = writeln!(self.out, "{pad}while ({c}) {{");
                self.emit_stmt_as_block_body(body, indent + 1);
                let _ = writeln!(self.out, "{pad}}}");
            }
            Stmt::DoWhile { body, cond, .. } => {
                let _ = writeln!(self.out, "{pad}loop {{");
                self.emit_stmt_as_block_body(body, indent + 1);
                let c = self.emit_expr(cond);
                let _ = writeln!(self.out, "{pad}    if (!({c})) {{ break; }}");
                let _ = writeln!(self.out, "{pad}}}");
            }
            Stmt::Switch { expr, cases, .. } => {
                let sel_ty = expr.ty.clone().unwrap_or(Type::Int);
                let sel = self.emit_expr(expr);
                let _ = writeln!(self.out, "{pad}switch ({sel}) {{");
                let mut has_default = false;
                for SwitchCase { labels, body, .. } in cases {
                    let mut case_vals = Vec::new();
                    let mut is_default = false;
                    for lbl in labels {
                        match lbl {
                            Some(v) => {
                                if sel_ty == Type::Uint {
                                    case_vals.push(format!("{}u", *v as u32));
                                } else {
                                    case_vals.push(format!("{v}i"));
                                }
                            }
                            None => {
                                is_default = true;
                                has_default = true;
                            }
                        }
                    }
                    if is_default && case_vals.is_empty() {
                        let _ = writeln!(self.out, "{pad}    default: {{");
                    } else if is_default {
                        let _ = writeln!(
                            self.out,
                            "{pad}    case {}, default: {{",
                            case_vals.join(", ")
                        );
                    } else {
                        let _ = writeln!(self.out, "{pad}    case {}: {{", case_vals.join(", "));
                    }
                    for s in body {
                        self.emit_stmt(s, indent + 2);
                    }
                    let _ = writeln!(self.out, "{pad}    }}");
                }
                if !has_default {
                    let _ = writeln!(self.out, "{pad}    default: {{}}");
                }
                let _ = writeln!(self.out, "{pad}}}");
            }
            Stmt::Return { value, .. } => {
                if let Some(v) = value {
                    let s = self.emit_expr(v);
                    let _ = writeln!(self.out, "{pad}return {s};");
                } else {
                    let _ = writeln!(self.out, "{pad}return;");
                }
            }
            Stmt::Break(_) => {
                let _ = writeln!(self.out, "{pad}break;");
            }
            Stmt::Continue(_) => {
                let _ = writeln!(self.out, "{pad}continue;");
            }
            Stmt::Discard(_) => {
                let _ = writeln!(self.out, "{pad}discard;");
            }
        }
    }

    fn emit_stmt_as_block_body(&mut self, stmt: &Stmt, indent: usize) {
        if let Stmt::Block(stmts) = stmt {
            self.local_shadows.push(HashSet::new());
            for s in stmts {
                self.emit_stmt(s, indent);
            }
            self.local_shadows.pop();
        } else {
            self.emit_stmt(stmt, indent);
        }
    }

    fn emit_expr_stmt(&mut self, expr: &Expr, pad: &str) {
        match &expr.kind {
            ExprKind::Assign { op, target, value } => {
                let lhs = self.emit_expr(target);
                let lt = target.ty.as_ref().unwrap_or(&Type::Float);
                let rt = value.ty.as_ref().unwrap_or(&Type::Float);
                let rhs = self.emit_expr_for_type(value, lt);
                let op_str = match op {
                    AssignOp::Assign => "=",
                    AssignOp::AddAssign => "+=",
                    AssignOp::SubAssign => "-=",
                    AssignOp::MulAssign => "*=",
                    AssignOp::DivAssign => "/=",
                    AssignOp::RemAssign => "%=",
                    AssignOp::ShlAssign => "<<=",
                    AssignOp::ShrAssign => ">>=",
                    AssignOp::BitAndAssign => "&=",
                    AssignOp::BitOrAssign => "|=",
                    AssignOp::BitXorAssign => "^=",
                };
                // Lower `vec += scalar`, `vec -= scalar`, `mat /= scalar` cleanly for WGSL
                if matches!(
                    op,
                    AssignOp::AddAssign | AssignOp::SubAssign | AssignOp::RemAssign
                ) && lt.is_vector()
                    && rt.is_scalar()
                {
                    let splat = format!("{}({})", wgsl_type(lt), self.emit_expr(value));
                    let _ = writeln!(self.out, "{pad}{lhs} {op_str} {splat};");
                } else if *op == AssignOp::DivAssign && lt.is_matrix() && rt == &Type::Float {
                    let val_s = self.emit_expr(value);
                    let _ = writeln!(self.out, "{pad}{lhs} *= (1.0 / ({val_s}));");
                } else {
                    let _ = writeln!(self.out, "{pad}{lhs} {op_str} {rhs};");
                }
            }
            ExprKind::PostfixIncDec { expr: inner, .. }
            | ExprKind::Unary {
                op: UnaryOp::PreInc | UnaryOp::PreDec,
                expr: inner,
            } => {
                let is_inc = match &expr.kind {
                    ExprKind::PostfixIncDec { inc, .. } => *inc,
                    ExprKind::Unary { op, .. } => *op == UnaryOp::PreInc,
                    _ => true,
                };
                let target = self.emit_expr(inner);
                let ty = inner.ty.as_ref().unwrap_or(&Type::Int);
                let op = if is_inc { "+=" } else { "-=" };
                let one = match ty {
                    Type::Float => "1.0".to_string(),
                    Type::Uint => "1u".to_string(),
                    Type::Int => "1i".to_string(),
                    v if v.is_vector() => {
                        let s = match v.scalar_type() {
                            Some(Type::Float) => "1.0",
                            Some(Type::Uint) => "1u",
                            _ => "1i",
                        };
                        format!("{}({s})", wgsl_type(v))
                    }
                    _ => "1i".to_string(),
                };
                let _ = writeln!(self.out, "{pad}{target} {op} {one};");
            }
            ExprKind::Call { callee, args } => {
                // Support out/inout calls on swizzles by hoisting temps if necessary
                if let Some((pre, call_str, post)) =
                    self.try_emit_user_call_with_temps(callee, args)
                {
                    for p in pre {
                        let _ = writeln!(self.out, "{pad}{p}");
                    }
                    let _ = writeln!(self.out, "{pad}{call_str};");
                    for p in post {
                        let _ = writeln!(self.out, "{pad}{p}");
                    }
                } else {
                    let s = self.emit_expr(expr);
                    let _ = writeln!(self.out, "{pad}{s};");
                }
            }
            _ => {
                let s = self.emit_expr(expr);
                let _ = writeln!(self.out, "{pad}_ = {s};");
            }
        }
    }

    fn emit_inline_stmt_expr(&mut self, expr: &Expr) -> String {
        match &expr.kind {
            ExprKind::Assign { op, target, value } => {
                let lhs = self.emit_expr(target);
                let rhs = self.emit_expr(value);
                let op_str = match op {
                    AssignOp::Assign => "=",
                    AssignOp::AddAssign => "+=",
                    AssignOp::SubAssign => "-=",
                    AssignOp::MulAssign => "*=",
                    AssignOp::DivAssign => "/=",
                    AssignOp::RemAssign => "%=",
                    AssignOp::ShlAssign => "<<=",
                    AssignOp::ShrAssign => ">>=",
                    AssignOp::BitAndAssign => "&=",
                    AssignOp::BitOrAssign => "|=",
                    AssignOp::BitXorAssign => "^=",
                };
                format!("{lhs} {op_str} {rhs}")
            }
            ExprKind::PostfixIncDec { expr: inner, inc } => {
                let t = self.emit_expr(inner);
                let op = if *inc { "+=" } else { "-=" };
                let one = match inner.ty.as_ref() {
                    Some(Type::Float) => "1.0",
                    Some(Type::Uint) => "1u",
                    _ => "1i",
                };
                format!("{t} {op} {one}")
            }
            ExprKind::Unary {
                op: UnaryOp::PreInc | UnaryOp::PreDec,
                expr: inner,
            } => {
                let t = self.emit_expr(inner);
                let op = if matches!(
                    expr.kind,
                    ExprKind::Unary {
                        op: UnaryOp::PreInc,
                        ..
                    }
                ) {
                    "+="
                } else {
                    "-="
                };
                let one = match inner.ty.as_ref() {
                    Some(Type::Float) => "1.0",
                    Some(Type::Uint) => "1u",
                    _ => "1i",
                };
                format!("{t} {op} {one}")
            }
            _ => self.emit_expr(expr),
        }
    }

    fn try_emit_user_call_with_temps(
        &mut self,
        callee: &str,
        args: &[Expr],
    ) -> Option<(Vec<String>, String, Vec<String>)> {
        let overloads = self.func_params.get(callee)?.clone();
        let arg_types: Vec<Type> = args
            .iter()
            .map(|a| a.ty.clone().unwrap_or(Type::Float))
            .collect();
        let (overload_idx, sig) = overloads.iter().enumerate().find(|(_, params)| {
            params.len() == arg_types.len()
                && params.iter().zip(&arg_types).all(|((_, pt), at)| pt == at)
        })?;

        let fn_name = if overload_idx == 0 {
            escape_ident(callee)
        } else {
            format!("{}_{}", escape_ident(callee), overload_idx)
        };

        let mut pre = Vec::new();
        let mut post = Vec::new();
        let mut emitted_args = Vec::new();

        for ((qual, pty), arg) in sig.iter().zip(args.iter()) {
            if pty.is_sampler() {
                let (tex, samp) = self.emit_sampler_pair(arg);
                emitted_args.push(tex);
                emitted_args.push(samp);
            } else if matches!(qual, ParamQualifier::Out | ParamQualifier::InOut) {
                let is_swizzle = matches!(
                    &arg.kind,
                    ExprKind::Member { object, .. }
                        if object.ty.as_ref().is_some_and(Type::is_vector)
                );
                if is_swizzle {
                    self.temp_counter += 1;
                    let tmp = format!("_gd_out_{}", self.temp_counter);
                    let arg_s = self.emit_expr(arg);
                    pre.push(format!("var {tmp}: {} = {arg_s};", wgsl_type(pty)));
                    emitted_args.push(format!("&{tmp}"));
                    post.push(format!("{arg_s} = {tmp};"));
                } else {
                    let arg_s = self.emit_expr(arg);
                    emitted_args.push(format!("&({arg_s})"));
                }
            } else {
                emitted_args.push(self.emit_expr_for_type(arg, pty));
            }
        }

        Some((pre, format!("{fn_name}({})", emitted_args.join(", ")), post))
    }

    // =========================================================================
    // Expression Emission
    // =========================================================================

    fn emit_expr_for_type(&mut self, expr: &Expr, expected: &Type) -> String {
        if let ExprKind::ArrayInitList(items) = &expr.kind
            && let Type::Array(elem_ty, _) = expected
        {
            let elems: Vec<String> = items
                .iter()
                .map(|it| self.emit_expr_for_type(it, elem_ty))
                .collect();
            return format!("{}({})", wgsl_type(expected), elems.join(", "));
        }
        self.emit_expr(expr)
    }

    fn is_shadowed_locally(&self, name: &str) -> bool {
        self.local_shadows.iter().any(|s| s.contains(name))
    }

    fn emit_expr(&mut self, expr: &Expr) -> String {
        match &expr.kind {
            ExprKind::BoolLit(b) => if *b { "true" } else { "false" }.to_string(),
            ExprKind::IntLit(v) => {
                if *v == i64::from(i32::MIN) {
                    "(-2147483647i - 1i)".to_string()
                } else {
                    format!("{v}i")
                }
            }
            ExprKind::UintLit(v) => format!("{v}u"),
            ExprKind::FloatLit(v) => format_wgsl_f32(*v),
            ExprKind::Ident(name) => {
                if name == "PI" && !self.is_shadowed_locally("PI") {
                    return "GD_PI".into();
                }
                if name == "TAU" && !self.is_shadowed_locally("TAU") {
                    return "GD_TAU".into();
                }
                if name == "E" && !self.is_shadowed_locally("E") {
                    return "GD_E".into();
                }
                if self.ptr_vars.contains(name) && !self.is_shadowed_locally(name) {
                    return format!("(*{})", escape_ident(name));
                }
                if !self.is_shadowed_locally(name)
                    && let Some(u_ty) = self.ubo_uniform_types.get(name)
                {
                    let escaped = escape_ident(name);
                    return match u_ty {
                        Type::Bool => format!("(material.{escaped} != 0u)"),
                        Type::Bvec2 => format!("(material.{escaped} != vec2<u32>(0u))"),
                        Type::Bvec3 => format!("(material.{escaped} != vec3<u32>(0u))"),
                        Type::Bvec4 => format!("(material.{escaped} != vec4<u32>(0u))"),
                        _ => format!("material.{escaped}"),
                    };
                }
                escape_ident(name)
            }
            ExprKind::Unary { op, expr: inner } => {
                let s = self.emit_expr(inner);
                match op {
                    UnaryOp::Neg => format!("(-({s}))"),
                    UnaryOp::Pos => format!("({s})"),
                    UnaryOp::LogicalNot => format!("(!({s}))"),
                    UnaryOp::BitNot => format!("(~({s}))"),
                    UnaryOp::PreInc => format!("(({s}) + 1i)"),
                    UnaryOp::PreDec => format!("(({s}) - 1i)"),
                }
            }
            ExprKind::PostfixIncDec { expr: inner, .. } => self.emit_expr(inner),
            ExprKind::Binary { op, left, right } => {
                let lt = left.ty.clone().unwrap_or(Type::Float);
                let rt = right.ty.clone().unwrap_or(Type::Float);
                let l = self.emit_expr(left);
                let r = self.emit_expr(right);

                // WGSL does not support `vec + scalar`, `vec - scalar`, `scalar / vec`, `mat / scalar`
                if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Rem) {
                    if lt.is_vector() && rt.is_scalar() {
                        let op_s = binary_op_str(*op);
                        return format!("({l} {op_s} {}({r}))", wgsl_type(&lt));
                    }
                    if rt.is_vector() && lt.is_scalar() {
                        let op_s = binary_op_str(*op);
                        return format!("({}({l}) {op_s} {r})", wgsl_type(&rt));
                    }
                }
                if *op == BinaryOp::Div && lt.is_scalar() && rt.is_vector() {
                    return format!("({}({l}) / {r})", wgsl_type(&rt));
                }
                if *op == BinaryOp::Div && lt.is_matrix() && rt == Type::Float {
                    return format!("({l} * (1.0 / ({r})))");
                }
                let op_s = binary_op_str(*op);
                format!("({l} {op_s} {r})")
            }
            ExprKind::Assign { op, target, value } => {
                let l = self.emit_expr(target);
                let r = self.emit_expr(value);
                let op_s = match op {
                    AssignOp::Assign => "=",
                    AssignOp::AddAssign => "+=",
                    AssignOp::SubAssign => "-=",
                    AssignOp::MulAssign => "*=",
                    AssignOp::DivAssign => "/=",
                    AssignOp::RemAssign => "%=",
                    AssignOp::ShlAssign => "<<=",
                    AssignOp::ShrAssign => ">>=",
                    AssignOp::BitAndAssign => "&=",
                    AssignOp::BitOrAssign => "|=",
                    AssignOp::BitXorAssign => "^=",
                };
                format!("{l} {op_s} {r}")
            }
            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                // WGSL `select(false_val, true_val, cond)` has reversed argument order vs `cond ? a : b`!
                let c = self.emit_expr(cond);
                let t = self.emit_expr(then_expr);
                let e = self.emit_expr(else_expr);
                format!("select({e}, {t}, {c})")
            }
            ExprKind::Member { object, field } => {
                let obj = self.emit_expr(object);
                let is_vec = object.ty.as_ref().is_some_and(Type::is_vector);
                if is_vec {
                    // Convert GLSL `.stpq` swizzles to `.xyzw` (WGSL only allows xyzw / rgba!)
                    let wgsl_swiz = normalize_swizzle(field);
                    format!("{obj}.{wgsl_swiz}")
                } else {
                    format!("{obj}.{}", escape_ident(field))
                }
            }
            ExprKind::MethodCall { object, method, .. } => {
                if method == "length"
                    && let Some(Type::Array(_, len)) = &object.ty
                {
                    return format!("{len}i");
                }
                "0i".into()
            }
            ExprKind::Index { object, index } => {
                let idx = self.emit_expr(index);
                // Check if indexing a wrapped uniform array (`material.weights[i].value`)
                if let ExprKind::Ident(ref name) = object.kind
                    && !self.is_shadowed_locally(name)
                    && self.wrapped_ubo_arrays.contains(name)
                {
                    let escaped = escape_ident(name);
                    if let Some(Type::Array(elem, _)) = self.ubo_uniform_types.get(name) {
                        if matches!(elem.as_ref(), Type::Bool) {
                            return format!("(material.{escaped}[{idx}].value != 0u)");
                        }
                        if matches!(elem.as_ref(), Type::Bvec2 | Type::Bvec3 | Type::Bvec4) {
                            let n = elem.vector_len().unwrap();
                            return format!("(material.{escaped}[{idx}].value != vec{n}<u32>(0u))");
                        }
                    }
                    return format!("material.{escaped}[{idx}].value");
                }
                let obj = self.emit_expr(object);
                format!("{obj}[{idx}]")
            }
            ExprKind::ArrayConstructor { elem_ty, len, args } => {
                let arr_ty = Type::Array(Box::new(elem_ty.clone()), *len);
                let elems: Vec<String> = args
                    .iter()
                    .map(|a| self.emit_expr_for_type(a, elem_ty))
                    .collect();
                format!("{}({})", wgsl_type(&arr_ty), elems.join(", "))
            }
            ExprKind::ArrayInitList(items) => {
                let ty = expr
                    .ty
                    .clone()
                    .unwrap_or(Type::Array(Box::new(Type::Float), items.len()));
                let elem_ty = match &ty {
                    Type::Array(e, _) => e.as_ref().clone(),
                    _ => Type::Float,
                };
                let elems: Vec<String> = items
                    .iter()
                    .map(|it| self.emit_expr_for_type(it, &elem_ty))
                    .collect();
                format!("{}({})", wgsl_type(&ty), elems.join(", "))
            }
            ExprKind::Call { callee, args } => {
                let ret_ty = expr.ty.clone().unwrap_or(Type::Float);
                self.emit_call(callee, args, &ret_ty)
            }
        }
    }

    fn emit_call(&mut self, callee: &str, args: &[Expr], ret_ty: &Type) -> String {
        // 1. Built-in type constructors
        if let Some(ctor_ty) = Type::from_builtin_keyword(callee) {
            return self.emit_builtin_constructor(&ctor_ty, args);
        }

        // 2. Struct constructor
        if self.program.structs.iter().any(|s| s.name == callee) {
            let emitted: Vec<String> = args.iter().map(|a| self.emit_expr(a)).collect();
            return format!("{}({})", escape_ident(callee), emitted.join(", "));
        }

        // 3. User-defined function
        if let Some((_, call_str, _)) = self.try_emit_user_call_with_temps(callee, args) {
            return call_str;
        }

        // 4. Built-in GLSL / Godot functions
        self.emit_builtin_call(callee, args, ret_ty)
    }

    fn emit_builtin_constructor(&mut self, target: &Type, args: &[Expr]) -> String {
        if target.is_scalar() {
            let a = self.emit_expr(&args[0]);
            return format!("{}({a})", wgsl_type(target));
        }

        if let Some(target_len) = target.vector_len() {
            let target_scalar = target.scalar_type().unwrap();
            if args.len() == 1 {
                let a_ty = args[0].ty.clone().unwrap_or(Type::Float);
                let a = self.emit_expr(&args[0]);
                if a_ty.is_scalar() {
                    let cast = if a_ty != target_scalar {
                        format!("{}({a})", wgsl_type(&target_scalar))
                    } else {
                        a
                    };
                    return format!("{}({cast})", wgsl_type(target));
                }
                if let Some(src_len) = a_ty.vector_len() {
                    let truncated = if src_len > target_len {
                        let swiz = match target_len {
                            2 => "xy",
                            3 => "xyz",
                            _ => "xyzw",
                        };
                        format!("({a}).{swiz}")
                    } else {
                        a
                    };
                    return format!("{}({truncated})", wgsl_type(target));
                }
            }
            let emitted: Vec<String> = args
                .iter()
                .map(|arg| {
                    let a_ty = arg.ty.clone().unwrap_or(Type::Float);
                    let s = self.emit_expr(arg);
                    if a_ty.scalar_type().as_ref() != Some(&target_scalar) {
                        if let Some(n) = a_ty.vector_len() {
                            let cast_vec = Type::make_vector(&target_scalar, n).unwrap();
                            format!("{}({s})", wgsl_type(&cast_vec))
                        } else {
                            format!("{}({s})", wgsl_type(&target_scalar))
                        }
                    } else {
                        s
                    }
                })
                .collect();
            return format!("{}({})", wgsl_type(target), emitted.join(", "));
        }

        if let Some(dim) = target.matrix_dim() {
            if args.len() == 1 {
                let a_ty = args[0].ty.clone().unwrap_or(Type::Float);
                let a = self.emit_expr(&args[0]);
                if a_ty == Type::Float || a_ty == Type::Int {
                    let fa = if a_ty == Type::Int {
                        format!("f32({a})")
                    } else {
                        a
                    };
                    return match dim {
                        2 => format!("gd_mat2_diag({fa})"),
                        3 => format!("gd_mat3_diag({fa})"),
                        4 => format!("gd_mat4_diag({fa})"),
                        _ => format!("{}({fa})", wgsl_type(target)),
                    };
                }
                if target == &Type::Mat3 && a_ty == Type::Mat4 {
                    return format!("gd_mat3_from_mat4({a})");
                }
                if target == &Type::Mat4 && a_ty == Type::Mat3 {
                    return format!("gd_mat4_from_mat3({a})");
                }
                if target == &a_ty {
                    return a;
                }
            }
            let emitted: Vec<String> = args.iter().map(|a| self.emit_expr(a)).collect();
            return format!("{}({})", wgsl_type(target), emitted.join(", "));
        }

        let emitted: Vec<String> = args.iter().map(|a| self.emit_expr(a)).collect();
        format!("{}({})", wgsl_type(target), emitted.join(", "))
    }

    fn emit_builtin_call(&mut self, name: &str, args: &[Expr], ret_ty: &Type) -> String {
        let non_fragment = !matches!(
            self.current_stage,
            FunctionStage::Fragment | FunctionStage::Sky | FunctionStage::Light
        );

        match name {
            "inversesqrt" => format!("inverseSqrt({})", self.emit_expr(&args[0])),
            "dFdx" => format!("dpdx({})", self.emit_expr(&args[0])),
            "dFdy" => format!("dpdy({})", self.emit_expr(&args[0])),
            "roundEven" => format!("round({})", self.emit_expr(&args[0])),
            "atan" => {
                if args.len() == 2 {
                    format!(
                        "atan2({}, {})",
                        self.emit_expr(&args[0]),
                        self.emit_expr(&args[1])
                    )
                } else {
                    format!("atan({})", self.emit_expr(&args[0]))
                }
            }
            "mod" => {
                let a = self.emit_expr(&args[0]);
                let b = self.emit_splatted_to(&args[1], ret_ty);
                let helper = match ret_ty {
                    Type::Vec2 => "gd_mod_vec2",
                    Type::Vec3 => "gd_mod_vec3",
                    Type::Vec4 => "gd_mod_vec4",
                    _ => "gd_mod_f32",
                };
                format!("{helper}({a}, {b})")
            }
            "pow" | "min" | "max" => {
                let a = self.emit_expr(&args[0]);
                let b = self.emit_splatted_to(&args[1], ret_ty);
                format!("{name}({a}, {b})")
            }
            "clamp" => {
                let x = self.emit_expr(&args[0]);
                let lo = self.emit_splatted_to(&args[1], ret_ty);
                let hi = self.emit_splatted_to(&args[2], ret_ty);
                format!("clamp({x}, {lo}, {hi})")
            }
            "step" => {
                let edge = self.emit_splatted_to(&args[0], ret_ty);
                let x = self.emit_expr(&args[1]);
                format!("step({edge}, {x})")
            }
            "smoothstep" => {
                let e0 = self.emit_splatted_to(&args[0], ret_ty);
                let e1 = self.emit_splatted_to(&args[1], ret_ty);
                let x = self.emit_expr(&args[2]);
                format!("smoothstep({e0}, {e1}, {x})")
            }
            "mix" => {
                let t_ty = args[2].ty.clone().unwrap_or(Type::Float);
                let a = self.emit_expr(&args[0]);
                let b = self.emit_expr(&args[1]);
                let t = self.emit_expr(&args[2]);
                if t_ty == Type::Bool || t_ty.scalar_type() == Some(Type::Bool) {
                    format!("select({a}, {b}, {t})")
                } else {
                    format!("mix({a}, {b}, {t})")
                }
            }
            "inverse" => {
                let m = self.emit_expr(&args[0]);
                match ret_ty {
                    Type::Mat2 => format!("gd_inverse_mat2({m})"),
                    Type::Mat3 => format!("gd_inverse_mat3({m})"),
                    Type::Mat4 => format!("gd_inverse_mat4({m})"),
                    _ => m,
                }
            }
            "matrixCompMult" => {
                let a = self.emit_expr(&args[0]);
                let b = self.emit_expr(&args[1]);
                match ret_ty {
                    Type::Mat2 => format!("gd_matrix_comp_mult_mat2({a}, {b})"),
                    Type::Mat3 => format!("gd_matrix_comp_mult_mat3({a}, {b})"),
                    Type::Mat4 => format!("gd_matrix_comp_mult_mat4({a}, {b})"),
                    _ => format!("({a} * {b})"),
                }
            }
            "outerProduct" => {
                let a = self.emit_expr(&args[0]);
                let b = self.emit_expr(&args[1]);
                match ret_ty {
                    Type::Mat2 => format!("gd_outer_product_mat2({a}, {b})"),
                    Type::Mat3 => format!("gd_outer_product_mat3({a}, {b})"),
                    Type::Mat4 => format!("gd_outer_product_mat4({a}, {b})"),
                    _ => a,
                }
            }
            "lessThan" => format!(
                "({} < {})",
                self.emit_expr(&args[0]),
                self.emit_expr(&args[1])
            ),
            "lessThanEqual" => {
                format!(
                    "({} <= {})",
                    self.emit_expr(&args[0]),
                    self.emit_expr(&args[1])
                )
            }
            "greaterThan" => {
                format!(
                    "({} > {})",
                    self.emit_expr(&args[0]),
                    self.emit_expr(&args[1])
                )
            }
            "greaterThanEqual" => {
                format!(
                    "({} >= {})",
                    self.emit_expr(&args[0]),
                    self.emit_expr(&args[1])
                )
            }
            "equal" => format!(
                "({} == {})",
                self.emit_expr(&args[0]),
                self.emit_expr(&args[1])
            ),
            "notEqual" => {
                format!(
                    "({} != {})",
                    self.emit_expr(&args[0]),
                    self.emit_expr(&args[1])
                )
            }
            "not" => format!("(!({}))", self.emit_expr(&args[0])),
            "isnan" => {
                let a = self.emit_expr(&args[0]);
                format!("(({a}) != ({a}))")
            }
            "isinf" => {
                let a = self.emit_expr(&args[0]);
                format!("(abs({a}) > 3.4028234e38)")
            }
            "floatBitsToInt" => format!(
                "bitcast<{}>({})",
                wgsl_type(ret_ty),
                self.emit_expr(&args[0])
            ),
            "floatBitsToUint" => format!(
                "bitcast<{}>({})",
                wgsl_type(ret_ty),
                self.emit_expr(&args[0])
            ),
            "intBitsToFloat" => format!(
                "bitcast<{}>({})",
                wgsl_type(ret_ty),
                self.emit_expr(&args[0])
            ),
            "uintBitsToFloat" => format!(
                "bitcast<{}>({})",
                wgsl_type(ret_ty),
                self.emit_expr(&args[0])
            ),
            "packHalf2x16" => format!("pack2x16float({})", self.emit_expr(&args[0])),
            "unpackHalf2x16" => format!("unpack2x16float({})", self.emit_expr(&args[0])),
            "packUnorm2x16" => format!("pack2x16unorm({})", self.emit_expr(&args[0])),
            "unpackUnorm2x16" => format!("unpack2x16unorm({})", self.emit_expr(&args[0])),
            "packSnorm2x16" => format!("pack2x16snorm({})", self.emit_expr(&args[0])),
            "unpackSnorm2x16" => format!("unpack2x16snorm({})", self.emit_expr(&args[0])),
            "packUnorm4x8" => format!("pack4x8unorm({})", self.emit_expr(&args[0])),
            "unpackUnorm4x8" => format!("unpack4x8unorm({})", self.emit_expr(&args[0])),
            "packSnorm4x8" => format!("pack4x8snorm({})", self.emit_expr(&args[0])),
            "unpackSnorm4x8" => format!("unpack4x8snorm({})", self.emit_expr(&args[0])),
            "bitCount" => format!("countOneBits({})", self.emit_expr(&args[0])),
            "bitfieldReverse" => format!("reverseBits({})", self.emit_expr(&args[0])),
            "findLSB" => format!("firstTrailingBit({})", self.emit_expr(&args[0])),
            "findMSB" => format!("firstLeadingBit({})", self.emit_expr(&args[0])),
            "bitfieldExtract" => format!(
                "extractBits({}, u32({}), u32({}))",
                self.emit_expr(&args[0]),
                self.emit_expr(&args[1]),
                self.emit_expr(&args[2])
            ),
            "bitfieldInsert" => format!(
                "insertBits({}, {}, u32({}), u32({}))",
                self.emit_expr(&args[0]),
                self.emit_expr(&args[1]),
                self.emit_expr(&args[2]),
                self.emit_expr(&args[3])
            ),
            "texture" => {
                let s_ty = args[0].ty.clone().unwrap_or(Type::Sampler2D);
                let (tex, samp) = self.emit_sampler_pair(&args[0]);
                let coord = self.emit_expr(&args[1]);
                if non_fragment {
                    if s_ty == Type::Sampler2DArray {
                        format!(
                            "textureSampleLevel({tex}, {samp}, ({coord}).xy, i32(round(({coord}).z)), 0.0)"
                        )
                    } else {
                        format!("textureSampleLevel({tex}, {samp}, {coord}, 0.0)")
                    }
                } else if args.len() == 3 {
                    let bias = self.emit_expr(&args[2]);
                    if s_ty == Type::Sampler2DArray {
                        format!(
                            "textureSampleBias({tex}, {samp}, ({coord}).xy, i32(round(({coord}).z)), {bias})"
                        )
                    } else {
                        format!("textureSampleBias({tex}, {samp}, {coord}, {bias})")
                    }
                } else if s_ty == Type::Sampler2DArray {
                    format!("textureSample({tex}, {samp}, ({coord}).xy, i32(round(({coord}).z)))")
                } else {
                    format!("textureSample({tex}, {samp}, {coord})")
                }
            }
            "textureLod" => {
                let s_ty = args[0].ty.clone().unwrap_or(Type::Sampler2D);
                let (tex, samp) = self.emit_sampler_pair(&args[0]);
                let coord = self.emit_expr(&args[1]);
                let lod = self.emit_expr(&args[2]);
                if s_ty == Type::Sampler2DArray {
                    format!(
                        "textureSampleLevel({tex}, {samp}, ({coord}).xy, i32(round(({coord}).z)), {lod})"
                    )
                } else {
                    format!("textureSampleLevel({tex}, {samp}, {coord}, {lod})")
                }
            }
            "textureGrad" => {
                let s_ty = args[0].ty.clone().unwrap_or(Type::Sampler2D);
                let (tex, samp) = self.emit_sampler_pair(&args[0]);
                let coord = self.emit_expr(&args[1]);
                let ddx = self.emit_expr(&args[2]);
                let ddy = self.emit_expr(&args[3]);
                if s_ty == Type::Sampler2DArray {
                    format!(
                        "textureSampleGrad({tex}, {samp}, ({coord}).xy, i32(round(({coord}).z)), {ddx}, {ddy})"
                    )
                } else {
                    format!("textureSampleGrad({tex}, {samp}, {coord}, {ddx}, {ddy})")
                }
            }
            "textureProj" => {
                let (tex, samp) = self.emit_sampler_pair(&args[0]);
                let p_ty = args[1].ty.clone().unwrap_or(Type::Vec4);
                let p = self.emit_expr(&args[1]);
                let proj_coord = match (args[0].ty.as_ref(), &p_ty) {
                    (Some(Type::Sampler3D), _) => format!("(({p}).xyz / ({p}).w)"),
                    (_, Type::Vec3) => format!("(({p}).xy / ({p}).z)"),
                    _ => format!("(({p}).xy / ({p}).w)"),
                };
                if non_fragment {
                    format!("textureSampleLevel({tex}, {samp}, {proj_coord}, 0.0)")
                } else {
                    format!("textureSample({tex}, {samp}, {proj_coord})")
                }
            }
            "texelFetch" => {
                let s_ty = args[0].ty.clone().unwrap_or(Type::Sampler2D);
                let (tex, _) = self.emit_sampler_pair(&args[0]);
                let coord = self.emit_expr(&args[1]);
                let lod = self.emit_expr(&args[2]);
                if s_ty == Type::Sampler2DArray {
                    format!("textureLoad({tex}, ({coord}).xy, ({coord}).z, {lod})")
                } else {
                    format!("textureLoad({tex}, {coord}, {lod})")
                }
            }
            "textureSize" => {
                let s_ty = args[0].ty.clone().unwrap_or(Type::Sampler2D);
                let (tex, _) = self.emit_sampler_pair(&args[0]);
                let lod = self.emit_expr(&args[1]);
                match s_ty {
                    Type::Sampler2D | Type::SamplerCube => {
                        format!("vec2<i32>(textureDimensions({tex}, {lod}))")
                    }
                    Type::Sampler3D => {
                        format!("vec3<i32>(textureDimensions({tex}, {lod}))")
                    }
                    Type::Sampler2DArray => {
                        format!(
                            "vec3<i32>(vec2<i32>(textureDimensions({tex}, {lod})), i32(textureNumLayers({tex})))"
                        )
                    }
                    _ => format!("vec2<i32>(textureDimensions({tex}, {lod}))"),
                }
            }
            "emit_subparticle" => {
                let emitted: Vec<String> = args.iter().map(|a| self.emit_expr(a)).collect();
                format!("gd_emit_subparticle({})", emitted.join(", "))
            }
            _ => {
                let emitted: Vec<String> = args.iter().map(|a| self.emit_expr(a)).collect();
                format!("{name}({})", emitted.join(", "))
            }
        }
    }

    fn emit_splatted_to(&mut self, expr: &Expr, target: &Type) -> String {
        let s = self.emit_expr(expr);
        let ety = expr.ty.clone().unwrap_or(Type::Float);
        if target.is_vector() && ety.is_scalar() {
            format!("{}({s})", wgsl_type(target))
        } else {
            s
        }
    }

    fn emit_sampler_pair(&self, expr: &Expr) -> (String, String) {
        if let ExprKind::Ident(ref name) = expr.kind {
            if name == "TEXTURE" && self.program.shader_type == ShaderType::CanvasItem {
                return ("gd_canvas_texture".into(), "gd_canvas_sampler".into());
            }
            if name == "RADIANCE" && self.program.shader_type == ShaderType::Sky {
                return (
                    "gd_sky_radiance_texture".into(),
                    "gd_sky_radiance_sampler".into(),
                );
            }
            let esc = escape_ident(name);
            return (format!("{esc}_texture"), format!("{esc}_sampler"));
        }
        ("gd_missing_texture".into(), "gd_missing_sampler".into())
    }
}

// =============================================================================
// Helper Utilities
// =============================================================================

fn stmt_list_mutates_ident(stmts: &[Stmt], name: &str) -> bool {
    stmts.iter().any(|s| stmt_mutates_ident(s, name))
}

fn stmt_mutates_ident(stmt: &Stmt, name: &str) -> bool {
    match stmt {
        Stmt::Block(v) => stmt_list_mutates_ident(v, name),
        Stmt::VarDecl { decls, .. } => decls
            .iter()
            .any(|d| d.init.as_ref().is_some_and(|e| expr_mutates_ident(e, name))),
        Stmt::Expr { expr, .. } => expr_mutates_ident(expr, name),
        Stmt::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            expr_mutates_ident(cond, name)
                || stmt_mutates_ident(then_branch, name)
                || else_branch
                    .as_deref()
                    .is_some_and(|e| stmt_mutates_ident(e, name))
        }
        Stmt::For {
            init,
            cond,
            post,
            body,
            ..
        } => {
            init.as_deref().is_some_and(|s| stmt_mutates_ident(s, name))
                || cond.as_ref().is_some_and(|e| expr_mutates_ident(e, name))
                || post.as_ref().is_some_and(|e| expr_mutates_ident(e, name))
                || stmt_mutates_ident(body, name)
        }
        Stmt::While { cond, body, .. } | Stmt::DoWhile { body, cond, .. } => {
            expr_mutates_ident(cond, name) || stmt_mutates_ident(body, name)
        }
        Stmt::Switch { expr, cases, .. } => {
            expr_mutates_ident(expr, name)
                || cases.iter().any(|c| stmt_list_mutates_ident(&c.body, name))
        }
        Stmt::Return { value, .. } => value.as_ref().is_some_and(|e| expr_mutates_ident(e, name)),
        Stmt::Break(_) | Stmt::Continue(_) | Stmt::Discard(_) | Stmt::Empty => false,
    }
}

fn expr_mutates_ident(expr: &Expr, name: &str) -> bool {
    match &expr.kind {
        ExprKind::Assign { target, value, .. } => {
            is_root_ident(target, name) || expr_mutates_ident(value, name)
        }
        ExprKind::PostfixIncDec { expr: inner, .. }
        | ExprKind::Unary {
            op: UnaryOp::PreInc | UnaryOp::PreDec,
            expr: inner,
        } => is_root_ident(inner, name),
        ExprKind::Unary { expr: inner, .. } => expr_mutates_ident(inner, name),
        ExprKind::Binary { left, right, .. } => {
            expr_mutates_ident(left, name) || expr_mutates_ident(right, name)
        }
        ExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_mutates_ident(cond, name)
                || expr_mutates_ident(then_expr, name)
                || expr_mutates_ident(else_expr, name)
        }
        ExprKind::Call { args, .. }
        | ExprKind::ArrayConstructor { args, .. }
        | ExprKind::ArrayInitList(args) => args.iter().any(|a| expr_mutates_ident(a, name)),
        ExprKind::MethodCall { object, args, .. } => {
            expr_mutates_ident(object, name) || args.iter().any(|a| expr_mutates_ident(a, name))
        }
        ExprKind::Member { object, .. } => expr_mutates_ident(object, name),
        ExprKind::Index { object, index } => {
            expr_mutates_ident(object, name) || expr_mutates_ident(index, name)
        }
        _ => false,
    }
}

fn is_root_ident(expr: &Expr, name: &str) -> bool {
    match &expr.kind {
        ExprKind::Ident(n) => n == name,
        ExprKind::Member { object, .. } | ExprKind::Index { object, .. } => {
            is_root_ident(object, name)
        }
        _ => false,
    }
}

fn stmt_list_reads_ident(stmts: &[Stmt], name: &str) -> bool {
    stmts.iter().any(|s| stmt_reads_ident(s, name))
}

fn stmt_reads_ident(stmt: &Stmt, name: &str) -> bool {
    match stmt {
        Stmt::Block(v) => stmt_list_reads_ident(v, name),
        Stmt::VarDecl { decls, .. } => decls
            .iter()
            .any(|d| d.init.as_ref().is_some_and(|e| expr_reads_ident(e, name))),
        Stmt::Expr { expr, .. } => expr_reads_ident(expr, name),
        Stmt::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            expr_reads_ident(cond, name)
                || stmt_reads_ident(then_branch, name)
                || else_branch
                    .as_deref()
                    .is_some_and(|e| stmt_reads_ident(e, name))
        }
        Stmt::For {
            init,
            cond,
            post,
            body,
            ..
        } => {
            init.as_deref().is_some_and(|s| stmt_reads_ident(s, name))
                || cond.as_ref().is_some_and(|e| expr_reads_ident(e, name))
                || post.as_ref().is_some_and(|e| expr_reads_ident(e, name))
                || stmt_reads_ident(body, name)
        }
        Stmt::While { cond, body, .. } | Stmt::DoWhile { body, cond, .. } => {
            expr_reads_ident(cond, name) || stmt_reads_ident(body, name)
        }
        Stmt::Switch { expr, cases, .. } => {
            expr_reads_ident(expr, name)
                || cases.iter().any(|c| stmt_list_reads_ident(&c.body, name))
        }
        Stmt::Return { value, .. } => value.as_ref().is_some_and(|e| expr_reads_ident(e, name)),
        _ => false,
    }
}

fn expr_reads_ident(expr: &Expr, name: &str) -> bool {
    match &expr.kind {
        ExprKind::Ident(n) => n == name,
        ExprKind::Unary { expr: inner, .. } | ExprKind::PostfixIncDec { expr: inner, .. } => {
            expr_reads_ident(inner, name)
        }
        ExprKind::Binary { left, right, .. } => {
            expr_reads_ident(left, name) || expr_reads_ident(right, name)
        }
        ExprKind::Assign { target, value, .. } => {
            expr_reads_ident(target, name) || expr_reads_ident(value, name)
        }
        ExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_reads_ident(cond, name)
                || expr_reads_ident(then_expr, name)
                || expr_reads_ident(else_expr, name)
        }
        ExprKind::Call { args, .. }
        | ExprKind::ArrayConstructor { args, .. }
        | ExprKind::ArrayInitList(args) => args.iter().any(|a| expr_reads_ident(a, name)),
        ExprKind::MethodCall { object, args, .. } => {
            expr_reads_ident(object, name) || args.iter().any(|a| expr_reads_ident(a, name))
        }
        ExprKind::Member { object, .. } => expr_reads_ident(object, name),
        ExprKind::Index { object, index } => {
            expr_reads_ident(object, name) || expr_reads_ident(index, name)
        }
        _ => false,
    }
}

fn wgsl_type(ty: &Type) -> String {
    match ty {
        Type::Void => "void".into(),
        Type::Bool => "bool".into(),
        Type::Int => "i32".into(),
        Type::Uint => "u32".into(),
        Type::Float => "f32".into(),
        Type::Vec2 => "vec2<f32>".into(),
        Type::Vec3 => "vec3<f32>".into(),
        Type::Vec4 => "vec4<f32>".into(),
        Type::Ivec2 => "vec2<i32>".into(),
        Type::Ivec3 => "vec3<i32>".into(),
        Type::Ivec4 => "vec4<i32>".into(),
        Type::Uvec2 => "vec2<u32>".into(),
        Type::Uvec3 => "vec3<u32>".into(),
        Type::Uvec4 => "vec4<u32>".into(),
        Type::Bvec2 => "vec2<bool>".into(),
        Type::Bvec3 => "vec3<bool>".into(),
        Type::Bvec4 => "vec4<bool>".into(),
        Type::Mat2 => "mat2x2<f32>".into(),
        Type::Mat3 => "mat3x3<f32>".into(),
        Type::Mat4 => "mat4x4<f32>".into(),
        Type::Sampler2D => "texture_2d<f32>".into(),
        Type::Sampler2DArray => "texture_2d_array<f32>".into(),
        Type::SamplerCube => "texture_cube<f32>".into(),
        Type::Sampler3D => "texture_3d<f32>".into(),
        Type::Struct(name) => escape_ident(name),
        Type::Array(inner, len) => format!("array<{}, {len}>", wgsl_type(inner)),
    }
}

fn wgsl_varying_scalar_or_vec(ty: &Type) -> String {
    match ty {
        Type::Bool => "u32".into(),
        Type::Bvec2 => "vec2<u32>".into(),
        Type::Bvec3 => "vec3<u32>".into(),
        Type::Bvec4 => "vec4<u32>".into(),
        _ => wgsl_type(ty),
    }
}

fn needs_ubo_array_wrapper(elem: &Type) -> bool {
    !matches!(
        elem,
        Type::Vec4 | Type::Ivec4 | Type::Uvec4 | Type::Mat3 | Type::Mat4
    )
}

fn ubo_wrapper_struct_name(elem: &Type) -> String {
    match elem {
        Type::Float => "GdUboF32".into(),
        Type::Int => "GdUboI32".into(),
        Type::Uint => "GdUboU32".into(),
        Type::Bool => "GdUboBool".into(),
        Type::Vec2 => "GdUboVec2".into(),
        Type::Vec3 => "GdUboVec3".into(),
        Type::Ivec2 => "GdUboIvec2".into(),
        Type::Ivec3 => "GdUboIvec3".into(),
        Type::Uvec2 => "GdUboUvec2".into(),
        Type::Uvec3 => "GdUboUvec3".into(),
        Type::Bvec2 => "GdUboBvec2".into(),
        Type::Bvec3 => "GdUboBvec3".into(),
        Type::Bvec4 => "GdUboBvec4".into(),
        Type::Mat2 => "GdUboMat2".into(),
        _ => "GdUboElem".into(),
    }
}

fn wgsl_ubo_elem_type(ty: &Type) -> String {
    match ty {
        Type::Bool => "u32".into(),
        Type::Bvec2 => "vec2<u32>".into(),
        Type::Bvec3 => "vec3<u32>".into(),
        Type::Bvec4 => "vec4<u32>".into(),
        _ => wgsl_type(ty),
    }
}

fn wgsl_ubo_field_type(ty: &Type) -> String {
    match ty {
        Type::Array(elem, len) => {
            if needs_ubo_array_wrapper(elem) {
                format!("array<{}, {len}>", ubo_wrapper_struct_name(elem))
            } else {
                format!("array<{}, {len}>", wgsl_ubo_elem_type(elem))
            }
        }
        _ => wgsl_ubo_elem_type(ty),
    }
}

fn wgsl_ubo_align_size(ty: &Type) -> (u32, u32) {
    match ty {
        Type::Float | Type::Int | Type::Uint | Type::Bool => (4, 4),
        Type::Vec2 | Type::Ivec2 | Type::Uvec2 | Type::Bvec2 => (8, 8),
        Type::Vec3 | Type::Ivec3 | Type::Uvec3 | Type::Bvec3 => (16, 12),
        Type::Vec4 | Type::Ivec4 | Type::Uvec4 | Type::Bvec4 => (16, 16),
        Type::Mat2 => (8, 16),
        Type::Mat3 => (16, 48),
        Type::Mat4 => (16, 64),
        Type::Array(elem, len) => {
            let (e_align, e_size) = wgsl_ubo_align_size(elem);
            let stride = align_up(e_size, e_align.max(16));
            (16, stride * (*len as u32))
        }
        _ => (16, 16),
    }
}

const fn align_up(offset: u32, align: u32) -> u32 {
    if align == 0 {
        offset
    } else {
        (offset + align - 1) & !(align - 1)
    }
}

fn binary_op_str(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
        BinaryOp::Rem => "%",
        BinaryOp::Shl => "<<",
        BinaryOp::Shr => ">>",
        BinaryOp::BitAnd => "&",
        BinaryOp::BitOr => "|",
        BinaryOp::BitXor => "^",
        BinaryOp::LogicalAnd => "&&",
        BinaryOp::LogicalOr => "||",
        BinaryOp::Eq => "==",
        BinaryOp::Ne => "!=",
        BinaryOp::Lt => "<",
        BinaryOp::Le => "<=",
        BinaryOp::Gt => ">",
        BinaryOp::Ge => ">=",
    }
}

fn format_wgsl_f32(v: f64) -> String {
    if !v.is_finite() {
        return "0.0".into();
    }
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

fn normalize_swizzle(swiz: &str) -> String {
    swiz.chars()
        .map(|c| match c {
            's' => 'x',
            't' => 'y',
            'p' => 'z',
            'q' => 'w',
            other => other,
        })
        .collect()
}

/// Escape identifiers that collide with WGSL keywords or reserved words while leaving
/// standard user/uniform identifiers untouched.
fn escape_ident(name: &str) -> String {
    const WGSL_RESERVED: &[&str] = &[
        "alias",
        "auto",
        "bitcast",
        "break",
        "case",
        "const",
        "const_assert",
        "continue",
        "continuing",
        "default",
        "diagnostic",
        "discard",
        "else",
        "enable",
        "false",
        "final",
        "fn",
        "for",
        "if",
        "input",
        "let",
        "loop",
        "mod",
        "mut",
        "override",
        "ptr",
        "ref",
        "requires",
        "return",
        "self",
        "set",
        "static",
        "struct",
        "super",
        "switch",
        "target",
        "true",
        "type",
        "typeof",
        "union",
        "unsafe",
        "use",
        "var",
        "where",
        "while",
        "yield",
    ];
    if WGSL_RESERVED.contains(&name) {
        format!("gd_{name}")
    } else {
        name.to_string()
    }
}

// =============================================================================
// Static WGSL Runtime Struct & Math Templates
// =============================================================================

const SPATIAL_SCENE_UNIFORMS_WGSL: &str = "\
struct SceneLight {
    position_type: vec4<f32>,
    direction_range: vec4<f32>,
    color_energy: vec4<f32>,
    spot_params: vec4<f32>,
};

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    inv_view: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    camera_pos: vec3<f32>,
    time: f32,
    viewport_size: vec2<f32>,
    light_count: u32,
    _pad0: u32,
    ambient_color: vec4<f32>,
    lights: array<SceneLight, 8>,
};

";

const CANVAS_SCENE_UNIFORMS_WGSL: &str = "\
struct CanvasLight2D {
    position_height: vec4<f32>,
    direction_is_dir: vec4<f32>,
    color: vec4<f32>,
    params: vec4<f32>,
};

struct SceneUniforms {
    model: mat4x4<f32>,
    canvas_matrix: mat4x4<f32>,
    screen_matrix: mat4x4<f32>,
    texture_pixel_size: vec2<f32>,
    screen_pixel_size: vec2<f32>,
    time: f32,
    light_count: u32,
    light_only: u32,
    _pad0: u32,
    lights: array<CanvasLight2D, 4>,
};

";

const PARTICLES_SCENE_UNIFORMS_WGSL: &str = "\
struct ParticleState {
    transform: mat4x4<f32>,
    velocity_mass: vec4<f32>,
    color: vec4<f32>,
    custom: vec4<f32>,
    flags_state: vec4<u32>,
    collision: vec4<f32>,
    userdata1: vec4<f32>,
    userdata2: vec4<f32>,
};

struct ParticlesSceneUniforms {
    emission_transform: mat4x4<f32>,
    attractor_force: vec4<f32>,
    time: f32,
    delta: f32,
    lifetime: f32,
    _pad0: f32,
    particle_count: u32,
    random_seed: u32,
    _pad1: u32,
    _pad2: u32,
};

";

const SKY_SCENE_UNIFORMS_WGSL: &str = "\
struct SkyLight {
    direction_size: vec4<f32>,
    color_energy: vec4<f32>,
};

struct SkySceneUniforms {
    inv_view: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    time: f32,
    pass_flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    lights: array<SkyLight, 4>,
};

";

const FOG_SCENE_UNIFORMS_WGSL: &str = "\
struct FogFroxel {
    albedo_density: vec4<f32>,
    emission_pad: vec4<f32>,
};

struct FogSceneUniforms {
    volume_origin: vec4<f32>,
    volume_size: vec4<f32>,
    froxel_dims: vec4<u32>,
    camera_pos: vec3<f32>,
    time: f32,
};

";

const LIGHT_ATTENUATION_WGSL: &str = "\
fn gd_compute_light_vec_and_atten(light: SceneLight, world_pos: vec3<f32>) -> vec4<f32> {
    let ltype: f32 = light.position_type.w;
    if (ltype < 0.5) {
        let dir: vec3<f32> = normalize(-light.direction_range.xyz);
        return vec4<f32>(dir, max(light.spot_params.w, 0.0));
    }
    let to_light: vec3<f32> = light.position_type.xyz - world_pos;
    let dist_sq: f32 = max(dot(to_light, to_light), 0.0001);
    let dist: f32 = sqrt(dist_sq);
    let l_dir: vec3<f32> = to_light / dist;
    let range: f32 = max(light.direction_range.w, 0.001);
    let norm_d: f32 = clamp(dist / range, 0.0, 1.0);
    let smooth_win: f32 = clamp(1.0 - norm_d * norm_d * norm_d * norm_d, 0.0, 1.0);
    var atten: f32 = (smooth_win * smooth_win) / (dist_sq + 1.0);
    if (ltype > 1.5) {
        let spot_dir: vec3<f32> = normalize(light.direction_range.xyz);
        let cos_angle: f32 = dot(-l_dir, spot_dir);
        let spot_factor: f32 = smoothstep(light.spot_params.y, max(light.spot_params.x, light.spot_params.y + 0.0001), cos_angle);
        atten *= spot_factor;
    }
    return vec4<f32>(l_dir, atten * max(light.spot_params.w, 0.0));
}

";

const INVERSE_MAT2_WGSL: &str = "\
fn gd_inverse_mat2(m: mat2x2<f32>) -> mat2x2<f32> {
    let det: f32 = m[0][0] * m[1][1] - m[1][0] * m[0][1];
    let inv_det: f32 = 1.0 / select(det, 1.0, abs(det) < 1e-8);
    return mat2x2<f32>(
        vec2<f32>(m[1][1], -m[0][1]) * inv_det,
        vec2<f32>(-m[1][0], m[0][0]) * inv_det,
    );
}

";

const INVERSE_MAT3_WGSL: &str = "\
fn gd_inverse_mat3(m: mat3x3<f32>) -> mat3x3<f32> {
    let c0: vec3<f32> = cross(m[1], m[2]);
    let c1: vec3<f32> = cross(m[2], m[0]);
    let c2: vec3<f32> = cross(m[0], m[1]);
    let det: f32 = dot(m[0], c0);
    let inv_det: f32 = 1.0 / select(det, 1.0, abs(det) < 1e-8);
    return transpose(mat3x3<f32>(c0 * inv_det, c1 * inv_det, c2 * inv_det));
}

";

const INVERSE_MAT4_WGSL: &str = "\
fn gd_inverse_mat4(m: mat4x4<f32>) -> mat4x4<f32> {
    let a: vec3<f32> = m[0].xyz;
    let b: vec3<f32> = m[1].xyz;
    let c: vec3<f32> = m[2].xyz;
    let d: vec3<f32> = m[3].xyz;
    let x: f32 = m[0].w;
    let y: f32 = m[1].w;
    let z: f32 = m[2].w;
    let w: f32 = m[3].w;
    let s: vec3<f32> = cross(a, b);
    let t: vec3<f32> = cross(c, d);
    let u: vec3<f32> = a * y - b * x;
    let v: vec3<f32> = c * w - d * z;
    let det: f32 = dot(s, v) + dot(t, u);
    let inv_det: f32 = 1.0 / select(det, 1.0, abs(det) < 1e-8);
    let s_i: vec3<f32> = s * inv_det;
    let t_i: vec3<f32> = t * inv_det;
    let u_i: vec3<f32> = u * inv_det;
    let v_i: vec3<f32> = v * inv_det;
    let r0: vec3<f32> = cross(b, v_i) + t_i * y;
    let r1: vec3<f32> = cross(v_i, a) - t_i * x;
    let r2: vec3<f32> = cross(d, u_i) + s_i * w;
    let r3: vec3<f32> = cross(u_i, c) - s_i * z;
    return mat4x4<f32>(
        vec4<f32>(r0.x, r1.x, r2.x, r3.x),
        vec4<f32>(r0.y, r1.y, r2.y, r3.y),
        vec4<f32>(r0.z, r1.z, r2.z, r3.z),
        vec4<f32>(-dot(b, t_i), dot(a, t_i), -dot(d, s_i), dot(c, s_i)),
    );
}

";

const MATRIX_COMP_MULT_WGSL: &str = "\
fn gd_matrix_comp_mult_mat2(a: mat2x2<f32>, b: mat2x2<f32>) -> mat2x2<f32> {
    return mat2x2<f32>(a[0] * b[0], a[1] * b[1]);
}
fn gd_matrix_comp_mult_mat3(a: mat3x3<f32>, b: mat3x3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(a[0] * b[0], a[1] * b[1], a[2] * b[2]);
}
fn gd_matrix_comp_mult_mat4(a: mat4x4<f32>, b: mat4x4<f32>) -> mat4x4<f32> {
    return mat4x4<f32>(a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]);
}

";

const OUTER_PRODUCT_WGSL: &str = "\
fn gd_outer_product_mat2(c: vec2<f32>, r: vec2<f32>) -> mat2x2<f32> {
    return mat2x2<f32>(c * r.x, c * r.y);
}
fn gd_outer_product_mat3(c: vec3<f32>, r: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(c * r.x, c * r.y, c * r.z);
}
fn gd_outer_product_mat4(c: vec4<f32>, r: vec4<f32>) -> mat4x4<f32> {
    return mat4x4<f32>(c * r.x, c * r.y, c * r.z, c * r.w);
}

";
