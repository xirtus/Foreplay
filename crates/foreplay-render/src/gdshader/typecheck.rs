//! Clean-room Godot 4 ShaderLanguage Semantic Analyzer & Typechecker.
//!
//! Mirrors `ShaderLanguage` type validation (`servers/rendering/shader_language.cpp`),
//! resolving every expression type, verifying stage-specific built-ins across all 5 domains
//! (`spatial`, `canvas_item`, `particles`, `sky`, `fog`), and collecting usage metadata for
//! optimal WGSL code generation.

use std::collections::{BTreeMap, HashSet};

use super::ast::{
    AssignOp, BinaryOp, Expr, ExprKind, FunctionDecl, ParamQualifier, ShaderCompileError,
    ShaderProgram, ShaderType, Span, Stmt, StructDecl, SwitchCase, Type, UnaryOp, UniformDecl,
    UniformType,
};

/// Which shader entry stage a function represents.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FunctionStage {
    Helper,
    Vertex,
    Fragment,
    Light,
    Start,
    Process,
    Sky,
    Fog,
}

/// Usage metadata discovered during semantic analysis to guide WGSL emission.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct ShaderUsageFlags {
    pub has_vertex_fn: bool,
    pub has_fragment_fn: bool,
    pub has_light_fn: bool,
    pub has_start_fn: bool,
    pub has_process_fn: bool,
    pub has_sky_fn: bool,
    pub has_fog_fn: bool,
    pub uses_normal_map: bool,
    pub uses_alpha_scissor: bool,
    pub uses_position_builtin: bool,
    pub uses_screen_texture: bool,
    pub uses_depth_texture: bool,
    pub uses_normal_roughness_texture: bool,
    pub uses_canvas_texture: bool,
    pub uses_sky_radiance: bool,
    pub uses_discard: bool,
    pub uses_mod: bool,
    pub uses_inverse_mat2: bool,
    pub uses_inverse_mat3: bool,
    pub uses_inverse_mat4: bool,
    pub uses_mat2_diag: bool,
    pub uses_mat3_diag: bool,
    pub uses_mat4_diag: bool,
    pub uses_mat3_from_mat4: bool,
    pub uses_mat4_from_mat3: bool,
    pub uses_matrix_comp_mult: bool,
    pub uses_outer_product: bool,
    pub uses_emit_subparticle: bool,
}

/// Output of semantic validation: type-annotated AST + usage flags.
#[derive(Clone, Debug)]
pub struct CheckedProgram {
    pub program: ShaderProgram,
    pub usage: ShaderUsageFlags,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
struct VarBinding {
    ty: Type,
    mutable: bool,
    is_varying: bool,
}

#[derive(Clone, Debug)]
struct FuncSig {
    return_ty: Type,
    params: Vec<(ParamQualifier, Type)>,
}

/// Typecheck a parsed `ShaderProgram` and annotate all expressions with their resolved `Type`.
pub fn typecheck(mut program: ShaderProgram) -> Result<CheckedProgram, ShaderCompileError> {
    let mut checker = TypeChecker {
        shader_type: program.shader_type,
        structs: BTreeMap::new(),
        consts: BTreeMap::new(),
        uniforms: BTreeMap::new(),
        varyings: BTreeMap::new(),
        functions: BTreeMap::new(),
        usage: ShaderUsageFlags::default(),
        warnings: Vec::new(),
        scopes: Vec::new(),
        current_stage: FunctionStage::Helper,
        current_return_ty: Type::Void,
        loop_depth: 0,
        switch_depth: 0,
    };

    checker.register_declarations(&program)?;
    checker.check_consts(&mut program.consts)?;
    checker.check_uniform_defaults(&mut program.uniforms)?;
    checker.check_functions(&mut program.functions)?;

    Ok(CheckedProgram {
        program,
        usage: checker.usage,
        warnings: checker.warnings,
    })
}

struct TypeChecker {
    shader_type: ShaderType,
    structs: BTreeMap<String, StructDecl>,
    consts: BTreeMap<String, Type>,
    uniforms: BTreeMap<String, Type>,
    varyings: BTreeMap<String, Type>,
    functions: BTreeMap<String, Vec<FuncSig>>,
    usage: ShaderUsageFlags,
    warnings: Vec<String>,
    scopes: Vec<BTreeMap<String, VarBinding>>,
    current_stage: FunctionStage,
    current_return_ty: Type,
    loop_depth: usize,
    switch_depth: usize,
}

impl TypeChecker {
    fn register_declarations(&mut self, program: &ShaderProgram) -> Result<(), ShaderCompileError> {
        let mut global_names = HashSet::new();

        for s in &program.structs {
            if !global_names.insert(s.name.clone()) {
                return Err(ShaderCompileError::TypeError {
                    message: format!("Duplicate declaration of struct '{}'", s.name),
                    span: s.span,
                });
            }
            let mut field_names = HashSet::new();
            for f in &s.fields {
                if !field_names.insert(f.name.clone()) {
                    return Err(ShaderCompileError::TypeError {
                        message: format!("Duplicate field '{}' in struct '{}'", f.name, s.name),
                        span: f.span,
                    });
                }
                if f.ty == Type::Void || f.ty.is_sampler() {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Invalid field type '{}' in struct '{}'",
                            f.ty.to_gdshader_name(),
                            s.name
                        ),
                        span: f.span,
                    });
                }
            }
            self.structs.insert(s.name.clone(), s.clone());
        }

        for c in &program.consts {
            if !global_names.insert(c.name.clone()) {
                return Err(ShaderCompileError::TypeError {
                    message: format!("Duplicate declaration of const '{}'", c.name),
                    span: c.span,
                });
            }
            if c.ty == Type::Void || c.ty.is_sampler() {
                return Err(ShaderCompileError::TypeError {
                    message: format!("Invalid const type '{}'", c.ty.to_gdshader_name()),
                    span: c.span,
                });
            }
            self.consts.insert(c.name.clone(), c.ty.clone());
        }

        for u in &program.uniforms {
            if !global_names.insert(u.name.clone()) {
                return Err(ShaderCompileError::TypeError {
                    message: format!("Duplicate declaration of uniform '{}'", u.name),
                    span: u.span,
                });
            }
            if UniformType::from_type(&u.ty).is_none() {
                return Err(ShaderCompileError::TypeError {
                    message: format!(
                        "Unsupported uniform type '{}' for '{}'",
                        u.ty.to_gdshader_name(),
                        u.name
                    ),
                    span: u.span,
                });
            }
            if u.hints.screen_texture {
                self.usage.uses_screen_texture = true;
            }
            if u.hints.depth_texture {
                self.usage.uses_depth_texture = true;
            }
            if u.hints.normal_roughness_texture {
                self.usage.uses_normal_roughness_texture = true;
            }
            self.uniforms.insert(u.name.clone(), u.ty.clone());
        }

        for v in &program.varyings {
            if !global_names.insert(v.name.clone()) {
                return Err(ShaderCompileError::TypeError {
                    message: format!("Duplicate declaration of varying '{}'", v.name),
                    span: v.span,
                });
            }
            if matches!(v.ty, Type::Void | Type::Struct(_)) || v.ty.is_sampler() {
                return Err(ShaderCompileError::TypeError {
                    message: format!(
                        "Invalid varying type '{}' for '{}'",
                        v.ty.to_gdshader_name(),
                        v.name
                    ),
                    span: v.span,
                });
            }
            self.varyings.insert(v.name.clone(), v.ty.clone());
        }

        let mut seen_entries = HashSet::new();
        for f in &program.functions {
            let stage = self.classify_stage(&f.name);
            if stage != FunctionStage::Helper {
                if !seen_entries.insert(f.name.clone()) {
                    return Err(ShaderCompileError::TypeError {
                        message: format!("Duplicate entry-point function '{}'", f.name),
                        span: f.span,
                    });
                }
                if f.return_ty != Type::Void || !f.params.is_empty() {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Entry-point function '{}' must have signature 'void {}()'",
                            f.name, f.name
                        ),
                        span: f.span,
                    });
                }
                match stage {
                    FunctionStage::Vertex => self.usage.has_vertex_fn = true,
                    FunctionStage::Fragment => self.usage.has_fragment_fn = true,
                    FunctionStage::Light => self.usage.has_light_fn = true,
                    FunctionStage::Start => self.usage.has_start_fn = true,
                    FunctionStage::Process => self.usage.has_process_fn = true,
                    FunctionStage::Sky => self.usage.has_sky_fn = true,
                    FunctionStage::Fog => self.usage.has_fog_fn = true,
                    FunctionStage::Helper => {}
                }
            }

            let sig = FuncSig {
                return_ty: f.return_ty.clone(),
                params: f
                    .params
                    .iter()
                    .map(|p| (p.qualifier, p.ty.clone()))
                    .collect(),
            };
            let entry = self.functions.entry(f.name.clone()).or_default();
            if entry.iter().any(|existing| {
                existing.params.len() == sig.params.len()
                    && existing
                        .params
                        .iter()
                        .zip(&sig.params)
                        .all(|((_, a), (_, b))| a == b)
            }) {
                return Err(ShaderCompileError::TypeError {
                    message: format!("Duplicate function definition '{}'", f.name),
                    span: f.span,
                });
            }
            entry.push(sig);
        }

        Ok(())
    }

    fn classify_stage(&self, name: &str) -> FunctionStage {
        match (self.shader_type, name) {
            (ShaderType::Spatial | ShaderType::CanvasItem, "vertex") => FunctionStage::Vertex,
            (ShaderType::Spatial | ShaderType::CanvasItem, "fragment") => FunctionStage::Fragment,
            (ShaderType::Spatial | ShaderType::CanvasItem, "light") => FunctionStage::Light,
            (ShaderType::Particles, "start") => FunctionStage::Start,
            (ShaderType::Particles, "process") => FunctionStage::Process,
            (ShaderType::Sky, "sky") => FunctionStage::Sky,
            (ShaderType::Fog, "fog") => FunctionStage::Fog,
            _ => FunctionStage::Helper,
        }
    }

    fn check_consts(
        &mut self,
        consts: &mut [super::ast::ConstDecl],
    ) -> Result<(), ShaderCompileError> {
        self.current_stage = FunctionStage::Helper;
        self.push_scope();
        self.register_math_constants();
        for c in consts.iter_mut() {
            let init_ty = self.check_expr_with_expected(&mut c.init, Some(&c.ty))?;
            if !types_assignable(&c.ty, &init_ty) {
                return Err(ShaderCompileError::TypeError {
                    message: format!(
                        "Const '{}' declared as '{}' but initialized with '{}'",
                        c.name,
                        c.ty.to_gdshader_name(),
                        init_ty.to_gdshader_name()
                    ),
                    span: c.span,
                });
            }
            self.bind_local(c.name.clone(), c.ty.clone(), false, false);
        }
        self.pop_scope();
        Ok(())
    }

    fn check_uniform_defaults(
        &mut self,
        uniforms: &mut [UniformDecl],
    ) -> Result<(), ShaderCompileError> {
        self.current_stage = FunctionStage::Helper;
        self.push_scope();
        self.register_math_constants();
        for (k, v) in &self.consts.clone() {
            self.bind_local(k.clone(), v.clone(), false, false);
        }
        for u in uniforms.iter_mut() {
            if let Some(expr) = &mut u.default_expr {
                let expr_ty = self.check_expr_with_expected(expr, Some(&u.ty))?;
                if !types_assignable(&u.ty, &expr_ty) {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Uniform '{}' of type '{}' cannot have default value of type '{}'",
                            u.name,
                            u.ty.to_gdshader_name(),
                            expr_ty.to_gdshader_name()
                        ),
                        span: u.span,
                    });
                }
            }
        }
        self.pop_scope();
        Ok(())
    }

    fn check_functions(&mut self, functions: &mut [FunctionDecl]) -> Result<(), ShaderCompileError> {
        for f in functions.iter_mut() {
            let stage = self.classify_stage(&f.name);
            self.current_stage = stage;
            self.current_return_ty = f.return_ty.clone();
            self.loop_depth = 0;
            self.switch_depth = 0;
            self.scopes.clear();

            // Global scope: constants, uniforms, varyings, built-ins for this stage
            self.push_scope();
            self.register_math_constants();
            for (k, v) in &self.consts.clone() {
                self.bind_local(k.clone(), v.clone(), false, false);
            }
            for (k, v) in &self.uniforms.clone() {
                self.bind_local(k.clone(), v.clone(), false, false);
            }
            let varying_writable = matches!(stage, FunctionStage::Vertex);
            for (k, v) in &self.varyings.clone() {
                self.bind_local(k.clone(), v.clone(), varying_writable, true);
            }
            self.register_stage_builtins(stage);

            // Function parameter scope
            self.push_scope();
            for p in &f.params {
                let mutable = p.qualifier != ParamQualifier::Const;
                self.bind_local(p.name.clone(), p.ty.clone(), mutable, false);
            }

            for stmt in &mut f.body {
                self.check_stmt(stmt)?;
            }

            self.pop_scope();
            self.pop_scope();
        }
        Ok(())
    }

    fn push_scope(&mut self) {
        self.scopes.push(BTreeMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn bind_local(&mut self, name: String, ty: Type, mutable: bool, is_varying: bool) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(
                name,
                VarBinding {
                    ty,
                    mutable,
                    is_varying,
                },
            );
        }
    }

    fn lookup_var(&self, name: &str) -> Option<&VarBinding> {
        for scope in self.scopes.iter().rev() {
            if let Some(b) = scope.get(name) {
                return Some(b);
            }
        }
        None
    }

    fn register_math_constants(&mut self) {
        self.bind_local("PI".into(), Type::Float, false, false);
        self.bind_local("TAU".into(), Type::Float, false, false);
        self.bind_local("E".into(), Type::Float, false, false);
    }

    fn register_stage_builtins(&mut self, stage: FunctionStage) {
        let shader_type = self.shader_type;
        let mut add = |name: &str, ty: Type, mutable: bool| {
            self.bind_local(name.to_string(), ty, mutable, false);
        };

        match (shader_type, stage) {
            (ShaderType::Spatial, FunctionStage::Vertex) => {
                // R/W
                add("VERTEX", Type::Vec3, true);
                add("NORMAL", Type::Vec3, true);
                add("TANGENT", Type::Vec3, true);
                add("BINORMAL", Type::Vec3, true);
                add("UV", Type::Vec2, true);
                add("UV2", Type::Vec2, true);
                add("COLOR", Type::Vec4, true);
                add("POSITION", Type::Vec4, true);
                add("POINT_SIZE", Type::Float, true);
                add("ROUGHNESS", Type::Float, true);
                add("MODELVIEW_MATRIX", Type::Mat4, true);
                add("MODELVIEW_NORMAL_MATRIX", Type::Mat3, true);
                // R/O
                add("TIME", Type::Float, false);
                add("VIEWPORT_SIZE", Type::Vec2, false);
                add("VERTEX_ID", Type::Int, false);
                add("INSTANCE_ID", Type::Int, false);
                add("INSTANCE_CUSTOM", Type::Vec4, false);
                add("MODEL_MATRIX", Type::Mat4, false);
                add("MODEL_NORMAL_MATRIX", Type::Mat3, false);
                add("VIEW_MATRIX", Type::Mat4, false);
                add("INV_VIEW_MATRIX", Type::Mat4, false);
                add("PROJECTION_MATRIX", Type::Mat4, false);
                add("INV_PROJECTION_MATRIX", Type::Mat4, false);
                add("MAIN_CAM_INV_VIEW_MATRIX", Type::Mat4, false);
                add("NODE_POSITION_WORLD", Type::Vec3, false);
                add("NODE_POSITION_VIEW", Type::Vec3, false);
                add("CAMERA_POSITION_WORLD", Type::Vec3, false);
                add("CAMERA_DIRECTION_WORLD", Type::Vec3, false);
                add("CAMERA_VISIBLE_LAYERS", Type::Uint, false);
                add("OUTPUT_IS_SRGB", Type::Bool, false);
            }
            (ShaderType::Spatial, FunctionStage::Fragment) => {
                // R/W
                add("ALBEDO", Type::Vec3, true);
                add("ALPHA", Type::Float, true);
                add("ALPHA_SCISSOR_THRESHOLD", Type::Float, true);
                add("ALPHA_HASH_SCALE", Type::Float, true);
                add("ALPHA_ANTIALIASING_EDGE", Type::Float, true);
                add("METALLIC", Type::Float, true);
                add("SPECULAR", Type::Float, true);
                add("ROUGHNESS", Type::Float, true);
                add("RIM", Type::Float, true);
                add("RIM_TINT", Type::Float, true);
                add("CLEARCOAT", Type::Float, true);
                add("CLEARCOAT_ROUGHNESS", Type::Float, true);
                add("ANISOTROPY", Type::Float, true);
                add("ANISOTROPY_FLOW", Type::Vec2, true);
                add("SSS_STRENGTH", Type::Float, true);
                add("SSS_TRANSMITTANCE_COLOR", Type::Vec4, true);
                add("SSS_TRANSMITTANCE_DEPTH", Type::Float, true);
                add("SSS_TRANSMITTANCE_BOOST", Type::Float, true);
                add("BACKLIGHT", Type::Vec3, true);
                add("AO", Type::Float, true);
                add("AO_LIGHT_AFFECT", Type::Float, true);
                add("EMISSION", Type::Vec3, true);
                add("FOG", Type::Vec4, true);
                add("RADIANCE", Type::Vec4, true);
                add("IRRADIANCE", Type::Vec4, true);
                add("NORMAL", Type::Vec3, true);
                add("NORMAL_MAP", Type::Vec3, true);
                add("NORMAL_MAP_DEPTH", Type::Float, true);
                add("TANGENT", Type::Vec3, true);
                add("BINORMAL", Type::Vec3, true);
                add("DEPTH", Type::Float, true);
                // R/O
                add("VERTEX", Type::Vec3, false);
                add("UV", Type::Vec2, false);
                add("UV2", Type::Vec2, false);
                add("COLOR", Type::Vec4, false);
                add("VIEW", Type::Vec3, false);
                add("FRAGCOORD", Type::Vec4, false);
                add("SCREEN_UV", Type::Vec2, false);
                add("POINT_COORD", Type::Vec2, false);
                add("FRONT_FACING", Type::Bool, false);
                add("TIME", Type::Float, false);
                add("VIEWPORT_SIZE", Type::Vec2, false);
                add("MODEL_MATRIX", Type::Mat4, false);
                add("VIEW_MATRIX", Type::Mat4, false);
                add("INV_VIEW_MATRIX", Type::Mat4, false);
                add("PROJECTION_MATRIX", Type::Mat4, false);
                add("INV_PROJECTION_MATRIX", Type::Mat4, false);
                add("MODELVIEW_MATRIX", Type::Mat4, false);
                add("NODE_POSITION_WORLD", Type::Vec3, false);
                add("NODE_POSITION_VIEW", Type::Vec3, false);
                add("CAMERA_POSITION_WORLD", Type::Vec3, false);
                add("CAMERA_DIRECTION_WORLD", Type::Vec3, false);
                add("OUTPUT_IS_SRGB", Type::Bool, false);
            }
            (ShaderType::Spatial, FunctionStage::Light) => {
                // R/W
                add("DIFFUSE_LIGHT", Type::Vec3, true);
                add("SPECULAR_LIGHT", Type::Vec3, true);
                add("ALPHA", Type::Float, true);
                // R/O
                add("VIEW", Type::Vec3, false);
                add("NORMAL", Type::Vec3, false);
                add("LIGHT", Type::Vec3, false);
                add("LIGHT_COLOR", Type::Vec3, false);
                add("ATTENUATION", Type::Float, false);
                add("ALBEDO", Type::Vec3, false);
                add("BACKLIGHT", Type::Vec3, false);
                add("METALLIC", Type::Float, false);
                add("ROUGHNESS", Type::Float, false);
                add("SPECULAR_AMOUNT", Type::Float, false);
                add("LIGHT_IS_DIRECTIONAL", Type::Bool, false);
                add("UV", Type::Vec2, false);
                add("UV2", Type::Vec2, false);
                add("FRAGCOORD", Type::Vec4, false);
                add("SCREEN_UV", Type::Vec2, false);
                add("TIME", Type::Float, false);
                add("VIEWPORT_SIZE", Type::Vec2, false);
                add("MODEL_MATRIX", Type::Mat4, false);
                add("VIEW_MATRIX", Type::Mat4, false);
                add("INV_VIEW_MATRIX", Type::Mat4, false);
                add("PROJECTION_MATRIX", Type::Mat4, false);
                add("NODE_POSITION_WORLD", Type::Vec3, false);
                add("CAMERA_POSITION_WORLD", Type::Vec3, false);
            }
            (ShaderType::CanvasItem, FunctionStage::Vertex) => {
                add("VERTEX", Type::Vec2, true);
                add("UV", Type::Vec2, true);
                add("COLOR", Type::Vec4, true);
                add("POINT_SIZE", Type::Float, true);
                add("TIME", Type::Float, false);
                add("MODEL_MATRIX", Type::Mat4, false);
                add("CANVAS_MATRIX", Type::Mat4, false);
                add("SCREEN_MATRIX", Type::Mat4, false);
                add("INSTANCE_ID", Type::Int, false);
                add("INSTANCE_CUSTOM", Type::Vec4, false);
                add("VERTEX_ID", Type::Int, false);
                add("TEXTURE_PIXEL_SIZE", Type::Vec2, false);
                add("AT_LIGHT_PASS", Type::Bool, false);
            }
            (ShaderType::CanvasItem, FunctionStage::Fragment) => {
                add("COLOR", Type::Vec4, true);
                add("NORMAL", Type::Vec3, true);
                add("NORMAL_MAP", Type::Vec3, true);
                add("NORMAL_MAP_DEPTH", Type::Float, true);
                add("SPECULAR_SHININESS", Type::Vec4, true);
                add("LIGHT_VERTEX", Type::Vec3, true);
                add("UV", Type::Vec2, false);
                add("SCREEN_UV", Type::Vec2, false);
                add("FRAGCOORD", Type::Vec4, false);
                add("VERTEX", Type::Vec2, false);
                add("POINT_COORD", Type::Vec2, false);
                add("TEXTURE", Type::Sampler2D, false);
                add("SPECULAR_SHININESS_TEXTURE", Type::Sampler2D, false);
                add("TEXTURE_PIXEL_SIZE", Type::Vec2, false);
                add("SCREEN_PIXEL_SIZE", Type::Vec2, false);
                add("TIME", Type::Float, false);
                add("AT_LIGHT_PASS", Type::Bool, false);
            }
            (ShaderType::CanvasItem, FunctionStage::Light) => {
                add("LIGHT", Type::Vec4, true);
                add("LIGHT_VERTEX", Type::Vec3, true);
                add("UV", Type::Vec2, false);
                add("COLOR", Type::Vec4, false);
                add("NORMAL", Type::Vec3, false);
                add("SPECULAR_SHININESS", Type::Vec4, false);
                add("LIGHT_COLOR", Type::Vec4, false);
                add("LIGHT_ENERGY", Type::Float, false);
                add("LIGHT_POSITION", Type::Vec3, false);
                add("LIGHT_DIRECTION", Type::Vec3, false);
                add("LIGHT_IS_DIRECTIONAL", Type::Bool, false);
                add("SHADOW_MODULATE", Type::Vec4, false);
                add("TEXTURE", Type::Sampler2D, false);
                add("TEXTURE_PIXEL_SIZE", Type::Vec2, false);
                add("SCREEN_UV", Type::Vec2, false);
                add("FRAGCOORD", Type::Vec4, false);
                add("TIME", Type::Float, false);
            }
            (ShaderType::Particles, FunctionStage::Start | FunctionStage::Process) => {
                add("COLOR", Type::Vec4, true);
                add("VELOCITY", Type::Vec3, true);
                add("MASS", Type::Float, true);
                add("ACTIVE", Type::Bool, true);
                add("CUSTOM", Type::Vec4, true);
                add("TRANSFORM", Type::Mat4, true);
                add("USERDATA1", Type::Vec4, true);
                add("USERDATA2", Type::Vec4, true);
                add("USERDATA3", Type::Vec4, true);
                add("USERDATA4", Type::Vec4, true);
                add("USERDATA5", Type::Vec4, true);
                add("USERDATA6", Type::Vec4, true);
                add("RESTART", Type::Bool, false);
                add("RESTART_POSITION", Type::Bool, false);
                add("RESTART_ROT_SCALE", Type::Bool, false);
                add("RESTART_VELOCITY", Type::Bool, false);
                add("RESTART_COLOR", Type::Bool, false);
                add("RESTART_CUSTOM", Type::Bool, false);
                add("TIME", Type::Float, false);
                add("DELTA", Type::Float, false);
                add("LIFETIME", Type::Float, false);
                add("INDEX", Type::Uint, false);
                add("NUMBER", Type::Uint, false);
                add("RANDOM_SEED", Type::Uint, false);
                add("EMISSION_TRANSFORM", Type::Mat4, false);
                add("ATTRACTOR_FORCE", Type::Vec3, false);
                add("COLLIDED", Type::Bool, false);
                add("COLLISION_NORMAL", Type::Vec3, false);
                add("COLLISION_DEPTH", Type::Float, false);
                add("AMOUNT_RATIO", Type::Float, false);
                add("FLAG_EMIT_POSITION", Type::Uint, false);
                add("FLAG_EMIT_ROT_SCALE", Type::Uint, false);
                add("FLAG_EMIT_VELOCITY", Type::Uint, false);
                add("FLAG_EMIT_COLOR", Type::Uint, false);
                add("FLAG_EMIT_CUSTOM", Type::Uint, false);
            }
            (ShaderType::Sky, FunctionStage::Sky) => {
                add("COLOR", Type::Vec3, true);
                add("ALPHA", Type::Float, true);
                add("FOG", Type::Vec4, true);
                add("TIME", Type::Float, false);
                add("EYEDIR", Type::Vec3, false);
                add("SCREEN_UV", Type::Vec2, false);
                add("SKY_COORDS", Type::Vec2, false);
                add("FRAGCOORD", Type::Vec4, false);
                add("POSITION", Type::Vec3, false);
                add("AT_HALF_RES_PASS", Type::Bool, false);
                add("AT_QUARTER_RES_PASS", Type::Bool, false);
                add("AT_CUBEMAP_PASS", Type::Bool, false);
                add("HALF_RES_COLOR", Type::Vec4, false);
                add("QUARTER_RES_COLOR", Type::Vec4, false);
                add("RADIANCE", Type::SamplerCube, false);
                for idx in 0..4 {
                    add(&format!("LIGHT{idx}_ENABLED"), Type::Bool, false);
                    add(&format!("LIGHT{idx}_DIRECTION"), Type::Vec3, false);
                    add(&format!("LIGHT{idx}_COLOR"), Type::Vec3, false);
                    add(&format!("LIGHT{idx}_ENERGY"), Type::Float, false);
                    add(&format!("LIGHT{idx}_SIZE"), Type::Float, false);
                }
            }
            (ShaderType::Fog, FunctionStage::Fog) => {
                add("ALBEDO", Type::Vec3, true);
                add("DENSITY", Type::Float, true);
                add("EMISSION", Type::Vec3, true);
                add("TIME", Type::Float, false);
                add("WORLD_POSITION", Type::Vec3, false);
                add("OBJECT_POSITION", Type::Vec3, false);
                add("UVW", Type::Vec3, false);
                add("SIZE", Type::Vec3, false);
                add("EXTENTS", Type::Vec3, false);
                add("SDF", Type::Float, false);
            }
            (_, FunctionStage::Helper) => {
                // Helper functions may read TIME in Godot 4.
                add("TIME", Type::Float, false);
            }
            _ => {}
        }
    }

    fn check_stmt(&mut self, stmt: &mut Stmt) -> Result<(), ShaderCompileError> {
        match stmt {
            Stmt::Empty => Ok(()),
            Stmt::Block(stmts) => {
                self.push_scope();
                for s in stmts {
                    self.check_stmt(s)?;
                }
                self.pop_scope();
                Ok(())
            }
            Stmt::VarDecl { is_const, decls, .. } => {
                for d in decls {
                    if d.ty == Type::Void || d.ty.is_sampler() {
                        return Err(ShaderCompileError::TypeError {
                            message: format!(
                                "Cannot declare local variable '{}' of type '{}'",
                                d.name,
                                d.ty.to_gdshader_name()
                            ),
                            span: d.span,
                        });
                    }
                    if let Some(init) = &mut d.init {
                        let init_ty = self.check_expr_with_expected(init, Some(&d.ty))?;
                        if !types_assignable(&d.ty, &init_ty) {
                            return Err(ShaderCompileError::TypeError {
                                message: format!(
                                    "Cannot initialize '{}' (type '{}') with expression of type '{}'",
                                    d.name,
                                    d.ty.to_gdshader_name(),
                                    init_ty.to_gdshader_name()
                                ),
                                span: d.span,
                            });
                        }
                    }
                    self.bind_local(d.name.clone(), d.ty.clone(), !*is_const, false);
                }
                Ok(())
            }
            Stmt::Expr { expr, .. } => {
                self.check_expr(expr)?;
                Ok(())
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
                span,
            } => {
                let cond_ty = self.check_expr(cond)?;
                if cond_ty != Type::Bool {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Condition in 'if' must be 'bool', got '{}'",
                            cond_ty.to_gdshader_name()
                        ),
                        span: *span,
                    });
                }
                self.check_stmt(then_branch)?;
                if let Some(el) = else_branch {
                    self.check_stmt(el)?;
                }
                Ok(())
            }
            Stmt::For {
                init,
                cond,
                post,
                body,
                span,
            } => {
                self.push_scope();
                if let Some(init_stmt) = init {
                    self.check_stmt(init_stmt)?;
                }
                if let Some(cond_expr) = cond {
                    let c_ty = self.check_expr(cond_expr)?;
                    if c_ty != Type::Bool {
                        return Err(ShaderCompileError::TypeError {
                            message: format!(
                                "Condition in 'for' loop must be 'bool', got '{}'",
                                c_ty.to_gdshader_name()
                            ),
                            span: *span,
                        });
                    }
                }
                if let Some(post_expr) = post {
                    self.check_expr(post_expr)?;
                }
                self.loop_depth += 1;
                self.check_stmt(body)?;
                self.loop_depth -= 1;
                self.pop_scope();
                Ok(())
            }
            Stmt::While { cond, body, span } => {
                let c_ty = self.check_expr(cond)?;
                if c_ty != Type::Bool {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Condition in 'while' loop must be 'bool', got '{}'",
                            c_ty.to_gdshader_name()
                        ),
                        span: *span,
                    });
                }
                self.loop_depth += 1;
                self.check_stmt(body)?;
                self.loop_depth -= 1;
                Ok(())
            }
            Stmt::DoWhile { body, cond, span } => {
                self.loop_depth += 1;
                self.check_stmt(body)?;
                self.loop_depth -= 1;
                let c_ty = self.check_expr(cond)?;
                if c_ty != Type::Bool {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Condition in 'do-while' loop must be 'bool', got '{}'",
                            c_ty.to_gdshader_name()
                        ),
                        span: *span,
                    });
                }
                Ok(())
            }
            Stmt::Switch { expr, cases, span } => {
                let expr_ty = self.check_expr(expr)?;
                if !matches!(expr_ty, Type::Int | Type::Uint) {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Switch selector must be 'int' or 'uint', got '{}'",
                            expr_ty.to_gdshader_name()
                        ),
                        span: *span,
                    });
                }
                self.switch_depth += 1;
                for SwitchCase { body, .. } in cases {
                    self.push_scope();
                    for s in body {
                        self.check_stmt(s)?;
                    }
                    self.pop_scope();
                }
                self.switch_depth -= 1;
                Ok(())
            }
            Stmt::Return { value, span } => {
                match (&self.current_return_ty.clone(), value) {
                    (Type::Void, Some(val)) => {
                        let _ = self.check_expr(val)?;
                        Err(ShaderCompileError::TypeError {
                            message: "Cannot return a value from a 'void' function".into(),
                            span: *span,
                        })
                    }
                    (Type::Void, None) => Ok(()),
                    (expected, None) => Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Expected return value of type '{}'",
                            expected.to_gdshader_name()
                        ),
                        span: *span,
                    }),
                    (expected, Some(val)) => {
                        let got = self.check_expr_with_expected(val, Some(expected))?;
                        if !types_assignable(expected, &got) {
                            return Err(ShaderCompileError::TypeError {
                                message: format!(
                                    "Return type mismatch: expected '{}', got '{}'",
                                    expected.to_gdshader_name(),
                                    got.to_gdshader_name()
                                ),
                                span: *span,
                            });
                        }
                        Ok(())
                    }
                }
            }
            Stmt::Break(span) => {
                if self.loop_depth == 0 && self.switch_depth == 0 {
                    return Err(ShaderCompileError::TypeError {
                        message: "'break' is only allowed inside loops or switch statements".into(),
                        span: *span,
                    });
                }
                Ok(())
            }
            Stmt::Continue(span) => {
                if self.loop_depth == 0 {
                    return Err(ShaderCompileError::TypeError {
                        message: "'continue' is only allowed inside loops".into(),
                        span: *span,
                    });
                }
                Ok(())
            }
            Stmt::Discard(span) => {
                if !matches!(
                    self.current_stage,
                    FunctionStage::Fragment | FunctionStage::Sky | FunctionStage::Helper
                ) {
                    return Err(ShaderCompileError::TypeError {
                        message: "'discard' is only valid in fragment or sky shaders".into(),
                        span: *span,
                    });
                }
                self.usage.uses_discard = true;
                Ok(())
            }
        }
    }

    fn check_expr(&mut self, expr: &mut Expr) -> Result<Type, ShaderCompileError> {
        self.check_expr_with_expected(expr, None)
    }

    fn check_expr_with_expected(
        &mut self,
        expr: &mut Expr,
        expected: Option<&Type>,
    ) -> Result<Type, ShaderCompileError> {
        let span = expr.span;
        let ty = match &mut expr.kind {
            ExprKind::BoolLit(_) => Type::Bool,
            ExprKind::IntLit(_) => Type::Int,
            ExprKind::UintLit(_) => Type::Uint,
            ExprKind::FloatLit(_) => Type::Float,
            ExprKind::Ident(name) => {
                if name == "TEXTURE" && self.shader_type == ShaderType::CanvasItem {
                    self.usage.uses_canvas_texture = true;
                }
                if name == "RADIANCE" && self.shader_type == ShaderType::Sky {
                    self.usage.uses_sky_radiance = true;
                }
                let binding = self.lookup_var(name).ok_or_else(|| {
                    ShaderCompileError::TypeError {
                        message: format!("Undeclared identifier '{name}'"),
                        span,
                    }
                })?;
                binding.ty.clone()
            }
            ExprKind::Unary { op, expr: inner } => {
                let inner_ty = self.check_expr(inner)?;
                match op {
                    UnaryOp::Neg | UnaryOp::Pos => {
                        if inner_ty.is_float_scalar_or_vec()
                            || inner_ty.is_integer_scalar_or_vec()
                            || inner_ty.is_matrix()
                        {
                            inner_ty
                        } else {
                            return Err(ShaderCompileError::TypeError {
                                message: format!(
                                    "Unary +/- not supported for '{}'",
                                    inner_ty.to_gdshader_name()
                                ),
                                span,
                            });
                        }
                    }
                    UnaryOp::LogicalNot => {
                        if inner_ty == Type::Bool {
                            Type::Bool
                        } else {
                            return Err(ShaderCompileError::TypeError {
                                message: format!(
                                    "Logical '!' requires 'bool', got '{}'",
                                    inner_ty.to_gdshader_name()
                                ),
                                span,
                            });
                        }
                    }
                    UnaryOp::BitNot => {
                        if inner_ty.is_integer_scalar_or_vec() {
                            inner_ty
                        } else {
                            return Err(ShaderCompileError::TypeError {
                                message: format!(
                                    "Bitwise '~' requires integer type, got '{}'",
                                    inner_ty.to_gdshader_name()
                                ),
                                span,
                            });
                        }
                    }
                    UnaryOp::PreInc | UnaryOp::PreDec => {
                        self.verify_lvalue(inner, span)?;
                        if inner_ty.is_integer_scalar_or_vec() || inner_ty.is_float_scalar_or_vec() {
                            inner_ty
                        } else {
                            return Err(ShaderCompileError::TypeError {
                                message: format!(
                                    "Prefix ++/-- not supported for '{}'",
                                    inner_ty.to_gdshader_name()
                                ),
                                span,
                            });
                        }
                    }
                }
            }
            ExprKind::PostfixIncDec { expr: inner, .. } => {
                let inner_ty = self.check_expr(inner)?;
                self.verify_lvalue(inner, span)?;
                if inner_ty.is_integer_scalar_or_vec() || inner_ty.is_float_scalar_or_vec() {
                    inner_ty
                } else {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Postfix ++/-- not supported for '{}'",
                            inner_ty.to_gdshader_name()
                        ),
                        span,
                    });
                }
            }
            ExprKind::Binary { op, left, right } => {
                let lt = self.check_expr(left)?;
                let rt = self.check_expr(right)?;
                self.check_binary_op(*op, &lt, &rt, span)?
            }
            ExprKind::Assign { op, target, value } => {
                let lt = self.check_expr(target)?;
                self.verify_lvalue(target, span)?;
                self.record_builtin_write(target);
                let expected_rhs = if *op == AssignOp::Assign {
                    Some(&lt)
                } else {
                    None
                };
                let rt = self.check_expr_with_expected(value, expected_rhs)?;
                match op {
                    AssignOp::Assign => {
                        if !types_assignable(&lt, &rt) {
                            return Err(ShaderCompileError::TypeError {
                                message: format!(
                                    "Cannot assign '{}' to '{}'",
                                    rt.to_gdshader_name(),
                                    lt.to_gdshader_name()
                                ),
                                span,
                            });
                        }
                    }
                    _ => {
                        let bin_op = match op {
                            AssignOp::AddAssign => BinaryOp::Add,
                            AssignOp::SubAssign => BinaryOp::Sub,
                            AssignOp::MulAssign => BinaryOp::Mul,
                            AssignOp::DivAssign => BinaryOp::Div,
                            AssignOp::RemAssign => BinaryOp::Rem,
                            AssignOp::ShlAssign => BinaryOp::Shl,
                            AssignOp::ShrAssign => BinaryOp::Shr,
                            AssignOp::BitAndAssign => BinaryOp::BitAnd,
                            AssignOp::BitOrAssign => BinaryOp::BitOr,
                            AssignOp::BitXorAssign => BinaryOp::BitXor,
                            AssignOp::Assign => unreachable!(),
                        };
                        let res = self.check_binary_op(bin_op, &lt, &rt, span)?;
                        if res != lt {
                            return Err(ShaderCompileError::TypeError {
                                message: format!(
                                    "Compound assignment result '{}' does not match target '{}'",
                                    res.to_gdshader_name(),
                                    lt.to_gdshader_name()
                                ),
                                span,
                            });
                        }
                    }
                }
                lt
            }
            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                let ct = self.check_expr(cond)?;
                if ct != Type::Bool {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Ternary condition must be 'bool', got '{}'",
                            ct.to_gdshader_name()
                        ),
                        span,
                    });
                }
                let tt = self.check_expr_with_expected(then_expr, expected)?;
                let et = self.check_expr_with_expected(else_expr, Some(&tt))?;
                if tt != et {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Ternary branches have incompatible types '{}' and '{}'",
                            tt.to_gdshader_name(),
                            et.to_gdshader_name()
                        ),
                        span,
                    });
                }
                tt
            }
            ExprKind::ArrayInitList(items) => {
                let Some(Type::Array(elem_ty, expected_len)) = expected else {
                    return Err(ShaderCompileError::TypeError {
                        message: "Array initializer list '{ ... }' requires a known array type".into(),
                        span,
                    });
                };
                if items.len() != *expected_len {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Array initializer has {} elements, expected {}",
                            items.len(),
                            expected_len
                        ),
                        span,
                    });
                }
                for item in items.iter_mut() {
                    let it = self.check_expr_with_expected(item, Some(elem_ty))?;
                    if !types_assignable(elem_ty, &it) {
                        return Err(ShaderCompileError::TypeError {
                            message: format!(
                                "Array element type mismatch: expected '{}', got '{}'",
                                elem_ty.to_gdshader_name(),
                                it.to_gdshader_name()
                            ),
                            span: item.span,
                        });
                    }
                }
                Type::Array(elem_ty.clone(), *expected_len)
            }
            ExprKind::ArrayConstructor { elem_ty, len, args } => {
                if args.len() != *len {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Array constructor '{}[{}]' expects {} elements, got {}",
                            elem_ty.to_gdshader_name(),
                            len,
                            len,
                            args.len()
                        ),
                        span,
                    });
                }
                for arg in args.iter_mut() {
                    let at = self.check_expr_with_expected(arg, Some(elem_ty))?;
                    if !types_assignable(elem_ty, &at) {
                        return Err(ShaderCompileError::TypeError {
                            message: format!(
                                "Array constructor element mismatch: expected '{}', got '{}'",
                                elem_ty.to_gdshader_name(),
                                at.to_gdshader_name()
                            ),
                            span: arg.span,
                        });
                    }
                }
                Type::Array(Box::new(elem_ty.clone()), *len)
            }
            ExprKind::Member { object, field } => {
                let obj_ty = self.check_expr(object)?;
                if let Type::Struct(ref struct_name) = obj_ty {
                    let s = self.structs.get(struct_name).ok_or_else(|| {
                        ShaderCompileError::TypeError {
                            message: format!("Unknown struct '{struct_name}'"),
                            span,
                        }
                    })?;
                    let f = s.fields.iter().find(|f| f.name == *field).ok_or_else(|| {
                        ShaderCompileError::TypeError {
                            message: format!("Struct '{struct_name}' has no field '{field}'"),
                            span,
                        }
                    })?;
                    f.ty.clone()
                } else if let Some(vec_len) = obj_ty.vector_len() {
                    let scalar = obj_ty.scalar_type().unwrap();
                    validate_swizzle(field, vec_len, false, span)?;
                    Type::make_vector(&scalar, field.len()).unwrap()
                } else {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Cannot access member '.{field}' on type '{}'",
                            obj_ty.to_gdshader_name()
                        ),
                        span,
                    });
                }
            }
            ExprKind::MethodCall {
                object,
                method,
                args,
            } => {
                let obj_ty = self.check_expr(object)?;
                if method == "length" && args.is_empty() && matches!(obj_ty, Type::Array(..)) {
                    Type::Int
                } else {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Unknown method '.{method}()' on type '{}'",
                            obj_ty.to_gdshader_name()
                        ),
                        span,
                    });
                }
            }
            ExprKind::Index { object, index } => {
                let obj_ty = self.check_expr(object)?;
                let idx_ty = self.check_expr(index)?;
                if !matches!(idx_ty, Type::Int | Type::Uint) {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Index expression must be 'int' or 'uint', got '{}'",
                            idx_ty.to_gdshader_name()
                        ),
                        span,
                    });
                }
                match obj_ty {
                    Type::Array(inner, _) => *inner,
                    Type::Vec2 | Type::Vec3 | Type::Vec4 => Type::Float,
                    Type::Ivec2 | Type::Ivec3 | Type::Ivec4 => Type::Int,
                    Type::Uvec2 | Type::Uvec3 | Type::Uvec4 => Type::Uint,
                    Type::Bvec2 | Type::Bvec3 | Type::Bvec4 => Type::Bool,
                    Type::Mat2 => Type::Vec2,
                    Type::Mat3 => Type::Vec3,
                    Type::Mat4 => Type::Vec4,
                    other => {
                        return Err(ShaderCompileError::TypeError {
                            message: format!(
                                "Cannot index into type '{}'",
                                other.to_gdshader_name()
                            ),
                            span,
                        });
                    }
                }
            }
            ExprKind::Call { callee, args } => {
                let callee_name = callee.clone();
                self.check_call(&callee_name, args, span)?
            }
        };

        expr.ty = Some(ty.clone());
        Ok(ty)
    }

    fn record_builtin_write(&mut self, target: &Expr) {
        let root_name = root_ident(target);
        if let Some(name) = root_name {
            match name {
                "NORMAL_MAP" | "NORMAL_MAP_DEPTH" => self.usage.uses_normal_map = true,
                "ALPHA_SCISSOR_THRESHOLD" => self.usage.uses_alpha_scissor = true,
                "POSITION" if self.current_stage == FunctionStage::Vertex => {
                    self.usage.uses_position_builtin = true;
                }
                _ => {}
            }
        }
    }

    fn verify_lvalue(&self, expr: &Expr, span: Span) -> Result<(), ShaderCompileError> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                let binding = self.lookup_var(name).ok_or_else(|| {
                    ShaderCompileError::TypeError {
                        message: format!("Undeclared identifier '{name}'"),
                        span,
                    }
                })?;
                if !binding.mutable {
                    let kind = if binding.is_varying {
                        "varying (read-only in this stage)"
                    } else {
                        "read-only variable/uniform/constant"
                    };
                    return Err(ShaderCompileError::TypeError {
                        message: format!("Cannot assign to {kind} '{name}'"),
                        span,
                    });
                }
                Ok(())
            }
            ExprKind::Member { object, field } => {
                self.verify_lvalue(object, span)?;
                if let Some(obj_ty) = &object.ty
                    && let Some(vec_len) = obj_ty.vector_len()
                {
                    validate_swizzle(field, vec_len, true, span)?;
                }
                Ok(())
            }
            ExprKind::Index { object, .. } => self.verify_lvalue(object, span),
            _ => Err(ShaderCompileError::TypeError {
                message: "Left-hand side of assignment is not assignable".into(),
                span,
            }),
        }
    }

    fn check_binary_op(
        &mut self,
        op: BinaryOp,
        lt: &Type,
        rt: &Type,
        span: Span,
    ) -> Result<Type, ShaderCompileError> {
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                if lt == rt
                    && (lt.is_float_scalar_or_vec()
                        || lt.is_integer_scalar_or_vec()
                        || lt.is_matrix())
                {
                    return Ok(lt.clone());
                }
                // Vector & matching scalar
                if lt.is_vector() && lt.scalar_type().as_ref() == Some(rt) {
                    return Ok(lt.clone());
                }
                if rt.is_vector() && rt.scalar_type().as_ref() == Some(lt) {
                    return Ok(rt.clone());
                }
                // Matrix & float scalar
                if lt.is_matrix() && rt == &Type::Float {
                    return Ok(lt.clone());
                }
                if rt.is_matrix() && lt == &Type::Float {
                    return Ok(rt.clone());
                }
                // Matrix * Vector and Vector * Matrix
                if op == BinaryOp::Mul {
                    match (lt, rt) {
                        (Type::Mat2, Type::Vec2) | (Type::Vec2, Type::Mat2) => {
                            return Ok(Type::Vec2);
                        }
                        (Type::Mat3, Type::Vec3) | (Type::Vec3, Type::Mat3) => {
                            return Ok(Type::Vec3);
                        }
                        (Type::Mat4, Type::Vec4) | (Type::Vec4, Type::Mat4) => {
                            return Ok(Type::Vec4);
                        }
                        _ => {}
                    }
                }
                Err(ShaderCompileError::TypeError {
                    message: format!(
                        "Incompatible operand types '{}' and '{}' for {:?}",
                        lt.to_gdshader_name(),
                        rt.to_gdshader_name(),
                        op
                    ),
                    span,
                })
            }
            BinaryOp::Rem => {
                if lt == rt && (lt.is_integer_scalar_or_vec() || lt.is_float_scalar_or_vec()) {
                    return Ok(lt.clone());
                }
                if lt.is_vector() && lt.scalar_type().as_ref() == Some(rt) {
                    return Ok(lt.clone());
                }
                Err(ShaderCompileError::TypeError {
                    message: format!(
                        "Incompatible operand types '{}' and '{}' for '%'",
                        lt.to_gdshader_name(),
                        rt.to_gdshader_name()
                    ),
                    span,
                })
            }
            BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
            | BinaryOp::Shr => {
                if lt == rt && lt.is_integer_scalar_or_vec() {
                    return Ok(lt.clone());
                }
                if lt.is_vector()
                    && lt.is_integer_scalar_or_vec()
                    && matches!(rt, Type::Int | Type::Uint)
                {
                    return Ok(lt.clone());
                }
                Err(ShaderCompileError::TypeError {
                    message: format!(
                        "Bitwise/shift operator requires integer types, got '{}' and '{}'",
                        lt.to_gdshader_name(),
                        rt.to_gdshader_name()
                    ),
                    span,
                })
            }
            BinaryOp::LogicalAnd | BinaryOp::LogicalOr => {
                if lt == &Type::Bool && rt == &Type::Bool {
                    Ok(Type::Bool)
                } else {
                    Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Logical operator requires 'bool' operands, got '{}' and '{}'",
                            lt.to_gdshader_name(),
                            rt.to_gdshader_name()
                        ),
                        span,
                    })
                }
            }
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
                if lt == rt && matches!(lt, Type::Float | Type::Int | Type::Uint) {
                    Ok(Type::Bool)
                } else {
                    Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Relational comparison requires matching scalar numeric types, got '{}' and '{}'",
                            lt.to_gdshader_name(),
                            rt.to_gdshader_name()
                        ),
                        span,
                    })
                }
            }
            BinaryOp::Eq | BinaryOp::Ne => {
                if lt == rt && lt != &Type::Void && !lt.is_sampler() {
                    Ok(Type::Bool)
                } else {
                    Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Equality comparison requires matching types, got '{}' and '{}'",
                            lt.to_gdshader_name(),
                            rt.to_gdshader_name()
                        ),
                        span,
                    })
                }
            }
        }
    }

    fn check_call(
        &mut self,
        callee: &str,
        args: &mut [Expr],
        span: Span,
    ) -> Result<Type, ShaderCompileError> {
        let mut arg_types = Vec::with_capacity(args.len());
        for arg in args.iter_mut() {
            arg_types.push(self.check_expr(arg)?);
        }

        // 1. Built-in type constructors (`vec3(...)`, `mat4(...)`, `float(...)`, etc.)
        if let Some(ctor_ty) = Type::from_builtin_keyword(callee) {
            return self.check_builtin_constructor(&ctor_ty, &arg_types, span);
        }

        // 2. Struct constructor
        if let Some(s) = self.structs.get(callee).cloned() {
            if arg_types.len() != s.fields.len() {
                return Err(ShaderCompileError::TypeError {
                    message: format!(
                        "Struct constructor '{}' expects {} arguments, got {}",
                        callee,
                        s.fields.len(),
                        arg_types.len()
                    ),
                    span,
                });
            }
            for (field, got) in s.fields.iter().zip(&arg_types) {
                if !types_assignable(&field.ty, got) {
                    return Err(ShaderCompileError::TypeError {
                        message: format!(
                            "Struct '{}' field '{}' expects '{}', got '{}'",
                            callee,
                            field.name,
                            field.ty.to_gdshader_name(),
                            got.to_gdshader_name()
                        ),
                        span,
                    });
                }
            }
            return Ok(Type::Struct(callee.to_string()));
        }

        // 3. User-defined functions
        if let Some(overloads) = self.functions.get(callee).cloned() {
            for sig in &overloads {
                if sig.params.len() == arg_types.len()
                    && sig
                        .params
                        .iter()
                        .zip(&arg_types)
                        .all(|((_, p_ty), a_ty)| types_assignable(p_ty, a_ty))
                {
                    for ((qual, _), arg_expr) in sig.params.iter().zip(args.iter()) {
                        if matches!(qual, ParamQualifier::Out | ParamQualifier::InOut) {
                            self.verify_lvalue(arg_expr, arg_expr.span)?;
                        }
                    }
                    return Ok(sig.return_ty.clone());
                }
            }
            return Err(ShaderCompileError::TypeError {
                message: format!(
                    "No matching overload for function '{}' with argument types ({})",
                    callee,
                    arg_types
                        .iter()
                        .map(Type::to_gdshader_name)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                span,
            });
        }

        // 4. Built-in GLSL / Godot functions
        self.check_builtin_function(callee, &arg_types, span)
    }

    fn check_builtin_constructor(
        &mut self,
        target: &Type,
        args: &[Type],
        span: Span,
    ) -> Result<Type, ShaderCompileError> {
        if args.is_empty() {
            return Err(ShaderCompileError::TypeError {
                message: format!(
                    "Constructor '{}' requires at least one argument",
                    target.to_gdshader_name()
                ),
                span,
            });
        }
        if target.is_scalar() {
            if args.len() != 1 || !args[0].is_scalar() {
                return Err(ShaderCompileError::TypeError {
                    message: format!(
                        "Scalar conversion '{}' expects 1 scalar argument",
                        target.to_gdshader_name()
                    ),
                    span,
                });
            }
            return Ok(target.clone());
        }
        if let Some(target_len) = target.vector_len() {
            if args.len() == 1 {
                if args[0].is_scalar() {
                    return Ok(target.clone());
                }
                if let Some(src_len) = args[0].vector_len()
                    && src_len >= target_len
                {
                    return Ok(target.clone());
                }
            }
            let mut total = 0usize;
            for a in args {
                let c = a.component_count().ok_or_else(|| {
                    ShaderCompileError::TypeError {
                        message: format!(
                            "Invalid argument '{}' in '{}' constructor",
                            a.to_gdshader_name(),
                            target.to_gdshader_name()
                        ),
                        span,
                    }
                })?;
                total += c;
            }
            if total != target_len {
                return Err(ShaderCompileError::TypeError {
                    message: format!(
                        "Constructor '{}' expects {} components, got {}",
                        target.to_gdshader_name(),
                        target_len,
                        total
                    ),
                    span,
                });
            }
            return Ok(target.clone());
        }
        if let Some(dim) = target.matrix_dim() {
            if args.len() == 1 {
                if args[0] == Type::Float || args[0] == Type::Int {
                    match dim {
                        2 => self.usage.uses_mat2_diag = true,
                        3 => self.usage.uses_mat3_diag = true,
                        4 => self.usage.uses_mat4_diag = true,
                        _ => {}
                    }
                    return Ok(target.clone());
                }
                if args[0].is_matrix() {
                    if target == &Type::Mat3 && args[0] == Type::Mat4 {
                        self.usage.uses_mat3_from_mat4 = true;
                    } else if target == &Type::Mat4 && args[0] == Type::Mat3 {
                        self.usage.uses_mat4_from_mat3 = true;
                    }
                    return Ok(target.clone());
                }
            }
            let expected_elems = dim * dim;
            let mut total = 0usize;
            for a in args {
                let c = a.component_count().ok_or_else(|| {
                    ShaderCompileError::TypeError {
                        message: format!(
                            "Invalid argument '{}' in '{}' constructor",
                            a.to_gdshader_name(),
                            target.to_gdshader_name()
                        ),
                        span,
                    }
                })?;
                total += c;
            }
            if total != expected_elems {
                return Err(ShaderCompileError::TypeError {
                    message: format!(
                        "Matrix constructor '{}' expects {} scalar components, got {}",
                        target.to_gdshader_name(),
                        expected_elems,
                        total
                    ),
                    span,
                });
            }
            return Ok(target.clone());
        }

        Err(ShaderCompileError::TypeError {
            message: format!("Cannot construct type '{}'", target.to_gdshader_name()),
            span,
        })
    }

    fn check_builtin_function(
        &mut self,
        name: &str,
        args: &[Type],
        span: Span,
    ) -> Result<Type, ShaderCompileError> {
        let err = |msg: String| ShaderCompileError::TypeError { message: msg, span };

        match name {
            // 1-arg float genType -> genType
            "radians" | "degrees" | "sin" | "cos" | "tan" | "asin" | "acos" | "sinh" | "cosh"
            | "tanh" | "asinh" | "acosh" | "atanh" | "exp" | "log" | "exp2" | "log2" | "sqrt"
            | "inversesqrt" | "floor" | "trunc" | "round" | "roundEven" | "ceil" | "fract"
            | "dFdx" | "dFdy" | "fwidth" | "normalize" => {
                if args.len() != 1 || !args[0].is_float_scalar_or_vec() {
                    return Err(err(format!(
                        "Built-in '{name}' expects 1 float or float-vector argument"
                    )));
                }
                Ok(args[0].clone())
            }
            "atan" => match args {
                [a] if a.is_float_scalar_or_vec() => Ok(a.clone()),
                [y, x] if y == x && y.is_float_scalar_or_vec() => Ok(y.clone()),
                _ => Err(err("Built-in 'atan' expects (genType) or (genType, genType)".into())),
            },
            "abs" | "sign" => {
                if args.len() != 1
                    || !(args[0].is_float_scalar_or_vec() || args[0].is_integer_scalar_or_vec())
                {
                    return Err(err(format!(
                        "Built-in '{name}' expects 1 numeric scalar or vector argument"
                    )));
                }
                Ok(args[0].clone())
            }
            "pow" => match args {
                [a, b] if a.is_float_scalar_or_vec() && (a == b || b == &Type::Float) => {
                    Ok(a.clone())
                }
                _ => Err(err("Built-in 'pow' expects (genType, genType|float)".into())),
            },
            "mod" => match args {
                [a, b] if a.is_float_scalar_or_vec() && (a == b || b == &Type::Float) => {
                    self.usage.uses_mod = true;
                    Ok(a.clone())
                }
                _ => Err(err("Built-in 'mod' expects (genType, genType|float)".into())),
            },
            "min" | "max" => match args {
                [a, b]
                    if (a.is_float_scalar_or_vec() || a.is_integer_scalar_or_vec())
                        && (a == b || a.scalar_type().as_ref() == Some(b)) =>
                {
                    Ok(a.clone())
                }
                _ => Err(err(format!(
                    "Built-in '{name}' expects matching numeric types or (vec, scalar)"
                ))),
            },
            "clamp" => match args {
                [x, lo, hi]
                    if (x.is_float_scalar_or_vec() || x.is_integer_scalar_or_vec())
                        && (lo == x || x.scalar_type().as_ref() == Some(lo))
                        && (hi == x || x.scalar_type().as_ref() == Some(hi)) =>
                {
                    Ok(x.clone())
                }
                _ => Err(err(
                    "Built-in 'clamp' expects (genType, genType|scalar, genType|scalar)".into(),
                )),
            },
            "mix" => match args {
                [a, b, t] if a == b && a.is_float_scalar_or_vec() && (t == a || t == &Type::Float) => {
                    Ok(a.clone())
                }
                [a, b, cond] if a == b && cond == &Type::Bool => Ok(a.clone()),
                [a, b, cond]
                    if a == b
                        && a.vector_len().is_some()
                        && cond.scalar_type() == Some(Type::Bool)
                        && cond.vector_len() == a.vector_len() =>
                {
                    Ok(a.clone())
                }
                _ => Err(err(
                    "Built-in 'mix' expects (genType, genType, genType|float|bool)".into(),
                )),
            },
            "step" => match args {
                [edge, x]
                    if x.is_float_scalar_or_vec() && (edge == x || edge == &Type::Float) =>
                {
                    Ok(x.clone())
                }
                _ => Err(err("Built-in 'step' expects (genType|float, genType)".into())),
            },
            "smoothstep" => match args {
                [e0, e1, x]
                    if x.is_float_scalar_or_vec()
                        && (e0 == x || e0 == &Type::Float)
                        && (e1 == x || e1 == &Type::Float) =>
                {
                    Ok(x.clone())
                }
                _ => Err(err(
                    "Built-in 'smoothstep' expects (genType|float, genType|float, genType)".into(),
                )),
            },
            "fma" => match args {
                [a, b, c] if a == b && b == c && a.is_float_scalar_or_vec() => Ok(a.clone()),
                _ => Err(err("Built-in 'fma' expects (genType, genType, genType)".into())),
            },
            "length" => match args {
                [a] if a.is_float_scalar_or_vec() => Ok(Type::Float),
                _ => Err(err("Built-in 'length' expects 1 float/vector argument".into())),
            },
            "distance" | "dot" => match args {
                [a, b] if a == b && a.is_float_scalar_or_vec() => Ok(Type::Float),
                _ => Err(err(format!(
                    "Built-in '{name}' expects 2 matching float/vector arguments"
                ))),
            },
            "cross" => match args {
                [Type::Vec3, Type::Vec3] => Ok(Type::Vec3),
                _ => Err(err("Built-in 'cross' expects (vec3, vec3)".into())),
            },
            "reflect" => match args {
                [i, n] if i == n && i.is_float_scalar_or_vec() => Ok(i.clone()),
                _ => Err(err("Built-in 'reflect' expects (genType, genType)".into())),
            },
            "refract" => match args {
                [i, n, Type::Float] if i == n && i.is_float_scalar_or_vec() => Ok(i.clone()),
                _ => Err(err(
                    "Built-in 'refract' expects (genType, genType, float)".into(),
                )),
            },
            "faceforward" => match args {
                [n, i, nref] if n == i && i == nref && n.is_float_scalar_or_vec() => Ok(n.clone()),
                _ => Err(err(
                    "Built-in 'faceforward' expects (genType, genType, genType)".into(),
                )),
            },
            "transpose" => match args {
                [m] if m.is_matrix() => Ok(m.clone()),
                _ => Err(err("Built-in 'transpose' expects a matrix argument".into())),
            },
            "determinant" => match args {
                [m] if m.is_matrix() => Ok(Type::Float),
                _ => Err(err("Built-in 'determinant' expects a matrix argument".into())),
            },
            "inverse" => match args {
                [Type::Mat2] => {
                    self.usage.uses_inverse_mat2 = true;
                    Ok(Type::Mat2)
                }
                [Type::Mat3] => {
                    self.usage.uses_inverse_mat3 = true;
                    Ok(Type::Mat3)
                }
                [Type::Mat4] => {
                    self.usage.uses_inverse_mat4 = true;
                    Ok(Type::Mat4)
                }
                _ => Err(err("Built-in 'inverse' expects mat2, mat3, or mat4".into())),
            },
            "matrixCompMult" => match args {
                [a, b] if a == b && a.is_matrix() => {
                    self.usage.uses_matrix_comp_mult = true;
                    Ok(a.clone())
                }
                _ => Err(err(
                    "Built-in 'matrixCompMult' expects two matching matrices".into(),
                )),
            },
            "outerProduct" => match args {
                [Type::Vec2, Type::Vec2] => {
                    self.usage.uses_outer_product = true;
                    Ok(Type::Mat2)
                }
                [Type::Vec3, Type::Vec3] => {
                    self.usage.uses_outer_product = true;
                    Ok(Type::Mat3)
                }
                [Type::Vec4, Type::Vec4] => {
                    self.usage.uses_outer_product = true;
                    Ok(Type::Mat4)
                }
                _ => Err(err(
                    "Built-in 'outerProduct' expects (vec2,vec2), (vec3,vec3), or (vec4,vec4)"
                        .into(),
                )),
            },
            "lessThan" | "lessThanEqual" | "greaterThan" | "greaterThanEqual" | "equal"
            | "notEqual" => match args {
                [a, b] if a == b && a.vector_len().is_some() => {
                    Ok(Type::make_vector(&Type::Bool, a.vector_len().unwrap()).unwrap())
                }
                _ => Err(err(format!(
                    "Built-in '{name}' expects two matching vector arguments"
                ))),
            },
            "any" | "all" => match args {
                [Type::Bvec2 | Type::Bvec3 | Type::Bvec4] => Ok(Type::Bool),
                _ => Err(err(format!("Built-in '{name}' expects a boolean vector"))),
            },
            "not" => match args {
                [b @ (Type::Bvec2 | Type::Bvec3 | Type::Bvec4)] => Ok(b.clone()),
                _ => Err(err("Built-in 'not' expects a boolean vector".into())),
            },
            "isnan" | "isinf" => match args {
                [Type::Float] => Ok(Type::Bool),
                [v] if v.is_float_scalar_or_vec() => {
                    Ok(Type::make_vector(&Type::Bool, v.vector_len().unwrap()).unwrap())
                }
                _ => Err(err(format!(
                    "Built-in '{name}' expects float or float vector"
                ))),
            },
            "floatBitsToInt" => match args {
                [Type::Float] => Ok(Type::Int),
                [v] if v.is_float_scalar_or_vec() => {
                    Ok(Type::make_vector(&Type::Int, v.vector_len().unwrap()).unwrap())
                }
                _ => Err(err("Built-in 'floatBitsToInt' expects float/vec".into())),
            },
            "floatBitsToUint" => match args {
                [Type::Float] => Ok(Type::Uint),
                [v] if v.is_float_scalar_or_vec() => {
                    Ok(Type::make_vector(&Type::Uint, v.vector_len().unwrap()).unwrap())
                }
                _ => Err(err("Built-in 'floatBitsToUint' expects float/vec".into())),
            },
            "intBitsToFloat" => match args {
                [Type::Int] => Ok(Type::Float),
                [v] if matches!(v, Type::Ivec2 | Type::Ivec3 | Type::Ivec4) => {
                    Ok(Type::make_vector(&Type::Float, v.vector_len().unwrap()).unwrap())
                }
                _ => Err(err("Built-in 'intBitsToFloat' expects int/ivec".into())),
            },
            "uintBitsToFloat" => match args {
                [Type::Uint] => Ok(Type::Float),
                [v] if matches!(v, Type::Uvec2 | Type::Uvec3 | Type::Uvec4) => {
                    Ok(Type::make_vector(&Type::Float, v.vector_len().unwrap()).unwrap())
                }
                _ => Err(err("Built-in 'uintBitsToFloat' expects uint/uvec".into())),
            },
            "packHalf2x16" | "packUnorm2x16" | "packSnorm2x16" => match args {
                [Type::Vec2] => Ok(Type::Uint),
                _ => Err(err(format!("Built-in '{name}' expects vec2"))),
            },
            "unpackHalf2x16" | "unpackUnorm2x16" | "unpackSnorm2x16" => match args {
                [Type::Uint] => Ok(Type::Vec2),
                _ => Err(err(format!("Built-in '{name}' expects uint"))),
            },
            "packUnorm4x8" | "packSnorm4x8" => match args {
                [Type::Vec4] => Ok(Type::Uint),
                _ => Err(err(format!("Built-in '{name}' expects vec4"))),
            },
            "unpackUnorm4x8" | "unpackSnorm4x8" => match args {
                [Type::Uint] => Ok(Type::Vec4),
                _ => Err(err(format!("Built-in '{name}' expects uint"))),
            },
            "bitCount" | "bitfieldReverse" | "findLSB" | "findMSB" => match args {
                [v] if v.is_integer_scalar_or_vec() => Ok(v.clone()),
                _ => Err(err(format!("Built-in '{name}' expects integer type"))),
            },
            "bitfieldExtract" => match args {
                [v, Type::Int, Type::Int] if v.is_integer_scalar_or_vec() => Ok(v.clone()),
                _ => Err(err(
                    "Built-in 'bitfieldExtract' expects (genIType|genUType, int, int)".into(),
                )),
            },
            "bitfieldInsert" => match args {
                [base, insert, Type::Int, Type::Int]
                    if base == insert && base.is_integer_scalar_or_vec() =>
                {
                    Ok(base.clone())
                }
                _ => Err(err(
                    "Built-in 'bitfieldInsert' expects (genType, genType, int, int)".into(),
                )),
            },
            // Texture sampling
            "texture" => match args {
                [Type::Sampler2D, Type::Vec2] | [Type::Sampler2D, Type::Vec2, Type::Float] => {
                    Ok(Type::Vec4)
                }
                [Type::Sampler2DArray | Type::SamplerCube | Type::Sampler3D, Type::Vec3]
                | [Type::Sampler2DArray | Type::SamplerCube | Type::Sampler3D, Type::Vec3, Type::Float] => {
                    Ok(Type::Vec4)
                }
                _ => Err(err(
                    "Built-in 'texture' expects (sampler2D, vec2[, bias]) or (sampler2DArray|samplerCube|sampler3D, vec3[, bias])".into(),
                )),
            },
            "textureLod" => match args {
                [Type::Sampler2D, Type::Vec2, Type::Float] => Ok(Type::Vec4),
                [Type::Sampler2DArray | Type::SamplerCube | Type::Sampler3D, Type::Vec3, Type::Float] => {
                    Ok(Type::Vec4)
                }
                _ => Err(err(
                    "Built-in 'textureLod' expects (sampler, coord, float lod)".into(),
                )),
            },
            "textureGrad" => match args {
                [Type::Sampler2D, Type::Vec2, Type::Vec2, Type::Vec2] => Ok(Type::Vec4),
                [Type::Sampler3D | Type::SamplerCube, Type::Vec3, Type::Vec3, Type::Vec3] => {
                    Ok(Type::Vec4)
                }
                [Type::Sampler2DArray, Type::Vec3, Type::Vec2, Type::Vec2] => Ok(Type::Vec4),
                _ => Err(err(
                    "Built-in 'textureGrad' expects (sampler, coord, dPdx, dPdy)".into(),
                )),
            },
            "textureProj" => match args {
                [Type::Sampler2D, Type::Vec3 | Type::Vec4]
                | [Type::Sampler2D, Type::Vec3 | Type::Vec4, Type::Float] => Ok(Type::Vec4),
                [Type::Sampler3D, Type::Vec4] | [Type::Sampler3D, Type::Vec4, Type::Float] => {
                    Ok(Type::Vec4)
                }
                _ => Err(err("Built-in 'textureProj' expects (sampler, proj_coord)".into())),
            },
            "texelFetch" => match args {
                [Type::Sampler2D, Type::Ivec2, Type::Int] => Ok(Type::Vec4),
                [Type::Sampler2DArray | Type::Sampler3D, Type::Ivec3, Type::Int] => Ok(Type::Vec4),
                _ => Err(err(
                    "Built-in 'texelFetch' expects (sampler, ivec_coord, int lod)".into(),
                )),
            },
            "textureSize" => match args {
                [Type::Sampler2D | Type::SamplerCube, Type::Int] => Ok(Type::Ivec2),
                [Type::Sampler2DArray | Type::Sampler3D, Type::Int] => Ok(Type::Ivec3),
                _ => Err(err(
                    "Built-in 'textureSize' expects (sampler, int lod)".into(),
                )),
            },
            "emit_subparticle" => {
                if self.shader_type != ShaderType::Particles {
                    return Err(err(
                        "'emit_subparticle' is only available in 'particles' shaders".into(),
                    ));
                }
                match args {
                    [Type::Mat4, Type::Vec3, Type::Vec4, Type::Vec4, Type::Uint] => {
                        self.usage.uses_emit_subparticle = true;
                        Ok(Type::Bool)
                    }
                    _ => Err(err(
                        "'emit_subparticle' expects (mat4, vec3, vec4, vec4, uint)".into(),
                    )),
                }
            }
            _ => Err(err(format!("Unknown function '{name}'"))),
        }
    }
}

fn root_ident(expr: &Expr) -> Option<&str> {
    match &expr.kind {
        ExprKind::Ident(name) => Some(name.as_str()),
        ExprKind::Member { object, .. } | ExprKind::Index { object, .. } => root_ident(object),
        _ => None,
    }
}

fn types_assignable(target: &Type, value: &Type) -> bool {
    target == value
}

fn validate_swizzle(
    field: &str,
    vec_len: usize,
    for_write: bool,
    span: Span,
) -> Result<(), ShaderCompileError> {
    if field.is_empty() || field.len() > 4 {
        return Err(ShaderCompileError::TypeError {
            message: format!("Invalid vector swizzle '.{field}'"),
            span,
        });
    }
    let mut set_id: Option<u8> = None;
    let mut seen_mask = 0u8;
    for ch in field.chars() {
        let (this_set, idx) = match ch {
            'x' => (0, 0),
            'y' => (0, 1),
            'z' => (0, 2),
            'w' => (0, 3),
            'r' => (1, 0),
            'g' => (1, 1),
            'b' => (1, 2),
            'a' => (1, 3),
            's' => (2, 0),
            't' => (2, 1),
            'p' => (2, 2),
            'q' => (2, 3),
            _ => {
                return Err(ShaderCompileError::TypeError {
                    message: format!("Invalid component '{ch}' in swizzle '.{field}'"),
                    span,
                });
            }
        };
        if let Some(prev) = set_id {
            if prev != this_set {
                return Err(ShaderCompileError::TypeError {
                    message: format!("Mixed swizzle coordinate sets in '.{field}'"),
                    span,
                });
            }
        } else {
            set_id = Some(this_set);
        }
        if idx >= vec_len {
            return Err(ShaderCompileError::TypeError {
                message: format!(
                    "Swizzle component '{ch}' out of range for {vec_len}-component vector"
                ),
                span,
            });
        }
        if for_write {
            let bit = 1u8 << idx;
            if seen_mask & bit != 0 {
                return Err(ShaderCompileError::TypeError {
                    message: format!("Duplicate component '{ch}' in write swizzle '.{field}'"),
                    span,
                });
            }
            seen_mask |= bit;
        }
    }
    Ok(())
}
