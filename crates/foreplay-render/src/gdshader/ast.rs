//! Clean-room Godot 4 ShaderLanguage AST, Type System, and Pipeline State Descriptors.
//!
//! Mirrors `ShaderLanguage` (`servers/rendering/shader_language.h`,
//! `servers/rendering/shader_language.cpp`) with a strictly typed, panic-free Rust AST
//! designed for safe lowering to WebGPU WGSL.

use std::fmt;

/// Source span within preprocessed `.gdshader` text (1-based line & column).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Span {
    pub line: u32,
    pub column: u32,
    pub offset: usize,
    pub len: usize,
}

impl Span {
    #[must_use]
    pub const fn new(line: u32, column: u32, offset: usize, len: usize) -> Self {
        Self {
            line,
            column,
            offset,
            len,
        }
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.column)
    }
}

/// All five Godot 4 shader domains.
///
/// Mirrors `Shader::Mode` (`servers/rendering/rendering_server.h`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShaderType {
    Spatial,
    CanvasItem,
    Particles,
    Sky,
    Fog,
}

impl ShaderType {
    /// Parse a Godot `shader_type` identifier.
    #[must_use]
    pub fn from_keyword(s: &str) -> Option<Self> {
        match s {
            "spatial" => Some(Self::Spatial),
            "canvas_item" => Some(Self::CanvasItem),
            "particles" => Some(Self::Particles),
            "sky" => Some(Self::Sky),
            "fog" => Some(Self::Fog),
            _ => None,
        }
    }

    /// Canonical Godot keyword for this shader type.
    #[must_use]
    pub const fn as_keyword(self) -> &'static str {
        match self {
            Self::Spatial => "spatial",
            Self::CanvasItem => "canvas_item",
            Self::Particles => "particles",
            Self::Sky => "sky",
            Self::Fog => "fog",
        }
    }
}

impl fmt::Display for ShaderType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_keyword())
    }
}

/// Texture sampling filter hint (`filter_*`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum SamplerFilter {
    #[default]
    Default,
    Nearest,
    Linear,
    NearestMipmap,
    LinearMipmap,
    NearestMipmapAnisotropic,
    LinearMipmapAnisotropic,
}

/// Texture coordinate wrap hint (`repeat_*`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum SamplerRepeat {
    #[default]
    Default,
    Enable,
    Disable,
}

/// Supported uniform data types in `.gdshader`.
///
/// Mirrors `ShaderLanguage::DataType` (`servers/rendering/shader_language.h`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum UniformType {
    Float,
    Int,
    Uint,
    Bool,
    Vec2,
    Vec3,
    Vec4,
    Ivec2,
    Ivec3,
    Ivec4,
    Uvec2,
    Uvec3,
    Uvec4,
    Bvec2,
    Bvec3,
    Bvec4,
    Mat2,
    Mat3,
    Mat4,
    Sampler2D,
    Sampler2DArray,
    SamplerCube,
    Sampler3D,
    Array(Box<UniformType>, usize),
}

impl UniformType {
    /// Returns true if this uniform represents a sampled texture resource rather than UBO data.
    #[must_use]
    pub const fn is_sampler(&self) -> bool {
        matches!(
            self,
            Self::Sampler2D | Self::Sampler2DArray | Self::SamplerCube | Self::Sampler3D
        )
    }

    /// Convert from internal semantic `Type` if representable as a uniform.
    #[must_use]
    pub fn from_type(ty: &Type) -> Option<Self> {
        match ty {
            Type::Float => Some(Self::Float),
            Type::Int => Some(Self::Int),
            Type::Uint => Some(Self::Uint),
            Type::Bool => Some(Self::Bool),
            Type::Vec2 => Some(Self::Vec2),
            Type::Vec3 => Some(Self::Vec3),
            Type::Vec4 => Some(Self::Vec4),
            Type::Ivec2 => Some(Self::Ivec2),
            Type::Ivec3 => Some(Self::Ivec3),
            Type::Ivec4 => Some(Self::Ivec4),
            Type::Uvec2 => Some(Self::Uvec2),
            Type::Uvec3 => Some(Self::Uvec3),
            Type::Uvec4 => Some(Self::Uvec4),
            Type::Bvec2 => Some(Self::Bvec2),
            Type::Bvec3 => Some(Self::Bvec3),
            Type::Bvec4 => Some(Self::Bvec4),
            Type::Mat2 => Some(Self::Mat2),
            Type::Mat3 => Some(Self::Mat3),
            Type::Mat4 => Some(Self::Mat4),
            Type::Sampler2D => Some(Self::Sampler2D),
            Type::Sampler2DArray => Some(Self::Sampler2DArray),
            Type::SamplerCube => Some(Self::SamplerCube),
            Type::Sampler3D => Some(Self::Sampler3D),
            Type::Array(inner, len) => Some(Self::Array(Box::new(Self::from_type(inner)?), *len)),
            Type::Void | Type::Struct(_) => None,
        }
    }

    /// Convert to internal semantic `Type`.
    #[must_use]
    pub fn to_type(&self) -> Type {
        match self {
            Self::Float => Type::Float,
            Self::Int => Type::Int,
            Self::Uint => Type::Uint,
            Self::Bool => Type::Bool,
            Self::Vec2 => Type::Vec2,
            Self::Vec3 => Type::Vec3,
            Self::Vec4 => Type::Vec4,
            Self::Ivec2 => Type::Ivec2,
            Self::Ivec3 => Type::Ivec3,
            Self::Ivec4 => Type::Ivec4,
            Self::Uvec2 => Type::Uvec2,
            Self::Uvec3 => Type::Uvec3,
            Self::Uvec4 => Type::Uvec4,
            Self::Bvec2 => Type::Bvec2,
            Self::Bvec3 => Type::Bvec3,
            Self::Bvec4 => Type::Bvec4,
            Self::Mat2 => Type::Mat2,
            Self::Mat3 => Type::Mat3,
            Self::Mat4 => Type::Mat4,
            Self::Sampler2D => Type::Sampler2D,
            Self::Sampler2DArray => Type::Sampler2DArray,
            Self::SamplerCube => Type::SamplerCube,
            Self::Sampler3D => Type::Sampler3D,
            Self::Array(inner, len) => Type::Array(Box::new(inner.to_type()), *len),
        }
    }

    /// Godot GLSL keyword representation of this uniform type.
    #[must_use]
    pub fn to_gdshader_type(&self) -> String {
        self.to_type().to_gdshader_name()
    }
}

/// Metadata hints attached to uniforms.
///
/// Mirrors `ShaderLanguage::ShaderNode::Uniform::Hint` (`servers/rendering/shader_language.h`).
#[derive(Clone, PartialEq, Debug)]
pub enum UniformHint {
    None,
    Range {
        min: f32,
        max: f32,
        step: Option<f32>,
    },
    SourceColor,
    DefaultWhite,
    DefaultBlack,
    DefaultTransparent,
    Normal,
    RoughnessR,
    RoughnessG,
    RoughnessB,
    RoughnessA,
    RoughnessNormal,
    RoughnessGray,
    Anisotropy,
    ScreenTexture,
    DepthTexture,
    NormalRoughnessTexture,
    Filter(SamplerFilter),
    Repeat(SamplerRepeat),
    InstanceIndex(u32),
    Multiple(Vec<UniformHint>),
}

/// Structured collection of all hints attached to a uniform declaration.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct UniformHints {
    pub raw_hints: Vec<UniformHint>,
    pub source_color: bool,
    pub range: Option<(f32, f32, Option<f32>)>,
    pub screen_texture: bool,
    pub depth_texture: bool,
    pub normal_roughness_texture: bool,
    pub default_white: bool,
    pub default_black: bool,
    pub default_transparent: bool,
    pub hint_normal: bool,
    pub filter: SamplerFilter,
    pub repeat: SamplerRepeat,
    pub instance_index: Option<u32>,
}

impl UniformHints {
    /// Merge a parsed hint into this structured hint bundle.
    pub fn push(&mut self, hint: UniformHint) {
        match &hint {
            UniformHint::None => return,
            UniformHint::Range { min, max, step } => {
                self.range = Some((*min, *max, *step));
            }
            UniformHint::SourceColor => self.source_color = true,
            UniformHint::DefaultWhite => self.default_white = true,
            UniformHint::DefaultBlack => self.default_black = true,
            UniformHint::DefaultTransparent => self.default_transparent = true,
            UniformHint::Normal => self.hint_normal = true,
            UniformHint::ScreenTexture => self.screen_texture = true,
            UniformHint::DepthTexture => self.depth_texture = true,
            UniformHint::NormalRoughnessTexture => self.normal_roughness_texture = true,
            UniformHint::Filter(f) => self.filter = *f,
            UniformHint::Repeat(r) => self.repeat = *r,
            UniformHint::InstanceIndex(idx) => self.instance_index = Some(*idx),
            UniformHint::Multiple(items) => {
                for item in items.clone() {
                    self.push(item);
                }
                return;
            }
            UniformHint::RoughnessR
            | UniformHint::RoughnessG
            | UniformHint::RoughnessB
            | UniformHint::RoughnessA
            | UniformHint::RoughnessNormal
            | UniformHint::RoughnessGray
            | UniformHint::Anisotropy => {}
        }
        self.raw_hints.push(hint);
    }

    /// Returns a backward-compatible single `UniformHint` summary.
    #[must_use]
    pub fn primary_hint(&self) -> UniformHint {
        match self.raw_hints.as_slice() {
            [] => UniformHint::None,
            [single] => single.clone(),
            many => UniformHint::Multiple(many.to_vec()),
        }
    }
}

/// Backward-compatible parsed uniform definition from a `.gdshader`.
#[derive(Clone, PartialEq, Debug)]
pub struct ShaderUniform {
    pub name: String,
    pub uniform_type: UniformType,
    pub hint: UniformHint,
    pub default_value: Option<String>,
}

/// Scope modifier on a `uniform` declaration (`uniform`, `global uniform`, `instance uniform`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum UniformScope {
    #[default]
    Material,
    Global,
    Instance,
}

/// Cull mode parsed from `render_mode`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum CullMode {
    #[default]
    Back,
    Front,
    Disabled,
}

/// Blend mode parsed from `render_mode`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum BlendMode {
    #[default]
    Mix,
    Add,
    Sub,
    Mul,
    PremulAlpha,
}

/// Depth-buffer write policy parsed from `render_mode`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum DepthDrawMode {
    #[default]
    Opaque,
    Always,
    Never,
}

/// Diffuse BRDF selection parsed from `render_mode`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum DiffuseMode {
    #[default]
    Burley,
    Lambert,
    LambertWrap,
    Toon,
}

/// Specular BRDF selection parsed from `render_mode`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum SpecularMode {
    #[default]
    SchlickGgx,
    Toon,
    Disabled,
}

/// Typed pipeline-state descriptor compiled from `render_mode` declarations.
///
/// Mirrors Godot's `ShaderCompiler::GeneratedCode` mode flags while translating cleanly
/// to WebGPU (`wgpu`) render-pipeline state descriptors.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct RenderPipelineState {
    pub unshaded: bool,
    pub cull_mode: CullMode,
    pub blend_mode: BlendMode,
    pub depth_draw: DepthDrawMode,
    pub depth_test_disabled: bool,
    pub depth_prepass_alpha: bool,
    pub world_vertex_coords: bool,
    pub vertex_lighting: bool,
    pub skip_vertex_transform: bool,
    pub diffuse_mode: DiffuseMode,
    pub specular_mode: SpecularMode,
    pub specular_occlusion_disabled: bool,
    pub wireframe: bool,
    // CanvasItem modes
    pub light_only: bool,
    // Particles modes
    pub keep_data: bool,
    pub disable_force: bool,
    pub disable_velocity: bool,
    pub collision_use_scale: bool,
    // Sky modes
    pub use_half_res_pass: bool,
    pub use_quarter_res_pass: bool,
    pub disable_fog: bool,
    /// Raw parsed mode identifiers in declaration order.
    pub raw_modes: Vec<String>,
}

impl RenderPipelineState {
    /// Apply a single Godot `render_mode` token, validating it against the shader domain.
    pub fn apply_mode(
        &mut self,
        shader_type: ShaderType,
        mode: &str,
        span: Span,
    ) -> Result<(), ShaderCompileError> {
        let valid = match shader_type {
            ShaderType::Spatial => match mode {
                "unshaded" => {
                    self.unshaded = true;
                    true
                }
                "cull_back" => {
                    self.cull_mode = CullMode::Back;
                    true
                }
                "cull_front" => {
                    self.cull_mode = CullMode::Front;
                    true
                }
                "cull_disabled" => {
                    self.cull_mode = CullMode::Disabled;
                    true
                }
                "blend_mix" => {
                    self.blend_mode = BlendMode::Mix;
                    true
                }
                "blend_add" => {
                    self.blend_mode = BlendMode::Add;
                    true
                }
                "blend_sub" => {
                    self.blend_mode = BlendMode::Sub;
                    true
                }
                "blend_mul" => {
                    self.blend_mode = BlendMode::Mul;
                    true
                }
                "blend_premul_alpha" => {
                    self.blend_mode = BlendMode::PremulAlpha;
                    true
                }
                "depth_draw_opaque" => {
                    self.depth_draw = DepthDrawMode::Opaque;
                    true
                }
                "depth_draw_always" => {
                    self.depth_draw = DepthDrawMode::Always;
                    true
                }
                "depth_draw_never" => {
                    self.depth_draw = DepthDrawMode::Never;
                    true
                }
                "depth_test_disabled" => {
                    self.depth_test_disabled = true;
                    true
                }
                "depth_prepass_alpha" => {
                    self.depth_prepass_alpha = true;
                    true
                }
                "world_vertex_coords" => {
                    self.world_vertex_coords = true;
                    true
                }
                "vertex_lighting" => {
                    self.vertex_lighting = true;
                    true
                }
                "skip_vertex_transform" => {
                    self.skip_vertex_transform = true;
                    true
                }
                "diffuse_burley" => {
                    self.diffuse_mode = DiffuseMode::Burley;
                    true
                }
                "diffuse_lambert" => {
                    self.diffuse_mode = DiffuseMode::Lambert;
                    true
                }
                "diffuse_lambert_wrap" => {
                    self.diffuse_mode = DiffuseMode::LambertWrap;
                    true
                }
                "diffuse_toon" => {
                    self.diffuse_mode = DiffuseMode::Toon;
                    true
                }
                "specular_schlick_ggx" => {
                    self.specular_mode = SpecularMode::SchlickGgx;
                    true
                }
                "specular_toon" => {
                    self.specular_mode = SpecularMode::Toon;
                    true
                }
                "specular_disabled" => {
                    self.specular_mode = SpecularMode::Disabled;
                    true
                }
                "specular_occlusion_disabled" => {
                    self.specular_occlusion_disabled = true;
                    true
                }
                "wireframe" => {
                    self.wireframe = true;
                    true
                }
                "ambient_light_disabled"
                | "fog_disabled"
                | "shadows_disabled"
                | "ensure_correct_normals"
                | "alpha_to_coverage"
                | "alpha_to_coverage_and_one"
                | "particle_trails"
                | "sss_mode_skin" => true,
                _ => false,
            },
            ShaderType::CanvasItem => match mode {
                "unshaded" => {
                    self.unshaded = true;
                    true
                }
                "light_only" => {
                    self.light_only = true;
                    true
                }
                "blend_mix" => {
                    self.blend_mode = BlendMode::Mix;
                    true
                }
                "blend_add" => {
                    self.blend_mode = BlendMode::Add;
                    true
                }
                "blend_sub" => {
                    self.blend_mode = BlendMode::Sub;
                    true
                }
                "blend_mul" => {
                    self.blend_mode = BlendMode::Mul;
                    true
                }
                "blend_premul_alpha" => {
                    self.blend_mode = BlendMode::PremulAlpha;
                    true
                }
                "skip_vertex_transform" => {
                    self.skip_vertex_transform = true;
                    true
                }
                "world_vertex_coords" => {
                    self.world_vertex_coords = true;
                    true
                }
                "blend_disabled" => true,
                _ => false,
            },
            ShaderType::Particles => match mode {
                "keep_data" => {
                    self.keep_data = true;
                    true
                }
                "disable_force" => {
                    self.disable_force = true;
                    true
                }
                "disable_velocity" => {
                    self.disable_velocity = true;
                    true
                }
                "collision_use_scale" => {
                    self.collision_use_scale = true;
                    true
                }
                _ => false,
            },
            ShaderType::Sky => match mode {
                "use_half_res_pass" => {
                    self.use_half_res_pass = true;
                    true
                }
                "use_quarter_res_pass" => {
                    self.use_quarter_res_pass = true;
                    true
                }
                "disable_fog" => {
                    self.disable_fog = true;
                    true
                }
                "use_debanding" => true,
                _ => false,
            },
            ShaderType::Fog => false,
        };

        if !valid {
            return Err(ShaderCompileError::InvalidRenderMode {
                mode: mode.to_string(),
                shader_type,
                span,
            });
        }
        if !self.raw_modes.iter().any(|m| m == mode) {
            self.raw_modes.push(mode.to_string());
        }
        Ok(())
    }

    /// Translate cull mode directly to WebGPU `wgpu::Face`.
    #[must_use]
    pub const fn wgpu_cull_mode(&self) -> Option<wgpu::Face> {
        match self.cull_mode {
            CullMode::Back => Some(wgpu::Face::Back),
            CullMode::Front => Some(wgpu::Face::Front),
            CullMode::Disabled => None,
        }
    }

    /// Translate blend mode directly to WebGPU `wgpu::BlendState`.
    #[must_use]
    pub const fn wgpu_blend_state(&self) -> wgpu::BlendState {
        match self.blend_mode {
            BlendMode::Mix => wgpu::BlendState::ALPHA_BLENDING,
            BlendMode::Add => wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            },
            BlendMode::Sub => wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::ReverseSubtract,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::ReverseSubtract,
                },
            },
            BlendMode::Mul => wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Dst,
                    dst_factor: wgpu::BlendFactor::Zero,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            },
            BlendMode::PremulAlpha => wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        }
    }

    /// Whether depth writes are enabled in the WebGPU depth-stencil state.
    #[must_use]
    pub const fn wgpu_depth_write_enabled(&self) -> bool {
        match self.depth_draw {
            DepthDrawMode::Always => true,
            DepthDrawMode::Never => false,
            DepthDrawMode::Opaque => matches!(self.blend_mode, BlendMode::Mix),
        }
    }

    /// Depth comparison function for WebGPU.
    #[must_use]
    pub const fn wgpu_depth_compare(&self) -> wgpu::CompareFunction {
        if self.depth_test_disabled {
            wgpu::CompareFunction::Always
        } else {
            wgpu::CompareFunction::LessEqual
        }
    }
}

/// Semantic type system for Godot 4 `.gdshader`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Type {
    Void,
    Bool,
    Int,
    Uint,
    Float,
    Vec2,
    Vec3,
    Vec4,
    Ivec2,
    Ivec3,
    Ivec4,
    Uvec2,
    Uvec3,
    Uvec4,
    Bvec2,
    Bvec3,
    Bvec4,
    Mat2,
    Mat3,
    Mat4,
    Sampler2D,
    Sampler2DArray,
    SamplerCube,
    Sampler3D,
    Struct(String),
    Array(Box<Type>, usize),
}

impl Type {
    /// Parse a built-in Godot type keyword.
    #[must_use]
    pub fn from_builtin_keyword(name: &str) -> Option<Self> {
        match name {
            "void" => Some(Self::Void),
            "bool" => Some(Self::Bool),
            "int" => Some(Self::Int),
            "uint" => Some(Self::Uint),
            "float" => Some(Self::Float),
            "vec2" => Some(Self::Vec2),
            "vec3" => Some(Self::Vec3),
            "vec4" => Some(Self::Vec4),
            "ivec2" => Some(Self::Ivec2),
            "ivec3" => Some(Self::Ivec3),
            "ivec4" => Some(Self::Ivec4),
            "uvec2" => Some(Self::Uvec2),
            "uvec3" => Some(Self::Uvec3),
            "uvec4" => Some(Self::Uvec4),
            "bvec2" => Some(Self::Bvec2),
            "bvec3" => Some(Self::Bvec3),
            "bvec4" => Some(Self::Bvec4),
            "mat2" => Some(Self::Mat2),
            "mat3" => Some(Self::Mat3),
            "mat4" => Some(Self::Mat4),
            "sampler2D" | "isampler2D" | "usampler2D" | "samplerExternalOES" => {
                Some(Self::Sampler2D)
            }
            "sampler2DArray" | "isampler2DArray" | "usampler2DArray" => Some(Self::Sampler2DArray),
            "samplerCube" | "samplerCubeArray" => Some(Self::SamplerCube),
            "sampler3D" | "isampler3D" | "usampler3D" => Some(Self::Sampler3D),
            _ => None,
        }
    }

    #[must_use]
    pub fn to_gdshader_name(&self) -> String {
        match self {
            Self::Void => "void".into(),
            Self::Bool => "bool".into(),
            Self::Int => "int".into(),
            Self::Uint => "uint".into(),
            Self::Float => "float".into(),
            Self::Vec2 => "vec2".into(),
            Self::Vec3 => "vec3".into(),
            Self::Vec4 => "vec4".into(),
            Self::Ivec2 => "ivec2".into(),
            Self::Ivec3 => "ivec3".into(),
            Self::Ivec4 => "ivec4".into(),
            Self::Uvec2 => "uvec2".into(),
            Self::Uvec3 => "uvec3".into(),
            Self::Uvec4 => "uvec4".into(),
            Self::Bvec2 => "bvec2".into(),
            Self::Bvec3 => "bvec3".into(),
            Self::Bvec4 => "bvec4".into(),
            Self::Mat2 => "mat2".into(),
            Self::Mat3 => "mat3".into(),
            Self::Mat4 => "mat4".into(),
            Self::Sampler2D => "sampler2D".into(),
            Self::Sampler2DArray => "sampler2DArray".into(),
            Self::SamplerCube => "samplerCube".into(),
            Self::Sampler3D => "sampler3D".into(),
            Self::Struct(name) => name.clone(),
            Self::Array(inner, len) => format!("{}[{}]", inner.to_gdshader_name(), len),
        }
    }

    /// True for scalar numeric/boolean types.
    #[must_use]
    pub const fn is_scalar(&self) -> bool {
        matches!(self, Self::Bool | Self::Int | Self::Uint | Self::Float)
    }

    /// True for floating-point scalars or float vectors.
    #[must_use]
    pub const fn is_float_scalar_or_vec(&self) -> bool {
        matches!(self, Self::Float | Self::Vec2 | Self::Vec3 | Self::Vec4)
    }

    /// True for signed/unsigned integer scalars or vectors.
    #[must_use]
    pub const fn is_integer_scalar_or_vec(&self) -> bool {
        matches!(
            self,
            Self::Int
                | Self::Uint
                | Self::Ivec2
                | Self::Ivec3
                | Self::Ivec4
                | Self::Uvec2
                | Self::Uvec3
                | Self::Uvec4
        )
    }

    /// True if this type requires `@interpolate(flat)` as a WGSL inter-stage varying.
    #[must_use]
    pub const fn requires_flat_interpolation(&self) -> bool {
        self.is_integer_scalar_or_vec()
            || matches!(self, Self::Bool | Self::Bvec2 | Self::Bvec3 | Self::Bvec4)
    }

    /// True for vector types (`vec*`, `ivec*`, `uvec*`, `bvec*`).
    #[must_use]
    pub const fn is_vector(&self) -> bool {
        self.vector_len().is_some()
    }

    /// Number of lanes if this is a vector, or `None` otherwise.
    #[must_use]
    pub const fn vector_len(&self) -> Option<usize> {
        match self {
            Self::Vec2 | Self::Ivec2 | Self::Uvec2 | Self::Bvec2 => Some(2),
            Self::Vec3 | Self::Ivec3 | Self::Uvec3 | Self::Bvec3 => Some(3),
            Self::Vec4 | Self::Ivec4 | Self::Uvec4 | Self::Bvec4 => Some(4),
            _ => None,
        }
    }

    /// Component scalar type for scalars and vectors.
    #[must_use]
    pub const fn scalar_type(&self) -> Option<Type> {
        match self {
            Self::Float
            | Self::Vec2
            | Self::Vec3
            | Self::Vec4
            | Self::Mat2
            | Self::Mat3
            | Self::Mat4 => Some(Self::Float),
            Self::Int | Self::Ivec2 | Self::Ivec3 | Self::Ivec4 => Some(Self::Int),
            Self::Uint | Self::Uvec2 | Self::Uvec3 | Self::Uvec4 => Some(Self::Uint),
            Self::Bool | Self::Bvec2 | Self::Bvec3 | Self::Bvec4 => Some(Self::Bool),
            _ => None,
        }
    }

    /// Build a vector (or scalar for `len == 1`) from a scalar element type.
    #[must_use]
    pub const fn make_vector(scalar: &Type, len: usize) -> Option<Type> {
        match (scalar, len) {
            (Self::Float, 1) => Some(Self::Float),
            (Self::Float, 2) => Some(Self::Vec2),
            (Self::Float, 3) => Some(Self::Vec3),
            (Self::Float, 4) => Some(Self::Vec4),
            (Self::Int, 1) => Some(Self::Int),
            (Self::Int, 2) => Some(Self::Ivec2),
            (Self::Int, 3) => Some(Self::Ivec3),
            (Self::Int, 4) => Some(Self::Ivec4),
            (Self::Uint, 1) => Some(Self::Uint),
            (Self::Uint, 2) => Some(Self::Uvec2),
            (Self::Uint, 3) => Some(Self::Uvec3),
            (Self::Uint, 4) => Some(Self::Uvec4),
            (Self::Bool, 1) => Some(Self::Bool),
            (Self::Bool, 2) => Some(Self::Bvec2),
            (Self::Bool, 3) => Some(Self::Bvec3),
            (Self::Bool, 4) => Some(Self::Bvec4),
            _ => None,
        }
    }

    /// True for matrix types.
    #[must_use]
    pub const fn is_matrix(&self) -> bool {
        matches!(self, Self::Mat2 | Self::Mat3 | Self::Mat4)
    }

    /// Matrix dimension N for `matN`.
    #[must_use]
    pub const fn matrix_dim(&self) -> Option<usize> {
        match self {
            Self::Mat2 => Some(2),
            Self::Mat3 => Some(3),
            Self::Mat4 => Some(4),
            _ => None,
        }
    }

    /// True for sampler/texture resource types.
    #[must_use]
    pub const fn is_sampler(&self) -> bool {
        matches!(
            self,
            Self::Sampler2D | Self::Sampler2DArray | Self::SamplerCube | Self::Sampler3D
        )
    }

    /// Number of scalar components packed by this type (for constructor validation).
    #[must_use]
    pub const fn component_count(&self) -> Option<usize> {
        match self {
            Self::Bool | Self::Int | Self::Uint | Self::Float => Some(1),
            Self::Vec2 | Self::Ivec2 | Self::Uvec2 | Self::Bvec2 => Some(2),
            Self::Vec3 | Self::Ivec3 | Self::Uvec3 | Self::Bvec3 => Some(3),
            Self::Vec4 | Self::Ivec4 | Self::Uvec4 | Self::Bvec4 => Some(4),
            Self::Mat2 => Some(4),
            Self::Mat3 => Some(9),
            Self::Mat4 => Some(16),
            _ => None,
        }
    }
}

/// Interpolation qualifier on `varying`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum InterpQualifier {
    #[default]
    Smooth,
    Flat,
}

/// Function parameter direction qualifier.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ParamQualifier {
    #[default]
    In,
    Out,
    InOut,
    Const,
}

/// Precision hint (`lowp`, `mediump`, `highp`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Precision {
    #[default]
    Default,
    Low,
    Medium,
    High,
}

/// Struct field declaration.
#[derive(Clone, PartialEq, Debug)]
pub struct StructField {
    pub name: String,
    pub ty: Type,
    pub span: Span,
}

/// `struct Name { ... };`
#[derive(Clone, PartialEq, Debug)]
pub struct StructDecl {
    pub name: String,
    pub fields: Vec<StructField>,
    pub span: Span,
}

/// Module-scope `const` declaration.
#[derive(Clone, PartialEq, Debug)]
pub struct ConstDecl {
    pub name: String,
    pub ty: Type,
    pub init: Expr,
    pub span: Span,
}

/// Module-scope `uniform` declaration.
#[derive(Clone, PartialEq, Debug)]
pub struct UniformDecl {
    pub name: String,
    pub ty: Type,
    pub scope: UniformScope,
    pub precision: Precision,
    pub hints: UniformHints,
    pub default_expr: Option<Expr>,
    pub default_source: Option<String>,
    pub group: Option<String>,
    pub span: Span,
}

/// Module-scope `varying` declaration.
#[derive(Clone, PartialEq, Debug)]
pub struct VaryingDecl {
    pub name: String,
    pub ty: Type,
    pub interpolation: InterpQualifier,
    pub span: Span,
}

/// Function parameter declaration.
#[derive(Clone, PartialEq, Debug)]
pub struct ParamDecl {
    pub qualifier: ParamQualifier,
    pub ty: Type,
    pub name: String,
    pub span: Span,
}

/// Function definition (`void vertex()`, `void fragment()`, `void light()`, helpers, etc.).
#[derive(Clone, PartialEq, Debug)]
pub struct FunctionDecl {
    pub name: String,
    pub return_ty: Type,
    pub params: Vec<ParamDecl>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// Complete parsed Godot 4 shader program AST.
#[derive(Clone, PartialEq, Debug)]
pub struct ShaderProgram {
    pub shader_type: ShaderType,
    pub pipeline_state: RenderPipelineState,
    pub structs: Vec<StructDecl>,
    pub consts: Vec<ConstDecl>,
    pub uniforms: Vec<UniformDecl>,
    pub varyings: Vec<VaryingDecl>,
    pub functions: Vec<FunctionDecl>,
}

/// Single variable declarator inside a `VarDecl` statement (`float a = 1.0, b = 2.0;`).
#[derive(Clone, PartialEq, Debug)]
pub struct VarDeclarator {
    pub name: String,
    pub ty: Type,
    pub init: Option<Expr>,
    pub span: Span,
}

/// Case branch inside a `switch` statement.
#[derive(Clone, PartialEq, Debug)]
pub struct SwitchCase {
    /// `None` represents `default:`.
    pub labels: Vec<Option<i64>>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// Statement AST node.
#[derive(Clone, PartialEq, Debug)]
pub enum Stmt {
    Block(Vec<Stmt>),
    VarDecl {
        is_const: bool,
        decls: Vec<VarDeclarator>,
        span: Span,
    },
    Expr {
        expr: Expr,
        span: Span,
    },
    If {
        cond: Expr,
        then_branch: Box<Stmt>,
        else_branch: Option<Box<Stmt>>,
        span: Span,
    },
    For {
        init: Option<Box<Stmt>>,
        cond: Option<Expr>,
        post: Option<Expr>,
        body: Box<Stmt>,
        span: Span,
    },
    While {
        cond: Expr,
        body: Box<Stmt>,
        span: Span,
    },
    DoWhile {
        body: Box<Stmt>,
        cond: Expr,
        span: Span,
    },
    Switch {
        expr: Expr,
        cases: Vec<SwitchCase>,
        span: Span,
    },
    Return {
        value: Option<Expr>,
        span: Span,
    },
    Break(Span),
    Continue(Span),
    Discard(Span),
    Empty,
}

/// Unary prefix operators.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum UnaryOp {
    Neg,
    Pos,
    LogicalNot,
    BitNot,
    PreInc,
    PreDec,
}

/// Binary operators.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    BitAnd,
    BitOr,
    BitXor,
    LogicalAnd,
    LogicalOr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Assignment operators.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
    RemAssign,
    ShlAssign,
    ShrAssign,
    BitAndAssign,
    BitOrAssign,
    BitXorAssign,
}

/// Typed expression AST node.
#[derive(Clone, PartialEq, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
    /// Populated by the typechecker.
    pub ty: Option<Type>,
}

impl Expr {
    #[must_use]
    pub fn new(kind: ExprKind, span: Span) -> Self {
        Self {
            kind,
            span,
            ty: None,
        }
    }
}

/// Expression variants.
#[derive(Clone, PartialEq, Debug)]
pub enum ExprKind {
    BoolLit(bool),
    IntLit(i64),
    UintLit(u64),
    FloatLit(f64),
    Ident(String),
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    PostfixIncDec {
        expr: Box<Expr>,
        inc: bool,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Assign {
        op: AssignOp,
        target: Box<Expr>,
        value: Box<Expr>,
    },
    Ternary {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    Call {
        callee: String,
        args: Vec<Expr>,
    },
    /// `float[3](1.0, 2.0, 3.0)` or `vec2[](a, b)`
    ArrayConstructor {
        elem_ty: Type,
        len: usize,
        args: Vec<Expr>,
    },
    /// `{ 1.0, 2.0, 3.0 }` C-style initializer list
    ArrayInitList(Vec<Expr>),
    Member {
        object: Box<Expr>,
        field: String,
    },
    Index {
        object: Box<Expr>,
        index: Box<Expr>,
    },
    /// Method call such as `arr.length()`
    MethodCall {
        object: Box<Expr>,
        method: String,
        args: Vec<Expr>,
    },
}

/// Compilation or syntax error encountered during `.gdshader` translation.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ShaderCompileError {
    MissingShaderType,
    UnsupportedShaderType(String),
    SyntaxError(String),
    InvalidNodeConnection(String),
    PreprocessError {
        message: String,
        line: u32,
    },
    TypeError {
        message: String,
        span: Span,
    },
    InvalidRenderMode {
        mode: String,
        shader_type: ShaderType,
        span: Span,
    },
    UnsupportedFeature {
        message: String,
        span: Span,
    },
}

impl fmt::Display for ShaderCompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingShaderType => write!(
                f,
                "Missing 'shader_type' declaration (expected spatial, canvas_item, particles, sky, or fog)"
            ),
            Self::UnsupportedShaderType(s) => write!(f, "Unsupported shader type '{s}'"),
            Self::SyntaxError(msg) => write!(f, "Shader syntax error: {msg}"),
            Self::InvalidNodeConnection(msg) => {
                write!(f, "Invalid visual shader graph connection: {msg}")
            }
            Self::PreprocessError { message, line } => {
                write!(f, "Shader preprocessor error at line {line}: {message}")
            }
            Self::TypeError { message, span } => {
                write!(f, "Shader type error at {span}: {message}")
            }
            Self::InvalidRenderMode {
                mode,
                shader_type,
                span,
            } => write!(
                f,
                "Invalid render_mode '{mode}' for shader_type '{shader_type}' at {span}"
            ),
            Self::UnsupportedFeature { message, span } => {
                write!(f, "Unsupported shader feature at {span}: {message}")
            }
        }
    }
}

impl std::error::Error for ShaderCompileError {}
