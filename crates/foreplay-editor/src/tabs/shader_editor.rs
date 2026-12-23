//! Shader Editor Dock (`foreplay-editor`).
//!
//! Mirrors Godot 4's Shader Editor bottom dock:
//! - Multi-tab `.gdshader` buffers covering all 5 Godot shader domains
//!   (`spatial`, `canvas_item`, `particles`, `sky`, `fog`).
//! - Code editor with line-number + structured diagnostic error gutter.
//! - Live uniform reflection generating interactive sliders / RGBA pickers from
//!   `foreplay_render::shader::compile_gdshader` (`CompiledShader` AST reflection), optionally
//!   syncing uniform overrides to the selected node via `EditorCommand::SetProperty`.
//! - Interactive `VisualShaderGraph` node palette, draggable node cards, and port wiring
//!   backed by `foreplay_render::shader::VisualShaderGraph`.
//! - Live WGSL compilation view powered by `foreplay_render::shader::compile_gdshader`.

use std::collections::BTreeMap;

use egui::{
    Align2, Color32, FontId, Pos2, Rect, RichText, ScrollArea, Sense, Stroke, TextEdit, Ui, Vec2,
    epaint::CubicBezierShape,
};
use foreplay_ir::{EditorCommand, IrValue};
use foreplay_render::shader::{
    CompiledShader, ShaderCompileError, ShaderType, ShaderUniform, UniformHint, UniformType,
    VisualShaderGraph, VisualShaderNode, compile_gdshader,
    gdshader::{lexer, parser, preprocessor},
};

use crate::ForeplayEditorApp;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS, CHROMA_VIOLET_ANIM,
    COLOR_ACCENT_BLUE, COLOR_BG_DARK, COLOR_ERROR_RED, COLOR_PANEL_BG, COLOR_SUCCESS_GREEN,
    COLOR_TEXT_MUTED, COLOR_WARN_YELLOW,
};
use crate::worldcraft::{icon, studio_tray::StudioTools};

/// Active view mode inside the Shader Editor dock.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ShaderViewMode {
    VisualShader,
    GdShaderCode,
    WgslCompiled,
}

/// All five Godot 4 shader domains supported by multi-tab editor buffers.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum ShaderDomain {
    Spatial,
    CanvasItem,
    Particles,
    Sky,
    Fog,
}

impl ShaderDomain {
    pub const ALL: [Self; 5] = [
        Self::Spatial,
        Self::CanvasItem,
        Self::Particles,
        Self::Sky,
        Self::Fog,
    ];

    /// Convert compiler `ShaderType` to `ShaderDomain`.
    #[must_use]
    pub const fn from_shader_type(st: ShaderType) -> Self {
        match st {
            ShaderType::Spatial => Self::Spatial,
            ShaderType::CanvasItem => Self::CanvasItem,
            ShaderType::Particles => Self::Particles,
            ShaderType::Sky => Self::Sky,
            ShaderType::Fog => Self::Fog,
        }
    }

    /// Keyword used after `shader_type` in `.gdshader` files.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Spatial => "spatial",
            Self::CanvasItem => "canvas_item",
            Self::Particles => "particles",
            Self::Sky => "sky",
            Self::Fog => "fog",
        }
    }

    /// Human-readable domain title.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Spatial => "Spatial (3D)",
            Self::CanvasItem => "CanvasItem (2D)",
            Self::Particles => "Particles (Compute)",
            Self::Sky => "Sky (Atmosphere)",
            Self::Fog => "Fog (Volumetric)",
        }
    }

    /// Subtle semantic badge color per shader domain.
    #[must_use]
    pub const fn accent_color(self) -> Color32 {
        match self {
            Self::Spatial => COLOR_ACCENT_BLUE,
            Self::CanvasItem => CHROMA_CYAN_2D,
            Self::Particles => CHROMA_AMBER_AUDIO,
            Self::Sky => CHROMA_VIOLET_ANIM,
            Self::Fog => CHROMA_EMERALD_THREEJS,
        }
    }

    /// Default starter `.gdshader` source for each Godot domain.
    #[must_use]
    pub fn starter_code(self) -> String {
        match self {
            Self::Spatial => r#"shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_back;

uniform sampler2D albedo_texture : source_color;
uniform float rough_mult : hint_range(0.0, 1.0, 0.01) = 0.65;
uniform float pulse_speed : hint_range(0.1, 8.0, 0.1) = 2.5;
uniform vec4 skate_glow : source_color = vec4(0.2, 0.7, 1.0, 1.0);

void fragment() {
    vec2 uv_tiled = UV * 2.0;
    float pulse = (sin(TIME * pulse_speed) + 1.0) * 0.5;
    ALBEDO = texture(albedo_texture, uv_tiled).rgb;
    EMISSION = skate_glow.rgb * pulse * 0.4;
    ROUGHNESS = rough_mult;
}
"#
            .to_owned(),
            Self::CanvasItem => r#"shader_type canvas_item;
render_mode blend_mix;

uniform float ripple_amp : hint_range(0.0, 0.15, 0.005) = 0.025;
uniform vec4 tint_color : source_color = vec4(0.35, 0.85, 1.0, 1.0);

void fragment() {
    vec2 uv = UV + vec2(sin(UV.y * 14.0 + TIME * 3.0) * ripple_amp, 0.0);
    vec4 tex = texture(TEXTURE, uv);
    COLOR = tex * tint_color;
}
"#
            .to_owned(),
            Self::Particles => r#"shader_type particles;

uniform float swirl_strength : hint_range(0.0, 10.0, 0.1) = 2.2;
uniform vec4 spark_tint : source_color = vec4(1.0, 0.6, 0.15, 1.0);

void start() {
    VELOCITY = vec3(0.0, 2.5, 0.0);
    COLOR = spark_tint;
}

void process() {
    VELOCITY.x += cos(TIME * swirl_strength) * DELTA;
    VELOCITY.z += sin(TIME * swirl_strength) * DELTA;
}
"#
            .to_owned(),
            Self::Sky => r#"shader_type sky;

uniform float horizon_softness : hint_range(0.05, 1.0, 0.01) = 0.35;
uniform vec4 zenith_color : source_color = vec4(0.08, 0.19, 0.48, 1.0);
uniform vec4 horizon_color : source_color = vec4(0.88, 0.62, 0.42, 1.0);

void sky() {
    float blend = clamp(EYEDIR.y / horizon_softness, 0.0, 1.0);
    COLOR = mix(horizon_color.rgb, zenith_color.rgb, blend);
}
"#
            .to_owned(),
            Self::Fog => r#"shader_type fog;

uniform float base_density : hint_range(0.0, 2.0, 0.02) = 0.45;
uniform vec4 fog_albedo : source_color = vec4(0.62, 0.78, 0.88, 1.0);

void fog() {
    float wave = 0.5 + 0.5 * sin(WORLD_POSITION.x * 0.4 + TIME);
    DENSITY = base_density * wave;
    ALBEDO = fog_albedo.rgb;
}
"#
            .to_owned(),
        }
    }
}

/// Diagnostic severity attached to `.gdshader` lines.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DiagnosticSeverity {
    Warning,
    Error,
}

/// Structured diagnostic entry associated with a 1-based source line.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ShaderDiagnostic {
    pub line: usize,
    pub column: usize,
    pub severity: DiagnosticSeverity,
    pub code: &'static str,
    pub message: String,
}

/// Compilation outcome from `foreplay_render::shader::compile_gdshader` across all 5 shader domains,
/// pairing full `CompiledShader` AST/UBO reflection with line-indexed diagnostics.
#[derive(Clone, PartialEq, Debug)]
pub enum CompileOutcome {
    /// Compiled directly to WGSL + AST reflection by `foreplay_render::shader::compile_gdshader`.
    Compiled { compiled: Box<CompiledShader> },
    /// Syntax, preprocessor, typecheck, or uniform error with line diagnostics.
    Error {
        summary: String,
        diagnostics: Vec<ShaderDiagnostic>,
    },
}

impl CompileOutcome {
    #[must_use]
    pub fn is_ok(&self) -> bool {
        matches!(self, Self::Compiled { .. })
    }

    #[must_use]
    pub fn diagnostics(&self) -> &[ShaderDiagnostic] {
        match self {
            Self::Error { diagnostics, .. } => diagnostics,
            Self::Compiled { .. } => &[],
        }
    }

    #[must_use]
    pub fn wgsl(&self) -> Option<&str> {
        match self {
            Self::Compiled { compiled } => Some(&compiled.wgsl),
            Self::Error { .. } => None,
        }
    }

    #[must_use]
    pub fn compiled(&self) -> Option<&CompiledShader> {
        match self {
            Self::Compiled { compiled } => Some(compiled),
            Self::Error { .. } => None,
        }
    }
}

/// Reflected `.gdshader` uniform parameter paired with its 1-based source line and UBO metadata.
#[derive(Clone, PartialEq, Debug)]
pub struct ParsedShaderUniform {
    pub line: usize,
    pub uniform: ShaderUniform,
    pub byte_offset: Option<u32>,
    pub byte_size: Option<u32>,
    pub binding: u32,
}

/// Editable live uniform override held in the Shader Editor material preview tray.
#[derive(Clone, PartialEq, Debug)]
pub enum UniformLiveValue {
    Float(f32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    SamplerPath(String),
}

impl UniformLiveValue {
    #[must_use]
    pub fn to_ir_value(&self) -> IrValue {
        match self {
            Self::Float(v) => IrValue::F64(f64::from(*v)),
            Self::Vec2(v) => IrValue::Vec2(*v),
            Self::Vec3(v) => IrValue::Vec3(*v),
            Self::Vec4(c) => IrValue::Color(*c),
            Self::SamplerPath(path) => IrValue::ResourcePath(path.clone()),
        }
    }

    #[must_use]
    pub fn to_gdshader_literal(&self) -> String {
        match self {
            Self::Float(v) => format!("{v:.4}"),
            Self::Vec2(v) => format!("vec2({:.4}, {:.4})", v[0], v[1]),
            Self::Vec3(v) => format!("vec3({:.4}, {:.4}, {:.4})", v[0], v[1], v[2]),
            Self::Vec4(v) => {
                format!("vec4({:.4}, {:.4}, {:.4}, {:.4})", v[0], v[1], v[2], v[3])
            }
            Self::SamplerPath(p) => p.clone(),
        }
    }
}

/// Kind of node inside the interactive VisualShader graph canvas.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VisualPaletteKind {
    FloatConstant,
    ColorConstant,
    Texture2D,
    Add,
    Multiply,
    DotProduct,
}

/// Interactive visual shader node card stored in canvas coordinates relative to graph origin.
#[derive(Clone, PartialEq, Debug)]
pub struct VisualGraphNodeItem {
    pub id: usize,
    pub node: VisualShaderNode,
    pub pos: Pos2,
    pub label: String,
    pub color: Color32,
}

impl VisualGraphNodeItem {
    #[must_use]
    pub fn input_port_labels(&self) -> &'static [&'static str] {
        match &self.node {
            VisualShaderNode::OutputSpatial => {
                &["ALBEDO", "ROUGHNESS", "METALLIC", "EMISSION", "ALPHA"]
            }
            VisualShaderNode::OutputCanvasItem => &["COLOR"],
            VisualShaderNode::OutputSky => &["COLOR", "ALPHA", "FOG"],
            VisualShaderNode::OutputParticles => &["VELOCITY", "COLOR", "CUSTOM", "ACTIVE"],
            VisualShaderNode::OutputFog => &["ALBEDO", "DENSITY", "EMISSION"],
            VisualShaderNode::Add
            | VisualShaderNode::Subtract
            | VisualShaderNode::Multiply
            | VisualShaderNode::Divide
            | VisualShaderNode::DotProduct
            | VisualShaderNode::Step
            | VisualShaderNode::Power => &["A", "B"],
            VisualShaderNode::Mix | VisualShaderNode::Clamp | VisualShaderNode::Smoothstep => {
                &["A", "B", "T"]
            }
            VisualShaderNode::Fresnel { .. } => &["N", "V", "Power"],
            VisualShaderNode::NormalMap => &["Map", "Depth"],
            VisualShaderNode::ScreenTexture | VisualShaderNode::DepthTexture => &["UV"],
            VisualShaderNode::VectorCompose => &["X", "Y", "Z", "W"],
            VisualShaderNode::VectorDecompose => &["Vec"],
            VisualShaderNode::FloatConstant(_)
            | VisualShaderNode::Vec2Constant(_)
            | VisualShaderNode::Vec3Constant(_)
            | VisualShaderNode::ColorConstant(_)
            | VisualShaderNode::Input(_)
            | VisualShaderNode::Texture2D { .. }
            | VisualShaderNode::CustomExpression { .. } => &[],
        }
    }

    #[must_use]
    pub fn output_port_label(&self) -> Option<&'static str> {
        match &self.node {
            VisualShaderNode::OutputSpatial
            | VisualShaderNode::OutputCanvasItem
            | VisualShaderNode::OutputSky
            | VisualShaderNode::OutputParticles
            | VisualShaderNode::OutputFog => None,
            VisualShaderNode::FloatConstant(_) => Some("val"),
            VisualShaderNode::Vec2Constant(_)
            | VisualShaderNode::Vec3Constant(_)
            | VisualShaderNode::VectorCompose => Some("vec"),
            VisualShaderNode::ColorConstant(_) | VisualShaderNode::ScreenTexture => Some("rgba"),
            VisualShaderNode::Texture2D { .. } | VisualShaderNode::NormalMap => Some("rgb"),
            VisualShaderNode::DepthTexture | VisualShaderNode::Fresnel { .. } => Some("val"),
            VisualShaderNode::VectorDecompose => Some("x"),
            VisualShaderNode::Input(_) => Some("in"),
            VisualShaderNode::Add
            | VisualShaderNode::Subtract
            | VisualShaderNode::Multiply
            | VisualShaderNode::Divide
            | VisualShaderNode::DotProduct
            | VisualShaderNode::Mix
            | VisualShaderNode::Clamp
            | VisualShaderNode::Smoothstep
            | VisualShaderNode::Step
            | VisualShaderNode::Power
            | VisualShaderNode::CustomExpression { .. } => Some("out"),
        }
    }
}

/// Interactive VisualShader graph state synced with `foreplay_render::shader::VisualShaderGraph`.
#[derive(Clone, PartialEq, Debug)]
pub struct VisualGraphEditorState {
    pub shader_type: ShaderType,
    pub nodes: Vec<VisualGraphNodeItem>,
    /// Directed edges `(from_node_idx, from_port) -> (to_node_idx, to_port)`.
    pub connections: Vec<((usize, usize), (usize, usize))>,
    pub selected_node_idx: Option<usize>,
    pub pending_output: Option<(usize, usize)>,
    pub texture_name_draft: String,
    pub next_spawn_step: usize,
}

impl Default for VisualGraphEditorState {
    fn default() -> Self {
        Self::new_starter(ShaderType::Spatial)
    }
}

impl VisualGraphEditorState {
    /// Builds the default Godot-style starter graph (`Color * Texture -> OutputSpatial`).
    #[must_use]
    pub fn new_starter(shader_type: ShaderType) -> Self {
        let output_node = match shader_type {
            ShaderType::Spatial => VisualShaderNode::OutputSpatial,
            ShaderType::CanvasItem => VisualShaderNode::OutputCanvasItem,
            ShaderType::Particles => VisualShaderNode::OutputParticles,
            ShaderType::Sky => VisualShaderNode::OutputSky,
            ShaderType::Fog => VisualShaderNode::OutputFog,
        };
        let nodes = vec![
            VisualGraphNodeItem {
                id: 0,
                node: output_node,
                pos: Pos2::new(470.0, 110.0),
                label: match shader_type {
                    ShaderType::Spatial => "Output: Spatial".into(),
                    ShaderType::CanvasItem => "Output: CanvasItem".into(),
                    ShaderType::Particles => "Output: Particles".into(),
                    ShaderType::Sky => "Output: Sky".into(),
                    ShaderType::Fog => "Output: Fog".into(),
                },
                color: Color32::from_rgb(0xfc, 0x7f, 0x7f),
            },
            VisualGraphNodeItem {
                id: 1,
                node: VisualShaderNode::Texture2D {
                    name: "albedo_texture".into(),
                },
                pos: Pos2::new(90.0, 75.0),
                label: "Texture2D: albedo".into(),
                color: COLOR_SUCCESS_GREEN,
            },
            VisualGraphNodeItem {
                id: 2,
                node: VisualShaderNode::ColorConstant([0.2, 0.7, 1.0, 1.0]),
                pos: Pos2::new(90.0, 175.0),
                label: "Color: Glow".into(),
                color: CHROMA_CYAN_2D,
            },
            VisualGraphNodeItem {
                id: 3,
                node: VisualShaderNode::Multiply,
                pos: Pos2::new(280.0, 110.0),
                label: "Math: Multiply".into(),
                color: COLOR_ACCENT_BLUE,
            },
            VisualGraphNodeItem {
                id: 4,
                node: VisualShaderNode::FloatConstant(0.65),
                pos: Pos2::new(280.0, 210.0),
                label: "Float: Roughness".into(),
                color: COLOR_WARN_YELLOW,
            },
        ];

        let mut connections = vec![((1, 0), (3, 0)), ((2, 0), (3, 1)), ((3, 0), (0, 0))];
        if shader_type == ShaderType::Spatial {
            connections.push(((4, 0), (0, 1)));
        }

        Self {
            shader_type,
            nodes,
            connections,
            selected_node_idx: None,
            pending_output: None,
            texture_name_draft: "detail_tex".into(),
            next_spawn_step: 0,
        }
    }

    /// Adds a palette node to the visual graph and returns its index.
    pub fn add_palette_node(&mut self, kind: VisualPaletteKind) -> usize {
        let idx = self.nodes.len();
        let col = self.next_spawn_step % 3;
        let row = (self.next_spawn_step / 3) % 4;
        self.next_spawn_step = self.next_spawn_step.wrapping_add(1);
        let pos = Pos2::new(110.0 + col as f32 * 135.0, 65.0 + row as f32 * 78.0);

        let (node, label, color) = match kind {
            VisualPaletteKind::FloatConstant => (
                VisualShaderNode::FloatConstant(0.5),
                format!("Float #{idx}"),
                COLOR_WARN_YELLOW,
            ),
            VisualPaletteKind::ColorConstant => (
                VisualShaderNode::ColorConstant([0.35, 0.78, 1.0, 1.0]),
                format!("Color #{idx}"),
                CHROMA_CYAN_2D,
            ),
            VisualPaletteKind::Texture2D => {
                let sanitized = sanitize_identifier(&self.texture_name_draft, idx);
                (
                    VisualShaderNode::Texture2D {
                        name: sanitized.clone(),
                    },
                    format!("Tex: {sanitized}"),
                    COLOR_SUCCESS_GREEN,
                )
            }
            VisualPaletteKind::Add => (
                VisualShaderNode::Add,
                format!("Math: Add #{idx}"),
                COLOR_ACCENT_BLUE,
            ),
            VisualPaletteKind::Multiply => (
                VisualShaderNode::Multiply,
                format!("Math: Mul #{idx}"),
                COLOR_ACCENT_BLUE,
            ),
            VisualPaletteKind::DotProduct => (
                VisualShaderNode::DotProduct,
                format!("Vec: Dot #{idx}"),
                CHROMA_VIOLET_ANIM,
            ),
        };

        self.nodes.push(VisualGraphNodeItem {
            id: idx,
            node,
            pos,
            label,
            color,
        });
        self.selected_node_idx = Some(idx);
        idx
    }

    /// Connects an output pin `(from_node, from_port)` to an input pin `(to_node, to_port)`.
    /// Replaces any prior wire bound to the same destination input port and prevents self-loops
    /// or direct cycles.
    pub fn connect_ports(&mut self, from: (usize, usize), to: (usize, usize)) -> bool {
        if from.0 == to.0 || from.0 >= self.nodes.len() || to.0 >= self.nodes.len() {
            return false;
        }
        if self.would_create_cycle(from.0, to.0) {
            return false;
        }
        self.connections
            .retain(|&(_, existing_to)| existing_to != to);
        self.connections.push((from, to));
        true
    }

    /// Removes all connections terminating on `to` or involving a node index.
    pub fn disconnect_input(&mut self, to: (usize, usize)) {
        self.connections
            .retain(|&(_, existing_to)| existing_to != to);
    }

    /// Converts this interactive state into `foreplay_render::shader::VisualShaderGraph`.
    #[must_use]
    pub fn to_render_graph(&self) -> VisualShaderGraph {
        let mut graph = VisualShaderGraph::new(self.shader_type);
        for item in self.nodes.iter().skip(1) {
            graph.add_node(item.node.clone());
        }
        for &(from, to) in &self.connections {
            graph.connect_ports(from, to);
        }
        graph
    }

    /// Emits clean topologically ordered `.gdshader` source representing this graph.
    #[must_use]
    pub fn generate_gdshader(&self) -> String {
        let mut code = String::new();
        match self.shader_type {
            ShaderType::Spatial => {
                code.push_str(
                    "shader_type spatial;\nrender_mode blend_mix, depth_draw_opaque;\n\n",
                );
            }
            ShaderType::CanvasItem => {
                code.push_str("shader_type canvas_item;\nrender_mode blend_mix;\n\n");
            }
            ShaderType::Particles => {
                code.push_str("shader_type particles;\n\n");
            }
            ShaderType::Sky => {
                code.push_str("shader_type sky;\n\n");
            }
            ShaderType::Fog => {
                code.push_str("shader_type fog;\n\n");
            }
        }

        let mut seen_samplers = Vec::new();
        for item in &self.nodes {
            if let VisualShaderNode::Texture2D { name } = &item.node
                && !seen_samplers.contains(name)
            {
                seen_samplers.push(name.clone());
                code.push_str(&format!("uniform sampler2D {name} : source_color;\n"));
            }
        }
        if !seen_samplers.is_empty() {
            code.push('\n');
        }

        code.push_str("void fragment() {\n");
        let order = self.topological_producer_order();
        for idx in order {
            let Some(item) = self.nodes.get(idx) else {
                continue;
            };
            match &item.node {
                VisualShaderNode::FloatConstant(v) => {
                    code.push_str(&format!("    vec4 n_{idx} = vec4({v:.4});\n"));
                }
                VisualShaderNode::ColorConstant(c) => {
                    code.push_str(&format!(
                        "    vec4 n_{idx} = vec4({:.4}, {:.4}, {:.4}, {:.4});\n",
                        c[0], c[1], c[2], c[3]
                    ));
                }
                VisualShaderNode::Texture2D { name } => {
                    code.push_str(&format!("    vec4 n_{idx} = texture({name}, UV);\n"));
                }
                VisualShaderNode::Add => {
                    let (a, b) = self.input_exprs(idx);
                    code.push_str(&format!("    vec4 n_{idx} = {a} + {b};\n"));
                }
                VisualShaderNode::Multiply => {
                    let (a, b) = self.input_exprs(idx);
                    code.push_str(&format!("    vec4 n_{idx} = {a} * {b};\n"));
                }
                VisualShaderNode::DotProduct => {
                    let (a, b) = self.input_exprs(idx);
                    code.push_str(&format!(
                        "    vec4 n_{idx} = vec4(dot(({a}).xyz, ({b}).xyz));\n"
                    ));
                }
                _ => {}
            }
        }

        match self.shader_type {
            ShaderType::Spatial => {
                for &((from_idx, _), (to_idx, to_port)) in &self.connections {
                    if to_idx != 0 {
                        continue;
                    }
                    match to_port {
                        0 => code.push_str(&format!("    ALBEDO = (n_{from_idx}).xyz;\n")),
                        1 => code.push_str(&format!("    ROUGHNESS = (n_{from_idx}).x;\n")),
                        2 => code.push_str(&format!("    METALLIC = (n_{from_idx}).x;\n")),
                        3 => code.push_str(&format!("    EMISSION = (n_{from_idx}).xyz;\n")),
                        4 => code.push_str(&format!("    ALPHA = (n_{from_idx}).w;\n")),
                        _ => {}
                    }
                }
            }
            ShaderType::CanvasItem => {
                for &((from_idx, _), (to_idx, to_port)) in &self.connections {
                    if to_idx == 0 && to_port == 0 {
                        code.push_str(&format!("    COLOR = n_{from_idx};\n"));
                    }
                }
            }
            ShaderType::Sky => {
                for &((from_idx, _), (to_idx, to_port)) in &self.connections {
                    if to_idx == 0 && to_port == 0 {
                        code.push_str(&format!("    COLOR = (n_{from_idx}).xyz;\n"));
                    }
                }
            }
            ShaderType::Particles | ShaderType::Fog => {
                for &((from_idx, _), (to_idx, to_port)) in &self.connections {
                    if to_idx == 0 && to_port == 0 {
                        code.push_str(&format!("    ALBEDO = (n_{from_idx}).xyz;\n"));
                    }
                }
            }
        }
        code.push_str("}\n");
        code
    }

    fn would_create_cycle(&self, from_node: usize, to_node: usize) -> bool {
        // Reaching `from_node` starting from `to_node` means adding `from -> to` closes a cycle.
        let mut stack = vec![to_node];
        let mut visited = vec![false; self.nodes.len()];
        while let Some(curr) = stack.pop() {
            if curr == from_node {
                return true;
            }
            if curr >= visited.len() || visited[curr] {
                continue;
            }
            visited[curr] = true;
            for &((src, _), (dst, _)) in &self.connections {
                if src == curr {
                    stack.push(dst);
                }
            }
        }
        false
    }

    fn topological_producer_order(&self) -> Vec<usize> {
        let count = self.nodes.len();
        let mut visited = vec![false; count];
        let mut order = Vec::new();
        for idx in 1..count {
            self.visit_dfs(idx, &mut visited, &mut order);
        }
        order
    }

    fn visit_dfs(&self, node: usize, visited: &mut [bool], order: &mut Vec<usize>) {
        if node == 0 || node >= visited.len() || visited[node] {
            return;
        }
        visited[node] = true;
        for &((src, _), (dst, _)) in &self.connections {
            if dst == node {
                self.visit_dfs(src, visited, order);
            }
        }
        order.push(node);
    }

    fn input_exprs(&self, node_idx: usize) -> (String, String) {
        let mut a = "vec4(1.0)".to_owned();
        let mut b = "vec4(1.0)".to_owned();
        for &((src, _), (dst, to_port)) in &self.connections {
            if dst == node_idx {
                if to_port == 0 {
                    a = format!("n_{src}");
                } else if to_port == 1 {
                    b = format!("n_{src}");
                }
            }
        }
        (a, b)
    }
}

/// One open shader buffer tab in the Shader Editor.
#[derive(Clone, PartialEq, Debug)]
pub struct ShaderBufferTab {
    pub id: usize,
    pub name: String,
    pub domain: ShaderDomain,
    pub code: String,
    pub visual_graph: VisualGraphEditorState,
}

/// Persistent state for the Godot-parity Shader Editor dock.
#[derive(Clone, PartialEq, Debug)]
pub struct ShaderEditorState {
    pub view_mode: ShaderViewMode,
    /// Mirrored `.gdshader` code of the active tab (kept synchronized for compatibility).
    pub shader_code: String,
    pub tabs: Vec<ShaderBufferTab>,
    pub active_tab: usize,
    pub next_tab_id: usize,
    pub uniform_values: BTreeMap<String, UniformLiveValue>,
    pub sync_uniforms_to_selected_node: bool,
    pub show_uniform_drawer: bool,
    last_synced_code: String,
}

impl Default for ShaderEditorState {
    fn default() -> Self {
        let tabs = vec![
            ShaderBufferTab {
                id: 1,
                name: "spatial_glow.gdshader".into(),
                domain: ShaderDomain::Spatial,
                code: ShaderDomain::Spatial.starter_code(),
                visual_graph: VisualGraphEditorState::new_starter(ShaderType::Spatial),
            },
            ShaderBufferTab {
                id: 2,
                name: "canvas_ripple.gdshader".into(),
                domain: ShaderDomain::CanvasItem,
                code: ShaderDomain::CanvasItem.starter_code(),
                visual_graph: VisualGraphEditorState::new_starter(ShaderType::CanvasItem),
            },
            ShaderBufferTab {
                id: 3,
                name: "particles_spark.gdshader".into(),
                domain: ShaderDomain::Particles,
                code: ShaderDomain::Particles.starter_code(),
                visual_graph: VisualGraphEditorState::new_starter(ShaderType::Spatial),
            },
            ShaderBufferTab {
                id: 4,
                name: "sky_horizon.gdshader".into(),
                domain: ShaderDomain::Sky,
                code: ShaderDomain::Sky.starter_code(),
                visual_graph: VisualGraphEditorState::new_starter(ShaderType::Spatial),
            },
            ShaderBufferTab {
                id: 5,
                name: "fog_volumetric.gdshader".into(),
                domain: ShaderDomain::Fog,
                code: ShaderDomain::Fog.starter_code(),
                visual_graph: VisualGraphEditorState::new_starter(ShaderType::Spatial),
            },
        ];
        let shader_code = tabs[0].code.clone();
        Self {
            view_mode: ShaderViewMode::VisualShader,
            last_synced_code: shader_code.clone(),
            shader_code,
            tabs,
            active_tab: 0,
            next_tab_id: 6,
            uniform_values: BTreeMap::new(),
            sync_uniforms_to_selected_node: false,
            show_uniform_drawer: true,
        }
    }
}

impl ShaderEditorState {
    /// Synchronizes external mutations to `self.shader_code` with the active tab buffer.
    pub fn sync_active_buffer(&mut self) {
        if self.tabs.is_empty() {
            let domain = ShaderDomain::Spatial;
            let id = self.next_tab_id;
            self.next_tab_id += 1;
            self.tabs.push(ShaderBufferTab {
                id,
                name: "shader_1.gdshader".into(),
                domain,
                code: self.shader_code.clone(),
                visual_graph: VisualGraphEditorState::new_starter(ShaderType::Spatial),
            });
            self.active_tab = 0;
            self.last_synced_code = self.shader_code.clone();
            return;
        }
        self.active_tab = self.active_tab.min(self.tabs.len() - 1);
        let tab = &mut self.tabs[self.active_tab];
        if self.shader_code != self.last_synced_code {
            tab.code = self.shader_code.clone();
            if let Some(domain) = detect_shader_domain(&tab.code) {
                tab.domain = domain;
            }
            self.last_synced_code = self.shader_code.clone();
        } else if tab.code != self.shader_code {
            self.shader_code = tab.code.clone();
            self.last_synced_code = self.shader_code.clone();
        }
    }

    /// Switches active buffer tab index safely and syncs `shader_code`.
    pub fn select_tab(&mut self, index: usize) {
        if index < self.tabs.len() {
            self.sync_active_buffer();
            self.active_tab = index;
            self.shader_code = self.tabs[index].code.clone();
            self.last_synced_code = self.shader_code.clone();
        }
    }

    /// Opens a new `.gdshader` buffer tab for the chosen Godot domain and focuses it.
    pub fn add_tab(&mut self, domain: ShaderDomain) -> usize {
        self.sync_active_buffer();
        let id = self.next_tab_id;
        self.next_tab_id += 1;
        let visual_st = match domain {
            ShaderDomain::CanvasItem => ShaderType::CanvasItem,
            ShaderDomain::Spatial
            | ShaderDomain::Particles
            | ShaderDomain::Sky
            | ShaderDomain::Fog => ShaderType::Spatial,
        };
        let code = domain.starter_code();
        self.tabs.push(ShaderBufferTab {
            id,
            name: format!("{}_{id}.gdshader", domain.keyword()),
            domain,
            code: code.clone(),
            visual_graph: VisualGraphEditorState::new_starter(visual_st),
        });
        self.active_tab = self.tabs.len() - 1;
        self.shader_code = code.clone();
        self.last_synced_code = code;
        self.active_tab
    }

    /// Closes tab at `index` (always keeping at least one buffer open).
    pub fn close_tab(&mut self, index: usize) -> bool {
        if self.tabs.len() <= 1 || index >= self.tabs.len() {
            return false;
        }
        self.tabs.remove(index);
        if self.active_tab >= self.tabs.len() {
            self.active_tab = self.tabs.len() - 1;
        }
        self.shader_code = self.tabs[self.active_tab].code.clone();
        self.last_synced_code = self.shader_code.clone();
        true
    }

    /// Active shader buffer reference.
    #[must_use]
    pub fn current_tab(&self) -> &ShaderBufferTab {
        &self.tabs[self.active_tab.min(self.tabs.len() - 1)]
    }
}

/// Detects the declared `shader_type <domain>;` using the canonical `.gdshader` lexer.
#[must_use]
pub fn detect_shader_domain(source: &str) -> Option<ShaderDomain> {
    let tokens = lexer::tokenize(source).ok()?;
    tokens.windows(2).find_map(|pair| {
        if matches!(pair[0].kind, lexer::TokenKind::ShaderType)
            && let lexer::TokenKind::Ident(ref kw) = pair[1].kind
        {
            ShaderType::from_keyword(kw).map(ShaderDomain::from_shader_type)
        } else {
            None
        }
    })
}

fn contains_ident_token(line: &str, ident: &str) -> bool {
    let code = line.split("//").next().unwrap_or("");
    code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|tok| tok == ident)
}

fn find_uniform_line(source: &str, name: &str) -> usize {
    source
        .lines()
        .enumerate()
        .find(|(_, raw)| contains_ident_token(raw, "uniform") && contains_ident_token(raw, name))
        .map_or(1, |(idx, _)| idx + 1)
}

fn uniforms_from_compiled(source: &str, compiled: &CompiledShader) -> Vec<ParsedShaderUniform> {
    compiled
        .uniforms
        .iter()
        .map(|u| ParsedShaderUniform {
            line: find_uniform_line(source, &u.name),
            uniform: u.to_shader_uniform(),
            byte_offset: u.byte_offset,
            byte_size: u.byte_size,
            binding: u.binding,
        })
        .collect()
}

/// Reflects all `uniform` declarations via `compile_gdshader` (falling back to AST parsing when
/// a function body is incomplete mid-edit), returning 1-based lines, hints, and UBO layout.
#[must_use]
pub fn parse_shader_uniforms(source: &str) -> Vec<ParsedShaderUniform> {
    if let Ok(compiled) = compile_gdshader(source) {
        return uniforms_from_compiled(source, &compiled);
    }
    let Ok(preprocessed) =
        preprocessor::preprocess(source, &preprocessor::PreprocessOptions::default())
    else {
        return Vec::new();
    };
    let Ok(tokens) = lexer::tokenize(&preprocessed) else {
        return Vec::new();
    };
    let Ok(program) = parser::parse_tokens(&tokens, &preprocessed) else {
        return Vec::new();
    };
    program
        .uniforms
        .iter()
        .filter_map(|u| {
            let uniform_type = UniformType::from_type(&u.ty)?;
            Some(ParsedShaderUniform {
                line: find_uniform_line(source, &u.name),
                uniform: ShaderUniform {
                    name: u.name.clone(),
                    uniform_type,
                    hint: u.hints.primary_hint(),
                    default_value: u.default_source.clone(),
                },
                byte_offset: None,
                byte_size: None,
                binding: 0,
            })
        })
        .collect()
}

/// Converts a parsed `.gdshader` default literal string into an editable `UniformLiveValue`.
#[must_use]
pub fn default_live_value(u: &ShaderUniform) -> UniformLiveValue {
    let fallback_vec = |n: f32| match u.hint {
        UniformHint::DefaultWhite => 1.0,
        UniformHint::DefaultBlack => 0.0,
        _ => n,
    };
    match u.uniform_type {
        UniformType::Float => {
            let fallback = match u.hint {
                UniformHint::Range { min, max, .. } => 0.5 * (min + max),
                _ => 0.5,
            };
            let parsed = u
                .default_value
                .as_deref()
                .and_then(|d| d.trim().parse::<f32>().ok())
                .unwrap_or(fallback);
            UniformLiveValue::Float(parsed)
        }
        UniformType::Vec2 => {
            let vals = parse_vec_components(u.default_value.as_deref(), 2);
            UniformLiveValue::Vec2([vals[0], vals[1]])
        }
        UniformType::Vec3 => {
            let vals = parse_vec_components(u.default_value.as_deref(), 3);
            UniformLiveValue::Vec3([vals[0], vals[1], vals[2]])
        }
        UniformType::Vec4 => {
            let vals = parse_vec_components(u.default_value.as_deref(), 4);
            let d = fallback_vec(vals[0]);
            if u.default_value.is_some() {
                UniformLiveValue::Vec4([vals[0], vals[1], vals[2], vals[3]])
            } else {
                UniformLiveValue::Vec4([d, d, d, 1.0])
            }
        }
        UniformType::Sampler2D
        | UniformType::Sampler2DArray
        | UniformType::SamplerCube
        | UniformType::Sampler3D => UniformLiveValue::SamplerPath(
            u.default_value
                .clone()
                .unwrap_or_else(|| "res://textures/default_albedo.png".into()),
        ),
        _ => {
            let parsed = u
                .default_value
                .as_deref()
                .and_then(|d| d.trim().parse::<f32>().ok())
                .unwrap_or(0.0);
            UniformLiveValue::Float(parsed)
        }
    }
}

fn parse_vec_components(expr: Option<&str>, count: usize) -> [f32; 4] {
    let mut out = [0.0_f32; 4];
    out[3] = 1.0;
    let Some(raw) = expr else {
        return out;
    };
    let trimmed = raw.trim();
    if let (Some(open), Some(close)) = (trimmed.find('('), trimmed.rfind(')'))
        && close > open
    {
        let parts: Vec<f32> = trimmed[open + 1..close]
            .split(',')
            .filter_map(|p| p.trim().parse::<f32>().ok())
            .collect();
        if parts.len() == 1 {
            for item in out.iter_mut().take(count) {
                *item = parts[0];
            }
        } else {
            for (i, &val) in parts.iter().take(count).enumerate() {
                out[i] = val;
            }
        }
    } else if let Ok(scalar) = trimmed.parse::<f32>() {
        for item in out.iter_mut().take(count) {
            *item = scalar;
        }
    }
    out
}

/// Compiles `.gdshader` source across all 5 domains via `foreplay_render::shader::compile_gdshader`
/// and maps `ShaderCompileError` spans + structural fallbacks into line-exact diagnostics.
#[must_use]
pub fn compile_and_diagnose(source: &str) -> CompileOutcome {
    match compile_gdshader(source) {
        Ok(compiled) => CompileOutcome::Compiled {
            compiled: Box::new(compiled),
        },
        Err(err) => {
            let (line, column) = extract_error_location(source, &err);
            let summary = err.to_string();
            let mut diagnostics = analyze_structural_diagnostics(source);
            let code = match &err {
                ShaderCompileError::UnsupportedShaderType(_) => "E002",
                ShaderCompileError::InvalidRenderMode { .. } => "E006",
                _ => "E001",
            };
            push_unique_diagnostic(
                &mut diagnostics,
                ShaderDiagnostic {
                    line,
                    column,
                    severity: DiagnosticSeverity::Error,
                    code,
                    message: summary.clone(),
                },
            );
            diagnostics.sort_by_key(|d| (d.line, d.column));
            CompileOutcome::Error {
                summary,
                diagnostics,
            }
        }
    }
}

fn parse_span_from_msg(msg: &str) -> Option<(usize, usize)> {
    let idx = msg.rfind(" at ")?;
    let tail = msg[idx + 4..].split([',', ' ', '\n']).next()?;
    let (l, c) = tail.split_once(':')?;
    Some((
        l.parse::<usize>().ok()?.max(1),
        c.parse::<usize>().ok()?.max(1),
    ))
}

fn extract_error_location(source: &str, err: &ShaderCompileError) -> (usize, usize) {
    match err {
        ShaderCompileError::MissingShaderType => (1, 1),
        ShaderCompileError::UnsupportedShaderType(_) => {
            let line = source
                .lines()
                .enumerate()
                .find(|(_, l)| contains_ident_token(l, "shader_type"))
                .map_or(1, |(i, _)| i + 1);
            (line, 1)
        }
        ShaderCompileError::PreprocessError { line, .. } => ((*line as usize).max(1), 1),
        ShaderCompileError::TypeError { span, .. }
        | ShaderCompileError::InvalidRenderMode { span, .. }
        | ShaderCompileError::UnsupportedFeature { span, .. } => {
            ((span.line as usize).max(1), (span.column as usize).max(1))
        }
        ShaderCompileError::SyntaxError(msg) | ShaderCompileError::InvalidNodeConnection(msg) => {
            parse_span_from_msg(msg).unwrap_or_else(|| (source.lines().count().max(1), 1))
        }
    }
}

/// Lightweight recovery scan run only when `compile_gdshader` fails, so multi-line gutter
/// diagnostics (unclosed `{}` and missing `;` on directive lines) stay visible simultaneously.
fn analyze_structural_diagnostics(source: &str) -> Vec<ShaderDiagnostic> {
    let mut diagnostics = Vec::new();
    let mut brace_stack: Vec<usize> = Vec::new();

    for (zero_idx, raw) in source.lines().enumerate() {
        let line_no = zero_idx + 1;
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if (line.starts_with("shader_type")
            || line.starts_with("uniform")
            || line.starts_with("render_mode"))
            && !line.ends_with([';', ',', '=', '('])
        {
            diagnostics.push(ShaderDiagnostic {
                line: line_no,
                column: raw.len().max(1),
                severity: DiagnosticSeverity::Error,
                code: "E004",
                message: format!("Expected ';' at end of declaration on line {line_no}."),
            });
        }
        for (col_idx, ch) in raw.chars().enumerate() {
            if ch == '{' {
                brace_stack.push(line_no);
            } else if ch == '}' && brace_stack.pop().is_none() {
                diagnostics.push(ShaderDiagnostic {
                    line: line_no,
                    column: col_idx + 1,
                    severity: DiagnosticSeverity::Error,
                    code: "E007",
                    message: "Unexpected closing '}' with no matching '{'.".into(),
                });
            }
        }
    }
    for open_line in brace_stack {
        diagnostics.push(ShaderDiagnostic {
            line: open_line,
            column: 1,
            severity: DiagnosticSeverity::Error,
            code: "E008",
            message: format!("Unclosed '{{' opened on line {open_line}."),
        });
    }
    diagnostics
}

fn push_unique_diagnostic(list: &mut Vec<ShaderDiagnostic>, diag: ShaderDiagnostic) {
    if !list
        .iter()
        .any(|d| d.line == diag.line && d.message == diag.message)
    {
        list.push(diag);
    }
}

/// Renders the Godot-parity Shader Editor dock inside `ForeplayEditorApp`.
pub fn show(app: &mut ForeplayEditorApp, ui: &mut Ui) {
    app.shader_editor_state.sync_active_buffer();
    let tools = StudioTools::for_app(app);
    let compact_drawer = tools.in_drawer && ui.available_height() < 185.0;

    let compile_outcome = compile_and_diagnose(&app.shader_editor_state.shader_code);

    ui.horizontal(|ui| {
        if !tools.in_drawer {
            ui.label(
                RichText::new("Shader Editor")
                    .strong()
                    .color(COLOR_ACCENT_BLUE),
            );
        }
        let mode = &mut app.shader_editor_state.view_mode;
        tools.select(
            ui,
            mode,
            ShaderViewMode::VisualShader,
            icon("network"),
            "Graph",
            "Graph",
        );
        tools.select(
            ui,
            mode,
            ShaderViewMode::GdShaderCode,
            icon("file-code"),
            ".gdshader",
            ".gdshader",
        );
        tools.select(
            ui,
            mode,
            ShaderViewMode::WgslCompiled,
            icon("braces"),
            "WGSL",
            "Compiled WGSL",
        );

        if !compact_drawer {
            ui.separator();
            let toggle_text = if app.shader_editor_state.show_uniform_drawer {
                "Uniforms [ON]"
            } else {
                "Uniforms"
            };
            if ui.small_button(toggle_text).clicked() {
                app.shader_editor_state.show_uniform_drawer =
                    !app.shader_editor_state.show_uniform_drawer;
            }
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if tools.in_drawer {
                let (glyph, color, text) = match &compile_outcome {
                    CompileOutcome::Compiled { compiled } => (
                        icon("circle-check"),
                        ShaderDomain::from_shader_type(compiled.shader_type).accent_color(),
                        format!(
                            "{} WGSL ({}B UBO)",
                            compiled.shader_type.as_keyword(),
                            compiled.ubo_layout.total_size_bytes
                        ),
                    ),
                    CompileOutcome::Error { summary, .. } => (
                        icon("circle-alert"),
                        COLOR_ERROR_RED,
                        format!("WGSL error: {summary}"),
                    ),
                };
                let caption = if tools.symbolic && compile_outcome.is_ok() {
                    glyph.to_owned()
                } else {
                    format!("{glyph}  {text}")
                };
                ui.add(egui::Label::new(RichText::new(caption).color(color)).truncate())
                    .on_hover_text(text);
                return;
            }

            match &compile_outcome {
                CompileOutcome::Compiled { compiled } => {
                    let domain = ShaderDomain::from_shader_type(compiled.shader_type);
                    ui.colored_label(
                        COLOR_SUCCESS_GREEN,
                        format!(
                            "{} WGSL OK ({} uniforms, {}B UBO)",
                            domain.label(),
                            compiled.uniforms.len(),
                            compiled.ubo_layout.total_size_bytes
                        ),
                    );
                }
                CompileOutcome::Error {
                    summary,
                    diagnostics,
                } => {
                    ui.colored_label(
                        COLOR_ERROR_RED,
                        format!("{} err(s): {summary}", diagnostics.len()),
                    );
                }
            }
        });
    });

    if !compact_drawer {
        render_shader_buffer_tab_bar(&mut app.shader_editor_state, ui);
    }

    ui.separator();

    match app.shader_editor_state.view_mode {
        ShaderViewMode::VisualShader => show_visual_shader(app, ui, tools.in_drawer),
        ShaderViewMode::GdShaderCode => show_gdshader(app, ui, &compile_outcome, compact_drawer),
        ShaderViewMode::WgslCompiled => show_wgsl(ui, &compile_outcome),
    }
}

fn render_shader_buffer_tab_bar(state: &mut ShaderEditorState, ui: &mut Ui) {
    ui.horizontal_wrapped(|ui| {
        let mut switch_to = None;
        let mut close_idx = None;
        let tab_count = state.tabs.len();

        for (idx, tab) in state.tabs.iter().enumerate() {
            let selected = idx == state.active_tab;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                let title = RichText::new(format!("[{}] {}", tab.domain.keyword(), tab.name))
                    .small()
                    .color(if selected {
                        Color32::WHITE
                    } else {
                        tab.domain.accent_color()
                    });
                if ui.selectable_label(selected, title).clicked() {
                    switch_to = Some(idx);
                }
                if tab_count > 1
                    && ui
                        .small_button("×")
                        .on_hover_text("Close shader buffer tab")
                        .clicked()
                {
                    close_idx = Some(idx);
                }
            });
        }

        if let Some(idx) = switch_to {
            state.select_tab(idx);
        }
        if let Some(idx) = close_idx {
            state.close_tab(idx);
        }

        ui.separator();
        ui.menu_button("+ New Tab", |ui| {
            for domain in ShaderDomain::ALL {
                if ui.button(domain.label()).clicked() {
                    state.add_tab(domain);
                    ui.close();
                }
            }
        });
    });
}

fn show_visual_shader(app: &mut ForeplayEditorApp, ui: &mut Ui, in_drawer: bool) {
    let compact = in_drawer && ui.available_height() < 176.0;
    let active_idx = app.shader_editor_state.active_tab;

    if !compact {
        let mut compile_status_text = String::new();
        let mut compile_status_ok = true;
        let mut sync_to_code = None;
        {
            let tab = &mut app.shader_editor_state.tabs[active_idx];
            let graph = &mut tab.visual_graph;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Palette:").small().color(COLOR_TEXT_MUTED));
                for (label, kind) in [
                    ("+ Float", VisualPaletteKind::FloatConstant),
                    ("+ Color", VisualPaletteKind::ColorConstant),
                    ("+ Tex2D", VisualPaletteKind::Texture2D),
                    ("+ Add", VisualPaletteKind::Add),
                    ("+ Mul", VisualPaletteKind::Multiply),
                    ("+ Dot", VisualPaletteKind::DotProduct),
                ] {
                    if ui.small_button(label).clicked() {
                        graph.add_palette_node(kind);
                    }
                }
                ui.separator();
                if ui
                    .small_button("Sync -> .gdshader")
                    .on_hover_text(
                        "Generate .gdshader code from the current VisualShader node graph",
                    )
                    .clicked()
                {
                    sync_to_code = Some(graph.generate_gdshader());
                }
                if graph.pending_output.is_some() && ui.small_button("Cancel Wire").clicked() {
                    graph.pending_output = None;
                }
                match graph.to_render_graph().compile_wgsl() {
                    Ok(wgsl) => {
                        compile_status_text = format!("Graph WGSL OK ({} B)", wgsl.len());
                        compile_status_ok = true;
                    }
                    Err(err) => {
                        compile_status_text = format!("Graph Err: {err}");
                        compile_status_ok = false;
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(compile_status_text)
                        .small()
                        .color(if compile_status_ok {
                            COLOR_SUCCESS_GREEN
                        } else {
                            COLOR_ERROR_RED
                        }),
                );
                if let Some(pending) = graph.pending_output {
                    ui.colored_label(
                        COLOR_WARN_YELLOW,
                        format!("Click an input port to wire from node #{}", pending.0),
                    );
                }
            });
        }
        if let Some(generated) = sync_to_code {
            app.shader_editor_state.tabs[active_idx].code = generated.clone();
            app.shader_editor_state.shader_code = generated.clone();
            app.shader_editor_state.last_synced_code = generated;
        }
    }

    let (rect, _resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, COLOR_BG_DARK);

    if compact {
        draw_compact_visual_graph(&painter, rect);
        return;
    }

    let graph = &mut app.shader_editor_state.tabs[active_idx].visual_graph;
    let card_w = 148.0_f32;

    // 1. Draw Bezier connections first so node cards sit on top
    for &((from_idx, _from_port), (to_idx, to_port)) in &graph.connections {
        let (Some(src), Some(dst)) = (graph.nodes.get(from_idx), graph.nodes.get(to_idx)) else {
            continue;
        };
        let src_h = card_height(src);
        let dst_h = card_height(dst);
        let p1 = rect.min + src.pos.to_vec2() + Vec2::new(card_w, src_h * 0.5);
        let p2 = port_input_pos(rect.min, dst, to_port, dst_h);
        let dx = ((p2.x - p1.x).abs() * 0.5).max(32.0);
        let shape = CubicBezierShape::from_points_stroke(
            [p1, p1 + Vec2::new(dx, 0.0), p2 - Vec2::new(dx, 0.0), p2],
            false,
            Color32::TRANSPARENT,
            Stroke::new(2.2, src.color),
        );
        painter.add(shape);
    }

    // 2. Render interactive node cards, drag behavior, and click-to-wire pins
    let mut click_action: Option<WireAction> = None;
    let node_count = graph.nodes.len();
    for idx in 0..node_count {
        let node_snapshot = graph.nodes[idx].clone();
        let card_h = card_height(&node_snapshot);
        let card_rect = Rect::from_min_size(
            rect.min + node_snapshot.pos.to_vec2(),
            Vec2::new(card_w, card_h),
        );
        let selected = graph.selected_node_idx == Some(idx);

        let card_resp = ui.interact(
            card_rect,
            ui.id().with(("vis_node", active_idx, idx)),
            Sense::click_and_drag(),
        );
        if card_resp.clicked() {
            graph.selected_node_idx = Some(idx);
        }
        if card_resp.dragged() {
            let new_pos = graph.nodes[idx].pos + card_resp.drag_delta();
            graph.nodes[idx].pos = Pos2::new(
                new_pos.x.clamp(8.0, (rect.width() - card_w - 8.0).max(8.0)),
                new_pos
                    .y
                    .clamp(8.0, (rect.height() - card_h - 8.0).max(8.0)),
            );
        }

        let border = if selected {
            Stroke::new(2.0, COLOR_WARN_YELLOW)
        } else {
            Stroke::new(1.4, node_snapshot.color)
        };
        painter.rect_filled(card_rect, 4.0, COLOR_PANEL_BG);
        painter.rect_stroke(card_rect, 4.0, border, egui::StrokeKind::Inside);
        painter.text(
            card_rect.min + Vec2::new(8.0, 6.0),
            Align2::LEFT_TOP,
            &node_snapshot.label,
            FontId::proportional(11.0),
            Color32::WHITE,
        );

        let in_ports = node_snapshot.input_port_labels();
        for (port_idx, port_name) in in_ports.iter().enumerate() {
            let p_pos = port_input_pos(rect.min, &node_snapshot, port_idx, card_h);
            let pin_rect = Rect::from_center_size(p_pos, Vec2::splat(13.0));
            let pin_resp = ui.interact(
                pin_rect,
                ui.id().with(("vis_in", active_idx, idx, port_idx)),
                Sense::click(),
            );
            let is_connected = graph
                .connections
                .iter()
                .any(|&(_, dst)| dst == (idx, port_idx));
            let pin_color = if pin_resp.hovered() {
                COLOR_WARN_YELLOW
            } else if is_connected {
                COLOR_SUCCESS_GREEN
            } else {
                COLOR_TEXT_MUTED
            };
            painter.circle_filled(p_pos, 4.5, pin_color);
            painter.text(
                p_pos + Vec2::new(8.0, 0.0),
                Align2::LEFT_CENTER,
                *port_name,
                FontId::proportional(9.5),
                COLOR_TEXT_MUTED,
            );
            if pin_resp.clicked() {
                if let Some(from) = graph.pending_output {
                    click_action = Some(WireAction::Connect(from, (idx, port_idx)));
                } else if is_connected {
                    click_action = Some(WireAction::Disconnect((idx, port_idx)));
                }
            }
        }

        if let Some(out_label) = node_snapshot.output_port_label() {
            let out_pos = card_rect.right_center();
            let pin_rect = Rect::from_center_size(out_pos, Vec2::splat(14.0));
            let pin_resp = ui.interact(
                pin_rect,
                ui.id().with(("vis_out", active_idx, idx)),
                Sense::click(),
            );
            let is_pending = graph.pending_output == Some((idx, 0));
            let pin_color = if is_pending || pin_resp.hovered() {
                COLOR_WARN_YELLOW
            } else {
                node_snapshot.color
            };
            painter.circle_filled(out_pos, 5.0, pin_color);
            painter.text(
                out_pos - Vec2::new(8.0, 0.0),
                Align2::RIGHT_CENTER,
                out_label,
                FontId::proportional(9.5),
                COLOR_TEXT_MUTED,
            );
            if pin_resp.clicked() {
                click_action = Some(WireAction::StartFrom((idx, 0)));
            }
        }
    }

    match click_action {
        Some(WireAction::StartFrom(from)) => graph.pending_output = Some(from),
        Some(WireAction::Connect(from, to)) => {
            graph.connect_ports(from, to);
            graph.pending_output = None;
        }
        Some(WireAction::Disconnect(to)) => graph.disconnect_input(to),
        None => {}
    }
}

enum WireAction {
    StartFrom((usize, usize)),
    Connect((usize, usize), (usize, usize)),
    Disconnect((usize, usize)),
}

fn card_height(node: &VisualGraphNodeItem) -> f32 {
    let ports = node.input_port_labels().len().max(1);
    (28.0 + ports as f32 * 16.0).max(46.0)
}

fn port_input_pos(origin: Pos2, node: &VisualGraphNodeItem, port_idx: usize, card_h: f32) -> Pos2 {
    let count = node.input_port_labels().len().max(1);
    let y_frac = (port_idx as f32 + 1.0) / (count as f32 + 1.0);
    origin + node.pos.to_vec2() + Vec2::new(0.0, 14.0 + (card_h - 14.0) * y_frac)
}

fn draw_compact_visual_graph(painter: &egui::Painter, rect: Rect) {
    let compact = rect.height() < 176.0;
    let offset = if compact { rect.height() * 0.25 } else { 60.0 };
    let lower_offset = if compact { offset } else { 50.0 };
    let card_h = if compact {
        (rect.height() * 0.38).clamp(24.0, 50.0)
    } else {
        50.0
    };
    let nodes = [
        (
            "Input: TIME",
            Pos2::new(rect.min.x + 80.0, rect.center().y - offset),
            COLOR_WARN_YELLOW,
        ),
        (
            "Math: Sin",
            Pos2::new(rect.min.x + 240.0, rect.center().y - offset),
            COLOR_ACCENT_BLUE,
        ),
        (
            "Vector: UV * 2",
            Pos2::new(rect.min.x + 160.0, rect.center().y + lower_offset),
            COLOR_SUCCESS_GREEN,
        ),
        (
            "Output: Fragment",
            Pos2::new(rect.min.x + 440.0, rect.center().y),
            Color32::from_rgb(0xfc, 0x7f, 0x7f),
        ),
    ];

    let mut rects = Vec::new();
    for (name, pos, color) in nodes {
        let card = Rect::from_center_size(pos, Vec2::new(130.0, card_h));
        rects.push(card);
        painter.rect_filled(card, 4.0, COLOR_PANEL_BG);
        painter.rect_stroke(card, 4.0, Stroke::new(1.5, color), egui::StrokeKind::Inside);
        painter.text(
            pos,
            Align2::CENTER_CENTER,
            name,
            FontId::proportional(11.0),
            Color32::WHITE,
        );
        painter.circle_filled(card.right_center(), 4.0, color);
        painter.circle_filled(card.left_center(), 4.0, COLOR_TEXT_MUTED);
    }

    for (from_idx, to_idx) in [(0, 1), (1, 3), (2, 3)] {
        let p1 = rects[from_idx].right_center();
        let p2 = rects[to_idx].left_center();
        let dx = (p2.x - p1.x) * 0.5;
        let shape = CubicBezierShape::from_points_stroke(
            [p1, p1 + Vec2::new(dx, 0.0), p2 - Vec2::new(dx, 0.0), p2],
            false,
            Color32::TRANSPARENT,
            Stroke::new(2.5, COLOR_ACCENT_BLUE),
        );
        painter.add(shape);
    }
}

fn show_gdshader(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    compile_outcome: &CompileOutcome,
    compact_drawer: bool,
) {
    let diagnostics = compile_outcome.diagnostics();
    let parsed_uniforms = match compile_outcome.compiled() {
        Some(compiled) => uniforms_from_compiled(&app.shader_editor_state.shader_code, compiled),
        None => parse_shader_uniforms(&app.shader_editor_state.shader_code),
    };
    let show_uniforms = !compact_drawer
        && app.shader_editor_state.show_uniform_drawer
        && !parsed_uniforms.is_empty();

    let available_w = ui.available_width();
    let uniform_panel_w = if show_uniforms {
        (available_w * 0.34).clamp(210.0, 320.0)
    } else {
        0.0
    };

    ui.horizontal_top(|ui| {
        let code_area_w =
            (available_w - uniform_panel_w - if show_uniforms { 12.0 } else { 0.0 }).max(200.0);
        ui.allocate_ui_with_layout(
            Vec2::new(code_area_w, ui.available_height()),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                render_code_editor_with_gutter(
                    &mut app.shader_editor_state,
                    diagnostics,
                    ui,
                    show_uniforms,
                );
            },
        );

        if show_uniforms {
            ui.separator();
            ui.allocate_ui_with_layout(
                Vec2::new(uniform_panel_w, ui.available_height()),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    render_live_uniform_controls(app, &parsed_uniforms, ui);
                },
            );
        }
    });
}

fn render_code_editor_with_gutter(
    state: &mut ShaderEditorState,
    diagnostics: &[ShaderDiagnostic],
    ui: &mut Ui,
    reserve_diag_footer: bool,
) {
    let diag_h = if diagnostics.is_empty() {
        0.0
    } else if reserve_diag_footer {
        72.0
    } else {
        64.0
    };
    let scroll_h = (ui.available_height() - diag_h - 6.0).max(80.0);

    ScrollArea::both().max_height(scroll_h).show(ui, |ui| {
        ui.horizontal_top(|ui| {
            // Left line-number & diagnostic error gutter
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                let line_count = state.shader_code.lines().count().max(1);
                for line_no in 1..=line_count {
                    let line_diag = diagnostics.iter().find(|d| d.line == line_no);
                    let (badge, color) = match line_diag {
                        Some(d) if d.severity == DiagnosticSeverity::Error => {
                            (format!("! {line_no:>3}"), COLOR_ERROR_RED)
                        }
                        Some(_) => (format!("~ {line_no:>3}"), COLOR_WARN_YELLOW),
                        None => (format!("  {line_no:>3}"), COLOR_TEXT_MUTED),
                    };
                    let lbl = ui.label(
                        RichText::new(badge)
                            .font(FontId::monospace(12.0))
                            .color(color),
                    );
                    if let Some(d) = line_diag {
                        lbl.on_hover_text(format!("[{}] {}", d.code, d.message));
                    }
                }
            });

            let edit_resp = ui.add(
                TextEdit::multiline(&mut state.shader_code)
                    .font(FontId::monospace(12.0))
                    .desired_width(f32::INFINITY)
                    .code_editor(),
            );
            if edit_resp.changed() {
                state.sync_active_buffer();
            }
        });
    });

    if !diagnostics.is_empty() {
        ui.separator();
        ScrollArea::vertical().max_height(diag_h).show(ui, |ui| {
            for diag in diagnostics {
                let color = match diag.severity {
                    DiagnosticSeverity::Error => COLOR_ERROR_RED,
                    DiagnosticSeverity::Warning => COLOR_WARN_YELLOW,
                };
                ui.colored_label(
                    color,
                    format!(
                        "Line {}:{} [{}] {}",
                        diag.line, diag.column, diag.code, diag.message
                    ),
                );
            }
        });
    }
}

fn render_live_uniform_controls(
    app: &mut ForeplayEditorApp,
    uniforms: &[ParsedShaderUniform],
    ui: &mut Ui,
) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Shader Params")
                .strong()
                .color(COLOR_ACCENT_BLUE),
        );
        if ui
            .small_button("Write Defaults")
            .on_hover_text("Write edited slider/color defaults back into .gdshader uniform lines")
            .clicked()
        {
            write_uniform_defaults_to_source(
                &mut app.shader_editor_state.shader_code,
                &app.shader_editor_state.uniform_values,
            );
            app.shader_editor_state.sync_active_buffer();
        }
    });

    ui.checkbox(
        &mut app.shader_editor_state.sync_uniforms_to_selected_node,
        "Sync to selected node",
    );
    ui.separator();

    let selected_id = app.selected_node;
    let existing_props = selected_id
        .and_then(|id| app.session.tree.active_scene.nodes.get(&id))
        .map(|n| n.properties.clone());

    let mut commands = Vec::new();

    ScrollArea::vertical().show(ui, |ui| {
        for parsed in uniforms {
            let u = &parsed.uniform;
            let entry = app
                .shader_editor_state
                .uniform_values
                .entry(u.name.clone())
                .or_insert_with(|| default_live_value(u));

            let mut edited = false;
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&u.name).strong());
                    let loc = match parsed.byte_offset {
                        Some(off) => format!("L{} @{off}", parsed.line),
                        None if u.uniform_type.is_sampler() => {
                            format!("L{} b{}", parsed.line, parsed.binding)
                        }
                        None => format!("L{}", parsed.line),
                    };
                    ui.colored_label(COLOR_TEXT_MUTED, loc);
                });

                match entry {
                    UniformLiveValue::Float(val) => {
                        let range = match u.hint {
                            UniformHint::Range { min, max, .. } => min..=max,
                            _ => -10.0..=10.0,
                        };
                        edited = ui.add(egui::Slider::new(val, range)).changed();
                    }
                    UniformLiveValue::Vec2(v) => {
                        ui.horizontal(|ui| {
                            edited |= ui
                                .add(egui::DragValue::new(&mut v[0]).speed(0.02))
                                .changed();
                            edited |= ui
                                .add(egui::DragValue::new(&mut v[1]).speed(0.02))
                                .changed();
                        });
                    }
                    UniformLiveValue::Vec3(v) => {
                        if matches!(u.hint, UniformHint::SourceColor) {
                            edited = ui.color_edit_button_rgb(v).changed();
                        } else {
                            ui.horizontal(|ui| {
                                edited |= ui
                                    .add(egui::DragValue::new(&mut v[0]).speed(0.02))
                                    .changed();
                                edited |= ui
                                    .add(egui::DragValue::new(&mut v[1]).speed(0.02))
                                    .changed();
                                edited |= ui
                                    .add(egui::DragValue::new(&mut v[2]).speed(0.02))
                                    .changed();
                            });
                        }
                    }
                    UniformLiveValue::Vec4(c) => {
                        if matches!(u.hint, UniformHint::SourceColor) {
                            edited = ui.color_edit_button_rgba_unmultiplied(c).changed();
                        } else {
                            ui.horizontal(|ui| {
                                for item in c.iter_mut() {
                                    edited |=
                                        ui.add(egui::DragValue::new(item).speed(0.02)).changed();
                                }
                            });
                        }
                    }
                    UniformLiveValue::SamplerPath(path) => {
                        edited = ui.text_edit_singleline(path).changed();
                    }
                }

                if edited
                    && app.shader_editor_state.sync_uniforms_to_selected_node
                    && let Some(node_id) = selected_id
                {
                    let key = format!("shader_param/{}", u.name);
                    let old_value = existing_props
                        .as_ref()
                        .and_then(|props| props.get(&key).cloned());
                    commands.push(EditorCommand::SetProperty {
                        node_id,
                        key,
                        old_value,
                        new_value: Some(entry.to_ir_value()),
                    });
                }
            });
        }
    });

    for cmd in commands {
        app.execute_command(cmd);
    }
}

/// Updates matching `uniform ... = <default>;` lines in `.gdshader` source from live overrides
/// using AST-reflected uniform metadata.
pub fn write_uniform_defaults_to_source(
    source: &mut String,
    overrides: &BTreeMap<String, UniformLiveValue>,
) {
    let parsed_uniforms = parse_shader_uniforms(source);
    if parsed_uniforms.is_empty() {
        return;
    }
    let mut lines: Vec<String> = source.lines().map(str::to_owned).collect();
    for item in parsed_uniforms {
        let u = &item.uniform;
        let line_idx = item.line.saturating_sub(1);
        if !u.uniform_type.is_sampler()
            && let Some(live) = overrides.get(&u.name)
            && line_idx < lines.len()
            && lines[line_idx].trim_end().ends_with(';')
        {
            let hint_suffix = if matches!(u.hint, UniformHint::None) {
                String::new()
            } else {
                format!(
                    " : {}",
                    foreplay_harness::godot_mcp_tools::format_uniform_hint(&u.hint)
                )
            };
            lines[line_idx] = format!(
                "uniform {} {}{} = {};",
                u.uniform_type.to_gdshader_type(),
                u.name,
                hint_suffix,
                live.to_gdshader_literal()
            );
        }
    }
    let mut rebuilt = lines.join("\n");
    if source.ends_with('\n') {
        rebuilt.push('\n');
    }
    *source = rebuilt;
}

fn show_wgsl(ui: &mut Ui, outcome: &CompileOutcome) {
    ScrollArea::both().show(ui, |ui| match outcome {
        CompileOutcome::Compiled { compiled } => {
            ui.colored_label(
                ShaderDomain::from_shader_type(compiled.shader_type).accent_color(),
                format!(
                    "Domain: {} | Entry points: {} | UBO: {}B (align {}B) | Varyings: {}",
                    compiled.shader_type,
                    compiled.entry_points.join(", "),
                    compiled.ubo_layout.total_size_bytes,
                    compiled.ubo_layout.alignment_bytes,
                    compiled.varyings.len(),
                ),
            );
            ui.add_space(4.0);
            let mut display_code = compiled.wgsl.clone();
            ui.add(
                TextEdit::multiline(&mut display_code)
                    .font(FontId::monospace(11.5))
                    .desired_width(f32::INFINITY)
                    .interactive(false),
            );
        }
        CompileOutcome::Error {
            summary,
            diagnostics,
        } => {
            ui.vertical(|ui| {
                ui.add_space(10.0);
                ui.group(|ui| {
                    ui.colored_label(
                        COLOR_ERROR_RED,
                        format!("Shader Compilation Error:\n{summary}"),
                    );
                    ui.add_space(6.0);
                    for d in diagnostics {
                        ui.colored_label(
                            COLOR_WARN_YELLOW,
                            format!("L{}:{} [{}] {}", d.line, d.column, d.code, d.message),
                        );
                    }
                    ui.add_space(6.0);
                    ui.colored_label(
                        COLOR_TEXT_MUTED,
                        "Fix errors in the '.gdshader' tab. Line diagnostics update on every keystroke.",
                    );
                });
            });
        }
    });
}

fn sanitize_identifier(raw: &str, idx: usize) -> String {
    let mut out: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if out.is_empty() || out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        out = format!("tex_{idx}_{out}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_tab_buffers_cover_all_five_domains_and_diagnose_lines() {
        let mut state = ShaderEditorState::default();
        assert_eq!(state.tabs.len(), 5);
        for (i, domain) in ShaderDomain::ALL.iter().enumerate() {
            state.select_tab(i);
            assert_eq!(state.current_tab().domain, *domain);
            let outcome = compile_and_diagnose(&state.shader_code);
            assert!(
                outcome.is_ok(),
                "starter buffer for {domain:?} failed diagnostics: {outcome:?}"
            );
            assert!(outcome.wgsl().is_some());
            let compiled = outcome.compiled().expect("compiled reflection");
            assert_eq!(
                ShaderDomain::from_shader_type(compiled.shader_type),
                *domain
            );
            assert!(!compiled.entry_points.is_empty());
            assert!(compiled.ubo_layout.total_size_bytes >= 16);
        }

        // Introduce a missing semicolon and unclosed brace on explicit lines
        let broken = "shader_type spatial;\nuniform float broken_param\nvoid fragment() {\n    ALBEDO = vec3(1.0);\n";
        let err_outcome = compile_and_diagnose(broken);
        assert!(!err_outcome.is_ok());
        assert!(err_outcome.diagnostics().iter().any(|d| d.line == 2));
        assert!(err_outcome.diagnostics().iter().any(|d| d.line == 3));
    }

    #[test]
    fn parses_live_uniform_sliders_and_source_color_and_rewrites_defaults() {
        let state = ShaderEditorState::default();
        let uniforms = parse_shader_uniforms(&state.tabs[0].code);
        assert!(uniforms.iter().any(|u| {
            u.uniform.name == "rough_mult"
                && matches!(u.uniform.hint, UniformHint::Range { min, max, .. } if (min - 0.0).abs() < 1e-4 && (max - 1.0).abs() < 1e-4)
        }));
        assert!(uniforms.iter().any(|u| {
            u.uniform.name == "skate_glow" && matches!(u.uniform.hint, UniformHint::SourceColor)
        }));

        let mut code = state.tabs[0].code.clone();
        let mut overrides = BTreeMap::new();
        overrides.insert("rough_mult".into(), UniformLiveValue::Float(0.25));
        overrides.insert(
            "skate_glow".into(),
            UniformLiveValue::Vec4([1.0, 0.25, 0.1, 1.0]),
        );
        write_uniform_defaults_to_source(&mut code, &overrides);
        assert!(code.contains("uniform float rough_mult : hint_range(0, 1, 0.01) = 0.2500;"));
        assert!(code.contains("1.0000, 0.2500, 0.1000, 1.0000"));
        assert!(compile_gdshader(&code).is_ok());
    }

    #[test]
    fn visual_graph_node_palette_and_wiring_compiles_cleanly() {
        let mut graph = VisualGraphEditorState::new_starter(ShaderType::Spatial);
        let f_idx = graph.add_palette_node(VisualPaletteKind::FloatConstant);
        let mul_idx = graph.add_palette_node(VisualPaletteKind::Multiply);
        assert!(graph.connect_ports((f_idx, 0), (mul_idx, 0)));
        assert!(graph.connect_ports((2, 0), (mul_idx, 1)));
        // Cycle back into node 2 must be rejected
        assert!(!graph.connect_ports((mul_idx, 0), (2, 0)));
        // Wire to Emission port (port 3 on OutputSpatial)
        assert!(graph.connect_ports((mul_idx, 0), (0, 3)));

        let generated = graph.generate_gdshader();
        assert!(generated.contains("EMISSION = (n_"));
        assert!(compile_gdshader(&generated).is_ok());
        assert!(graph.to_render_graph().compile_wgsl().is_ok());
    }
}
