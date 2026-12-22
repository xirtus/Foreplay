//! Clean-room Godot 4 `VisualShader` Graph -> `.gdshader` -> WGSL Compiler.
//!
//! Mirrors `VisualShader` (`scene/resources/visual_shader.cpp`) with deterministic
//! topological sorting, cycle detection, typed port coercion, and full domain coverage
//! (`Spatial`, `CanvasItem`, `Particles`, `Sky`, `Fog`).

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;

use super::ast::{ShaderCompileError, ShaderType, Type, UniformType};
use super::wgsl_emit::CompiledShader;
use super::{compile_gdshader, compile_gdshader_to_wgsl};

/// Visual shader node types for Godot-style visual shader graphs.
#[derive(Clone, PartialEq, Debug)]
pub enum VisualShaderNode {
    FloatConstant(f32),
    Vec2Constant([f32; 2]),
    Vec3Constant([f32; 3]),
    ColorConstant([f32; 4]),
    /// Built-in domain input (e.g. `"UV"`, `"TIME"`, `"NORMAL"`, `"VIEW"`, `"EYEDIR"`,
    /// `"VELOCITY"`, `"WORLD_POSITION"`, `"SCREEN_UV"`, `"UVW"`, `"SDF"`).
    Input(String),
    Texture2D {
        name: String,
    },
    /// Samples the viewport color buffer (`hint_screen_texture`).
    /// Input 0: optional UV (`vec2`, defaults to `SCREEN_UV`).
    /// Outputs: port 0 = `vec4` RGBA, port 1 = `float` alpha.
    ScreenTexture,
    /// Samples the scene depth buffer (`hint_depth_texture`).
    /// Input 0: optional UV (`vec2`, defaults to `SCREEN_UV`).
    /// Output: port 0 = `float` depth.
    DepthTexture,
    /// Fresnel rim term `pow(1.0 - clamp(dot(N, V), 0.0, 1.0), power)`.
    /// Inputs: 0 = Normal (`vec3`), 1 = View (`vec3`), 2 = Power (`float`).
    /// Output: port 0 = `float`.
    Fresnel {
        invert: bool,
        power: f32,
    },
    Add,
    Subtract,
    Multiply,
    Divide,
    DotProduct,
    /// `mix(a, b, weight)` — inputs: 0 = `a`, 1 = `b`, 2 = `weight`.
    Mix,
    /// `clamp(x, min, max)` — inputs: 0 = `x`, 1 = `min`, 2 = `max`.
    Clamp,
    /// `smoothstep(edge0, edge1, x)` — inputs: 0 = `edge0`, 1 = `edge1`, 2 = `x`.
    Smoothstep,
    /// `step(edge, x)` — inputs: 0 = `edge`, 1 = `x`.
    Step,
    /// `pow(base, exponent)` — inputs: 0 = `base`, 1 = `exponent`.
    Power,
    /// Tangent-space normal map node — inputs: 0 = `normal_map` (`vec3`/`vec4`), 1 = `depth` (`float`).
    /// Outputs: port 0 = `vec3` normal map, port 1 = `float` depth.
    NormalMap,
    /// Custom `.gdshader` snippet compiled safely through the full AST/typechecker pipeline.
    CustomExpression {
        name: String,
        input_ports: Vec<(String, UniformType)>,
        output_ports: Vec<(String, UniformType)>,
        expression: String,
    },
    /// Composes scalar inputs (ports 0..=3: x, y, z, w) into `vec3` (if 3 or fewer inputs) or `vec4` (if port 3 connected).
    VectorCompose,
    /// Decomposes a vector (port 0) into scalar ports 0 (`x`), 1 (`y`), 2 (`z`), 3 (`w`).
    VectorDecompose,
    /// Master output node for `spatial` fragment stage.
    /// Ports: 0=ALBEDO, 1=ROUGHNESS, 2=METALLIC, 3=EMISSION, 4=ALPHA, 5=NORMAL_MAP, 6=NORMAL_MAP_DEPTH, 7=AO, 8=SPECULAR.
    OutputSpatial,
    /// Master output node for `canvas_item` fragment stage.
    /// Ports: 0=COLOR, 1=NORMAL_MAP, 2=NORMAL_MAP_DEPTH.
    OutputCanvasItem,
    /// Master output node for `sky` stage.
    /// Ports: 0=COLOR, 1=ALPHA, 2=FOG.
    OutputSky,
    /// Master output node for `particles` process stage.
    /// Ports: 0=VELOCITY, 1=COLOR, 2=CUSTOM, 3=ACTIVE.
    OutputParticles,
    /// Master output node for `fog` stage.
    /// Ports: 0=ALBEDO, 1=DENSITY, 2=EMISSION.
    OutputFog,
}

/// Visual shader graph that compiles into valid `.gdshader` and WGSL.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct VisualShaderGraph {
    pub shader_type: Option<ShaderType>,
    pub nodes: Vec<VisualShaderNode>,
    /// Connections `(from_node, from_port) -> (to_node, to_port)`.
    pub connections: Vec<((usize, usize), (usize, usize))>,
}

impl VisualShaderGraph {
    /// Create a new visual shader graph with its domain master output node at index `0`.
    #[must_use]
    pub fn new(shader_type: ShaderType) -> Self {
        let mut g = Self {
            shader_type: Some(shader_type),
            nodes: Vec::new(),
            connections: Vec::new(),
        };

        match shader_type {
            ShaderType::Spatial => g.nodes.push(VisualShaderNode::OutputSpatial),
            ShaderType::CanvasItem => g.nodes.push(VisualShaderNode::OutputCanvasItem),
            ShaderType::Sky => g.nodes.push(VisualShaderNode::OutputSky),
            ShaderType::Particles => g.nodes.push(VisualShaderNode::OutputParticles),
            ShaderType::Fog => g.nodes.push(VisualShaderNode::OutputFog),
        }
        g
    }

    /// Add a node to the visual graph. Returns the node index.
    pub fn add_node(&mut self, node: VisualShaderNode) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// Connect output port of one node to input port of another node.
    pub fn connect_ports(&mut self, from: (usize, usize), to: (usize, usize)) {
        self.connections.push((from, to));
    }

    /// Generate clean, type-safe Godot 4 `.gdshader` source from this visual graph.
    pub fn to_gdshader(&self) -> Result<String, ShaderCompileError> {
        let st = self
            .shader_type
            .ok_or(ShaderCompileError::MissingShaderType)?;
        let order = self.topological_sort()?;

        let mut src = String::new();
        let _ = writeln!(src, "shader_type {};\n", st.as_keyword());

        // Emit uniform declarations for texture/screen/depth nodes
        let mut emitted_tex_names = Vec::new();
        let mut needs_screen_tex = false;
        let mut needs_depth_tex = false;
        for node in &self.nodes {
            match node {
                VisualShaderNode::Texture2D { name } => {
                    if !emitted_tex_names.contains(name) {
                        let _ = writeln!(src, "uniform sampler2D {name};");
                        emitted_tex_names.push(name.clone());
                    }
                }
                VisualShaderNode::ScreenTexture => needs_screen_tex = true,
                VisualShaderNode::DepthTexture => needs_depth_tex = true,
                _ => {}
            }
        }
        if needs_screen_tex {
            src.push_str(
                "uniform sampler2D gd_vs_screen_tex : hint_screen_texture, filter_linear_mipmap;\n",
            );
        }
        if needs_depth_tex {
            src.push_str(
                "uniform sampler2D gd_vs_depth_tex : hint_depth_texture, filter_nearest;\n",
            );
        }
        if !emitted_tex_names.is_empty() || needs_screen_tex || needs_depth_tex {
            src.push('\n');
        }

        // Open domain entry function
        match st {
            ShaderType::Spatial | ShaderType::CanvasItem => src.push_str("void fragment() {\n"),
            ShaderType::Sky => src.push_str("void sky() {\n"),
            ShaderType::Particles => {
                src.push_str("void start() {}\n\nvoid process() {\n");
            }
            ShaderType::Fog => src.push_str("void fog() {\n"),
        }

        // Map `(node_idx, output_port) -> (expr_text, Type)`
        let mut port_map: BTreeMap<(usize, usize), (String, Type)> = BTreeMap::new();

        for idx in order {
            let node = &self.nodes[idx];
            match node {
                VisualShaderNode::FloatConstant(val) => {
                    let _ = writeln!(src, "    float n_{idx} = {};", fmt_f32(*val));
                    port_map.insert((idx, 0), (format!("n_{idx}"), Type::Float));
                }
                VisualShaderNode::Vec2Constant(v) => {
                    let _ = writeln!(
                        src,
                        "    vec2 n_{idx} = vec2({}, {});",
                        fmt_f32(v[0]),
                        fmt_f32(v[1])
                    );
                    port_map.insert((idx, 0), (format!("n_{idx}"), Type::Vec2));
                }
                VisualShaderNode::Vec3Constant(v) => {
                    let _ = writeln!(
                        src,
                        "    vec3 n_{idx} = vec3({}, {}, {});",
                        fmt_f32(v[0]),
                        fmt_f32(v[1]),
                        fmt_f32(v[2])
                    );
                    port_map.insert((idx, 0), (format!("n_{idx}"), Type::Vec3));
                }
                VisualShaderNode::ColorConstant(c) => {
                    let _ = writeln!(
                        src,
                        "    vec4 n_{idx} = vec4({}, {}, {}, {});",
                        fmt_f32(c[0]),
                        fmt_f32(c[1]),
                        fmt_f32(c[2]),
                        fmt_f32(c[3])
                    );
                    port_map.insert((idx, 0), (format!("n_{idx}"), Type::Vec4));
                    port_map.insert((idx, 1), (format!("n_{idx}.a"), Type::Float));
                }
                VisualShaderNode::Input(name) => {
                    let ty = builtin_input_type(st, name);
                    let _ = writeln!(src, "    {} n_{idx} = {name};", ty.to_gdshader_name());
                    port_map.insert((idx, 0), (format!("n_{idx}"), ty));
                }
                VisualShaderNode::Texture2D { name } => {
                    let uv = self
                        .resolve_input(idx, 0, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Vec2))
                        .unwrap_or_else(|| default_uv_for_domain(st).to_string());
                    let _ = writeln!(src, "    vec4 n_{idx} = texture({name}, {uv});");
                    port_map.insert((idx, 0), (format!("n_{idx}"), Type::Vec4));
                    port_map.insert((idx, 1), (format!("n_{idx}.a"), Type::Float));
                }
                VisualShaderNode::ScreenTexture => {
                    let uv = self
                        .resolve_input(idx, 0, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Vec2))
                        .unwrap_or_else(|| default_screen_uv_for_domain(st).to_string());
                    let _ = writeln!(src, "    vec4 n_{idx} = texture(gd_vs_screen_tex, {uv});");
                    port_map.insert((idx, 0), (format!("n_{idx}"), Type::Vec4));
                    port_map.insert((idx, 1), (format!("n_{idx}.a"), Type::Float));
                }
                VisualShaderNode::DepthTexture => {
                    let uv = self
                        .resolve_input(idx, 0, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Vec2))
                        .unwrap_or_else(|| default_screen_uv_for_domain(st).to_string());
                    let _ = writeln!(src, "    float n_{idx} = texture(gd_vs_depth_tex, {uv}).r;");
                    port_map.insert((idx, 0), (format!("n_{idx}"), Type::Float));
                }
                VisualShaderNode::Fresnel { invert, power } => {
                    let n_expr = self
                        .resolve_input(idx, 0, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Vec3))
                        .unwrap_or_else(|| default_normal_for_domain(st).to_string());
                    let v_expr = self
                        .resolve_input(idx, 1, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Vec3))
                        .unwrap_or_else(|| default_view_for_domain(st).to_string());
                    let p_expr = self
                        .resolve_input(idx, 2, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Float))
                        .unwrap_or_else(|| fmt_f32(*power));
                    if *invert {
                        let _ = writeln!(
                            src,
                            "    float n_{idx} = pow(clamp(dot(normalize({n_expr}), normalize({v_expr})), 0.0, 1.0), {p_expr});"
                        );
                    } else {
                        let _ = writeln!(
                            src,
                            "    float n_{idx} = pow(1.0 - clamp(dot(normalize({n_expr}), normalize({v_expr})), 0.0, 1.0), {p_expr});"
                        );
                    }
                    port_map.insert((idx, 0), (format!("n_{idx}"), Type::Float));
                }
                VisualShaderNode::Add
                | VisualShaderNode::Subtract
                | VisualShaderNode::Multiply
                | VisualShaderNode::Divide => {
                    let op = match node {
                        VisualShaderNode::Add => "+",
                        VisualShaderNode::Subtract => "-",
                        VisualShaderNode::Multiply => "*",
                        VisualShaderNode::Divide => "/",
                        _ => unreachable!(),
                    };
                    let default_rhs =
                        if matches!(node, VisualShaderNode::Multiply | VisualShaderNode::Divide) {
                            "1.0"
                        } else {
                            "0.0"
                        };
                    let in0 = self.resolve_input(idx, 0, &port_map);
                    let in1 = self.resolve_input(idx, 1, &port_map);
                    let res_ty = widest_float_type(
                        in0.as_ref().map(|(_, t)| t),
                        in1.as_ref().map(|(_, t)| t),
                    );
                    let e0 = in0
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| zero_for(&res_ty));
                    let e1 = in1
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| coerce(default_rhs, &Type::Float, &res_ty));
                    let _ = writeln!(
                        src,
                        "    {} n_{idx} = ({e0}) {op} ({e1});",
                        res_ty.to_gdshader_name()
                    );
                    port_map.insert((idx, 0), (format!("n_{idx}"), res_ty));
                }
                VisualShaderNode::DotProduct => {
                    let e0 = self
                        .resolve_input(idx, 0, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Vec3))
                        .unwrap_or_else(|| "vec3(0.0)".into());
                    let e1 = self
                        .resolve_input(idx, 1, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Vec3))
                        .unwrap_or_else(|| "vec3(0.0)".into());
                    let _ = writeln!(src, "    float n_{idx} = dot({e0}, {e1});");
                    port_map.insert((idx, 0), (format!("n_{idx}"), Type::Float));
                }
                VisualShaderNode::Mix => {
                    let in0 = self.resolve_input(idx, 0, &port_map);
                    let in1 = self.resolve_input(idx, 1, &port_map);
                    let in2 = self.resolve_input(idx, 2, &port_map);
                    let res_ty = widest_float_type(
                        in0.as_ref().map(|(_, t)| t),
                        in1.as_ref().map(|(_, t)| t),
                    );
                    let a = in0
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| zero_for(&res_ty));
                    let b = in1
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| one_for(&res_ty));
                    let w = in2
                        .map(|(e, t)| {
                            if t == res_ty {
                                e
                            } else {
                                coerce(&e, &t, &Type::Float)
                            }
                        })
                        .unwrap_or_else(|| "0.5".into());
                    let _ = writeln!(
                        src,
                        "    {} n_{idx} = mix({a}, {b}, {w});",
                        res_ty.to_gdshader_name()
                    );
                    port_map.insert((idx, 0), (format!("n_{idx}"), res_ty));
                }
                VisualShaderNode::Clamp => {
                    let in0 = self.resolve_input(idx, 0, &port_map);
                    let res_ty = in0
                        .as_ref()
                        .map(|(_, t)| float_compat_type(t))
                        .unwrap_or(Type::Float);
                    let x = in0
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| zero_for(&res_ty));
                    let lo = self
                        .resolve_input(idx, 1, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| zero_for(&res_ty));
                    let hi = self
                        .resolve_input(idx, 2, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| one_for(&res_ty));
                    let _ = writeln!(
                        src,
                        "    {} n_{idx} = clamp({x}, {lo}, {hi});",
                        res_ty.to_gdshader_name()
                    );
                    port_map.insert((idx, 0), (format!("n_{idx}"), res_ty));
                }
                VisualShaderNode::Smoothstep => {
                    let in2 = self.resolve_input(idx, 2, &port_map);
                    let res_ty = in2
                        .as_ref()
                        .map(|(_, t)| float_compat_type(t))
                        .unwrap_or(Type::Float);
                    let e0 = self
                        .resolve_input(idx, 0, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| zero_for(&res_ty));
                    let e1 = self
                        .resolve_input(idx, 1, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| one_for(&res_ty));
                    let x = in2
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| zero_for(&res_ty));
                    let _ = writeln!(
                        src,
                        "    {} n_{idx} = smoothstep({e0}, {e1}, {x});",
                        res_ty.to_gdshader_name()
                    );
                    port_map.insert((idx, 0), (format!("n_{idx}"), res_ty));
                }
                VisualShaderNode::Step => {
                    let in1 = self.resolve_input(idx, 1, &port_map);
                    let res_ty = in1
                        .as_ref()
                        .map(|(_, t)| float_compat_type(t))
                        .unwrap_or(Type::Float);
                    let edge = self
                        .resolve_input(idx, 0, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| coerce("0.5", &Type::Float, &res_ty));
                    let x = in1
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| zero_for(&res_ty));
                    let _ = writeln!(
                        src,
                        "    {} n_{idx} = step({edge}, {x});",
                        res_ty.to_gdshader_name()
                    );
                    port_map.insert((idx, 0), (format!("n_{idx}"), res_ty));
                }
                VisualShaderNode::Power => {
                    let in0 = self.resolve_input(idx, 0, &port_map);
                    let res_ty = in0
                        .as_ref()
                        .map(|(_, t)| float_compat_type(t))
                        .unwrap_or(Type::Float);
                    let base = in0
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| one_for(&res_ty));
                    let exp = self
                        .resolve_input(idx, 1, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &res_ty))
                        .unwrap_or_else(|| coerce("2.0", &Type::Float, &res_ty));
                    let _ = writeln!(
                        src,
                        "    {} n_{idx} = pow(max({base}, {}), {exp});",
                        res_ty.to_gdshader_name(),
                        coerce("0.0001", &Type::Float, &res_ty)
                    );
                    port_map.insert((idx, 0), (format!("n_{idx}"), res_ty));
                }
                VisualShaderNode::NormalMap => {
                    let map_expr = self
                        .resolve_input(idx, 0, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Vec3))
                        .unwrap_or_else(|| "vec3(0.5, 0.5, 1.0)".into());
                    let depth_expr = self
                        .resolve_input(idx, 1, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Float))
                        .unwrap_or_else(|| "1.0".into());
                    let _ = writeln!(src, "    vec3 n_{idx}_map = {map_expr};");
                    let _ = writeln!(src, "    float n_{idx}_depth = {depth_expr};");
                    port_map.insert((idx, 0), (format!("n_{idx}_map"), Type::Vec3));
                    port_map.insert((idx, 1), (format!("n_{idx}_depth"), Type::Float));
                }
                VisualShaderNode::CustomExpression {
                    input_ports,
                    output_ports,
                    expression,
                    ..
                } => {
                    for (out_p, (_, out_uty)) in output_ports.iter().enumerate() {
                        let ty = out_uty.to_type();
                        let _ = writeln!(
                            src,
                            "    {} n_{idx}_out_{out_p} = {};",
                            ty.to_gdshader_name(),
                            zero_for(&ty)
                        );
                        port_map.insert((idx, out_p), (format!("n_{idx}_out_{out_p}"), ty));
                    }
                    src.push_str("    {\n");
                    for (in_p, (in_name, in_uty)) in input_ports.iter().enumerate() {
                        let ty = in_uty.to_type();
                        let val = self
                            .resolve_input(idx, in_p, &port_map)
                            .map(|(e, t)| coerce(&e, &t, &ty))
                            .unwrap_or_else(|| zero_for(&ty));
                        let _ =
                            writeln!(src, "        {} {in_name} = {val};", ty.to_gdshader_name());
                    }
                    for (out_name, out_uty) in output_ports {
                        let ty = out_uty.to_type();
                        let _ = writeln!(
                            src,
                            "        {} {out_name} = {};",
                            ty.to_gdshader_name(),
                            zero_for(&ty)
                        );
                    }
                    for line in expression.lines() {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            let _ = writeln!(src, "        {trimmed}");
                        }
                    }
                    for (out_p, (out_name, _)) in output_ports.iter().enumerate() {
                        let _ = writeln!(src, "        n_{idx}_out_{out_p} = {out_name};");
                    }
                    src.push_str("    }\n");
                }
                VisualShaderNode::VectorCompose => {
                    let x = self
                        .resolve_input(idx, 0, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Float))
                        .unwrap_or_else(|| "0.0".into());
                    let y = self
                        .resolve_input(idx, 1, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Float))
                        .unwrap_or_else(|| "0.0".into());
                    let z = self
                        .resolve_input(idx, 2, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Float))
                        .unwrap_or_else(|| "0.0".into());
                    let w_opt = self
                        .resolve_input(idx, 3, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Float));
                    if let Some(w) = w_opt {
                        let _ = writeln!(src, "    vec4 n_{idx} = vec4({x}, {y}, {z}, {w});");
                        port_map.insert((idx, 0), (format!("n_{idx}"), Type::Vec4));
                    } else {
                        let _ = writeln!(src, "    vec3 n_{idx} = vec3({x}, {y}, {z});");
                        port_map.insert((idx, 0), (format!("n_{idx}"), Type::Vec3));
                    }
                }
                VisualShaderNode::VectorDecompose => {
                    let src_v = self
                        .resolve_input(idx, 0, &port_map)
                        .map(|(e, t)| coerce(&e, &t, &Type::Vec4))
                        .unwrap_or_else(|| "vec4(0.0)".into());
                    let _ = writeln!(src, "    vec4 n_{idx} = {src_v};");
                    port_map.insert((idx, 0), (format!("n_{idx}.x"), Type::Float));
                    port_map.insert((idx, 1), (format!("n_{idx}.y"), Type::Float));
                    port_map.insert((idx, 2), (format!("n_{idx}.z"), Type::Float));
                    port_map.insert((idx, 3), (format!("n_{idx}.w"), Type::Float));
                }
                VisualShaderNode::OutputSpatial => {
                    for &((from_node, from_port), (to_node, to_port)) in &self.connections {
                        if to_node == idx
                            && let Some((expr, ty)) = port_map.get(&(from_node, from_port))
                        {
                            match to_port {
                                0 => {
                                    let _ = writeln!(
                                        src,
                                        "    ALBEDO = {};",
                                        coerce(expr, ty, &Type::Vec3)
                                    );
                                }
                                1 => {
                                    let _ = writeln!(
                                        src,
                                        "    ROUGHNESS = {};",
                                        coerce(expr, ty, &Type::Float)
                                    );
                                }
                                2 => {
                                    let _ = writeln!(
                                        src,
                                        "    METALLIC = {};",
                                        coerce(expr, ty, &Type::Float)
                                    );
                                }
                                3 => {
                                    let _ = writeln!(
                                        src,
                                        "    EMISSION = {};",
                                        coerce(expr, ty, &Type::Vec3)
                                    );
                                }
                                4 => {
                                    let alpha_val = if *ty == Type::Vec4 {
                                        format!("({expr}).w")
                                    } else {
                                        coerce(expr, ty, &Type::Float)
                                    };
                                    let _ = writeln!(src, "    ALPHA = {alpha_val};");
                                }
                                5 => {
                                    let _ = writeln!(
                                        src,
                                        "    NORMAL_MAP = {};",
                                        coerce(expr, ty, &Type::Vec3)
                                    );
                                }
                                6 => {
                                    let _ = writeln!(
                                        src,
                                        "    NORMAL_MAP_DEPTH = {};",
                                        coerce(expr, ty, &Type::Float)
                                    );
                                }
                                7 => {
                                    let _ = writeln!(
                                        src,
                                        "    AO = {};",
                                        coerce(expr, ty, &Type::Float)
                                    );
                                }
                                8 => {
                                    let _ = writeln!(
                                        src,
                                        "    SPECULAR = {};",
                                        coerce(expr, ty, &Type::Float)
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
                VisualShaderNode::OutputCanvasItem => {
                    for &((from_node, from_port), (to_node, to_port)) in &self.connections {
                        if to_node == idx
                            && let Some((expr, ty)) = port_map.get(&(from_node, from_port))
                        {
                            match to_port {
                                0 => {
                                    let _ = writeln!(
                                        src,
                                        "    COLOR = {};",
                                        coerce(expr, ty, &Type::Vec4)
                                    );
                                }
                                1 => {
                                    let _ = writeln!(
                                        src,
                                        "    NORMAL_MAP = {};",
                                        coerce(expr, ty, &Type::Vec3)
                                    );
                                }
                                2 => {
                                    let _ = writeln!(
                                        src,
                                        "    NORMAL_MAP_DEPTH = {};",
                                        coerce(expr, ty, &Type::Float)
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
                VisualShaderNode::OutputSky => {
                    for &((from_node, from_port), (to_node, to_port)) in &self.connections {
                        if to_node == idx
                            && let Some((expr, ty)) = port_map.get(&(from_node, from_port))
                        {
                            match to_port {
                                0 => {
                                    let _ = writeln!(
                                        src,
                                        "    COLOR = {};",
                                        coerce(expr, ty, &Type::Vec3)
                                    );
                                }
                                1 => {
                                    let _ = writeln!(
                                        src,
                                        "    ALPHA = {};",
                                        coerce(expr, ty, &Type::Float)
                                    );
                                }
                                2 => {
                                    let _ = writeln!(
                                        src,
                                        "    FOG = {};",
                                        coerce(expr, ty, &Type::Vec4)
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
                VisualShaderNode::OutputParticles => {
                    for &((from_node, from_port), (to_node, to_port)) in &self.connections {
                        if to_node == idx
                            && let Some((expr, ty)) = port_map.get(&(from_node, from_port))
                        {
                            match to_port {
                                0 => {
                                    let _ = writeln!(
                                        src,
                                        "    VELOCITY = {};",
                                        coerce(expr, ty, &Type::Vec3)
                                    );
                                }
                                1 => {
                                    let _ = writeln!(
                                        src,
                                        "    COLOR = {};",
                                        coerce(expr, ty, &Type::Vec4)
                                    );
                                }
                                2 => {
                                    let _ = writeln!(
                                        src,
                                        "    CUSTOM = {};",
                                        coerce(expr, ty, &Type::Vec4)
                                    );
                                }
                                3 => {
                                    let _ = writeln!(
                                        src,
                                        "    ACTIVE = {};",
                                        coerce(expr, ty, &Type::Bool)
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
                VisualShaderNode::OutputFog => {
                    for &((from_node, from_port), (to_node, to_port)) in &self.connections {
                        if to_node == idx
                            && let Some((expr, ty)) = port_map.get(&(from_node, from_port))
                        {
                            match to_port {
                                0 => {
                                    let _ = writeln!(
                                        src,
                                        "    ALBEDO = {};",
                                        coerce(expr, ty, &Type::Vec3)
                                    );
                                }
                                1 => {
                                    let _ = writeln!(
                                        src,
                                        "    DENSITY = {};",
                                        coerce(expr, ty, &Type::Float)
                                    );
                                }
                                2 => {
                                    let _ = writeln!(
                                        src,
                                        "    EMISSION = {};",
                                        coerce(expr, ty, &Type::Vec3)
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }

        src.push_str("}\n");
        Ok(src)
    }

    /// Compile this visual graph into valid WGSL.
    pub fn compile_wgsl(&self) -> Result<String, ShaderCompileError> {
        let gdshader = self.to_gdshader()?;
        compile_gdshader_to_wgsl(&gdshader)
    }

    /// Compile this visual graph into a full `CompiledShader` with reflection and pipeline state.
    pub fn compile(&self) -> Result<CompiledShader, ShaderCompileError> {
        let gdshader = self.to_gdshader()?;
        compile_gdshader(&gdshader)
    }

    fn resolve_input(
        &self,
        node_idx: usize,
        input_port: usize,
        port_map: &BTreeMap<(usize, usize), (String, Type)>,
    ) -> Option<(String, Type)> {
        for &((from_node, from_port), (to_node, to_port)) in &self.connections {
            if to_node == node_idx
                && to_port == input_port
                && let Some(entry) = port_map.get(&(from_node, from_port))
            {
                return Some(entry.clone());
            }
        }
        None
    }

    /// Kahn topological sort with connection bounds and cycle validation.
    fn topological_sort(&self) -> Result<Vec<usize>, ShaderCompileError> {
        let n = self.nodes.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indegree: Vec<usize> = vec![0; n];

        for &((from_node, _), (to_node, _)) in &self.connections {
            if from_node >= n || to_node >= n {
                return Err(ShaderCompileError::InvalidNodeConnection(format!(
                    "Node index out of bounds: ({from_node} -> {to_node}) with {n} nodes"
                )));
            }
            if from_node == to_node {
                return Err(ShaderCompileError::InvalidNodeConnection(format!(
                    "Self-loop on node {from_node}"
                )));
            }
            if !adj[from_node].contains(&to_node) {
                adj[from_node].push(to_node);
                indegree[to_node] += 1;
            }
        }

        // Ensure output master nodes are scheduled after non-output nodes even if unconnected.
        let mut queue = VecDeque::new();
        for (i, deg) in indegree.iter().enumerate() {
            if *deg == 0 && !is_output_node(&self.nodes[i]) {
                queue.push_back(i);
            }
        }
        for (i, deg) in indegree.iter().enumerate() {
            if *deg == 0 && is_output_node(&self.nodes[i]) {
                queue.push_back(i);
            }
        }

        let mut order = Vec::with_capacity(n);
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    queue.push_back(v);
                }
            }
        }

        if order.len() != n {
            return Err(ShaderCompileError::InvalidNodeConnection(
                "Cycle detected in VisualShaderGraph".into(),
            ));
        }

        Ok(order)
    }
}

const fn is_output_node(node: &VisualShaderNode) -> bool {
    matches!(
        node,
        VisualShaderNode::OutputSpatial
            | VisualShaderNode::OutputCanvasItem
            | VisualShaderNode::OutputSky
            | VisualShaderNode::OutputParticles
            | VisualShaderNode::OutputFog
    )
}

fn fmt_f32(v: f32) -> String {
    if !v.is_finite() {
        return "0.0".into();
    }
    let s = format!("{v:.6}");
    let trimmed = s.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_string()
    }
}

fn float_compat_type(ty: &Type) -> Type {
    match ty {
        Type::Vec2 | Type::Ivec2 | Type::Uvec2 | Type::Bvec2 => Type::Vec2,
        Type::Vec3 | Type::Ivec3 | Type::Uvec3 | Type::Bvec3 => Type::Vec3,
        Type::Vec4 | Type::Ivec4 | Type::Uvec4 | Type::Bvec4 => Type::Vec4,
        _ => Type::Float,
    }
}

fn widest_float_type(a: Option<&Type>, b: Option<&Type>) -> Type {
    let rank = |t: Option<&Type>| match t {
        Some(Type::Vec4) => 4,
        Some(Type::Vec3) => 3,
        Some(Type::Vec2) => 2,
        _ => 1,
    };
    match rank(a).max(rank(b)) {
        4 => Type::Vec4,
        3 => Type::Vec3,
        2 => Type::Vec2,
        _ => Type::Float,
    }
}

fn zero_for(ty: &Type) -> String {
    match ty {
        Type::Bool => "false".into(),
        Type::Int => "0".into(),
        Type::Uint => "0u".into(),
        Type::Float => "0.0".into(),
        Type::Vec2 => "vec2(0.0)".into(),
        Type::Vec3 => "vec3(0.0)".into(),
        Type::Vec4 => "vec4(0.0)".into(),
        Type::Ivec2 => "ivec2(0)".into(),
        Type::Ivec3 => "ivec3(0)".into(),
        Type::Ivec4 => "ivec4(0)".into(),
        Type::Uvec2 => "uvec2(0u)".into(),
        Type::Uvec3 => "uvec3(0u)".into(),
        Type::Uvec4 => "uvec4(0u)".into(),
        Type::Mat2 => "mat2(1.0)".into(),
        Type::Mat3 => "mat3(1.0)".into(),
        Type::Mat4 => "mat4(1.0)".into(),
        _ => "0.0".into(),
    }
}

fn one_for(ty: &Type) -> String {
    match ty {
        Type::Vec2 => "vec2(1.0)".into(),
        Type::Vec3 => "vec3(1.0)".into(),
        Type::Vec4 => "vec4(1.0)".into(),
        _ => "1.0".into(),
    }
}

fn coerce(expr: &str, from: &Type, to: &Type) -> String {
    if from == to {
        return expr.to_string();
    }
    match (from, to) {
        (Type::Float, Type::Vec2) => format!("vec2({expr})"),
        (Type::Float, Type::Vec3) => format!("vec3({expr})"),
        (Type::Float, Type::Vec4) => format!("vec4({expr}, {expr}, {expr}, 1.0)"),
        (Type::Vec2, Type::Float) => format!("({expr}).x"),
        (Type::Vec2, Type::Vec3) => format!("vec3({expr}, 0.0)"),
        (Type::Vec2, Type::Vec4) => format!("vec4({expr}, 0.0, 1.0)"),
        (Type::Vec3, Type::Float) => format!("({expr}).x"),
        (Type::Vec3, Type::Vec2) => format!("({expr}).xy"),
        (Type::Vec3, Type::Vec4) => format!("vec4({expr}, 1.0)"),
        (Type::Vec4, Type::Float) => format!("({expr}).x"),
        (Type::Vec4, Type::Vec2) => format!("({expr}).xy"),
        (Type::Vec4, Type::Vec3) => format!("({expr}).xyz"),
        (Type::Float, Type::Bool) => format!("(({expr}) > 0.5)"),
        (Type::Bool, Type::Float) => format!("(({expr}) ? 1.0 : 0.0)"),
        (Type::Int, Type::Float) | (Type::Uint, Type::Float) => format!("float({expr})"),
        (Type::Float, Type::Int) => format!("int({expr})"),
        (Type::Float, Type::Uint) => format!("uint({expr})"),
        _ => expr.to_string(),
    }
}

fn builtin_input_type(st: ShaderType, name: &str) -> Type {
    match (st, name) {
        (_, "TIME" | "DELTA" | "LIFETIME" | "SDF" | "PI" | "TAU" | "E") => Type::Float,
        (_, "UV" | "UV2" | "SCREEN_UV" | "SKY_COORDS" | "VIEWPORT_SIZE" | "TEXTURE_PIXEL_SIZE") => {
            Type::Vec2
        }
        (
            _,
            "NORMAL"
            | "VIEW"
            | "EYEDIR"
            | "VELOCITY"
            | "WORLD_POSITION"
            | "OBJECT_POSITION"
            | "UVW"
            | "SIZE"
            | "POSITION"
            | "TANGENT"
            | "BINORMAL"
            | "ATTRACTOR_FORCE"
            | "CAMERA_POSITION_WORLD"
            | "LIGHT0_DIRECTION",
        ) => Type::Vec3,
        (ShaderType::CanvasItem, "VERTEX") => Type::Vec2,
        (ShaderType::Spatial, "VERTEX") => Type::Vec3,
        (_, "COLOR" | "FRAGCOORD" | "CUSTOM") => Type::Vec4,
        (_, "ACTIVE" | "FRONT_FACING" | "AT_CUBEMAP_PASS") => Type::Bool,
        _ => Type::Float,
    }
}

const fn default_uv_for_domain(st: ShaderType) -> &'static str {
    match st {
        ShaderType::Spatial | ShaderType::CanvasItem => "UV",
        ShaderType::Sky => "SKY_COORDS",
        ShaderType::Particles => "CUSTOM.xy",
        ShaderType::Fog => "UVW.xy",
    }
}

const fn default_screen_uv_for_domain(st: ShaderType) -> &'static str {
    match st {
        ShaderType::Spatial | ShaderType::CanvasItem | ShaderType::Sky => "SCREEN_UV",
        ShaderType::Particles => "CUSTOM.xy",
        ShaderType::Fog => "UVW.xy",
    }
}

const fn default_normal_for_domain(st: ShaderType) -> &'static str {
    match st {
        ShaderType::Spatial | ShaderType::CanvasItem => "NORMAL",
        ShaderType::Sky => "vec3(0.0, 1.0, 0.0)",
        ShaderType::Particles => "vec3(0.0, 1.0, 0.0)",
        ShaderType::Fog => "normalize(WORLD_POSITION + vec3(0.0001))",
    }
}

const fn default_view_for_domain(st: ShaderType) -> &'static str {
    match st {
        ShaderType::Spatial => "VIEW",
        ShaderType::Sky => "(-EYEDIR)",
        ShaderType::CanvasItem | ShaderType::Particles | ShaderType::Fog => "vec3(0.0, 0.0, 1.0)",
    }
}
