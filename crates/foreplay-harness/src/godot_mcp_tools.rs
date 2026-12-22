//! Godot 4 Subsystem MCP & JSON-RPC 2.0 Agent Tools (`foreplay-harness::godot_mcp_tools`).
//!
//! Licensed under `GPL-3.0-only`.
//!
//! Mirrors `EditorNode3DGizmo` / Godot MCP Agent API tool contracts (`AGENTS.md`), exposing:
//! - `nav_bake_tile` & `nav_find_path` (`foreplay_core::{bake_navmesh, bake_tiled_navmesh, NavMapQuery, NavCrowdManager}`)
//! - `csg_boolean_op` (`foreplay_core::csg::{csg_boolean, CsgPrimitive}`)
//! - `gdshader_compile_and_reflect` (`foreplay_render::shader::compile_gdshader` full AST/WGSL reflection)
//! - `physics_step_character` & `physics_raycast_3d` (`foreplay_physics::{CharacterBody3D, RapierSpace3D}`)
//! - `curve3d_sample_and_noise` (`foreplay_ir::curves_noise::{Curve3D, FastNoiseLite}`)

use crate::rpc::RpcError;
use bevy_math::{EulerRot, Mat4, Quat, Vec3};
use foreplay_core::csg::{CsgOperation, CsgPolygonMode, CsgPrimitive, csg_boolean};
use foreplay_core::nav_baker::{NavBakeConfig, NavGeometryInput, bake_navmesh, bake_tiled_navmesh};
use foreplay_core::nav_crowd::{
    CrowdAgent, NavCrowdManager, NavLinkKind, NavMapQuery, NavWaypoint, NavigationLayers,
    NavigationLink3D,
};
use foreplay_core::navigation::NavMesh3D;
use foreplay_ir::NodeId;
use foreplay_ir::curves_noise::{Curve3D, FastNoiseLite, FractalType};
use foreplay_physics::{
    BodyType, CharacterBody3D, Collider3D, PhysicsWorldState, RapierSpace3D, RigidBodyConfig3D,
    ShapeConfig3D, StaticAabb,
};
use foreplay_render::shader::{
    BlendMode, CompiledShader, CompiledUniform, CompiledVarying, RenderPipelineState,
    SamplerFilter, SamplerRepeat, UniformHint, UniformScope, compile_gdshader,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Canonical names of the Godot MCP / JSON-RPC subsystem tools.
pub const GODOT_MCP_TOOLS: [&str; 7] = [
    "nav_bake_tile",
    "nav_find_path",
    "csg_boolean_op",
    "gdshader_compile_and_reflect",
    "physics_step_character",
    "physics_raycast_3d",
    "curve3d_sample_and_noise",
];

/// Returns JSON Schema metadata for all 7 Godot subsystem MCP tools.
#[must_use]
pub fn godot_mcp_tool_schemas() -> Value {
    json!([
        {
            "name": "foreplay/nav_bake_tile",
            "description": "Bake a Recast-style voxel NavMesh3D (single mesh or tiled chunks) from triangle geometry.",
            "inputSchema": {
                "type": "object",
                "required": ["vertices", "triangles"],
                "properties": {
                    "vertices": { "type": "array" },
                    "triangles": { "type": "array" },
                    "cell_size": { "type": "number" },
                    "cell_height": { "type": "number" },
                    "tile_size": { "type": "integer" }
                }
            }
        },
        {
            "name": "foreplay/nav_find_path",
            "description": "Solve layered NavMesh pathfinding with off-mesh links and optional RVO2/ORCA crowd simulation step.",
            "inputSchema": {
                "type": "object",
                "required": ["start", "target"],
                "properties": {
                    "polygons": { "type": "array" },
                    "geometry": { "type": "object" },
                    "start": { "type": "array" },
                    "target": { "type": "array" },
                    "agent_layers": { "type": "integer" },
                    "links": { "type": "array" },
                    "crowd_agents": { "type": "array" }
                }
            }
        },
        {
            "name": "foreplay/csg_boolean_op",
            "description": "Evaluate CSG boolean solid geometry (union, intersection, subtraction) between primitives.",
            "inputSchema": {
                "type": "object",
                "required": ["op", "a", "b"],
                "properties": {
                    "op": { "type": "string", "enum": ["union", "intersection", "subtraction"] },
                    "a": { "type": "object" },
                    "b": { "type": "object" },
                    "a_transform": { "type": "object" },
                    "b_transform": { "type": "object" }
                }
            }
        },
        {
            "name": "foreplay/gdshader_compile_and_reflect",
            "description": "Compile Godot 4 .gdshader source to WGSL across all 5 domains and reflect AST uniforms, UBO offsets, render_state, stage_mask, and varyings.",
            "inputSchema": {
                "type": "object",
                "required": ["source"],
                "properties": {
                    "source": { "type": "string" }
                }
            }
        },
        {
            "name": "foreplay/physics_step_character",
            "description": "Step a Godot 4 CharacterBody3D via move_and_slide against static AABBs and floor plane.",
            "inputSchema": {
                "type": "object",
                "required": ["position", "velocity"],
                "properties": {
                    "position": { "type": "array" },
                    "velocity": { "type": "array" },
                    "dt": { "type": "number" },
                    "steps": { "type": "integer" },
                    "static_aabbs": { "type": "array" }
                }
            }
        },
        {
            "name": "foreplay/physics_raycast_3d",
            "description": "Cast a 3D ray inside a RapierSpace3D physics world and return closest collider hit.",
            "inputSchema": {
                "type": "object",
                "required": ["from", "to", "bodies"],
                "properties": {
                    "from": { "type": "array" },
                    "to": { "type": "array" },
                    "bodies": { "type": "array" },
                    "collision_mask": { "type": "integer" }
                }
            }
        },
        {
            "name": "foreplay/curve3d_sample_and_noise",
            "description": "Evaluate a cubic Bezier Curve3D arc-length spline and deterministic 3D FBM procedural noise.",
            "inputSchema": {
                "type": "object",
                "required": ["points"],
                "properties": {
                    "points": { "type": "array" },
                    "sample_count": { "type": "integer" },
                    "noise": { "type": "object" }
                }
            }
        }
    ])
}

/// Dispatches any `godot_mcp_tools` action by short name or `"foreplay/<name>"`.
pub fn dispatch_godot_mcp_tool(method: &str, params: &Value) -> Result<Value, RpcError> {
    let short = method.strip_prefix("foreplay/").unwrap_or(method);
    match short {
        "nav_bake_tile" => handle_nav_bake_tile(params),
        "nav_find_path" => handle_nav_find_path(params),
        "csg_boolean_op" => handle_csg_boolean_op(params),
        "gdshader_compile_and_reflect" => handle_gdshader_compile_and_reflect(params),
        "physics_step_character" => handle_physics_step_character(params),
        "physics_raycast_3d" => handle_physics_raycast_3d(params),
        "curve3d_sample_and_noise" => handle_curve3d_sample_and_noise(params),
        _ => Err(RpcError::method_not_found(method)),
    }
}

// ============================================================================
// 1. Navigation Baking & Pathfinding / ORCA Crowd Tools
// ============================================================================

#[derive(Deserialize)]
struct NavGeometrySpec {
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[usize; 3]>,
}

#[derive(Deserialize)]
struct NavBakeParams {
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[usize; 3]>,
    #[serde(default)]
    cell_size: Option<f32>,
    #[serde(default)]
    cell_height: Option<f32>,
    #[serde(default)]
    agent_radius: Option<f32>,
    #[serde(default)]
    agent_height: Option<f32>,
    #[serde(default)]
    agent_max_climb: Option<f32>,
    #[serde(default)]
    agent_max_slope_deg: Option<f32>,
    #[serde(default)]
    tile_size: Option<usize>,
    #[serde(default)]
    border_size: Option<usize>,
    #[serde(default)]
    tile_coords: Option<[i32; 2]>,
}

fn build_nav_config(req: &NavBakeParams) -> NavBakeConfig {
    let mut cfg = NavBakeConfig::default();
    if let Some(v) = req.cell_size {
        cfg.cell_size = v;
    }
    if let Some(v) = req.cell_height {
        cfg.cell_height = v;
    }
    if let Some(v) = req.agent_radius {
        cfg.agent_radius = v;
    }
    if let Some(v) = req.agent_height {
        cfg.agent_height = v;
    }
    if let Some(v) = req.agent_max_climb {
        cfg.agent_max_climb = v;
    }
    if let Some(v) = req.agent_max_slope_deg {
        cfg.agent_max_slope_deg = v;
    }
    if let Some(v) = req.tile_size {
        cfg.tile_size = v;
    }
    if let Some(v) = req.border_size {
        cfg.border_size = v;
    }
    cfg
}

fn navmesh_to_polygons(nav: &NavMesh3D) -> Vec<Vec<[f32; 3]>> {
    nav.polygons
        .iter()
        .map(|poly| poly.iter().map(|&vi| nav.vertices[vi]).collect())
        .collect()
}

/// MCP tool `nav_bake_tile`: voxel-bakes input triangle geometry into convex `NavMesh3D` polygons.
pub fn handle_nav_bake_tile(params: &Value) -> Result<Value, RpcError> {
    let req: NavBakeParams = serde_json::from_value(params.clone())
        .map_err(|e| RpcError::invalid_params(format!("invalid nav_bake_tile params: {e}")))?;

    let mut geom = NavGeometryInput::new();
    geom.add_mesh(&req.vertices, &req.triangles);

    let cfg = build_nav_config(&req);

    if cfg.tile_size > 0 {
        let tiled = bake_tiled_navmesh(&geom, &cfg)
            .map_err(|e| RpcError::invalid_params(format!("navmesh tiled bake failed: {e}")))?;
        let nav = tiled.to_nav_mesh();
        let selected_tile_polys = req.tile_coords.map(|[tx, tz]| {
            tiled
                .tiles
                .get(&(tx, tz))
                .map(|tile| {
                    tile.poly_mesh
                        .polygons
                        .iter()
                        .map(|p| p.iter().map(|&vi| tile.poly_mesh.vertices[vi]).collect())
                        .collect::<Vec<Vec<[f32; 3]>>>()
                })
                .unwrap_or_default()
        });
        let polygons = selected_tile_polys.unwrap_or_else(|| navmesh_to_polygons(&nav));
        Ok(json!({
            "tiled": true,
            "tile_count": tiled.tiles.len(),
            "tiles_x": tiled.tiles_x,
            "tiles_z": tiled.tiles_z,
            "polygon_count": polygons.len(),
            "vertex_count": nav.vertices.len(),
            "polygons": polygons,
        }))
    } else {
        let res = bake_navmesh(&geom, &cfg)
            .map_err(|e| RpcError::invalid_params(format!("navmesh bake failed: {e}")))?;
        let polygons = navmesh_to_polygons(&res.nav_mesh);
        Ok(json!({
            "tiled": false,
            "tile_count": 1,
            "polygon_count": polygons.len(),
            "vertex_count": res.nav_mesh.vertices.len(),
            "region_count": res.contours.contours.len(),
            "polygons": polygons,
        }))
    }
}

#[derive(Deserialize)]
struct NavLinkSpec {
    id: u64,
    from: [f32; 3],
    to: [f32; 3],
    #[serde(default = "default_true")]
    bidirectional: bool,
    #[serde(default = "default_layer_one")]
    layers: u32,
    #[serde(default)]
    enter_cost: Option<f32>,
    #[serde(default)]
    travel_cost: Option<f32>,
    #[serde(default)]
    kind: Option<String>,
}

#[derive(Deserialize)]
struct NavCrowdAgentSpec {
    id: u64,
    position: [f32; 3],
    preferred_velocity: [f32; 3],
    #[serde(default = "default_agent_radius")]
    radius: f32,
    #[serde(default = "default_agent_speed")]
    max_speed: f32,
}

#[derive(Deserialize)]
struct NavFindPathParams {
    #[serde(default)]
    polygons: Option<Vec<Vec<[f32; 3]>>>,
    #[serde(default)]
    geometry: Option<NavGeometrySpec>,
    start: [f32; 3],
    target: [f32; 3],
    #[serde(default = "default_layer_one")]
    agent_layers: u32,
    #[serde(default)]
    links: Vec<NavLinkSpec>,
    #[serde(default)]
    crowd_agents: Vec<NavCrowdAgentSpec>,
    #[serde(default)]
    crowd_steps: usize,
    #[serde(default = "default_dt")]
    dt: f32,
}

fn default_true() -> bool {
    true
}

fn default_layer_one() -> u32 {
    1
}

fn default_agent_radius() -> f32 {
    0.4
}

fn default_agent_speed() -> f32 {
    4.0
}

fn default_dt() -> f32 {
    1.0 / 60.0
}

/// MCP tool `nav_find_path`: layered `NavMapQuery` pathfinding + `NavCrowdManager` RVO2 simulation.
pub fn handle_nav_find_path(params: &Value) -> Result<Value, RpcError> {
    let req: NavFindPathParams = serde_json::from_value(params.clone())
        .map_err(|e| RpcError::invalid_params(format!("invalid nav_find_path params: {e}")))?;

    let mut nav = NavMesh3D::new();
    if let Some(polys) = req.polygons {
        for poly in polys {
            nav.add_polygon(poly);
        }
    } else if let Some(geom_spec) = req.geometry {
        let mut geom = NavGeometryInput::new();
        geom.add_mesh(&geom_spec.vertices, &geom_spec.triangles);
        let cfg = NavBakeConfig::default();
        let res = bake_navmesh(&geom, &cfg)
            .map_err(|e| RpcError::invalid_params(format!("navmesh auto-bake failed: {e}")))?;
        nav = res.nav_mesh;
    } else {
        return Err(RpcError::invalid_params(
            "nav_find_path requires either 'polygons' or 'geometry'",
        ));
    }

    let mut map_query = NavMapQuery::new(&nav);
    for link_spec in req.links {
        let kind = match link_spec.kind.as_deref() {
            Some("ladder") => NavLinkKind::Ladder,
            Some("drop") => NavLinkKind::Drop,
            Some("portal") => NavLinkKind::Portal,
            _ => NavLinkKind::Jump,
        };
        let mut link = NavigationLink3D::new(
            link_spec.id,
            Vec3::from_array(link_spec.from),
            Vec3::from_array(link_spec.to),
        )
        .with_bidirectional(link_spec.bidirectional)
        .with_layers(NavigationLayers(link_spec.layers))
        .with_kind(kind);
        if let (Some(ec), Some(tc)) = (link_spec.enter_cost, link_spec.travel_cost) {
            link = link.with_costs(ec, tc);
        }
        map_query.add_link(link);
    }

    let path_opt = map_query.find_path_with_links(
        Vec3::from_array(req.start),
        Vec3::from_array(req.target),
        NavigationLayers(req.agent_layers),
    );

    let (found, waypoints_json, off_mesh_links_used, total_length) = match path_opt {
        Some(path) => {
            let pts = path.positions();
            let mut len = 0.0_f32;
            for w in pts.windows(2) {
                len += w[0].distance(w[1]);
            }
            let links_used = path
                .waypoints
                .iter()
                .filter(|w| matches!(w, NavWaypoint::OffMeshLink { .. }))
                .count();
            let coords: Vec<[f32; 3]> = pts.iter().map(Vec3::to_array).collect();
            (true, coords, links_used, len)
        }
        None => (false, Vec::new(), 0, 0.0),
    };

    let mut crowd_out = Vec::new();
    if !req.crowd_agents.is_empty() {
        let mut crowd = NavCrowdManager::new();
        for spec in req.crowd_agents {
            let mut agent = CrowdAgent::new(
                spec.id,
                Vec3::from_array(spec.position),
                spec.radius,
                spec.max_speed,
            );
            agent.preferred_velocity = Vec3::from_array(spec.preferred_velocity);
            crowd.add_agent(agent);
        }
        let steps = req.crowd_steps.clamp(1, 512);
        let dt = req.dt.clamp(1e-4, 0.25);
        for _ in 0..steps {
            crowd.step(dt);
        }
        for a in &crowd.agents {
            crowd_out.push(json!({
                "id": a.id,
                "position": a.position.to_array(),
                "velocity": a.velocity.to_array(),
            }));
        }
    }

    Ok(json!({
        "found": found,
        "waypoint_count": waypoints_json.len(),
        "waypoints": waypoints_json,
        "off_mesh_links_used": off_mesh_links_used,
        "total_length": total_length,
        "crowd_agents": crowd_out,
    }))
}

// ============================================================================
// 2. CSG Boolean Solid Geometry Tool
// ============================================================================

#[derive(Deserialize, Default)]
struct CsgTransformSpec {
    #[serde(default)]
    position: Option<[f32; 3]>,
    #[serde(default)]
    euler_deg: Option<[f32; 3]>,
    #[serde(default)]
    scale: Option<[f32; 3]>,
}

impl CsgTransformSpec {
    fn to_mat4(&self) -> Mat4 {
        let pos = Vec3::from_array(self.position.unwrap_or([0.0, 0.0, 0.0]));
        let deg = self.euler_deg.unwrap_or([0.0, 0.0, 0.0]);
        let rot = Quat::from_euler(
            EulerRot::YXZ,
            deg[1].to_radians(),
            deg[0].to_radians(),
            deg[2].to_radians(),
        );
        let scale = Vec3::from_array(self.scale.unwrap_or([1.0, 1.0, 1.0]));
        Mat4::from_scale_rotation_translation(scale, rot, pos)
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum CsgPrimitiveSpec {
    Box {
        size: [f32; 3],
    },
    Sphere {
        radius: f32,
        #[serde(default = "default_radial")]
        radial_segments: usize,
        #[serde(default = "default_rings")]
        rings: usize,
    },
    Cylinder {
        radius: f32,
        height: f32,
        #[serde(default = "default_sides")]
        sides: usize,
        #[serde(default)]
        cone: bool,
    },
    Torus {
        inner_radius: f32,
        outer_radius: f32,
        #[serde(default = "default_sides")]
        sides: usize,
        #[serde(default = "default_ring_segs")]
        ring_segments: usize,
    },
    Polygon {
        points: Vec<[f32; 2]>,
        depth: f32,
    },
}

fn default_radial() -> usize {
    16
}

fn default_rings() -> usize {
    8
}

fn default_sides() -> usize {
    16
}

fn default_ring_segs() -> usize {
    8
}

impl CsgPrimitiveSpec {
    fn to_primitive(&self) -> CsgPrimitive {
        match self {
            Self::Box { size } => CsgPrimitive::Box {
                size: Vec3::from_array(*size),
            },
            Self::Sphere {
                radius,
                radial_segments,
                rings,
            } => CsgPrimitive::Sphere {
                radius: *radius,
                radial_segments: *radial_segments,
                rings: *rings,
            },
            Self::Cylinder {
                radius,
                height,
                sides,
                cone,
            } => CsgPrimitive::Cylinder {
                radius: *radius,
                height: *height,
                sides: *sides,
                cone: *cone,
            },
            Self::Torus {
                inner_radius,
                outer_radius,
                sides,
                ring_segments,
            } => CsgPrimitive::Torus {
                inner_radius: *inner_radius,
                outer_radius: *outer_radius,
                sides: *sides,
                ring_segments: *ring_segments,
            },
            Self::Polygon { points, depth } => CsgPrimitive::Polygon {
                points: points.clone(),
                depth: *depth,
                mode: CsgPolygonMode::Depth,
            },
        }
    }
}

#[derive(Deserialize)]
struct CsgBooleanParams {
    op: String,
    a: CsgPrimitiveSpec,
    b: CsgPrimitiveSpec,
    #[serde(default)]
    a_transform: CsgTransformSpec,
    #[serde(default)]
    b_transform: CsgTransformSpec,
    #[serde(default = "default_true")]
    include_mesh: bool,
}

/// MCP tool `csg_boolean_op`: evaluates `Union`/`Intersection`/`Subtraction` via `foreplay_core::csg`.
pub fn handle_csg_boolean_op(params: &Value) -> Result<Value, RpcError> {
    let req: CsgBooleanParams = serde_json::from_value(params.clone())
        .map_err(|e| RpcError::invalid_params(format!("invalid csg_boolean_op params: {e}")))?;

    let op = match req.op.to_ascii_lowercase().as_str() {
        "union" => CsgOperation::Union,
        "intersection" | "intersect" => CsgOperation::Intersection,
        "subtraction" | "subtract" | "difference" => CsgOperation::Subtraction,
        other => {
            return Err(RpcError::invalid_params(format!(
                "unsupported CSG op '{other}'; expected union, intersection, or subtraction"
            )));
        }
    };

    let prim_a = req.a.to_primitive();
    let prim_b = req.b.to_primitive();
    let mat_a = req.a_transform.to_mat4();
    let mat_b = req.b_transform.to_mat4();

    let mesh = csg_boolean(&prim_a, mat_a, &prim_b, mat_b, op);
    let mut out = json!({
        "op": format!("{op:?}"),
        "triangle_count": mesh.triangle_count(),
        "vertex_count": mesh.positions.len(),
        "index_count": mesh.indices.len(),
        "is_watertight": mesh.is_watertight(),
        "signed_volume": mesh.signed_volume(),
    });

    if req.include_mesh {
        out["positions"] = json!(mesh.positions);
        out["normals"] = json!(mesh.normals);
        out["indices"] = json!(mesh.indices);
    }
    Ok(out)
}

// ============================================================================
// 3. `.gdshader` Compile & Reflection Tool
// ============================================================================

#[derive(Serialize)]
struct ReflectedUniform {
    name: String,
    uniform_type: String,
    scope: &'static str,
    hint: String,
    hints: Vec<String>,
    default_value: Option<String>,
    group: Option<String>,
    binding: u32,
    sampler_binding: Option<u32>,
    byte_offset: Option<u32>,
    byte_size: Option<u32>,
}

#[derive(Serialize)]
struct ReflectedVarying {
    name: String,
    varying_type: String,
    interpolation: &'static str,
    first_location: u32,
    location_count: u32,
}

/// Formats a typed [`UniformHint`] back to its canonical `.gdshader` hint string.
#[must_use]
pub fn format_uniform_hint(hint: &UniformHint) -> String {
    match hint {
        UniformHint::None => "none".to_string(),
        UniformHint::Range { min, max, step } => match step {
            Some(s) => format!("hint_range({min}, {max}, {s})"),
            None => format!("hint_range({min}, {max})"),
        },
        UniformHint::SourceColor => "source_color".to_string(),
        UniformHint::DefaultWhite => "hint_default_white".to_string(),
        UniformHint::DefaultBlack => "hint_default_black".to_string(),
        UniformHint::DefaultTransparent => "hint_default_transparent".to_string(),
        UniformHint::Normal => "hint_normal".to_string(),
        UniformHint::RoughnessR => "hint_roughness_r".to_string(),
        UniformHint::RoughnessG => "hint_roughness_g".to_string(),
        UniformHint::RoughnessB => "hint_roughness_b".to_string(),
        UniformHint::RoughnessA => "hint_roughness_a".to_string(),
        UniformHint::RoughnessNormal => "hint_roughness_normal".to_string(),
        UniformHint::RoughnessGray => "hint_roughness_gray".to_string(),
        UniformHint::Anisotropy => "hint_anisotropy".to_string(),
        UniformHint::ScreenTexture => "hint_screen_texture".to_string(),
        UniformHint::DepthTexture => "hint_depth_texture".to_string(),
        UniformHint::NormalRoughnessTexture => "hint_normal_roughness_texture".to_string(),
        UniformHint::Filter(f) => match f {
            SamplerFilter::Default => "filter_default",
            SamplerFilter::Nearest => "filter_nearest",
            SamplerFilter::Linear => "filter_linear",
            SamplerFilter::NearestMipmap => "filter_nearest_mipmap",
            SamplerFilter::LinearMipmap => "filter_linear_mipmap",
            SamplerFilter::NearestMipmapAnisotropic => "filter_nearest_mipmap_anisotropic",
            SamplerFilter::LinearMipmapAnisotropic => "filter_linear_mipmap_anisotropic",
        }
        .to_string(),
        UniformHint::Repeat(r) => match r {
            SamplerRepeat::Default => "repeat_default",
            SamplerRepeat::Enable => "repeat_enable",
            SamplerRepeat::Disable => "repeat_disable",
        }
        .to_string(),
        UniformHint::InstanceIndex(idx) => format!("instance_index({idx})"),
        UniformHint::Multiple(items) => items
            .iter()
            .map(format_uniform_hint)
            .collect::<Vec<_>>()
            .join(", "),
    }
}

fn reflect_uniform(u: &CompiledUniform) -> ReflectedUniform {
    let hints: Vec<String> = u.hints.raw_hints.iter().map(format_uniform_hint).collect();
    let hint = format_uniform_hint(&u.hints.primary_hint());
    let scope = match u.scope {
        UniformScope::Material => "material",
        UniformScope::Global => "global",
        UniformScope::Instance => "instance",
    };
    ReflectedUniform {
        name: u.name.clone(),
        uniform_type: u.uniform_type.to_gdshader_type(),
        scope,
        hint,
        hints,
        default_value: u.default_value.clone(),
        group: u.group.clone(),
        binding: u.binding,
        sampler_binding: u.sampler_binding,
        byte_offset: u.byte_offset,
        byte_size: u.byte_size,
    }
}

fn reflect_varying(v: &CompiledVarying) -> ReflectedVarying {
    ReflectedVarying {
        name: v.name.clone(),
        varying_type: v.ty.to_gdshader_name(),
        interpolation: match v.interpolation {
            foreplay_render::shader::InterpQualifier::Smooth => "smooth",
            foreplay_render::shader::InterpQualifier::Flat => "flat",
        },
        first_location: v.first_location,
        location_count: v.location_count,
    }
}

fn reflect_render_state(state: &RenderPipelineState) -> Value {
    let blend_mode = match state.blend_mode {
        BlendMode::Mix => "mix",
        BlendMode::Add => "add",
        BlendMode::Sub => "sub",
        BlendMode::Mul => "mul",
        BlendMode::PremulAlpha => "premul_alpha",
    };
    json!({
        "cull_mode": format!("{:?}", state.cull_mode).to_ascii_lowercase(),
        "blend_mode": blend_mode,
        "depth_draw": format!("{:?}", state.depth_draw).to_ascii_lowercase(),
        "depth_test_disabled": state.depth_test_disabled,
        "depth_prepass_alpha": state.depth_prepass_alpha,
        "depth_write_enabled": state.wgpu_depth_write_enabled(),
        "unshaded": state.unshaded,
        "world_vertex_coords": state.world_vertex_coords,
        "vertex_lighting": state.vertex_lighting,
        "skip_vertex_transform": state.skip_vertex_transform,
        "diffuse_mode": format!("{:?}", state.diffuse_mode).to_ascii_lowercase(),
        "specular_mode": format!("{:?}", state.specular_mode).to_ascii_lowercase(),
        "specular_occlusion_disabled": state.specular_occlusion_disabled,
        "wireframe": state.wireframe,
        "light_only": state.light_only,
        "keep_data": state.keep_data,
        "disable_force": state.disable_force,
        "disable_velocity": state.disable_velocity,
        "collision_use_scale": state.collision_use_scale,
        "use_half_res_pass": state.use_half_res_pass,
        "use_quarter_res_pass": state.use_quarter_res_pass,
        "disable_fog": state.disable_fog,
        "raw_modes": state.raw_modes,
    })
}

/// MCP tool `gdshader_compile_and_reflect`: compiles `.gdshader` -> WGSL via `compile_gdshader`
/// across all 5 shader domains and reflects AST uniforms, UBO offsets, render state, stage mask,
/// and varyings.
pub fn handle_gdshader_compile_and_reflect(params: &Value) -> Result<Value, RpcError> {
    let source = params
        .get("source")
        .and_then(|v| v.as_str())
        .ok_or_else(|| RpcError::invalid_params("missing 'source' string"))?;

    let compiled: CompiledShader = compile_gdshader(source)
        .map_err(|e| RpcError::invalid_params(format!("gdshader compile error: {e}")))?;

    let uniforms: Vec<ReflectedUniform> = compiled.uniforms.iter().map(reflect_uniform).collect();
    let varyings: Vec<ReflectedVarying> = compiled.varyings.iter().map(reflect_varying).collect();
    let has_vertex_stage = compiled.entry_points.iter().any(|e| e == "vs_main");
    let has_fragment_stage = compiled.entry_points.iter().any(|e| e == "fs_main");
    let has_compute_stage = compiled
        .entry_points
        .iter()
        .any(|e| matches!(e.as_str(), "start_main" | "process_main" | "fog_main"));

    Ok(json!({
        "valid": true,
        "shader_type": compiled.shader_type.as_keyword(),
        "render_modes": compiled.pipeline_state.raw_modes,
        "render_state": reflect_render_state(&compiled.pipeline_state),
        "uniforms": uniforms,
        "ubo_layout": {
            "total_size_bytes": compiled.ubo_layout.total_size_bytes,
            "alignment_bytes": compiled.ubo_layout.alignment_bytes,
        },
        "varyings": varyings,
        "entry_points": compiled.entry_points,
        "stage_mask": {
            "vertex": compiled.usage.has_vertex_fn,
            "fragment": compiled.usage.has_fragment_fn,
            "light": compiled.usage.has_light_fn,
            "start": compiled.usage.has_start_fn,
            "process": compiled.usage.has_process_fn,
            "sky": compiled.usage.has_sky_fn,
            "fog": compiled.usage.has_fog_fn,
            "wgsl_vertex": has_vertex_stage,
            "wgsl_fragment": has_fragment_stage,
            "wgsl_compute": has_compute_stage,
        },
        "warnings": compiled.warnings,
        "wgsl": compiled.wgsl,
        "wgsl_bytes": compiled.wgsl.len(),
        "has_vertex_stage": has_vertex_stage,
        "has_fragment_stage": has_fragment_stage,
        "has_compute_stage": has_compute_stage,
    }))
}

// ============================================================================
// 4. Physics (`CharacterBody3D` + `RapierSpace3D` Raycast) Tools
// ============================================================================

#[derive(Deserialize)]
struct StaticAabbSpec {
    min: [f32; 3],
    max: [f32; 3],
    #[serde(default = "default_layer_one")]
    collision_layer: u32,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum CharacterColliderSpec {
    Sphere { radius: f32 },
    Aabb { half_extents: [f32; 3] },
}

#[derive(Deserialize)]
struct PhysicsStepCharacterParams {
    position: [f32; 3],
    velocity: [f32; 3],
    #[serde(default = "default_dt")]
    dt: f32,
    #[serde(default = "default_steps")]
    steps: usize,
    #[serde(default)]
    gravity: Option<[f32; 3]>,
    #[serde(default)]
    collider: Option<CharacterColliderSpec>,
    #[serde(default)]
    static_aabbs: Vec<StaticAabbSpec>,
    #[serde(default)]
    floor_max_angle_deg: Option<f32>,
    #[serde(default)]
    floor_snap_length: Option<f32>,
    #[serde(default)]
    floor_stop_on_slope: Option<bool>,
}

fn default_steps() -> usize {
    1
}

/// MCP tool `physics_step_character`: steps a Godot 4 [`CharacterBody3D`] against static AABBs.
pub fn handle_physics_step_character(params: &Value) -> Result<Value, RpcError> {
    let req: PhysicsStepCharacterParams = serde_json::from_value(params.clone()).map_err(|e| {
        RpcError::invalid_params(format!("invalid physics_step_character params: {e}"))
    })?;

    let collider = match req.collider {
        Some(CharacterColliderSpec::Sphere { radius }) => Collider3D::Sphere {
            radius: radius.max(0.05),
        },
        Some(CharacterColliderSpec::Aabb { half_extents }) => Collider3D::Aabb {
            half_extents: Vec3::from_array(half_extents),
        },
        None => Collider3D::Sphere { radius: 0.5 },
    };

    let char_id = NodeId::new(1, 1).ok_or_else(|| RpcError::internal("invalid NodeId"))?;
    let mut body = CharacterBody3D::new(char_id, Vec3::from_array(req.position), collider);
    body.velocity = Vec3::from_array(req.velocity);
    if let Some(deg) = req.floor_max_angle_deg {
        body.floor_max_angle = deg.to_radians();
    }
    if let Some(snap) = req.floor_snap_length {
        body.floor_snap_length = snap.max(0.0);
    }
    if let Some(stop) = req.floor_stop_on_slope {
        body.floor_stop_on_slope = stop;
    }

    let mut world = PhysicsWorldState::new();
    for aabb in req.static_aabbs {
        world.static_aabbs.push(StaticAabb {
            min: Vec3::from_array(aabb.min),
            max: Vec3::from_array(aabb.max),
            collision_layer: aabb.collision_layer,
        });
    }

    let grav = Vec3::from_array(req.gravity.unwrap_or([0.0, -9.81, 0.0]));
    let steps = req.steps.clamp(1, 600);
    let dt = req.dt.clamp(1e-4, 0.25);

    for _ in 0..steps {
        body.velocity += grav * dt;
        let _ = body.move_and_slide(dt, &world);
    }

    Ok(json!({
        "position": body.position.to_array(),
        "velocity": body.velocity.to_array(),
        "is_on_floor": body.is_on_floor(),
        "is_on_wall": body.is_on_wall(),
        "is_on_ceiling": body.is_on_ceiling(),
        "floor_normal": body.floor_normal().to_array(),
        "wall_normal": body.wall_normal().to_array(),
        "steps_run": steps,
    }))
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum RayBodyShapeSpec {
    Cuboid { half_extents: [f32; 3] },
    Ball { radius: f32 },
    CapsuleY { half_height: f32, radius: f32 },
    Cylinder { half_height: f32, radius: f32 },
}

#[derive(Deserialize)]
struct RayBodySpec {
    id: u32,
    position: [f32; 3],
    #[serde(default)]
    body_type: Option<String>,
    shape: RayBodyShapeSpec,
    #[serde(default = "default_layer_one")]
    collision_layer: u32,
    #[serde(default = "default_layer_one")]
    collision_mask: u32,
}

#[derive(Deserialize)]
struct PhysicsRaycastParams {
    from: [f32; 3],
    to: [f32; 3],
    #[serde(default)]
    bodies: Vec<RayBodySpec>,
    #[serde(default = "default_mask_all")]
    collision_mask: u32,
    #[serde(default)]
    exclude_ids: Vec<u32>,
}

fn default_mask_all() -> u32 {
    u32::MAX
}

/// MCP tool `physics_raycast_3d`: populates a [`RapierSpace3D`] and executes `direct_state().intersect_ray`.
pub fn handle_physics_raycast_3d(params: &Value) -> Result<Value, RpcError> {
    let req: PhysicsRaycastParams = serde_json::from_value(params.clone())
        .map_err(|e| RpcError::invalid_params(format!("invalid physics_raycast_3d params: {e}")))?;

    let mut space = RapierSpace3D::new();
    for b in req.bodies {
        let nid = NodeId::new(b.id, 1)
            .ok_or_else(|| RpcError::invalid_params(format!("invalid body id {}", b.id)))?;
        let bt = match b.body_type.as_deref() {
            Some("dynamic") => BodyType::Dynamic,
            Some("kinematic") => BodyType::KinematicPositionBased,
            _ => BodyType::Fixed,
        };
        let cfg = RigidBodyConfig3D {
            body_type: bt,
            position: Vec3::from_array(b.position),
            collision_layer: b.collision_layer,
            collision_mask: b.collision_mask,
            ..Default::default()
        };
        space.add_rigid_body(nid, &cfg);

        let shape = match b.shape {
            RayBodyShapeSpec::Cuboid { half_extents } => ShapeConfig3D::Cuboid {
                half_extents: Vec3::from_array(half_extents),
            },
            RayBodyShapeSpec::Ball { radius } => ShapeConfig3D::Ball { radius },
            RayBodyShapeSpec::CapsuleY {
                half_height,
                radius,
            } => ShapeConfig3D::CapsuleY {
                half_height,
                radius,
            },
            RayBodyShapeSpec::Cylinder {
                half_height,
                radius,
            } => ShapeConfig3D::Cylinder {
                half_height,
                radius,
            },
        };
        space.add_collider(nid, shape, 0.0, 0.5, b.collision_layer, b.collision_mask);
    }

    let exclude: Vec<NodeId> = req
        .exclude_ids
        .iter()
        .filter_map(|&id| NodeId::new(id, 1))
        .collect();

    let hit = space.direct_state().intersect_ray(
        Vec3::from_array(req.from),
        Vec3::from_array(req.to),
        req.collision_mask,
        &exclude,
    );

    match hit {
        Some(h) => Ok(json!({
            "hit": true,
            "body_id": h.body_id.map(|id| id.index),
            "point": h.point.to_array(),
            "normal": h.normal.to_array(),
            "distance": h.distance,
        })),
        None => Ok(json!({
            "hit": false,
            "body_id": Value::Null,
            "point": Value::Null,
            "normal": Value::Null,
            "distance": Value::Null,
        })),
    }
}

// ============================================================================
// 5. Curve3D Spline + Deterministic 3D FBM Procedural Noise Tool
// ============================================================================

#[derive(Deserialize)]
struct CurvePoint3DSpec {
    position: [f32; 3],
    #[serde(default)]
    in_tangent: Option<[f32; 3]>,
    #[serde(default)]
    out_tangent: Option<[f32; 3]>,
}

#[derive(Deserialize)]
struct NoiseConfigSpec {
    #[serde(default = "default_seed")]
    seed: i64,
    #[serde(default = "default_freq")]
    frequency: f32,
    #[serde(default = "default_octaves")]
    octaves: u32,
    #[serde(default = "default_lacunarity")]
    lacunarity: f32,
    #[serde(default = "default_gain")]
    gain: f32,
    #[serde(default = "default_amplitude")]
    amplitude: f32,
}

impl Default for NoiseConfigSpec {
    fn default() -> Self {
        Self {
            seed: 1337,
            frequency: 0.25,
            octaves: 3,
            lacunarity: 2.0,
            gain: 0.5,
            amplitude: 1.0,
        }
    }
}

fn default_seed() -> i64 {
    1337
}

fn default_freq() -> f32 {
    0.25
}

fn default_octaves() -> u32 {
    3
}

fn default_lacunarity() -> f32 {
    2.0
}

fn default_gain() -> f32 {
    0.5
}

fn default_amplitude() -> f32 {
    1.0
}

#[derive(Deserialize)]
struct CurveAndNoiseParams {
    points: Vec<CurvePoint3DSpec>,
    #[serde(default = "default_sample_count")]
    sample_count: usize,
    #[serde(default)]
    noise: NoiseConfigSpec,
}

fn default_sample_count() -> usize {
    8
}

/// MCP tool `curve3d_sample_and_noise`: evaluates a cubic Bezier `Curve3D` arc-length
/// spline and samples deterministic 3D FBM procedural noise (`FastNoiseLite`) along the curve.
pub fn handle_curve3d_sample_and_noise(params: &Value) -> Result<Value, RpcError> {
    let req: CurveAndNoiseParams = serde_json::from_value(params.clone()).map_err(|e| {
        RpcError::invalid_params(format!("invalid curve3d_sample_and_noise params: {e}"))
    })?;

    if req.points.len() < 2 {
        return Err(RpcError::invalid_params(
            "curve3d_sample_and_noise requires at least 2 control points",
        ));
    }

    let mut curve = Curve3D::new();
    for pt in &req.points {
        curve.add_point(
            pt.position,
            pt.in_tangent.unwrap_or([0.0, 0.0, 0.0]),
            pt.out_tangent.unwrap_or([0.0, 0.0, 0.0]),
            0.0,
        );
    }
    let total_len = curve.get_baked_length();

    let mut noise = FastNoiseLite::new(req.noise.seed as i32);
    noise.frequency = req.noise.frequency.max(1e-5);
    noise.fractal_type = FractalType::Fbm;
    noise.fractal_octaves = req.noise.octaves.clamp(1, 8);
    noise.fractal_lacunarity = req.noise.lacunarity.max(1.0);
    noise.fractal_gain = req.noise.gain.clamp(0.0, 1.0);

    let sample_n = req.sample_count.clamp(2, 256);
    let mut samples = Vec::with_capacity(sample_n);
    for i in 0..sample_n {
        let frac = (i as f32) / ((sample_n - 1) as f32);
        let target_dist = frac * total_len;
        let sample = curve.sample_baked_with_rotation(target_dist, false, false);
        let noise_val =
            noise.get_noise_3d(sample.position[0], sample.position[1], sample.position[2]);
        let displaced = [
            sample.position[0],
            sample.position[1] + noise_val * req.noise.amplitude,
            sample.position[2],
        ];
        samples.push(json!({
            "offset": target_dist,
            "t": frac,
            "position": sample.position,
            "tangent": sample.forward,
            "noise_value": noise_val,
            "displaced_position": displaced,
        }));
    }

    Ok(json!({
        "point_count": req.points.len(),
        "baked_length": total_len,
        "sample_count": samples.len(),
        "samples": samples,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HarnessRpcServer, HarnessSession};
    use foreplay_ir::IrScene;

    #[test]
    fn mcp_nav_bake_tile_and_find_path_roundtrip() {
        let mut session = HarnessSession::new(IrScene::new("NavMcpScene"));

        // Bake a 6m x 6m elevated walkable floor quad via JSON-RPC
        let bake_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "foreplay/nav_bake_tile",
            "params": {
                "vertices": [
                    [-3.0, 0.0, -3.0],
                    [ 3.0, 0.0, -3.0],
                    [ 3.0, 0.0,  3.0],
                    [-3.0, 0.0,  3.0]
                ],
                "triangles": [[0, 2, 1], [0, 3, 2]],
                "cell_size": 0.25,
                "cell_height": 0.1,
                "agent_radius": 0.25
            }
        });
        let bake_res: Value = serde_json::from_str(&HarnessRpcServer::handle_json(
            &mut session,
            &bake_req.to_string(),
        ))
        .unwrap();
        assert!(
            bake_res["result"]["polygon_count"].as_u64().unwrap() >= 1,
            "expected baked polygons: {bake_res}"
        );

        // Build two disconnected quads linked by an off-mesh jump link and simulate 2 ORCA crowd agents
        let find_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "foreplay/nav_find_path",
            "params": {
                "polygons": [
                    [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 0.0, 4.0], [0.0, 0.0, 4.0]],
                    [[10.0, 2.0, 0.0], [14.0, 2.0, 0.0], [14.0, 2.0, 4.0], [10.0, 2.0, 4.0]]
                ],
                "start": [1.0, 0.0, 2.0],
                "target": [13.0, 2.0, 2.0],
                "agent_layers": 1,
                "links": [{
                    "id": 42,
                    "from": [3.5, 0.0, 2.0],
                    "to": [10.5, 2.0, 2.0],
                    "bidirectional": false,
                    "layers": 1,
                    "kind": "jump"
                }],
                "crowd_agents": [
                    { "id": 1, "position": [0.0, 0.0, 0.0], "preferred_velocity": [2.0, 0.0, 0.0] },
                    { "id": 2, "position": [2.0, 0.0, 0.05], "preferred_velocity": [-2.0, 0.0, 0.0] }
                ],
                "crowd_steps": 10,
                "dt": 0.05
            }
        });
        let find_res: Value = serde_json::from_str(&HarnessRpcServer::handle_json(
            &mut session,
            &find_req.to_string(),
        ))
        .unwrap();
        assert_eq!(find_res["result"]["found"], true);
        assert_eq!(find_res["result"]["off_mesh_links_used"], 1);
        assert!(find_res["result"]["waypoint_count"].as_u64().unwrap() >= 3);
        assert_eq!(
            find_res["result"]["crowd_agents"].as_array().unwrap().len(),
            2
        );
    }

    #[test]
    fn mcp_csg_boolean_op_watertight_subtraction() {
        let mut session = HarnessSession::new(IrScene::new("CsgMcpScene"));
        let req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "foreplay/csg_boolean_op",
            "params": {
                "op": "subtraction",
                "a": { "kind": "box", "size": [2.0, 2.0, 2.0] },
                "b": { "kind": "box", "size": [1.0, 1.0, 1.0] },
                "a_transform": { "position": [0.0, 0.0, 0.0] },
                "b_transform": { "position": [0.0, 0.5, 0.0] },
                "include_mesh": false
            }
        });
        let res: Value = serde_json::from_str(&HarnessRpcServer::handle_json(
            &mut session,
            &req.to_string(),
        ))
        .unwrap();
        assert_eq!(res["result"]["is_watertight"], true);
        assert!(res["result"]["triangle_count"].as_u64().unwrap() > 12);
        let vol = res["result"]["signed_volume"].as_f64().unwrap();
        assert!((vol - 7.0).abs() < 0.05, "expected volume ~7.0, got {vol}");
    }

    #[test]
    fn mcp_gdshader_compile_and_reflect_spatial_all_domains_and_error() {
        let mut session = HarnessSession::new(IrScene::new("ShaderMcpScene"));
        let src = r#"
            shader_type spatial;
            render_mode cull_disabled, unshaded;
            uniform float roughness_scale : hint_range(0.0, 1.0) = 0.5;
            uniform vec4 tint : source_color;
            varying vec2 v_uv;
            void vertex() {
                v_uv = UV;
            }
            void fragment() {
                ALBEDO = tint.rgb * roughness_scale * v_uv.x;
            }
        "#;
        let req = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "foreplay/gdshader_compile_and_reflect",
            "params": { "source": src }
        });
        let res: Value = serde_json::from_str(&HarnessRpcServer::handle_json(
            &mut session,
            &req.to_string(),
        ))
        .unwrap();
        assert_eq!(res["result"]["valid"], true);
        assert_eq!(res["result"]["shader_type"], "spatial");
        assert_eq!(
            res["result"]["render_modes"],
            json!(["cull_disabled", "unshaded"])
        );
        assert_eq!(res["result"]["render_state"]["cull_mode"], "disabled");
        assert_eq!(res["result"]["render_state"]["unshaded"], true);
        assert_eq!(res["result"]["uniforms"].as_array().unwrap().len(), 2);
        assert_eq!(res["result"]["uniforms"][0]["byte_offset"], 0);
        assert_eq!(res["result"]["uniforms"][1]["byte_offset"], 16);
        assert_eq!(res["result"]["varyings"][0]["name"], "v_uv");
        assert_eq!(res["result"]["varyings"][0]["varying_type"], "vec2");
        assert_eq!(res["result"]["stage_mask"]["vertex"], true);
        assert_eq!(res["result"]["stage_mask"]["fragment"], true);
        assert_eq!(res["result"]["has_fragment_stage"], true);
        assert!(
            res["result"]["wgsl"]
                .as_str()
                .unwrap()
                .contains("roughness_scale: f32")
        );

        // Verify all 5 domains compile and reflect full stage masks
        for (domain, shader_src, expected_entry) in [
            (
                "canvas_item",
                "shader_type canvas_item;\nrender_mode blend_add;\nvoid fragment() { COLOR = vec4(1.0); }",
                "fs_main",
            ),
            (
                "particles",
                "shader_type particles;\nrender_mode keep_data;\nvoid start() { ACTIVE = true; }\nvoid process() { VELOCITY = vec3(0.0, 1.0, 0.0); }",
                "process_main",
            ),
            (
                "sky",
                "shader_type sky;\nrender_mode use_half_res_pass;\nvoid sky() { COLOR = vec3(0.2, 0.4, 0.8); }",
                "fs_main",
            ),
            (
                "fog",
                "shader_type fog;\nvoid fog() { DENSITY = 0.5; ALBEDO = vec3(0.8); }",
                "fog_main",
            ),
        ] {
            let domain_req = json!({
                "jsonrpc": "2.0",
                "id": 40,
                "method": "foreplay/gdshader_compile_and_reflect",
                "params": { "source": shader_src }
            });
            let domain_res: Value = serde_json::from_str(&HarnessRpcServer::handle_json(
                &mut session,
                &domain_req.to_string(),
            ))
            .unwrap();
            assert_eq!(domain_res["result"]["shader_type"], domain);
            assert!(
                domain_res["result"]["entry_points"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|e| e == expected_entry),
                "domain {domain} missing expected entry point {expected_entry}: {domain_res}"
            );
        }

        let bad_req = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "foreplay/gdshader_compile_and_reflect",
            "params": { "source": "void fragment() { ALBEDO = vec3(1.0); }" }
        });
        let bad_res: Value = serde_json::from_str(&HarnessRpcServer::handle_json(
            &mut session,
            &bad_req.to_string(),
        ))
        .unwrap();
        assert_eq!(bad_res["error"]["code"], -32602);
    }

    #[test]
    fn mcp_physics_step_character_and_raycast_3d() {
        let mut session = HarnessSession::new(IrScene::new("PhysicsMcpScene"));

        // Step sphere character moving +X above floor plane toward a wall AABB
        let step_req = json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "foreplay/physics_step_character",
            "params": {
                "position": [0.0, 0.55, 0.0],
                "velocity": [5.0, -2.0, 0.0],
                "dt": 0.02,
                "steps": 15,
                "collider": { "kind": "sphere", "radius": 0.5 },
                "static_aabbs": [{
                    "min": [1.0, 0.0, -2.0],
                    "max": [2.0, 3.0,  2.0],
                    "collision_layer": 1
                }]
            }
        });
        let step_res: Value = serde_json::from_str(&HarnessRpcServer::handle_json(
            &mut session,
            &step_req.to_string(),
        ))
        .unwrap();
        assert_eq!(step_res["result"]["is_on_floor"], true);
        let x = step_res["result"]["position"][0].as_f64().unwrap();
        assert!(
            x <= 0.55,
            "character should stop/slide against wall at x=1-0.5=0.5, got {x}"
        );

        // Raycast 3D against RapierSpace3D cuboid
        let ray_req = json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "foreplay/physics_raycast_3d",
            "params": {
                "from": [0.0, 1.0, 5.0],
                "to":   [0.0, 1.0, -5.0],
                "bodies": [{
                    "id": 9,
                    "position": [0.0, 1.0, 0.0],
                    "body_type": "fixed",
                    "shape": { "kind": "cuboid", "half_extents": [1.0, 1.0, 1.0] }
                }]
            }
        });
        let ray_res: Value = serde_json::from_str(&HarnessRpcServer::handle_json(
            &mut session,
            &ray_req.to_string(),
        ))
        .unwrap();
        assert_eq!(ray_res["result"]["hit"], true);
        assert_eq!(ray_res["result"]["body_id"], 9);
        let hit_z = ray_res["result"]["point"][2].as_f64().unwrap();
        assert!(
            (hit_z - 1.0).abs() < 1e-3,
            "expected hit z=1.0, got {hit_z}"
        );
        let nz = ray_res["result"]["normal"][2].as_f64().unwrap();
        assert!((nz - 1.0).abs() < 1e-3, "expected normal +Z, got {nz}");
    }

    #[test]
    fn mcp_curve3d_sample_and_noise_deterministic() {
        let mut session = HarnessSession::new(IrScene::new("CurveNoiseScene"));
        let req = json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "foreplay/curve3d_sample_and_noise",
            "params": {
                "points": [
                    { "position": [0.0, 0.0, 0.0], "out_tangent": [0.0, 2.0, 0.0] },
                    { "position": [4.0, 0.0, 0.0], "in_tangent": [0.0, 2.0, 0.0] }
                ],
                "sample_count": 9,
                "noise": { "seed": 2026, "frequency": 0.5, "octaves": 4, "amplitude": 1.5 }
            }
        });
        let res1 = HarnessRpcServer::handle_json(&mut session, &req.to_string());
        let res2 = HarnessRpcServer::handle_json(&mut session, &req.to_string());
        assert_eq!(res1, res2, "curve + noise evaluation must be deterministic");

        let parsed: Value = serde_json::from_str(&res1).unwrap();
        let baked_len = parsed["result"]["baked_length"].as_f64().unwrap();
        assert!(
            baked_len > 4.2,
            "curved Bezier arc length should exceed 4.0 chord, got {baked_len}"
        );
        let samples = parsed["result"]["samples"].as_array().unwrap();
        assert_eq!(samples.len(), 9);
        let mid_y = samples[4]["position"][1].as_f64().unwrap();
        assert!(mid_y > 1.0, "midpoint should arch upward, got y={mid_y}");
        let schemas = godot_mcp_tool_schemas();
        assert_eq!(schemas.as_array().unwrap().len(), GODOT_MCP_TOOLS.len());
    }
}
